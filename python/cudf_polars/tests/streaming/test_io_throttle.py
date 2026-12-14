# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl

from rapidsmpf.memory.buffer import MemoryType

from cudf_polars.engine.options import StreamingOptions
from cudf_polars.streaming.actor_graph.io_throttle import IOThrottle
from cudf_polars.streaming.actor_graph.utils import gather_in_task_group
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.utils.config import ConfigOptions, IOThrottleMode

if TYPE_CHECKING:
    from collections.abc import Callable


class FakeSpillManager:
    """Model of the rapidsmpf spill manager over a ``FakeBufferResource``."""

    def __init__(self, br: FakeBufferResource) -> None:
        self.br = br
        self.generation = 0
        self.asked: list[int] = []
        self.error: Exception | None = None

    def spill_generation(self, mem_type: MemoryType) -> int:
        return self.generation

    def spill(
        self, amount: int, mem_type: MemoryType | None = None, *, cause: Any = None
    ) -> int:
        if amount == 0:
            return 0
        self.generation += 1
        self.asked.append(amount)
        if self.error is not None:
            raise self.error
        freed = min(amount, self.br.spillable)
        self.br.spillable -= freed
        self.br.available += freed
        return freed

    def spill_to_make_headroom(
        self,
        headroom: int = 0,
        mem_type: MemoryType | None = None,
        *,
        cause: Any = None,
    ) -> tuple[int, int]:
        deficit = max(headroom - self.br.available, 0)
        return deficit, self.spill(deficit)


class FakeBufferResource:
    def __init__(
        self, *, available: int, spillable: int = 0, limit: int = 1 << 40
    ) -> None:
        self.available = available
        self.spillable = spillable
        self.limit = limit
        self.spill_manager = FakeSpillManager(self)

    def memory_available_for_reservation(self, mem_type: MemoryType) -> int:
        return self.available

    def memory_limit(self, mem_type: MemoryType) -> int:
        return self.limit


class FakeIRContext:
    async def to_thread(self, func: Callable[..., Any], *args: Any, **kwargs: Any):
        return func(*args, **kwargs)


def make_throttle(
    br: FakeBufferResource,
    mode: IOThrottleMode = IOThrottleMode.ON_SPILL,
    *,
    pressure: bool = True,
    **kwargs: Any,
) -> IOThrottle:
    throttle = IOThrottle(br, mode, **kwargs)
    if pressure:
        # A device spill request after the throttle was created switches it on.
        br.spill_manager.generation += 1
    return throttle


async def max_concurrent_reads(throttle: IOThrottle, nreads: int, need: int) -> int:
    inside = 0
    peak = 0

    async def read() -> None:
        nonlocal inside, peak
        async with throttle.read(need, FakeIRContext()):  # type: ignore[arg-type]
            inside += 1
            peak = max(peak, inside)
            for _ in range(3):
                await asyncio.sleep(0)
            inside -= 1

    await gather_in_task_group(*(read() for _ in range(nreads)))
    return peak


async def read_available(throttle: IOThrottle, br: FakeBufferResource, need: int):
    async with throttle.read(need, FakeIRContext()):  # type: ignore[arg-type]
        return br.available


def test_off_never_throttles() -> None:
    br = FakeBufferResource(available=0)
    throttle = make_throttle(br, IOThrottleMode.OFF)
    assert not throttle.active
    assert asyncio.run(max_concurrent_reads(throttle, 4, need=10)) == 4
    assert br.spill_manager.asked == []


def test_one_read_at_a_time_from_the_first_spill() -> None:
    br = FakeBufferResource(available=100)
    br.spill_manager.spill(1)  # Before the throttle: doesn't count.
    throttle = make_throttle(br, pressure=False)
    assert not throttle.active
    assert asyncio.run(max_concurrent_reads(throttle, 4, need=10)) == 4
    br.spill_manager.spill(0)
    assert not throttle.active
    br.spill_manager.spill(1)
    assert throttle.active
    assert asyncio.run(max_concurrent_reads(throttle, 4, need=10)) == 1


def test_gate_spills_the_deficit() -> None:
    br = FakeBufferResource(available=10, spillable=100)
    throttle = make_throttle(br)
    assert asyncio.run(read_available(throttle, br, 50)) == 50
    assert br.spill_manager.asked == [40]


def test_gate_waits_while_memory_is_released() -> None:
    br = FakeBufferResource(available=0)
    throttle = make_throttle(br, stall_window=0.5)

    async def release() -> None:
        for _ in range(10):
            await asyncio.sleep(0.02)
            br.available += 10

    async def run() -> int:
        available, _ = await gather_in_task_group(
            read_available(throttle, br, 100), release()
        )
        return available

    assert asyncio.run(run()) >= 100


def test_gate_goes_ahead_after_a_stall() -> None:
    br = FakeBufferResource(available=10)
    throttle = make_throttle(br, stall_window=0.05)
    with pytest.warns(RuntimeWarning, match="without progress"):
        assert asyncio.run(read_available(throttle, br, 100)) == 10


def test_stall_is_remembered_until_progress() -> None:
    br = FakeBufferResource(available=10)
    throttle = make_throttle(br, stall_window=0.05)
    with pytest.warns(RuntimeWarning, match="without progress"):
        assert asyncio.run(read_available(throttle, br, 100)) == 10
    # Without progress, the next read goes ahead after a single spill attempt.
    br.spill_manager.asked.clear()
    assert asyncio.run(read_available(throttle, br, 100)) == 10
    assert br.spill_manager.asked == [90]
    # Once spilling frees memory, reads wait for room again.
    br.spillable = 100
    assert asyncio.run(read_available(throttle, br, 100)) == 100


def test_spill_error_counts_as_no_progress() -> None:
    br = FakeBufferResource(available=10, spillable=100)
    throttle = make_throttle(br, stall_window=0.05)
    br.spill_manager.error = RuntimeError("spill target is full")
    with pytest.warns(RuntimeWarning, match="without progress"):
        assert asyncio.run(read_available(throttle, br, 100)) == 10


def test_need_is_capped_at_the_device_limit() -> None:
    br = FakeBufferResource(available=100, limit=100)
    throttle = make_throttle(br)
    asyncio.run(read_available(throttle, br, 1000))
    assert br.spill_manager.asked == []


def test_zero_byte_read_is_not_gated() -> None:
    br = FakeBufferResource(available=-10)
    throttle = make_throttle(br, stall_window=10.0)
    asyncio.run(read_available(throttle, br, 0))
    assert br.spill_manager.asked == []


def test_first_device_spill_switches_the_throttle(spmd_engine_factory) -> None:
    engine = spmd_engine_factory(StreamingOptions())
    context = engine.context
    context.br().spill_manager.spill(1, MemoryType.DEVICE)
    throttle = IOThrottle.from_context(context, IOThrottleMode.ON_SPILL)
    assert not throttle.active
    context.br().spill_manager.spill(1, MemoryType.DEVICE)
    assert throttle.active
    assert not IOThrottle.from_context(context, IOThrottleMode.ON_SPILL).active


@pytest.fixture
def source(tmp_path) -> pl.LazyFrame:
    for i in range(4):
        pl.DataFrame(
            {"a": list(range(i * 50, (i + 1) * 50))[::-1], "b": [i] * 50}
        ).write_parquet(tmp_path / f"part.{i}.parquet")
    return pl.scan_parquet(tmp_path / "*.parquet")


@pytest.mark.parametrize("mode", ["on_spill", "off"])
@pytest.mark.parametrize("parquet", [True, False])
def test_reads_are_gated_under_pressure(
    spmd_engine_factory,
    monkeypatch: pytest.MonkeyPatch,
    source: pl.LazyFrame,
    mode: str,
    *,
    parquet: bool,
) -> None:
    from cudf_polars.streaming.actor_graph import io
    from cudf_polars.streaming.actor_graph.collectives import sort

    engine = spmd_engine_factory(
        StreamingOptions(
            io_throttle=mode,
            max_rows_per_partition=20,
            target_partition_size=1_000,
            fallback_mode="raise",
            raise_on_fail=True,
        )
    )
    throttles: list[IOThrottle] = []
    # Whether the throttle was held, for each scan read and sort replay chunk.
    held: dict[str, list[bool]] = {"scan": [], "sort": []}
    original_from_context = IOThrottle.from_context

    def from_context(*args: Any, **kwargs: Any) -> IOThrottle:
        throttle = original_from_context(*args, **kwargs)
        # Act as if the rank already needed to spill.
        throttle._pressure = throttle._mode == IOThrottleMode.ON_SPILL
        throttles.append(throttle)
        return throttle

    def spy(name: str, func: Callable[..., Any]) -> Callable[..., Any]:
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            held[name].append(throttles[-1]._lock.locked())
            return await func(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(IOThrottle, "from_context", from_context)
    monkeypatch.setattr(io, "reserve_memory", spy("scan", io.reserve_memory))
    monkeypatch.setattr(
        sort,
        "make_table_chunks_available_or_wait",
        spy("sort", sort.make_table_chunks_available_or_wait),
    )
    q = (source if parquet else pl.LazyFrame(source.collect())).sort("a")
    assert_gpu_result_equal(q, engine=engine)
    assert held["scan"]
    assert held["sort"]
    expected = mode == "on_spill"
    assert set(held["scan"]) == {expected}
    assert set(held["sort"]) == {expected}


def test_config_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDF_POLARS__EXECUTOR__IO_THROTTLE", raising=False)
    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
    assert config.executor.io_throttle == IOThrottleMode.ON_SPILL


def test_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__IO_THROTTLE", "off")
    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
    assert config.executor.io_throttle == IOThrottleMode.OFF


def test_config_invalid() -> None:
    with pytest.raises(ValueError, match="'foo' is not a valid IOThrottleMode"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(executor="streaming", executor_options={"io_throttle": "foo"})
        )


def test_stall_timeout_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(
        "CUDF_POLARS__EXECUTOR__IO_THROTTLE_STALL_TIMEOUT", raising=False
    )
    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
    assert config.executor.io_throttle_stall_timeout == 30.0
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming", executor_options={"io_throttle_stall_timeout": 5}
        )
    )
    assert config.executor.io_throttle_stall_timeout == 5.0
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__IO_THROTTLE_STALL_TIMEOUT", "2.5")
    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
    assert config.executor.io_throttle_stall_timeout == 2.5


@pytest.mark.parametrize("value", [0, -1.0, float("inf"), float("nan")])
def test_stall_timeout_invalid(value: float) -> None:
    with pytest.raises(ValueError, match="io_throttle_stall_timeout must be positive"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"io_throttle_stall_timeout": value},
            )
        )


def test_stall_timeout_reaches_the_throttle(
    spmd_engine_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = spmd_engine_factory(
        StreamingOptions(io_throttle_stall_timeout=7.0, fallback_mode="raise")
    )
    windows: list[float] = []
    original_from_context = IOThrottle.from_context

    def from_context(*args: Any, **kwargs: Any) -> IOThrottle:
        throttle = original_from_context(*args, **kwargs)
        windows.append(throttle._stall_window)
        return throttle

    monkeypatch.setattr(IOThrottle, "from_context", from_context)
    pl.LazyFrame({"a": [3, 1, 2]}).sort("a").collect(engine=engine)
    assert windows == [7.0]
