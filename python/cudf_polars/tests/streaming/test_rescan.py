# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for rescanning a shared scan instead of buffering it in a fanout."""

from __future__ import annotations

import concurrent.futures
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl

from cudf_polars import Translator
from cudf_polars.dsl.traversal import traversal
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.engine.spmd import SPMDEngine
from cudf_polars.streaming.actor_graph import io as actor_io
from cudf_polars.streaming.actor_graph.collectives import (
    ReserveOpIDs,
    collective_id_scope,
)
from cudf_polars.streaming.actor_graph.core import determine_fanout_nodes
from cudf_polars.streaming.io import StreamingScan
from cudf_polars.streaming.parallel import lower_ir_graph
from cudf_polars.streaming.statistics import collect_statistics
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.testing.io import make_partitioned_source
from cudf_polars.utils.config import ConfigOptions, parse_rescan_threshold

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from cudf_polars.dsl.ir import IR
    from cudf_polars.engine.core import StreamingEngine
    from cudf_polars.streaming.actor_graph.dispatch import FanoutInfo

pytestmark = [pytest.mark.spmd]

# Pinned so that the scan plan does not depend on `min_device_size`.
SMALL_PARTITIONS = {"max_rows_per_partition": 500, "target_partition_size": 4096}


@pytest.fixture
def source(tmp_path: Path) -> pl.LazyFrame:
    df = pl.DataFrame(
        {"k": [i % 50 for i in range(2_000)], "v": range(2_000), "x": range(2_000)}
    )
    make_partitioned_source(df, tmp_path, "parquet", n_files=4)
    return pl.scan_parquet(tmp_path)


def groupby_joined_back(lf: pl.LazyFrame) -> pl.LazyFrame:
    # The shape of TPC-H Q18.
    totals = (
        lf.group_by("k")
        .agg(pl.col("v").sum().alias("total"))
        .filter(pl.col("total") > 0)
    )
    return lf.join(totals, on="k").select("k", "v", "total")


def unique_joined_back(lf: pl.LazyFrame) -> pl.LazyFrame:
    keys = lf.select(pl.col("k").alias("key")).unique()
    return lf.join(keys, left_on="k", right_on="key", how="left", coalesce=False)


def self_join(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.join(lf.select("k", pl.col("v").alias("w")), on="k")


def fanouts(
    q: pl.LazyFrame, executor_options: dict[str, Any], *, nranks: int = 1
) -> dict[IR, FanoutInfo]:
    engine = pl.GPUEngine(
        executor="streaming",
        executor_options={**SMALL_PARTITIONS, **executor_options},
    )
    config = ConfigOptions.from_polars_engine(engine)
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        stats = collect_statistics(ir, config, executor)
    lowered = lower_ir_graph(ir, config, stats, nranks=nranks)
    root = lowered.lowered
    dep_count: defaultdict[IR, int] = defaultdict(int)
    for node in traversal([root]):
        for child in node.children:
            dep_count[child] += 1
    return determine_fanout_nodes(
        root,
        lowered.partition_info,
        dep_count,
        executor=config.executor,
        nranks=nranks,
    )


def scan_fanouts(
    q: pl.LazyFrame, executor_options: dict[str, Any], *, nranks: int = 1
) -> list[FanoutInfo]:
    return [
        info
        for node, info in fanouts(q, executor_options, nranks=nranks).items()
        if isinstance(node, StreamingScan)
    ]


def scan_estimate(q: pl.LazyFrame) -> int:
    """Return the estimated output size of the only scan in ``q``."""
    engine = pl.GPUEngine(executor="streaming", executor_options=SMALL_PARTITIONS)
    config = ConfigOptions.from_polars_engine(engine)
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        stats = collect_statistics(ir, config, executor)
    lowered = lower_ir_graph(ir, config, stats)
    (info,) = (
        info
        for node, info in lowered.partition_info.items()
        if isinstance(node, StreamingScan)
    )
    assert info.io_plan is not None
    assert info.io_plan.estimated_chunk_bytes is not None
    return info.count * info.io_plan.estimated_chunk_bytes


def lowered_scans(q: pl.LazyFrame, executor_options: dict[str, Any]) -> list[list[str]]:
    """Return the columns of each scan in the lowered graph of ``q``, sorted."""
    engine = pl.GPUEngine(
        executor="streaming", executor_options={**SMALL_PARTITIONS, **executor_options}
    )
    config = ConfigOptions.from_polars_engine(engine)
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        stats = collect_statistics(ir, config, executor)
    root = lower_ir_graph(ir, config, stats).lowered
    return sorted(
        list(node.schema)
        for node in traversal([root])
        if isinstance(node, StreamingScan)
    )


def test_rescan_detected(source: pl.LazyFrame) -> None:
    # Both consumers read all columns, so they share one scan that is rescanned.
    infos = scan_fanouts(groupby_joined_back(source), {"rescan_threshold": "0%"})
    assert len(infos) == 1
    assert infos[0].unbounded
    assert infos[0].rescan


def test_rescan_narrows(source: pl.LazyFrame) -> None:
    q = unique_joined_back(source)
    assert lowered_scans(q, {"rescan_threshold": "0%"}) == [["k"], ["k", "v", "x"]]
    assert scan_fanouts(q, {"rescan_threshold": "0%"}) == []
    assert lowered_scans(q, {"rescan_threshold": None}) == [["k", "v", "x"]]


@pytest.mark.parametrize(
    "executor_options",
    [{"rescan_threshold": 2**62}, {"rescan_threshold": None}],
    ids=["above_threshold", "disabled"],
)
def test_rescan_not_chosen(
    source: pl.LazyFrame, executor_options: dict[str, Any]
) -> None:
    infos = scan_fanouts(unique_joined_back(source), executor_options)
    assert len(infos) == 1
    assert infos[0].unbounded
    assert not infos[0].rescan


@pytest.mark.parametrize(
    "min_device_size,nranks,expected",
    [(1, 1, True), (0, 1, True), (2, 1, False), (1, 2, False)],
    ids=["at_threshold", "below", "above", "per_rank"],
)
def test_rescan_threshold(
    source: pl.LazyFrame, min_device_size: int, nranks: int, *, expected: bool
) -> None:
    # `min_device_size` is in units of the scan's estimated output size.
    q = groupby_joined_back(source)
    estimate = scan_estimate(q)
    (info,) = scan_fanouts(
        q,
        {"rescan_threshold": "100%", "min_device_size": min_device_size * estimate},
        nranks=nranks,
    )
    assert info.rescan is expected


@pytest.mark.parametrize("offset,expected", [(0, True), (1, False)])
def test_rescan_threshold_bytes(
    source: pl.LazyFrame, offset: int, *, expected: bool
) -> None:
    q = groupby_joined_back(source)
    (info,) = scan_fanouts(q, {"rescan_threshold": scan_estimate(q) + offset})
    assert info.rescan is expected


def test_rescan_requires_size_estimate(tmp_path: Path) -> None:
    df = pl.DataFrame({"k": [i % 50 for i in range(2_000)], "v": range(2_000)})
    make_partitioned_source(df, tmp_path, "csv", n_files=4)
    q = unique_joined_back(pl.scan_csv(tmp_path / "*"))
    (info,) = scan_fanouts(q, {"rescan_threshold": "0%"})
    assert info.unbounded
    assert not info.rescan


def test_rescan_requires_blocking_consumer(source: pl.LazyFrame) -> None:
    infos = scan_fanouts(self_join(source), {"rescan_threshold": "0%"})
    assert len(infos) == 1
    assert infos[0].unbounded
    assert not infos[0].rescan


def test_rescan_requires_scan() -> None:
    lf = pl.LazyFrame({"k": [i % 50 for i in range(2_000)], "v": range(2_000)})
    result = fanouts(unique_joined_back(lf), {"rescan_threshold": "0%"})
    assert result
    assert not any(info.rescan for info in result.values())


def test_scan_reserves_id_per_consumer(source: pl.LazyFrame) -> None:
    engine = pl.GPUEngine(executor="streaming")
    q = unique_joined_back(source)
    ir = Translator(q._ldf.visit(), engine).translate_ir()
    config = ConfigOptions.from_polars_engine(engine)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        stats = collect_statistics(ir, config, executor)
    root = lower_ir_graph(ir, config, stats).lowered
    with collective_id_scope(), ReserveOpIDs(root) as collective_id_map:
        (ids,) = (
            ids
            for node, ids in collective_id_map.items()
            if isinstance(node, StreamingScan)
        )
        assert len(ids) == 2
        all_ids = [i for ids in collective_id_map.values() for i in ids]
        assert len(set(all_ids)) == len(all_ids)


@pytest.mark.parametrize("query", [groupby_joined_back, unique_joined_back])
@pytest.mark.parametrize("threshold", ["0%", None], ids=["rescan", "fanout"])
def test_rescan_result(
    source: pl.LazyFrame,
    streaming_engine_factory: Callable[..., StreamingEngine],
    monkeypatch: pytest.MonkeyPatch,
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    threshold: str | None,
) -> None:
    collective_ids: list[int] = []
    scan_node = actor_io.scan_node

    def spy(*args: Any, **kwargs: Any) -> Any:
        collective_ids.append(kwargs["collective_id"])
        return scan_node(*args, **kwargs)

    monkeypatch.setattr(actor_io, "scan_node", spy)
    engine = streaming_engine_factory(
        StreamingOptions(max_rows_per_partition=500, rescan_threshold=threshold)
    )
    assert_gpu_result_equal(query(source), engine=engine, check_row_order=False)
    if not isinstance(engine, SPMDEngine):
        # The other engines build the network in worker processes.
        return
    if threshold is None:
        assert len(collective_ids) == 1
    else:
        assert len(collective_ids) == 2
        assert len(set(collective_ids)) == 2


@pytest.mark.parametrize(
    "env,expected",
    [("50%", "50%"), ("12GiB", "12GiB"), ("none", None), ("None", None)],
)
def test_rescan_threshold_env(
    monkeypatch: pytest.MonkeyPatch, env: str, expected: str | None
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__RESCAN_THRESHOLD", env)
    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
    assert config.executor.rescan_threshold == expected


@pytest.mark.parametrize("value", ["-1%", "nan%", "inf%", "x%", "abc", -1])
def test_rescan_threshold_invalid(value: str | int) -> None:
    with pytest.raises(ValueError, match="rescan_threshold must be a percentage"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming", executor_options={"rescan_threshold": value}
            )
        )


@pytest.mark.parametrize(
    "value,device_size,expected",
    [
        ("25%", 1000, 250),
        (" 25 %", 1000, 250),
        ("25%", None, None),
        ("1KiB", None, 1024),
        (4096, None, 4096),
    ],
)
def test_parse_rescan_threshold(
    value: str | int, device_size: int | None, expected: int | None
) -> None:
    assert parse_rescan_threshold(value, device_size) == expected


def test_rescan_threshold_none_roundtrip() -> None:
    options = StreamingOptions.from_dict(
        StreamingOptions(rescan_threshold=None).to_dict()
    )
    assert options.to_executor_options()["rescan_threshold"] is None
