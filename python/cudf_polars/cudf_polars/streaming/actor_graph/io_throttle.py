# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-rank throttling of reads under device memory pressure."""

from __future__ import annotations

import asyncio
import contextlib
import time
import warnings
from typing import TYPE_CHECKING

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import SpillCause, SpillReason
from rapidsmpf.statistics import Formatter

from cudf_polars.utils.config import IOThrottleMode

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from rapidsmpf.memory.buffer_resource import BufferResource
    from rapidsmpf.memory.reservation_events import ReservationContext
    from rapidsmpf.statistics import Statistics
    from rapidsmpf.streaming.core.context import Context

    from cudf_polars.dsl.ir import IRExecutionContext


# Sleep between two gate passes when a spill freed less than asked.
_RETRY_INTERVAL = 0.05


class IOThrottle:
    """
    Throttle the reads of a rank once its device memory is under pressure.

    A read is a producer that brings new data into device memory and that
    nothing already held depends on: a scan read, or the sort's replay of its
    buffered chunks into the shuffle. Until the rank first needs to spill
    device memory after the throttle is created, reads run ungated. From then
    on, at most one read runs at a time, and it waits until the device has room
    for it, asking the spill manager to make that room. A wait that makes no
    progress for ``stall_window`` seconds goes ahead anyway, so a rank with
    nothing left to spill does not hang. After such a stall, reads go ahead
    after one spill attempt until a spill frees memory or device room grows
    again.

    Parameters
    ----------
    br
        The buffer resource of the rank.
    mode
        When to throttle.
    statistics
        The statistics of the rank. The throttle records its waits there when
        enabled.
    stall_window
        Seconds a wait may go without progress before the read goes ahead.
    """

    def __init__(
        self,
        br: BufferResource,
        mode: IOThrottleMode,
        *,
        statistics: Statistics | None = None,
        stall_window: float = 30.0,
    ) -> None:
        self._br = br
        self._mode = IOThrottleMode(mode)
        self._statistics = statistics
        self._stall_window = stall_window
        self._lock = asyncio.Lock()
        self._warned = False
        # Device room at the last stall, while no progress has been made since.
        self._stalled_at: int | None = None
        # The device spill count when the throttle was created. The throttle
        # switches on once the count moves past it.
        self._generation = br.spill_manager.spill_generation(MemoryType.DEVICE)
        self._pressure = False

    @classmethod
    def from_context(
        cls, context: Context, mode: IOThrottleMode, *, stall_window: float = 30.0
    ) -> IOThrottle:
        """
        Create the throttle of a rank for one network run.

        Parameters
        ----------
        context
            The rapidsmpf context of the rank.
        mode
            When to throttle.
        stall_window
            Seconds a wait may go without progress before the read goes ahead.

        Returns
        -------
        The throttle.
        """
        return cls(
            context.br(),
            mode,
            statistics=context.statistics(),
            stall_window=stall_window,
        )

    @property
    def active(self) -> bool:
        """Whether reads are currently throttled."""
        if not self._pressure and self._mode != IOThrottleMode.OFF:
            generation = self._br.spill_manager.spill_generation(MemoryType.DEVICE)
            if generation != self._generation:
                self._pressure = True
                self._add_stat("io-throttle-switch", 1, Formatter.Default)
        return self._pressure

    @contextlib.asynccontextmanager
    async def read(
        self,
        need: int,
        ir_context: IRExecutionContext,
        reservation_context: ReservationContext | None = None,
    ) -> AsyncIterator[None]:
        """
        Admit one read.

        Hold the returned context until the read has allocated its output.

        Parameters
        ----------
        need
            Device memory the read allocates, in bytes.
        ir_context
            The execution context of the reading actor. Spilling runs on its
            thread pool.
        reservation_context
            Attribution of the spills the wait asks for.
        """
        if not self.active:
            yield
            return
        async with self._lock:
            await self._wait_for_room(need, ir_context, reservation_context)
            yield

    async def _wait_for_room(
        self,
        need: int,
        ir_context: IRExecutionContext,
        reservation_context: ReservationContext | None,
    ) -> None:
        br = self._br
        need = min(need, br.memory_limit(MemoryType.DEVICE))
        if need <= 0:
            return
        available = br.memory_available_for_reservation(MemoryType.DEVICE)
        if available >= need:
            return
        cause = SpillCause(
            reason=SpillReason.HEADROOM_REQUEST, trigger=reservation_context
        )
        start = last_progress = time.monotonic()
        best = available
        if self._stalled_at is not None and available > self._stalled_at:
            self._stalled_at = None  # Room grew since the stall.
        spilled_total = 0
        stalled = False
        while available < need:
            try:
                # Waits for a spill already running, then spills the deficit
                # it finds under the spill lock.
                deficit, spilled = await ir_context.to_thread(
                    br.spill_manager.spill_to_make_headroom,
                    need,
                    MemoryType.DEVICE,
                    cause=cause,
                )
            except Exception:
                # A spill function failed, e.g. its target memory is full.
                deficit, spilled = need - available, 0
            spilled_total += spilled
            available = br.memory_available_for_reservation(MemoryType.DEVICE)
            if deficit == 0 or available >= need:
                break
            now = time.monotonic()
            if spilled > 0 or available > best:
                self._stalled_at = None
                last_progress = now
                best = max(best, available)
            elif (
                self._stalled_at is not None
                or now - last_progress >= self._stall_window
            ):
                stalled = True
                self._stalled_at = available
                break
            if spilled < deficit:
                await asyncio.sleep(_RETRY_INTERVAL)
        self._add_stat("io-throttle-wait", time.monotonic() - start, Formatter.Duration)
        self._add_stat("io-throttle-spilled", spilled_total, Formatter.Bytes)
        if stalled:
            self._add_stat("io-throttle-stalled", 1, Formatter.Default)
            if not self._warned:
                self._warned = True
                warnings.warn(
                    f"io_throttle: a read waited {self._stall_window:g} s for "
                    f"{need} bytes of device memory without progress, and goes "
                    f"ahead with {available} bytes available for reservation. "
                    "Device memory is held by data that cannot be spilled.",
                    RuntimeWarning,
                    stacklevel=1,
                )

    def _add_stat(self, name: str, value: float, formatter: Formatter) -> None:
        stats = self._statistics
        if stats is None or not stats.enabled:
            return
        stats.add_report_entry(name, [name], formatter)
        stats.add_stat(name, value)
