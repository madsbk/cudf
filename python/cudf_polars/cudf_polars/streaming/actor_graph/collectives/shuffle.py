# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shuffle logic for the RapidsMPF streaming runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pylibcudf as plc
import pylibcudf.partitioning
from cudf_streaming.channel_metadata import (
    ChannelMetadata,
    HashScheme,
    Partitioning,
)
from cudf_streaming.partition_utils import (
    partition_and_pack_cost as py_partition_and_pack_cost,
    split_and_pack as py_split_and_pack,
    split_and_pack_cost as py_split_and_pack_cost,
    unpack_and_concat as py_unpack_and_concat,
    unpack_and_concat_cost as py_unpack_and_concat_cost,
)
from cudf_streaming.table_chunk import (
    TableChunk,
    make_table_chunks_available_or_wait,
)
from rapidsmpf.communicator.single import new_communicator as single_comm
from rapidsmpf.config import Options, get_environment_variables
from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.memory_reservation import opaque_memory_usage
from rapidsmpf.shuffler import PartitionAssignment
from rapidsmpf.streaming.coll.shuffler import ShufflerAsync
from rapidsmpf.streaming.core.actor import define_actor
from rapidsmpf.streaming.core.context import Context
from rapidsmpf.streaming.core.memory_reserve_or_wait import reserve_memory
from rapidsmpf.streaming.core.message import Message

from cudf_polars.containers import DataFrame
from cudf_polars.dsl.expr import Col
from cudf_polars.dsl.traversal import traversal
from cudf_polars.dsl.utils.naming import names_to_indices
from cudf_polars.quent._reservation_sites import ReservationSite
from cudf_polars.streaming.actor_graph.dispatch import (
    generate_ir_sub_network,
    ir_context_for_node,
)
from cudf_polars.streaming.actor_graph.nodes import shutdown_on_error
from cudf_polars.streaming.actor_graph.utils import (
    ChannelManager,
    _is_already_partitioned,
    recv_metadata,
    send_metadata,
)
from cudf_polars.streaming.shuffle import Shuffle
from cudf_polars.utils.cuda_stream import stream_ordered_after

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import TracebackType

    from cudf_streaming.table_chunk import AvailableTableChunk
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.memory.buffer_resource import BufferResource
    from rapidsmpf.memory.packed_data import PackedData
    from rapidsmpf.memory.reservation_events import ReservationContext
    from rapidsmpf.streaming.core.channel import Channel
    from rmm.pylibrmm.stream import Stream

    from cudf_polars.dsl.expr import NamedExpr
    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.actor_graph.core import SubNetGenerator
    from cudf_polars.typing import Schema


class ShuffleManager:
    """
    ShufflerAsync manager.

    Use as an async context manager, which releases the shuffler on exit.

    Parameters
    ----------
    context
        The streaming context.
    comm
        The communicator.
    num_partitions
        The number of partitions to shuffle into.
    collective_id
        The collective ID.
    partition_assignment, optional
        How to assign partition IDs to ranks: ROUND_ROBIN (default) or
        CONTIGUOUS. Use CONTIGUOUS for sort so each rank gets adjacent
        partition IDs and concatenation order matches global order.
    """

    class Inserter:
        """
        Context manager for the insert phase of a shuffle operation.

        Obtained via :meth:`ShuffleManager.inserting`. On exit, signals
        the end of insertion to all ranks by calling ``insert_finished()``.

        :meth:`insert_hash` and :meth:`insert_hash_keys` release the chunk
        they are given, so it must not be used afterwards. :meth:`insert_split`
        and :meth:`insert_index` leave the chunk to the caller.

        Parameters
        ----------
        manager
            The shuffle manager to insert into.
        """

        def __init__(self, manager: ShuffleManager):
            self._manager = manager

        async def insert_hash(
            self, chunk: AvailableTableChunk, columns_to_hash: tuple[int, ...]
        ) -> None:
            """
            Partition chunk by hash and insert into the shuffler.

            The chunk is reordered by partition with ``hash_partition`` and then
            released, which frees the device memory it owns. The reordered table
            is then packed and inserted.

            Parameters
            ----------
            chunk
                The chunk to partition. Must be available in device memory.
            columns_to_hash
                Indices of the columns of ``chunk`` to hash.

            Warnings
            --------
            The chunk is released by this call, so neither it nor any table
            returned by its ``table_view()`` may be used afterwards.
            """
            br = self._manager.context.br()
            stream = chunk.stream
            # The reorder and the pack each allocate the chunk's packed size.
            # Releasing the chunk in between frees the memory the pack needs,
            # so they are reserved one at a time.
            reservation = await reserve_memory(
                self._manager.context,
                py_split_and_pack_cost(chunk.table_view(), stream, br),
                # The chunk's data moves into the reordered table,
                # so nothing lasting is added.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            with opaque_memory_usage(reservation):
                partitioned_table, offsets = plc.partitioning.hash_partition(
                    chunk.table_view(),
                    list(columns_to_hash),
                    self._manager.num_partitions,
                    stream=stream,
                    mr=br.device_mr,
                )
            chunk.release()
            await self._insert_partitioned(partitioned_table, offsets, stream)

        async def insert_hash_keys(
            self,
            chunk: AvailableTableChunk,
            keys: tuple[NamedExpr, ...],
            schema: Schema,
        ) -> None:
            """
            Partition chunk by hash of ``keys`` evaluated over it, and insert.

            The keys are evaluated over the chunk into a key table, and the
            chunk is reordered by partition with ``hash_partition``. The key
            table and the chunk are then released, which frees the device
            memory they own. The reordered table is then packed and inserted.

            Parameters
            ----------
            chunk
                The chunk to partition. Must be available in device memory.
            keys
                The expressions to hash, evaluated over ``chunk``.
            schema
                The schema of ``chunk``.

            Warnings
            --------
            The chunk is released by this call, so neither it nor any table
            returned by its ``table_view()`` may be used afterwards.
            """
            br = self._manager.context.br()
            stream = chunk.stream
            # Three allocations of the chunk's packed size: the key table, the
            # reorder, then the pack. The pack is reserved after the chunk and
            # the key table are released.
            #
            # Charging the key table a whole chunk is an approximation, not a
            # bound. A key expression that expands its input evaluates to more
            # than the chunk's packed size and under-reserves.
            chunk_nbytes = py_split_and_pack_cost(chunk.table_view(), stream, br)
            reservation = await reserve_memory(
                self._manager.context,
                2 * chunk_nbytes,
                # The chunk's data moves into the reordered table and the key
                # table is freed.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            with opaque_memory_usage(reservation.split(chunk_nbytes)):
                key_table = _evaluate_key_table(chunk, keys, schema)
            with opaque_memory_usage(reservation):
                partitioned_table, offsets = plc.partitioning.hash_partition(
                    chunk.table_view(),
                    key_table,
                    self._manager.num_partitions,
                    stream=stream,
                    mr=br.device_mr,
                )
            del key_table
            chunk.release()
            await self._insert_partitioned(partitioned_table, offsets, stream)

        async def _insert_partitioned(
            self, partitioned_table: plc.Table, offsets: list[int], stream: Stream
        ) -> None:
            """
            Pack a table reordered by partition and insert it into the shuffler.

            Reserves the device memory of the pack before packing.

            Parameters
            ----------
            partitioned_table
                The table, with the rows of each partition contiguous.
            offsets
                The ``num_partitions + 1`` row offsets of the partitions in
                ``partitioned_table``, as returned by ``hash_partition``.
            stream
                CUDA stream on which ``partitioned_table`` was created and on
                which the pack runs.
            """
            br = self._manager.context.br()
            reservation = await reserve_memory(
                self._manager.context,
                py_split_and_pack_cost(partitioned_table, stream, br),
                # The reordered table moves into shuffler-owned packed buffers.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            self._manager.shuffler.insert(
                py_split_and_pack(
                    table=partitioned_table,
                    splits=list(offsets[1:-1]),
                    stream=stream,
                    br=br,
                    reservation=reservation,
                )
            )

        async def insert_split(
            self, chunk: AvailableTableChunk, splits: list[int]
        ) -> None:
            """Split chunk at the given indices and insert into the shuffler."""
            br = self._manager.context.br()
            reservation = await reserve_memory(
                self._manager.context,
                py_split_and_pack_cost(chunk.table_view(), chunk.stream, br),
                # The chunk's data moves into shuffler-owned packed buffers,
                # nothing lasting is added.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            self._manager.shuffler.insert(
                py_split_and_pack(
                    table=chunk.table_view(),
                    splits=splits,
                    stream=chunk.stream,
                    br=br,
                    reservation=reservation,
                )
            )

        async def insert_index(
            self,
            chunk: AvailableTableChunk,
            partition_map: AvailableTableChunk,
            *,
            ir_context: IRExecutionContext,
        ) -> None:
            """
            Partition chunk by a separate single-column partition-map and insert.

            Parameters
            ----------
            chunk
                The payload chunk to partition. Its schema is preserved
                unchanged in the shuffler output.
            partition_map
                Single-column ``TableChunk`` whose integer values give the
                target partition ID for each row. Must be row-aligned with
                ``chunk``.
            ir_context
                The IR execution context.
            """
            br = self._manager.context.br()
            # This covers the reorder plus the pack.
            reservation = await reserve_memory(
                self._manager.context,
                py_partition_and_pack_cost(chunk.table_view(), chunk.stream, br),
                # The chunk's data moves into shuffler-owned packed buffers,
                # nothing lasting is added.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            reorder_nbytes = py_split_and_pack_cost(
                chunk.table_view(), chunk.stream, br
            )
            with stream_ordered_after(
                ir_context.get_cuda_stream,
                upstreams=(chunk.stream, partition_map.stream),
            ) as stream:
                partition_map_col = partition_map.table_view().columns()[0]
                with opaque_memory_usage(reservation.split(reorder_nbytes)):
                    reordered, offsets = plc.partitioning.partition(
                        chunk.table_view(),
                        partition_map_col,
                        self._manager.num_partitions,
                        stream=stream,
                        mr=br.device_mr,
                    )
                self._manager.shuffler.insert(
                    py_split_and_pack(
                        table=reordered,
                        splits=list(offsets[1:-1]),
                        stream=stream,
                        br=br,
                        reservation=reservation,
                    )
                )

        async def __aenter__(self) -> ShuffleManager.Inserter:
            """Enter the context manager."""
            return self

        async def __aexit__(self, *args: object) -> None:
            """Exit the context manager, calling ``insert_finished()``."""
            await self._manager.shuffler.insert_finished()

    def __init__(
        self,
        context: Context,
        comm: Communicator,
        num_partitions: int,
        collective_id: int,
        *,
        partition_assignment: PartitionAssignment = PartitionAssignment.ROUND_ROBIN,
        reservation_context: ReservationContext | None,
    ):
        self.context = context
        self.comm = comm
        self.num_partitions = num_partitions
        self.collective_id = collective_id
        self.reservation_context = reservation_context
        self.shuffler = ShufflerAsync(
            context,
            comm,
            collective_id,
            num_partitions,
            partition_assignment=partition_assignment,
            reservation_context=self.reservation_context,
        )

    async def __aenter__(self) -> ShuffleManager:
        """Enter the context manager."""
        await self.shuffler.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Exit the context manager, releasing the shuffler."""
        await self.shuffler.__aexit__(exc_type, exc, tb)

    def inserting(self) -> ShuffleManager.Inserter:
        """Return a context manager for the insert phase."""
        return ShuffleManager.Inserter(self)

    def local_partitions(self) -> list[int]:
        """Get the local partition IDs for this rank."""
        return self.shuffler.local_partitions()

    async def extract_chunk(self, partition_id: int, stream: Stream) -> plc.Table:
        """
        Extract a chunk from the ShuffleManager.

        Parameters
        ----------
        partition_id
            The partition ID of the chunk to extract.
        stream
            The stream to use for chunk extraction.

        Returns
        -------
        The extracted table.
        """
        partitions = self.shuffler.extract(partition_id)
        reservation = await reserve_memory(
            self.context,
            py_unpack_and_concat_cost(partitions),
            # Representation change: the packed input is consumed as the
            # unpacked table is produced, at roughly the same size.
            net_memory_delta=0,
            reservation_context=self.reservation_context,
        )
        return py_unpack_and_concat(
            partitions=partitions,
            stream=stream,
            br=self.context.br(),
            reservation=reservation,
        )

    def extract_pieces(self, partition_id: int) -> list[PackedData]:
        """
        Extract raw packed items for a partition without unpacking.

        Parameters
        ----------
        partition_id
            The partition ID to extract.

        Returns
        -------
        list[PackedData]
            Raw packed items for the partition.
        """
        return self.shuffler.extract(partition_id)


class LocalRepartitioner:
    """
    Local re-partitioner that wraps a completed :class:`ShuffleManager`.

    Use as an async context manager, which releases the local shuffle on exit.
    The wrapped :class:`ShuffleManager` must stay open until then.

    Parameters
    ----------
    shuffle
        Completed inter-rank :class:`ShuffleManager` (insertion phase done).
        The repartitioner consumes whatever local partitions this rank owns.
    local_count
        Number of local output partitions to produce.
    """

    def __init__(self, shuffle: ShuffleManager, local_count: int) -> None:
        self._global_shuffle = shuffle
        self._br = shuffle.context.br()
        options = Options(get_environment_variables())
        local_comm = single_comm(options, shuffle.comm.progress_thread)
        local_ctx = Context(local_comm.logger, self._br, options)
        self._local_shuffle = ShuffleManager(
            local_ctx,
            local_comm,
            local_count,
            shuffle.collective_id,
            reservation_context=shuffle.reservation_context,
        )

    async def __aenter__(self) -> LocalRepartitioner:
        """Enter the context manager."""
        await self._local_shuffle.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Exit the context manager, releasing the local shuffle."""
        await self._local_shuffle.__aexit__(exc_type, exc, tb)

    def _iter_pieces(self) -> Iterator[Any]:
        for partition_id in self._global_shuffle.local_partitions():
            yield from self._global_shuffle.extract_pieces(partition_id)

    async def _unpack_table(self, piece: Any, stream: Stream) -> plc.Table | None:
        # TODO: batch pieces up to target_partition_size before unpacking
        pieces = [piece]
        reservation = await reserve_memory(
            self._global_shuffle.context,
            py_unpack_and_concat_cost(pieces),
            # Representation change: the packed input is consumed as the
            # unpacked table is produced, at roughly the same size.
            net_memory_delta=0,
            reservation_context=self._global_shuffle.reservation_context,
        )
        table = py_unpack_and_concat(
            pieces,
            stream=stream,
            br=self._br,
            reservation=reservation,
        )
        return None if table.num_rows() == 0 else table

    async def repartition_by_hash(
        self, *, columns_to_hash: tuple[int, ...], stream: Stream
    ) -> None:
        """
        Re-partition items by hash of the given columns.

        Parameters
        ----------
        columns_to_hash
            Tuple of column indices to use for hashing.
        stream
            CUDA stream for the unpack operation.
        """
        async with self._local_shuffle.inserting() as inserter:
            for piece in self._iter_pieces():
                table = await self._unpack_table(piece, stream)
                if table is not None:
                    chunk = TableChunk.from_pylibcudf_table(
                        table, stream, exclusive_view=True, br=self._br
                    )
                    del table
                    await inserter.insert_hash(chunk, columns_to_hash)
                    del chunk

    async def repartition_by_index(
        self,
        *,
        partition_col: int,
        stream: Stream,
        ir_context: IRExecutionContext,
        drop_partition_col: bool = True,
    ) -> None:
        """
        Re-partition items by a pre-computed integer column in the received data.

        Parameters
        ----------
        partition_col
            Index of the integer column whose values give the target
            local partition ID for each row.
        stream
            CUDA stream for the unpack operation.
        ir_context
            The IR execution context that provides the stream for the
            reorder in ``insert_index``.
        drop_partition_col
            If ``True`` (default), the partition column is stripped from the
            payload before inserting. If ``False``, it is kept in the output.
        """
        async with self._local_shuffle.inserting() as inserter:
            for piece in self._iter_pieces():
                table = await self._unpack_table(piece, stream)
                if table is None:
                    continue
                cols = table.columns()
                payload = TableChunk.from_pylibcudf_table(
                    plc.Table(
                        [
                            c
                            for i, c in enumerate(cols)
                            if not drop_partition_col or i != partition_col
                        ]
                    ),
                    stream,
                    exclusive_view=False,
                    br=self._br,
                )
                partition_map = TableChunk.from_pylibcudf_table(
                    plc.Table([cols[partition_col]]),
                    stream,
                    exclusive_view=False,
                    br=self._br,
                )
                await inserter.insert_index(
                    payload, partition_map, ir_context=ir_context
                )
                del cols, table, payload, partition_map

    def local_partitions(self) -> list[int]:
        """Return the local partition IDs."""
        return self._local_shuffle.local_partitions()

    async def extract_chunk(self, partition_id: int, stream: Stream) -> plc.Table:
        """
        Extract the table for *partition_id* from the local shuffle.

        Parameters
        ----------
        partition_id
            The local partition to extract.
        stream
            CUDA stream for the unpack operation.
        """
        return await self._local_shuffle.extract_chunk(partition_id, stream)


def _key_column_indices(
    keys: tuple[NamedExpr, ...], schema: Schema
) -> tuple[int, ...] | None:
    """Return column indices for simple column keys, or None for expressions."""
    names: list[str] = []
    for key in keys:
        if not isinstance(key.value, Col):
            return None
        names.append(key.value.name)
    return names_to_indices(names, schema)


def _ensure_pointwise_keys(keys: tuple[NamedExpr, ...]) -> None:
    if not all(expr.is_pointwise for expr in traversal([key.value for key in keys])):
        raise NotImplementedError("Shuffle requires pointwise key expressions.")


def _evaluate_key_table(
    chunk: AvailableTableChunk, keys: tuple[NamedExpr, ...], schema: Schema
) -> plc.Table:
    return _evaluate_keys(chunk.table_view(), chunk.stream, keys, schema)


def _evaluate_keys(
    table: plc.Table, stream: Stream, keys: tuple[NamedExpr, ...], schema: Schema
) -> plc.Table:
    df = DataFrame.from_table(
        table,
        list(schema.keys()),
        list(schema.values()),
        stream,
    )
    return plc.Table([key.evaluate(df).obj for key in keys])


# Target size of a stored piece of a two-step shuffle, and the share of the
# device memory limit one receive-side group may use.
_TWO_STEP_PIECE_BYTES = 128 * 2**20
_TWO_STEP_DEVICE_SHARE = 8
# The first receive-side group is at most this size, which stays under the
# ``size_type`` row limit for any row of at least one byte. Its bytes per row
# then cap later groups at ``_TWO_STEP_MAX_GROUP_ROWS`` rows.
_TWO_STEP_FIRST_GROUP_BYTES = 2**30
_TWO_STEP_MAX_GROUP_ROWS = 2**30


def _two_step_group_bytes(
    br: BufferResource, local_partition_count: int, override: int
) -> int:
    """Return the unpack cost of the received pieces one receive-side pass partitions."""
    if override > 0:
        return override
    by_output = max(1, local_partition_count) * _TWO_STEP_PIECE_BYTES
    limit = br.memory_limit(MemoryType.DEVICE)
    if limit <= 0:
        return by_output
    return max(1, min(by_output, limit // _TWO_STEP_DEVICE_SHARE))


def _rank_major_gather_map(
    gather_map: plc.Column,
    offsets: list[int],
    nranks: int,
    stream: Stream,
    mr: Any,
) -> tuple[plc.Column, list[int]]:
    """
    Reorder a gather map grouped by partition so it is grouped by owning rank.

    Partition ``pid`` is owned by rank ``pid % nranks``. The segments of each
    rank's partitions are made adjacent, in increasing partition order.

    Parameters
    ----------
    gather_map
        Row indices grouped by partition, as returned by
        ``hash_partition_indices``.
    offsets
        The ``num_partitions + 1`` partition offsets into ``gather_map``.
    nranks
        The number of ranks.
    stream
        CUDA stream for the reorder.
    mr
        Device memory resource for the reordered map.

    Returns
    -------
    The reordered gather map and the ``nranks + 1`` rank offsets into it.
    """
    num_partitions = len(offsets) - 1
    bounds: list[int] = []
    rank_offsets = [0]
    for rank in range(nranks):
        nrows = 0
        for pid in range(rank, num_partitions, nranks):
            start, stop = offsets[pid], offsets[pid + 1]
            if stop > start:
                bounds.extend((start, stop))
                nrows += stop - start
        rank_offsets.append(rank_offsets[-1] + nrows)
    if len(bounds) <= 2:
        # Zero or one non-empty partition, already in place.
        return gather_map, rank_offsets
    segments = plc.copying.slice(gather_map, bounds, stream=stream)
    return plc.concatenate.concatenate(segments, stream=stream, mr=mr), rank_offsets


class TwoStepHashShuffle:
    """
    Hash shuffle that exchanges one piece per destination rank.

    Has the same output as a :class:`ShuffleManager` hash shuffle with
    ``ROUND_ROBIN`` partition assignment: the same rows in the same partition
    IDs on the same ranks. Each insert is split into one piece per destination
    rank and exchanged through a shuffler with ``nranks`` partitions. When
    insertion finishes, the receiving rank concatenates the received pieces in
    groups, hash partitions each group into ``num_partitions`` and stores the
    pieces in a local single-rank shuffler, from which the partitions are
    extracted.

    Use as an async context manager, which releases both shufflers on exit.

    Parameters
    ----------
    context
        The streaming context.
    comm
        The communicator. Must have more than one rank.
    num_partitions
        The number of partitions to shuffle into.
    collective_id
        The collective ID.
    columns_to_hash
        Indices of the columns to hash, or ``None`` to hash ``keys``.
    keys
        The pointwise expressions to hash when ``columns_to_hash`` is ``None``.
    schema
        The schema of the inserted chunks, used to evaluate ``keys``.
    get_cuda_stream
        Returns the CUDA stream for the receive-side partitioning.
    group_bytes
        Unpack cost (see ``unpack_and_concat_cost``) of the received pieces
        partitioned at a time, or ``0`` to derive it from the local partition
        count and the device memory limit. Groups are also kept under
        ``2**30`` rows.
    reservation_context
        The reservation context for device memory reservations.
    """

    class Inserter:
        """
        Context manager for the insert phase of a two-step shuffle.

        Obtained via :meth:`TwoStepHashShuffle.inserting`. On exit, it
        finishes the exchange and partitions the received data on this rank.

        :meth:`insert_hash` and :meth:`insert_hash_keys` release the chunk
        they are given, so it must not be used afterwards. The hash keys
        they are given must be the ones the shuffle was created with.

        Parameters
        ----------
        manager
            The shuffle to insert into.
        """

        def __init__(self, manager: TwoStepHashShuffle):
            self._manager = manager

        async def insert_hash(
            self, chunk: AvailableTableChunk, columns_to_hash: tuple[int, ...]
        ) -> None:
            """
            Partition chunk by hash of columns and insert.

            Parameters
            ----------
            chunk
                The chunk to partition. Must be available in device memory.
                Released by this call.
            columns_to_hash
                Indices of the columns of ``chunk`` to hash. Must equal the
                shuffle's ``columns_to_hash``.
            """
            assert tuple(columns_to_hash) == self._manager._columns_to_hash
            await self._manager._insert(chunk)

        async def insert_hash_keys(
            self,
            chunk: AvailableTableChunk,
            keys: tuple[NamedExpr, ...],
            schema: Schema,
        ) -> None:
            """
            Partition chunk by hash of ``keys`` evaluated over it, and insert.

            Parameters
            ----------
            chunk
                The chunk to partition. Must be available in device memory.
                Released by this call.
            keys
                The expressions to hash. Must equal the shuffle's ``keys``.
            schema
                The schema of ``chunk``.
            """
            assert self._manager._columns_to_hash is None
            assert keys == self._manager._keys
            await self._manager._insert(chunk)

        async def __aenter__(self) -> TwoStepHashShuffle.Inserter:
            """Enter the context manager."""
            return self

        async def __aexit__(
            self, exc_type: type[BaseException] | None, *args: object
        ) -> None:
            """
            Exit the context manager, finishing the exchange.

            Without an exception, the received data is then partitioned into
            the local shuffler.
            """
            await self._manager._global.shuffler.insert_finished()
            if exc_type is None:
                await self._manager._partition_received()

    def __init__(
        self,
        context: Context,
        comm: Communicator,
        num_partitions: int,
        collective_id: int,
        *,
        columns_to_hash: tuple[int, ...] | None,
        keys: tuple[NamedExpr, ...] = (),
        schema: Schema | None = None,
        get_cuda_stream: Callable[[], Stream],
        group_bytes: int = 0,
        reservation_context: ReservationContext | None,
    ):
        if comm.nranks < 2:
            raise ValueError("TwoStepHashShuffle requires more than one rank")
        if columns_to_hash is None and (not keys or schema is None):
            raise ValueError("Hashing expressions requires keys and schema")
        self.context = context
        self.comm = comm
        self.num_partitions = num_partitions
        self.collective_id = collective_id
        self.reservation_context = reservation_context
        self._columns_to_hash = (
            None if columns_to_hash is None else tuple(columns_to_hash)
        )
        self._keys = keys
        self._schema = schema
        self._get_cuda_stream = get_cuda_stream
        self._br = context.br()
        self._owned = list(range(comm.rank, num_partitions, comm.nranks))
        self._group_bytes = _two_step_group_bytes(
            self._br, len(self._owned), group_bytes
        )
        self._group_limit = self._group_bytes
        self._min_bytes_per_row = 2**63
        # Partition ``r`` of the global shuffler is the piece for rank ``r``.
        self._global = ShuffleManager(
            context,
            comm,
            comm.nranks,
            collective_id,
            reservation_context=reservation_context,
        )
        options = Options(get_environment_variables())
        local_comm = single_comm(options, comm.progress_thread)
        local_ctx = Context(local_comm.logger, self._br, options)
        self._local = ShuffleManager(
            local_ctx,
            local_comm,
            num_partitions,
            collective_id,
            reservation_context=reservation_context,
        )

    async def __aenter__(self) -> TwoStepHashShuffle:
        """Enter the context manager."""
        await self._global.__aenter__()
        try:
            await self._local.__aenter__()
        except BaseException as e:
            await self._global.__aexit__(type(e), e, e.__traceback__)
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Exit the context manager, releasing both shufflers."""
        try:
            await self._local.__aexit__(exc_type, exc, tb)
        finally:
            await self._global.__aexit__(exc_type, exc, tb)

    def inserting(self) -> TwoStepHashShuffle.Inserter:
        """Return a context manager for the insert phase."""
        return TwoStepHashShuffle.Inserter(self)

    def local_partitions(self) -> list[int]:
        """Get the partition IDs this rank owns, as with ``ROUND_ROBIN``."""
        return list(self._owned)

    async def extract_chunk(self, partition_id: int, stream: Stream) -> plc.Table:
        """
        Extract a partition this rank owns.

        Parameters
        ----------
        partition_id
            The partition ID to extract.
        stream
            The stream to use for chunk extraction.

        Returns
        -------
        The extracted table.
        """
        return await self._local.extract_chunk(partition_id, stream)

    def _key_table(self, table: plc.Table, stream: Stream) -> plc.Table:
        if self._columns_to_hash is not None:
            columns = table.columns()
            return plc.Table([columns[i] for i in self._columns_to_hash])
        assert self._schema is not None
        return _evaluate_keys(table, stream, self._keys, self._schema)

    async def _insert(self, chunk: AvailableTableChunk) -> None:
        """Split chunk into one piece per destination rank and insert it."""
        stream = chunk.stream
        nranks = self.comm.nranks
        chunk_nbytes = py_split_and_pack_cost(chunk.table_view(), stream, self._br)
        # The key table (for expressions) and the reordered table each
        # allocate about the chunk's packed size. The gather map and its
        # rank-ordered copy, 8 bytes per row while both are alive, are not
        # reserved, like the scratch of ``hash_partition``.
        expression_keys = self._columns_to_hash is None
        reservation = await reserve_memory(
            self.context,
            (2 if expression_keys else 1) * chunk_nbytes,
            # The chunk's data moves into the reordered table and the key
            # table is freed.
            net_memory_delta=0,
            reservation_context=self.reservation_context,
        )
        with opaque_memory_usage(reservation):
            key_table = self._key_table(chunk.table_view(), stream)
            gather_map, offsets = plc.partitioning.hash_partition_indices(
                key_table,
                self.num_partitions,
                plc.partitioning.PartitionOrder.UNSTABLE,
                stream=stream,
                mr=self._br.device_mr,
            )
            del key_table
            gather_map, rank_offsets = _rank_major_gather_map(
                gather_map, offsets, nranks, stream, self._br.device_mr
            )
            reordered = plc.copying.gather(
                chunk.table_view(),
                gather_map,
                plc.copying.OutOfBoundsPolicy.DONT_CHECK,
                stream=stream,
                mr=self._br.device_mr,
            )
            del gather_map
        chunk.release()
        reservation = await reserve_memory(
            self.context,
            py_split_and_pack_cost(reordered, stream, self._br),
            # The reordered table moves into shuffler-owned packed buffers.
            net_memory_delta=0,
            reservation_context=self.reservation_context,
        )
        self._global.shuffler.insert(
            py_split_and_pack(
                table=reordered,
                splits=rank_offsets[1:-1],
                stream=stream,
                br=self._br,
                reservation=reservation,
            )
        )

    def _iter_groups(self, pieces: list[PackedData]) -> Iterator[list[PackedData]]:
        """
        Group received pieces, in order, by their unpack cost.

        A group is at most ``self._group_limit``, which is read for each piece
        so the caller can lower it between groups. A piece above the limit is
        a group of its own.
        """
        group: list[PackedData] = []
        group_nbytes = 0
        for piece in pieces:
            nbytes = py_unpack_and_concat_cost([piece])
            if group and group_nbytes + nbytes > self._group_limit:
                yield group
                group, group_nbytes = [], 0
            group.append(piece)
            group_nbytes += nbytes
        if group:
            yield group

    def _limit_group_rows(self, nbytes: int, nrows: int) -> None:
        """Lower the group limit so a group of rows this wide stays under the row cap."""
        if nrows == 0:
            return
        bytes_per_row = max(1, nbytes // nrows)
        self._min_bytes_per_row = min(self._min_bytes_per_row, bytes_per_row)
        self._group_limit = max(
            1,
            min(
                self._group_bytes,
                self._min_bytes_per_row * _TWO_STEP_MAX_GROUP_ROWS,
            ),
        )

    async def _partition_received(self) -> None:
        """Partition the received pieces into the local shuffler."""
        pieces = self._global.extract_pieces(self.comm.rank)
        # Until a group shows the bytes per row, groups stay small enough to
        # be under the row limit whatever the row width.
        self._group_limit = min(self._group_bytes, _TWO_STEP_FIRST_GROUP_BYTES)
        filled: set[int] = set()
        empty_template: plc.Table | None = None
        stream = self._get_cuda_stream()
        async with self._local.inserting():
            for group in self._iter_groups(pieces):
                nonempty, template = await self._insert_group(
                    group, stream, need_template=empty_template is None
                )
                filled.update(nonempty)
                if template is not None:
                    empty_template = template
            # Every owned partition gets at least one piece, so an empty
            # partition is extracted with its schema, as in a one-step shuffle.
            missing = [pid for pid in self._owned if pid not in filled]
            if missing and empty_template is not None:
                empty = py_split_and_pack(
                    table=empty_template,
                    splits=[0] * (len(missing) - 1),
                    stream=stream,
                    br=self._br,
                )
                self._local.shuffler.insert(
                    {pid: empty[i] for i, pid in enumerate(missing)}
                )

    async def _insert_group(
        self, group: list[PackedData], stream: Stream, *, need_template: bool
    ) -> tuple[list[int], plc.Table | None]:
        """
        Hash partition a group of received pieces into the local shuffler.

        Parameters
        ----------
        group
            The received pieces. They are consumed.
        stream
            CUDA stream for the unpack, the partitioning and the pack.
        need_template
            Whether to return an empty table with the schema of the pieces.

        Returns
        -------
        The partition IDs that got rows, and the empty table if requested
        and the pieces have columns.
        """
        reservation = await reserve_memory(
            self.context,
            py_unpack_and_concat_cost(group),
            # Representation change: the packed input is consumed as the
            # unpacked table is produced, at roughly the same size.
            net_memory_delta=0,
            reservation_context=self.reservation_context,
        )
        table = py_unpack_and_concat(
            group, stream=stream, br=self._br, reservation=reservation
        )
        template = (
            plc.copying.empty_like(table)
            if need_template and table.num_columns() > 0
            else None
        )
        if table.num_rows() == 0:
            return [], template
        nbytes = py_split_and_pack_cost(table, stream, self._br)
        self._limit_group_rows(nbytes, table.num_rows())
        reservation = await reserve_memory(
            self.context,
            (2 if self._columns_to_hash is None else 1) * nbytes,
            # The table's data moves into the partitioned table and the key
            # table is freed.
            net_memory_delta=0,
            reservation_context=self.reservation_context,
        )
        with opaque_memory_usage(reservation):
            key_table = self._key_table(table, stream)
            partitioned, offsets = plc.partitioning.hash_partition(
                table,
                key_table,
                self.num_partitions,
                stream=stream,
                mr=self._br.device_mr,
            )
            del key_table, table
        nonempty = [
            pid for pid in range(self.num_partitions) if offsets[pid + 1] > offsets[pid]
        ]
        nranks = self.comm.nranks
        if any(pid % nranks != self.comm.rank for pid in nonempty):
            raise RuntimeError(
                "Two-step shuffle received rows of a partition this rank does not own"
            )
        reservation = await reserve_memory(
            self.context,
            py_split_and_pack_cost(partitioned, stream, self._br),
            # The partitioned table moves into shuffler-owned packed buffers.
            net_memory_delta=0,
            reservation_context=self.reservation_context,
        )
        # Split only at the non-empty partitions, so no empty pieces are packed.
        packed = py_split_and_pack(
            table=partitioned,
            splits=[offsets[pid] for pid in nonempty[1:]],
            stream=stream,
            br=self._br,
            reservation=reservation,
        )
        del partitioned
        self._local.shuffler.insert({pid: packed[i] for i, pid in enumerate(nonempty)})
        return nonempty, template


def make_hash_shuffle(
    context: Context,
    comm: Communicator,
    num_partitions: int,
    collective_id: int,
    *,
    ir_context: IRExecutionContext,
    columns_to_hash: tuple[int, ...] | None,
    keys: tuple[NamedExpr, ...] = (),
    schema: Schema | None = None,
    reservation_context: ReservationContext | None,
) -> ShuffleManager | TwoStepHashShuffle:
    """
    Return the shuffle for a hash shuffle with ``ROUND_ROBIN`` assignment.

    A :class:`TwoStepHashShuffle` when ``ir_context.two_step_shuffle`` is set
    and ``comm`` has more than one rank, otherwise a :class:`ShuffleManager`.
    Both are inserted into with ``insert_hash`` or ``insert_hash_keys``.

    Parameters
    ----------
    context
        The streaming context.
    comm
        The communicator.
    num_partitions
        The number of partitions to shuffle into.
    collective_id
        The collective ID.
    ir_context
        The IR execution context.
    columns_to_hash
        Indices of the columns to hash, or ``None`` to hash ``keys``.
    keys
        The pointwise expressions to hash when ``columns_to_hash`` is ``None``.
    schema
        The schema of the inserted chunks, used to evaluate ``keys``.
    reservation_context
        The reservation context for device memory reservations.
    """
    if ir_context.two_step_shuffle and comm.nranks > 1:
        return TwoStepHashShuffle(
            context,
            comm,
            num_partitions,
            collective_id,
            columns_to_hash=columns_to_hash,
            keys=keys,
            schema=schema,
            get_cuda_stream=ir_context.get_cuda_stream,
            group_bytes=ir_context.two_step_shuffle_group_bytes,
            reservation_context=reservation_context,
        )
    return ShuffleManager(
        context,
        comm,
        num_partitions,
        collective_id,
        reservation_context=reservation_context,
    )


async def _global_shuffle(
    context: Context,
    comm: Communicator,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    ch_in: Channel[TableChunk],
    keys_to_hash: tuple[NamedExpr, ...],
    input_schema: Schema,
    num_partitions: int,
    collective_id: int,
) -> None:
    """
    Global shuffle implementation.

    Parameters
    ----------
    context
        The streaming context.
    comm
        The communicator.
    ir_context
        The execution context for the IR node.
    ch_out
        Output Channel[TableChunk] with metadata and data channels.
    ch_in
        Input Channel[TableChunk] with metadata and data channels.
    keys_to_hash
        Tuple of expressions to use for hashing.
    input_schema
        Schema of incoming chunks used to evaluate ``keys_to_hash``.
    num_partitions
        Number of partitions to shuffle into.
    collective_id
        The collective ID.
    """
    _ensure_pointwise_keys(keys_to_hash)
    columns_to_hash = _key_column_indices(keys_to_hash, input_schema)
    metadata_in = await recv_metadata(ch_in, context)
    reservation_context = ir_context.channel_reservation_context()

    # Check if we can skip the shuffle (already partitioned correctly)
    if columns_to_hash is not None and _is_already_partitioned(
        metadata_in, columns_to_hash, num_partitions, comm.nranks
    ):
        # Forward metadata and data unchanged
        await send_metadata(ch_out, context, metadata_in)
        while (msg := await ch_in.recv(context)) is not None:
            await ch_out.send(context, msg, reservation_context=reservation_context)
        await ch_out.drain(context)
        return

    # Normal shuffle path
    output_metadata = ChannelMetadata(
        local_count=max(1, num_partitions // comm.nranks),
        partitioning=(
            Partitioning(
                inter_rank=HashScheme(columns_to_hash, num_partitions),
                local="inherit",
            )
            if columns_to_hash is not None
            else None
        ),
    )
    await send_metadata(ch_out, context, output_metadata)

    # When input is duplicated, only rank 0 should contribute data.
    # Other ranks still participate in the shuffle protocol.
    skip_insert = metadata_in.duplicated and comm.rank != 0

    async with make_hash_shuffle(
        context,
        comm,
        num_partitions,
        collective_id,
        ir_context=ir_context,
        columns_to_hash=columns_to_hash,
        keys=keys_to_hash,
        schema=input_schema,
        reservation_context=ir_context.maybe_reservation_context(
            ReservationSite.GLOBAL_SHUFFLE
        ),
    ) as shuffle:
        async with shuffle.inserting() as inserter:
            while (msg := await ch_in.recv(context)) is not None:
                if not skip_insert:
                    chunk, _ = await make_table_chunks_available_or_wait(
                        context,
                        TableChunk.from_message(msg, br=context.br()),
                        reserve_extra=0,
                        net_memory_delta=0,
                        reservation_context=ir_context.maybe_reservation_context(
                            ReservationSite.GLOBAL_SHUFFLE_INPUT
                        ),
                    )
                    if columns_to_hash is None:
                        await inserter.insert_hash_keys(
                            chunk, keys_to_hash, input_schema
                        )
                    else:
                        await inserter.insert_hash(
                            chunk,
                            columns_to_hash,
                        )

        for partition_id in shuffle.local_partitions():
            stream = ir_context.get_cuda_stream()
            await ch_out.send(
                context,
                Message(
                    partition_id,
                    TableChunk.from_pylibcudf_table(
                        table=await shuffle.extract_chunk(partition_id, stream),
                        stream=stream,
                        exclusive_view=True,
                        br=context.br(),
                    ),
                ),
                reservation_context=reservation_context,
            )

    await ch_out.drain(context)


@define_actor()
async def shuffle_actor(
    context: Context,
    comm: Communicator,
    ir_context: IRExecutionContext,
    ch_in: Channel[TableChunk],
    ch_out: Channel[TableChunk],
    keys_to_hash: tuple[NamedExpr, ...],
    input_schema: Schema,
    num_partitions: int,
    collective_id: int,
) -> None:
    """
    Global shuffle actor.

    Hash-partition input rows and exchange partitions across ranks.

    Parameters
    ----------
    context
        The rapidsmpf context.
    comm
        The communicator.
    ir_context
        The execution context for the IR node.
    ch_in
        Input Channel[TableChunk] with metadata and data channels.
    ch_out
        Output Channel[TableChunk] with metadata and data channels.
    keys_to_hash
        Tuple of expressions to use for hashing.
    input_schema
        Schema of incoming chunks used to evaluate ``keys_to_hash``.
    num_partitions
        Number of partitions to shuffle into.
    collective_id
        The collective ID.
    """
    async with shutdown_on_error(
        context,
        chs_in=(ch_in,),
        chs_out=(ch_out,),
        ir_context=ir_context,
    ) as actor_scope:
        ir_context = actor_scope.require_ir_context()
        await _global_shuffle(
            context,
            comm,
            ir_context,
            ch_out,
            ch_in,
            keys_to_hash,
            input_schema,
            num_partitions,
            collective_id,
        )


@generate_ir_sub_network.register(Shuffle)
def _(
    ir: Shuffle, rec: SubNetGenerator
) -> tuple[dict[IR, list[Any]], dict[IR, ChannelManager]]:
    # Local shuffle operation.

    # Process children
    (child,) = ir.children
    nodes, channels = rec(child)

    _ensure_pointwise_keys(ir.keys)

    context = rec.state["context"]
    num_partitions = rec.state["partition_info"][ir].count

    # Look up the reserved collective ID for this operation
    collective_id = rec.state["collective_id_map"][ir][0]

    # Create output ChannelManager
    channels[ir] = ChannelManager(rec.state["context"])
    ir_context = ir_context_for_node(rec, ir)

    nodes[ir] = [
        shuffle_actor(
            context,
            rec.state["comm"],
            ir_context,
            ch_in=channels[child].reserve_output_slot(),
            ch_out=channels[ir].reserve_input_slot(),
            keys_to_hash=ir.keys,
            input_schema=child.schema,
            num_partitions=num_partitions,
            collective_id=collective_id,
        )
    ]

    return nodes, channels
