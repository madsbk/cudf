# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio

import pyarrow as pa
import pytest

import polars as pl
from polars.testing import assert_frame_equal

import pylibcudf as plc
from cudf_streaming.channel_metadata import (
    ChannelMetadata,
    HashScheme,
    Partitioning,
)
from cudf_streaming.table_chunk import TableChunk
from rmm.pylibrmm.stream import DEFAULT_STREAM

from cudf_polars.containers import DataFrame, DataType
from cudf_polars.dsl import expr
from cudf_polars.dsl.ir import IRExecutionContext
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.engine.spmd import allgather_polars_dataframe
from cudf_polars.streaming.actor_graph.collectives.common import reserve_op_id
from cudf_polars.streaming.actor_graph.collectives.shuffle import (
    LocalRepartitioner,
    ShuffleManager,
    TwoStepHashShuffle,
    _rank_major_gather_map,
)
from cudf_polars.streaming.actor_graph.utils import (
    _is_already_partitioned,
)
from cudf_polars.testing.asserts import assert_gpu_result_equal


@pytest.mark.parametrize(
    "options",
    [
        StreamingOptions(max_rows_per_partition=1, broadcast_limit=48),
        StreamingOptions(max_rows_per_partition=5, broadcast_limit=48),
    ],
)
def test_join_rapidsmpf(streaming_engine_factory, options) -> None:
    streaming_engine = streaming_engine_factory(options)
    left = pl.LazyFrame(
        {
            "x": range(15),
            "y": [1, 2, 3] * 5,
            "z": [1.0, 2.0, 3.0, 4.0, 5.0] * 3,
        }
    )
    right = pl.LazyFrame(
        {
            "xx": range(6),
            "y": [2, 4, 3] * 2,
            "zz": [1, 2] * 3,
        }
    )
    q = left.join(right, on="y", how="inner")
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=False)


@pytest.mark.parametrize(
    "options",
    [
        StreamingOptions(max_rows_per_partition=1),
        StreamingOptions(max_rows_per_partition=5),
    ],
)
def test_sort_rapidsmpf(streaming_engine_factory, options) -> None:
    streaming_engine = streaming_engine_factory(options)
    df = pl.LazyFrame(
        {
            "x": range(15),
            "y": [1, 2, 3] * 5,
            "z": [1.0, 2.0, 3.0, 4.0, 5.0] * 3,
        }
    )
    q = df.sort(by=["y", "z"])
    assert_gpu_result_equal(q, engine=streaming_engine, check_row_order=True)


@pytest.mark.parametrize(
    "join_expr",
    [
        pl.col("y") * 2,
        [pl.col("y"), pl.col("a") + 1],
    ],
)
def test_join_non_col_keys_rapidsmpf(streaming_engine_factory, join_expr) -> None:
    """Pointwise expression keys are evaluated transiently for hash shuffling."""
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=1,
            target_partition_size=1,
            broadcast_limit=1,
            raise_on_fail=True,
        )
    )
    left = pl.LazyFrame(
        {
            "a": [1, 2, 3, 4] * 3,
            "y": [10, 20, 30, 40] * 3,
            "val_l": range(12),
        }
    )
    right = pl.LazyFrame(
        {
            "a": [1, 2, 3, 4] * 2,
            "y": [10, 20, 30, 40] * 2,
            "val_r": range(8),
        }
    )
    q = left.join(right, on=join_expr, how="inner", coalesce=True)
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def test_join_asymmetric_non_col_keys_rapidsmpf(streaming_engine_factory) -> None:
    """Asymmetric pointwise expressions can be hash-shuffled without payload columns."""
    engine = streaming_engine_factory(
        StreamingOptions(
            max_rows_per_partition=1,
            target_partition_size=1,
            broadcast_limit=1,
            raise_on_fail=True,
        )
    )
    left = pl.LazyFrame({"a": [1, 2, 3, 4], "val_l": ["x", "y", "z", "w"]})
    right = pl.LazyFrame({"b": [2, 3, 4, 5], "val_r": ["p", "q", "r", "s"]})
    q = left.join(right, left_on=pl.col("a") + 1, right_on=pl.col("b"), how="inner")
    assert_gpu_result_equal(q, engine=engine, check_row_order=False)


def _partitioning(columns=(0, 1), modulus=8, local="inherit"):
    """The partitioning `test_is_already_partitioned` queries for, unless overridden."""
    return Partitioning(inter_rank=HashScheme(columns, modulus), local=local)


@pytest.mark.parametrize(
    "partitioning,expected",
    [
        pytest.param(_partitioning(), True, id="exact-match"),
        pytest.param(_partitioning(columns=(0,)), False, id="different-columns"),
        pytest.param(_partitioning(modulus=16), False, id="different-modulus"),
        pytest.param(_partitioning(local=None), False, id="local-none"),
        pytest.param(
            _partitioning(local=HashScheme((0,), 4)), False, id="local-not-inherit"
        ),
        pytest.param(None, False, id="no-partitioning"),
    ],
)
def test_is_already_partitioned(partitioning, expected):
    metadata = ChannelMetadata(4, partitioning=partitioning)
    assert (
        _is_already_partitioned(
            metadata, columns_to_hash=(0, 1), num_partitions=8, nranks=1
        )
        is expected
    )


@pytest.mark.spmd
@pytest.mark.parametrize("local_count", [1, 2, 4])
@pytest.mark.parametrize("by_keys", [False, True], ids=["columns", "keys"])
def test_local_repartitioner_hash(
    spmd_engine, local_count, by_keys, monkeypatch
) -> None:
    context = spmd_engine.context
    comm = spmd_engine.comm

    pl_df = pl.DataFrame({"key": list(range(4)) * 3, "val": list(range(12))})
    col_names = pl_df.columns
    dtypes = [DataType(dt) for dt in pl_df.dtypes]
    schema = dict(zip(col_names, dtypes, strict=True))

    results: list[tuple[int, pl.DataFrame]] = []

    async def _run() -> None:
        stream = context.br().stream_pool.get_stream()
        cudf_df = DataFrame.from_polars(pl_df, stream)
        with reserve_op_id() as op_id:
            async with ShuffleManager(
                context,
                comm,
                num_partitions=comm.nranks,
                collective_id=op_id,
                reservation_context=None,
            ) as shuffle:
                async with shuffle.inserting() as inserter:
                    chunk = TableChunk.from_pylibcudf_table(
                        cudf_df.table, stream, exclusive_view=True, br=context.br()
                    )
                    del cudf_df
                    insert_partitioned = inserter._insert_partitioned
                    checked = False

                    async def check_released_before_pack(*args) -> None:
                        # The insert releases the chunk before packing.
                        nonlocal checked
                        with pytest.raises(ValueError, match="released"):
                            chunk.table_view()
                        checked = True
                        await insert_partitioned(*args)

                    monkeypatch.setattr(
                        inserter, "_insert_partitioned", check_released_before_pack
                    )
                    if by_keys:
                        key = expr.NamedExpr("key", expr.Col(schema["key"], "key"))
                        await inserter.insert_hash_keys(chunk, (key,), schema)
                    else:
                        await inserter.insert_hash(chunk, columns_to_hash=(0,))
                    assert checked

                async with LocalRepartitioner(
                    shuffle, local_count=local_count
                ) as local:
                    await local.repartition_by_hash(columns_to_hash=(0,), stream=stream)

                    for pid in local.local_partitions():
                        tbl = await local.extract_chunk(pid, stream)
                        results.append(
                            (
                                pid,
                                DataFrame.from_table(
                                    tbl, col_names, dtypes, stream
                                ).to_polars(),
                            )
                        )

    asyncio.run(_run())

    assert len(results) == local_count

    # Same key always lands in the same local partition.
    key_to_pid: dict[int, int] = {}
    for pid, df in results:
        for key_val in df["key"].to_list():
            assert key_to_pid.setdefault(key_val, pid) == pid

    # AllGather across ranks: every rank inserts 12 rows, all must survive.
    local_df = pl.concat([df for _, df in results])
    with reserve_op_id() as op_id:
        global_df = allgather_polars_dataframe(
            engine=spmd_engine, local_df=local_df, op_id=op_id
        )
    assert global_df.height == 12 * comm.nranks


@pytest.mark.spmd
@pytest.mark.parametrize("local_count", [1, 2, 4])
def test_local_repartitioner_index(spmd_engine, local_count) -> None:
    context = spmd_engine.context
    comm = spmd_engine.comm

    pl_payload = pl.DataFrame(
        {
            "local_part": [i % local_count for i in range(12)],
            "val": list(range(12)),
        }
    )
    pl_rank_part = pl.DataFrame({"rank_part": [i % comm.nranks for i in range(12)]})
    out_col_names = ["val"]
    out_dtypes = [DataType(pl.Int32())]

    results: list[tuple[int, pl.DataFrame]] = []

    async def _run() -> None:
        stream = context.br().stream_pool.get_stream()
        ir_context = IRExecutionContext(
            get_cuda_stream=context.br().stream_pool.get_stream
        )
        payload_df = DataFrame.from_polars(pl_payload, stream)
        rank_part_df = DataFrame.from_polars(pl_rank_part, stream)

        with reserve_op_id() as op_id:
            async with ShuffleManager(
                context,
                comm,
                num_partitions=comm.nranks,
                collective_id=op_id,
                reservation_context=None,
            ) as shuffle:
                async with shuffle.inserting() as inserter:
                    await inserter.insert_index(
                        TableChunk.from_pylibcudf_table(
                            payload_df.table,
                            stream,
                            exclusive_view=True,
                            br=context.br(),
                        ),
                        TableChunk.from_pylibcudf_table(
                            rank_part_df.table,
                            stream,
                            exclusive_view=True,
                            br=context.br(),
                        ),
                        ir_context=ir_context,
                    )

                async with LocalRepartitioner(
                    shuffle, local_count=local_count
                ) as local:
                    await local.repartition_by_index(
                        partition_col=0, stream=stream, ir_context=ir_context
                    )

                    for pid in local.local_partitions():
                        tbl = await local.extract_chunk(pid, stream)
                        results.append(
                            (
                                pid,
                                DataFrame.from_table(
                                    tbl, out_col_names, out_dtypes, stream
                                ).to_polars(),
                            )
                        )

    asyncio.run(_run())

    assert len(results) == local_count

    # Routing: val=v must land in local partition v % local_count (== local_part).
    for pid, df in results:
        assert df.columns == ["val"]
        for val in df["val"].to_list():
            assert val % local_count == pid

    # Global: every inserted row survives.
    local_df = pl.concat([df for _, df in results])
    with reserve_op_id() as op_id:
        global_df = allgather_polars_dataframe(
            engine=spmd_engine, local_df=local_df, op_id=op_id
        )
    assert global_df.height == 12 * comm.nranks


_TWO_STEP_SCHEMA = {"key": pl.Int64, "s": pl.String, "val": pl.Int64}


def _two_step_input(rank: int) -> list[pl.DataFrame]:
    """Rank-local input chunks with null keys, strings and one empty chunk."""
    frames = []
    for i, nrows in enumerate([60, 0, 75, 120]):
        base = 1000 * rank + 100 * i
        frames.append(
            pl.DataFrame(
                {
                    "key": [
                        None if j % 11 == 0 else (base + j) % 37 for j in range(nrows)
                    ],
                    "s": [
                        None if j % 7 == 0 else f"r{rank}c{i}j{j}" for j in range(nrows)
                    ],
                    "val": [base + j for j in range(nrows)],
                },
                schema=_TWO_STEP_SCHEMA,
            )
        )
    return frames


async def _run_hash_shuffle(
    context, make_shuffle, frames: list[pl.DataFrame], *, by_keys: bool
) -> dict[int, pl.DataFrame | None]:
    """Insert ``frames`` into a hash shuffle and return its local partitions."""
    names = list(_TWO_STEP_SCHEMA)
    dtypes = [DataType(dt) for dt in _TWO_STEP_SCHEMA.values()]
    schema = dict(zip(names, dtypes, strict=True))
    key = expr.NamedExpr("key", expr.Col(schema["key"], "key"))
    stream = context.br().stream_pool.get_stream()
    partitions: dict[int, pl.DataFrame | None] = {}
    with reserve_op_id() as op_id:
        async with make_shuffle(op_id, schema, key) as shuffle:
            async with shuffle.inserting() as inserter:
                for frame in frames:
                    cudf_df = DataFrame.from_polars(frame, stream)
                    chunk = TableChunk.from_pylibcudf_table(
                        cudf_df.table, stream, exclusive_view=True, br=context.br()
                    )
                    del cudf_df
                    if by_keys:
                        await inserter.insert_hash_keys(chunk, (key,), schema)
                    else:
                        await inserter.insert_hash(chunk, (0,))
            for pid in shuffle.local_partitions():
                table = await shuffle.extract_chunk(pid, stream)
                partitions[pid] = (
                    None
                    if table.num_columns() == 0
                    else DataFrame.from_table(table, names, dtypes, stream)
                    .to_polars()
                    .sort(names, nulls_last=True)
                )
    return partitions


@pytest.mark.spmd
@pytest.mark.parametrize("num_partitions", [1, 3, 8, 13])
@pytest.mark.parametrize("by_keys", [False, True], ids=["columns", "keys"])
@pytest.mark.parametrize("inserting", ["all", "rank0", "none"])
@pytest.mark.parametrize(
    "group_bytes", [0, 1, 4096], ids=["auto", "piece_per_group", "pieces_per_group"]
)
def test_two_step_shuffle_matches_one_step(
    spmd_engine, num_partitions, by_keys, inserting, group_bytes
) -> None:
    """A two-step shuffle gives the same rows per partition ID on the same ranks."""
    context = spmd_engine.context
    comm = spmd_engine.comm
    if comm.nranks < 2:
        pytest.skip("the two-step shuffle needs more than one rank")
    inserts = inserting == "all" or (inserting == "rank0" and comm.rank == 0)
    frames = _two_step_input(comm.rank) if inserts else []

    def one_step(op_id, schema, key):
        return ShuffleManager(
            context, comm, num_partitions, op_id, reservation_context=None
        )

    def two_step(op_id, schema, key):
        return TwoStepHashShuffle(
            context,
            comm,
            num_partitions,
            op_id,
            columns_to_hash=None if by_keys else (0,),
            keys=(key,) if by_keys else (),
            schema=schema,
            get_cuda_stream=context.br().stream_pool.get_stream,
            group_bytes=group_bytes,
            reservation_context=None,
        )

    expected = asyncio.run(
        _run_hash_shuffle(context, one_step, frames, by_keys=by_keys)
    )
    got = asyncio.run(_run_hash_shuffle(context, two_step, frames, by_keys=by_keys))

    assert list(got) == list(expected)
    for pid, expected_df in expected.items():
        got_df = got[pid]
        if expected_df is None:
            assert got_df is None
        else:
            assert got_df is not None
            assert_frame_equal(got_df, expected_df)


def test_rank_major_gather_map() -> None:
    """Partition segments are reordered so each rank's partitions are adjacent."""
    # Five partitions of sizes 2, 0, 3, 1, 2: partitions 0, 2, 4 belong to
    # rank 0 and partitions 1, 3 to rank 1.
    gather_map = plc.Column.from_arrow(
        pa.array([10, 11, 12, 13, 14, 15, 16, 17], pa.int32())
    )
    offsets = [0, 2, 2, 5, 6, 8]
    reordered, rank_offsets = _rank_major_gather_map(
        gather_map, offsets, 2, DEFAULT_STREAM, None
    )
    assert rank_offsets == [0, 7, 8]
    assert reordered.to_arrow().to_pylist() == [10, 11, 12, 13, 14, 16, 17, 15]


@pytest.mark.spmd
@pytest.mark.parametrize("query", ["join", "join_keys", "group_by", "n_unique"])
def test_two_step_shuffle_option(spmd_engine_factory, query, monkeypatch) -> None:
    """Queries give the same result with the two-step shuffle on and off."""
    inserts = 0
    insert = TwoStepHashShuffle._insert

    async def counting_insert(self, chunk) -> None:
        nonlocal inserts
        inserts += 1
        await insert(self, chunk)

    monkeypatch.setattr(TwoStepHashShuffle, "_insert", counting_insert)
    left = pl.LazyFrame(
        {
            "k": [i % 97 for i in range(2000)],
            "s": [None if i % 13 == 0 else str(i % 5) for i in range(2000)],
            "v": range(2000),
        }
    )
    right = pl.LazyFrame({"k": [i % 89 for i in range(500)], "w": range(500)})
    q = {
        "join": left.join(right, on="k"),
        "join_keys": left.join(
            right, left_on=pl.col("k") * 2, right_on=pl.col("k") * 2
        ).select("k", "v", "w"),
        "group_by": left.group_by("k", "s").agg(pl.col("v").sum(), pl.len()),
        "n_unique": left.group_by("k").agg(pl.col("s").n_unique()),
    }[query]

    def options(*, two_step: bool) -> StreamingOptions:
        return StreamingOptions(
            max_rows_per_partition=100,
            target_partition_size=1_000,
            broadcast_limit=1,
            fallback_mode="raise",
            two_step_shuffle=two_step,
        )

    expected = q.collect(engine=spmd_engine_factory(options(two_step=False)))
    assert inserts == 0
    engine = spmd_engine_factory(options(two_step=True))
    got = q.collect(engine=engine)
    assert_frame_equal(got, expected, check_row_order=False)
    if engine.nranks > 1:
        assert inserts > 0
    else:
        assert inserts == 0


def test_two_step_group_row_cap() -> None:
    """Receive-side groups are capped by the narrowest row width seen."""
    shuffle = TwoStepHashShuffle.__new__(TwoStepHashShuffle)
    shuffle._group_bytes = 20 * 2**30
    shuffle._group_limit = 2**30
    shuffle._min_bytes_per_row = 2**63
    shuffle._limit_group_rows(0, 0)
    assert shuffle._group_limit == 2**30
    # 8 bytes per row: 2**30 rows is 8 GiB, under the byte budget.
    shuffle._limit_group_rows(8_000, 1_000)
    assert shuffle._group_limit == 8 * 2**30
    # Wider rows later do not raise the cap.
    shuffle._limit_group_rows(100_000, 1_000)
    assert shuffle._group_limit == 8 * 2**30
    # Narrower rows lower it.
    shuffle._limit_group_rows(4_000, 1_000)
    assert shuffle._group_limit == 4 * 2**30
    # With wide rows the byte budget is the limit.
    wide = TwoStepHashShuffle.__new__(TwoStepHashShuffle)
    wide._group_bytes = 2**30
    wide._min_bytes_per_row = 2**63
    wide._limit_group_rows(1_000_000, 1_000)
    assert wide._group_limit == 2**30
