# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Give consumers of a rescanned scan their own scan of only the columns they read."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from cudf_polars.dsl import expr
from cudf_polars.dsl.ir import GroupBy, Projection, Select
from cudf_polars.dsl.traversal import post_traversal, traversal
from cudf_polars.streaming.base import IOPartitionPlan, PartitionInfo

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from cudf_polars.dsl.ir import IR
    from cudf_polars.streaming.io import StreamingScan
    from cudf_polars.utils.config import StreamingExecutor


def _expr_columns(exprs: tuple[expr.NamedExpr, ...]) -> set[str] | None:
    """Return the columns ``exprs`` read, or ``None`` if that is not known."""
    columns: set[str] = set()
    for node in traversal([e.value for e in exprs]):
        if isinstance(node, expr.ColRef):
            return None
        if isinstance(node, expr.Col):
            columns.add(node.name)
    return columns


def _columns_read(consumer: IR) -> set[str] | None:
    """Return the columns ``consumer`` reads from its only child, or ``None`` for all."""
    if len(consumer.children) != 1:
        return None
    if isinstance(consumer, Projection):
        return set(consumer.schema)
    if isinstance(consumer, Select):
        return _expr_columns(consumer.exprs)
    if isinstance(consumer, GroupBy):
        return _expr_columns((*consumer.keys, *consumer.agg_requests))
    return None


def _can_narrow(scan: StreamingScan) -> bool:
    base = scan.base_scan
    return (
        base.typ == "parquet"
        and base.predicate is None
        and base.row_index is None
        and base.include_file_paths is None
        and base.hive_parts is None
        and base.lake_options is None
    )


def _narrow(scan: StreamingScan, columns: set[str]) -> StreamingScan:
    """Return ``scan`` reading only ``columns``."""
    from cudf_polars.dsl.ir import Scan
    from cudf_polars.streaming.io import StreamingScan

    base = scan.base_scan
    schema = {name: dtype for name, dtype in base.schema.items() if name in columns}
    with_columns = [
        name for name in (base.with_columns or base.schema) if name in columns
    ]
    narrow_base = Scan(
        schema,
        base.typ,
        base.reader_options,
        base.cloud_options,
        base.paths,
        with_columns,
        base.skip_rows,
        base.n_rows,
        base.row_index,
        base.include_file_paths,
        base.predicate,
        base.parquet_options,
        base.hive_parts,
        base.lake_options,
    )
    tasks = [
        type(task)(
            narrow_base,
            *(getattr(task, attr) for attr in type(task)._non_child[1:]),
        )
        for task in scan.tasks
    ]
    return StreamingScan(tasks, narrow_base)


def narrow_rescanned_scans(
    root: IR,
    partition_info: MutableMapping[IR, PartitionInfo],
    executor: StreamingExecutor,
    nranks: int,
) -> tuple[IR, MutableMapping[IR, PartitionInfo], dict[IR, IR]]:
    """
    Give each consumer of a rescanned scan its own scan of the columns it reads.

    Parameters
    ----------
    root
        Root of the lowered IR graph.
    partition_info
        Partition information for each IR node.
    executor
        The streaming executor options.
    nranks
        The number of ranks.

    Returns
    -------
    root
        The new root.
    partition_info
        Partition information, with entries for the new nodes.
    replaced
        Mapping from each rebuilt node to its replacement.

    Notes
    -----
    Applies to the scans that ``determine_fanout_nodes`` marks for rescan. A
    consumer that reads all columns of the scan keeps reading the original
    scan.
    """
    from cudf_polars.streaming.actor_graph.core import determine_fanout_nodes
    from cudf_polars.streaming.io import StreamingScan

    dep_count: defaultdict[IR, int] = defaultdict(int)
    consumers: defaultdict[IR, list[IR]] = defaultdict(list)
    for node in traversal([root]):
        for child in node.children:
            dep_count[child] += 1
            consumers[child].append(node)
    fanouts = determine_fanout_nodes(
        root, partition_info, dep_count, executor=executor, nranks=nranks
    )

    narrowed: dict[tuple[IR, IR], StreamingScan] = {}
    for scan, info in fanouts.items():
        if not (info.rescan and isinstance(scan, StreamingScan) and _can_narrow(scan)):
            continue
        for consumer in dict.fromkeys(consumers[scan]):
            columns = _columns_read(consumer)
            if columns is None or not columns < set(scan.schema):
                continue
            copy = _narrow(scan, columns)
            narrowed[consumer, scan] = copy
            scan_info = partition_info[scan]
            plan = scan_info.io_plan
            partition_info[copy] = PartitionInfo(
                scan_info.count,
                io_plan=None
                if plan is None
                else IOPartitionPlan(
                    plan.factor,
                    plan.flavor,
                    estimated_chunk_bytes=None
                    if plan.estimated_chunk_bytes is None
                    else max(
                        plan.estimated_chunk_bytes * len(columns) // len(scan.schema),
                        1,
                    ),
                ),
            )
    if not narrowed:
        return root, partition_info, {}

    replaced: dict[IR, IR] = {}
    for node in post_traversal([root]):
        children = [
            narrowed.get((node, child), replaced.get(child, child))
            for child in node.children
        ]
        if any(
            new is not old for new, old in zip(children, node.children, strict=True)
        ):
            new_node = node.reconstruct(children)
            replaced[node] = new_node
            partition_info[new_node] = partition_info[node]
    return replaced.get(root, root), partition_info, replaced
