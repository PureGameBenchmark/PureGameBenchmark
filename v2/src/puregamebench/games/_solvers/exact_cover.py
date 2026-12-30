"""Exact Algorithm X (DLX), Union-Find, and exact Q(sqrt(2)) geometry."""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
import time
from typing import Any


def solve_exact_cover(
    columns: Sequence[Hashable] | int,
    rows: Sequence[Sequence[Hashable]] | Mapping[Any, Sequence[Hashable]],
    limit: int = 2,
    deadline_mono: float | None = None,
    secondary_columns: Sequence[Hashable] | None = None,
) -> list[list[Any]]:
    """Solve exact cover via Algorithm X (Dancing Links) with MRV column selection.

    Args:
        columns: Either an integer count ``n`` (representing columns ``0..n-1``)
            or a sequence of unique hashable primary column identifiers. Every
            primary column must be covered exactly once.
        rows: Either a sequence of column lists (returning 0-based row indices)
            or a mapping ``row_key -> columns`` (returning matching ``row_key``s).
        limit: Maximum number of solutions to collect before stopping early.
        deadline_mono: Optional monotonic clock deadline (``time.monotonic()``);
            raises ``TimeoutError`` if exceeded.
        secondary_columns: Optional sequence of unique hashable columns that
            may be covered at most once (0 or 1 times).

    Returns:
        Up to ``limit`` solutions, each a list of row keys (or row indices).
    """
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError("solve_exact_cover exceeded deadline")
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")

    if isinstance(columns, int) and not isinstance(columns, bool):
        if columns < 0:
            raise ValueError(f"columns count must be non-negative, got {columns}")
        primary_cols: list[Hashable] = list(range(columns))
    else:
        primary_cols = list(columns)
        if len(set(primary_cols)) != len(primary_cols):
            raise ValueError("Duplicate column in columns")

    sec_cols: list[Hashable] = [] if secondary_columns is None else list(secondary_columns)
    if len(set(sec_cols)) != len(sec_cols):
        raise ValueError("Duplicate column in secondary_columns")

    primary_count = len(primary_cols)
    if primary_count == 0:
        return [[]] if limit > 0 else []
    if limit == 0:
        return []

    col_to_idx: dict[Hashable, int] = {}
    for idx, col in enumerate(primary_cols, start=1):
        col_to_idx[col] = idx
    for offset, col in enumerate(sec_cols, start=primary_count + 1):
        if col in col_to_idx:
            raise ValueError(f"Column {col!r} appears in both primary and secondary columns")
        col_to_idx[col] = offset

    total_cols = primary_count + len(sec_cols)

    # Flat index arrays for Dancing Links nodes.
    # Node 0 is root; 1..primary_count are primary headers;
    # primary_count+1..total_cols are secondary headers (not in root ring).
    L: list[int] = [0] * (total_cols + 1)
    R: list[int] = [0] * (total_cols + 1)
    U: list[int] = [0] * (total_cols + 1)
    D: list[int] = [0] * (total_cols + 1)
    C: list[int] = [0] * (total_cols + 1)
    size: list[int] = [0] * (total_cols + 1)
    row_keys: list[Any] = [None] * (total_cols + 1)

    L[0] = primary_count
    R[0] = 1
    for c in range(1, primary_count + 1):
        L[c] = c - 1
        R[c] = c + 1 if c < primary_count else 0
        U[c] = c
        D[c] = c
        C[c] = c
    for c in range(primary_count + 1, total_cols + 1):
        L[c] = c
        R[c] = c
        U[c] = c
        D[c] = c
        C[c] = c

    row_entries: Iterable[tuple[Any, Sequence[Hashable]]]
    if isinstance(rows, Mapping):
        row_entries = rows.items()
    else:
        row_entries = enumerate(rows)

    for r_key, raw_cols in row_entries:
        unique_cols = list(dict.fromkeys(raw_cols))
        if not unique_cols:
            continue
        col_idxs: list[int] = []
        for col in unique_cols:
            c_idx = col_to_idx.get(col)
            if c_idx is None:
                raise ValueError(f"Unknown column {col!r} in row {r_key!r}")
            col_idxs.append(c_idx)

        first_node = len(L)
        n_nodes = len(col_idxs)
        for k, c_idx in enumerate(col_idxs):
            node = first_node + k
            left_node = first_node + (k - 1) % n_nodes
            right_node = first_node + (k + 1) % n_nodes
            up_node = U[c_idx]
            L.append(left_node)
            R.append(right_node)
            U.append(up_node)
            D.append(c_idx)
            C.append(c_idx)
            size.append(0)
            row_keys.append(r_key)
            D[up_node] = node
            U[c_idx] = node
            size[c_idx] += 1

    def cover(c: int) -> None:
        R[L[c]] = R[c]
        L[R[c]] = L[c]
        i = D[c]
        while i != c:
            j = R[i]
            while j != i:
                U[D[j]] = U[j]
                D[U[j]] = D[j]
                size[C[j]] -= 1
                j = R[j]
            i = D[i]

    def uncover(c: int) -> None:
        i = U[c]
        while i != c:
            j = L[i]
            while j != i:
                size[C[j]] += 1
                U[D[j]] = j
                D[U[j]] = j
                j = L[j]
            i = U[i]
        R[L[c]] = c
        L[R[c]] = c

    def choose_mrv() -> int:
        best_c = R[0]
        best_s = size[best_c]
        if best_s <= 1:
            return best_c
        c = R[best_c]
        while c != 0:
            s = size[c]
            if s < best_s:
                best_s = s
                best_c = c
                if best_s <= 1:
                    break
            c = R[c]
        return best_c

    c0 = choose_mrv()
    if size[c0] == 0:
        return []

    cover(c0)
    # Stack frame: [col_header, current_row_node, row_is_applied]
    stack: list[list[Any]] = [[c0, D[c0], False]]
    solution: list[Any] = []
    results: list[list[Any]] = []
    steps = 0

    while stack:
        if deadline_mono is not None:
            steps += 1
            if (steps & 255) == 0 and time.monotonic() > deadline_mono:
                raise TimeoutError("solve_exact_cover exceeded deadline")

        frame = stack[-1]
        c = frame[0]
        r = frame[1]

        if frame[2]:
            solution.pop()
            j = L[r]
            while j != r:
                uncover(C[j])
                j = L[j]
            r = D[r]
            frame[1] = r
            frame[2] = False

        if r == c:
            uncover(c)
            stack.pop()
            continue

        solution.append(row_keys[r])
        j = R[r]
        while j != r:
            cover(C[j])
            j = R[j]
        frame[2] = True

        if R[0] == 0:
            results.append(list(solution))
            if len(results) >= limit:
                return results
            continue

        next_c = choose_mrv()
        if size[next_c] == 0:
            continue

        cover(next_c)
        stack.append([next_c, D[next_c], False])

    return results


def count_solutions(
    columns: Sequence[Hashable] | int,
    rows: Sequence[Sequence[Hashable]] | Mapping[Any, Sequence[Hashable]],
    limit: int = 2,
    deadline_mono: float | None = None,
    secondary_columns: Sequence[Hashable] | None = None,
) -> int:
    """Count exact cover solutions up to ``limit``."""
    return len(
        solve_exact_cover(
            columns=columns,
            rows=rows,
            limit=limit,
            deadline_mono=deadline_mono,
            secondary_columns=secondary_columns,
        )
    )
