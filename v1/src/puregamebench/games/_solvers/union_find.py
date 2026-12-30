"""Disjoint-set (Union-Find) with union-by-rank and iterative path compression."""
from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Generic, TypeVar

T = TypeVar("T", bound=Hashable)


class UnionFind(Generic[T]):
    """Union-Find data structure supporting ``n`` integers or arbitrary hashable items."""

    def __init__(self, items_or_n: int | Iterable[T] = 0) -> None:
        if isinstance(items_or_n, int) and not isinstance(items_or_n, bool):
            if items_or_n < 0:
                raise ValueError(f"UnionFind size must be non-negative, got {items_or_n}")
            items: list[Any] = list(range(items_or_n))
        else:
            items = list(dict.fromkeys(items_or_n))

        n = len(items)
        self._items: list[T] = items
        self._index: dict[T, int] = {item: idx for idx, item in enumerate(items)}
        self._parent: list[int] = list(range(n))
        self._rank: list[int] = [0] * n
        self._size: list[int] = [1] * n
        self._count: int = n

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, item: object) -> bool:
        return item in self._index

    def add(self, item: T) -> bool:
        """Add ``item`` as a singleton component if not already present."""
        if item in self._index:
            return False
        idx = len(self._items)
        self._items.append(item)
        self._index[item] = idx
        self._parent.append(idx)
        self._rank.append(0)
        self._size.append(1)
        self._count += 1
        return True

    def _find_idx(self, idx: int) -> int:
        parent = self._parent
        root = idx
        while parent[root] != root:
            root = parent[root]
        while idx != root:
            nxt = parent[idx]
            parent[idx] = root
            idx = nxt
        return root

    def find(self, x: T) -> T:
        """Return the representative item of ``x``'s component."""
        idx = self._index[x]
        return self._items[self._find_idx(idx)]

    def union(self, a: T, b: T) -> bool:
        """Merge components containing ``a`` and ``b``. Return True if merged."""
        ra = self._find_idx(self._index[a])
        rb = self._find_idx(self._index[b])
        if ra == rb:
            return False
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        self._count -= 1
        return True

    def connected(self, a: T, b: T) -> bool:
        """Return True iff ``a`` and ``b`` belong to the same component."""
        return self._find_idx(self._index[a]) == self._find_idx(self._index[b])

    def component_count(self) -> int:
        """Return the current number of disjoint components."""
        return self._count

    def component_size(self, x: T) -> int:
        """Return the number of items in ``x``'s component."""
        return self._size[self._find_idx(self._index[x])]

    def components(self) -> list[list[T]]:
        """Return all components in deterministic insertion-root order."""
        groups: dict[int, list[T]] = {}
        for idx, item in enumerate(self._items):
            root = self._find_idx(idx)
            groups.setdefault(root, []).append(item)
        return list(groups.values())
