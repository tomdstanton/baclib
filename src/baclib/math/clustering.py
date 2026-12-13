r"""Ragged Structure-of-Arrays partition containers (`Cluster`, `Clusters`)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from baclib.native.loader import Native
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


class Cluster(View["Clusters"]):
    r"""Zero-copy scalar cursor representing a single cluster or community in a [`Clusters`][baclib.math.clustering.Clusters] batch."""

    __slots__ = ()
    _batch: Clusters

    representative: Column[int] = Column("representatives", int)

    def __init__(self, representative: int, members: Types.Int32Array | Sequence[int]) -> None:
        m_arr = np.ascontiguousarray(members, dtype=np.int32)
        self._bind_row(
            representatives=int(representative),
            members=m_arr,
            offsets=0,
            lengths=len(m_arr),
        )

    @property
    def members(self) -> Types.Int32Array:
        r"""Zero-copy 1D array view of item/vertex indices belonging to this cluster."""
        off = int(self._batch.offsets[self._index])
        return self._batch.members[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Number of items/vertices in this cluster."""
        return int(self._batch.lengths[self._index])


@dataclass(slots=True, frozen=True)
class Clusters(RaggedBatch[Cluster]):
    r"""Ragged Structure-of-Arrays (SoA) container for partitions of items or graph vertices."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("members",)

    representatives: Types.Int32Array
    members: Types.Int32Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @property
    def n_nodes(self) -> int:
        r"""Total number of partitioned items/vertices $N$."""
        return self.total_elements

    @property
    def cluster_ids(self) -> Types.Int32Array:
        r"""1D array of length `n_nodes` mapping each item $u \in [0, N-1]$ to its cluster ID $c \in [0, C-1]$."""
        m_start, m_end = self.active_bounds
        if len(self.offsets) == 0 or m_end <= m_start:
            return Types.EMPTY_I32
        active_members = self.members[m_start:m_end]
        if (max_m := int(active_members.max())) < 0:
            return Types.EMPTY_I32
        out = np.full(max_m + 1, -1, dtype=np.int32)
        out[active_members] = np.repeat(np.arange(len(self.lengths), dtype=np.int32), self.lengths)
        return out

    @classmethod
    def from_labels(
        cls,
        labels: Types.Int32Array | Sequence[int],
        representatives: Types.Int32Array | Sequence[int] | None = None,
    ) -> Clusters:
        r"""Construct [`Clusters`][baclib.math.clustering.Clusters] from a 1D `int32` label vector in $O(N)$ time."""
        lbl = np.ascontiguousarray(labels, dtype=np.int32)
        if len(lbl) == 0:
            return cls.empty()
        reps, members, offsets, lengths = Native.clusters_from_labels(lbl)
        if representatives is not None:
            r_arr = np.ascontiguousarray(representatives, dtype=np.int32)
            if len(r_arr) != len(offsets):
                raise ValueError(f"representatives length ({len(r_arr)}) must match n_clusters ({len(offsets)}).")
            return cls(representatives=r_arr, members=members, offsets=offsets, lengths=lengths)
        return cls(representatives=reps, members=members, offsets=offsets, lengths=lengths)
