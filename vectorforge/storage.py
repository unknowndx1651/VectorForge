from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
JsonScalar = str | int | float | bool | None


class VectorStore:
    """Store fixed-dimension float32 vectors and their associated records."""

    def __init__(self, dim: int, metric: str) -> None:
        
        if dim < 1:
            raise ValueError("dim must be at least 1")
        
        if metric not in {"cosine", "euclidean", "dot"}:
            raise ValueError("metric must be 'cosine', 'euclidean', or 'dot'")

        self.dim = dim
        self.metric = metric
        self._capacity = 0
        self._count = 0
        self._vectors = np.empty((0, dim), dtype=np.float32)
        self._id_to_row: dict[str, int] = {}
        self._row_to_id: list[str] = []
        self._metadata: list[dict[str, JsonScalar]] = []


    @property
    def count(self) -> int:
        """Return the number of stored vectors."""
        return self._count

    @property
    def vectors(self) -> FloatArray:
        """Return a view containing only the used vector rows."""
        return self._vectors[: self._count]

    @property
    def ids(self) -> tuple[str, ...]:
        """Return IDs in storage row order."""
        return tuple(self._row_to_id)

    @property
    def metadata(self) -> tuple[dict[str, JsonScalar], ...]:
        """Return metadata in storage row order."""
        return tuple(self._metadata)



    def insert(
        self,
        vector_id: str,
        vector: object,
        metadata: dict[str, JsonScalar] | None = None,
    ) -> int:
        """Insert one vector and return its storage row."""
        return self.bulk_insert([vector_id], [vector], [metadata])[0]



    def bulk_insert(
        self,
        ids: list[str],
        vectors: object,
        metadatas: list[dict[str, JsonScalar] | None] | None = None,
    ) -> list[int]:
        """Validate and insert a batch atomically, returning its storage rows."""
        
        if metadatas is None:
            metadatas = [None] * len(ids)
            
        if len(ids) != len(metadatas):
            raise ValueError("ids and metadatas must have the same length")

        batch = np.asarray(vectors, dtype=np.float32)
        
        if batch.ndim != 2 or batch.shape != (len(ids), self.dim):
            raise ValueError(f"vectors must have shape ({len(ids)}, {self.dim})")
        
        if not np.isfinite(batch).all():
            raise ValueError("vectors must contain only finite values")

        if len(set(ids)) != len(ids):
            raise ValueError("IDs in the batch must be unique")
        
        if any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("IDs must be non-empty strings containing a non-whitespace character")
        
        if any(item in self._id_to_row for item in ids):
            raise ValueError("IDs must not already exist in the store")

        for item in metadatas:
            if item is not None and not self._valid_metadata(item):
                raise ValueError("metadata must contain only JSON scalar values")

        if self.metric == "cosine" and np.any(np.linalg.norm(batch, axis=1) == 0):
            raise ValueError("zero vectors are not allowed with cosine metric")

        rows = list(range(self._count, self._count + len(ids)))
        self._ensure_capacity(self._count + len(ids))

        self._vectors[self._count : self._count + len(ids)] = batch
        for row, vector_id, item in zip(rows, ids, metadatas):
            self._id_to_row[vector_id] = row
            self._row_to_id.append(vector_id)
            self._metadata.append({} if item is None else dict(item))
        self._count += len(ids)
        return rows



    @staticmethod
    def _valid_metadata(item: dict[str, Any]) -> bool:
        """Check that metadata values are JSON scalars."""
        
        return isinstance(item, dict) and all(
            value is None
            or isinstance(value, (str, int, float, bool))
            and (not isinstance(value, float) or np.isfinite(value))
            for value in item.values()
        )
        
        

    def _ensure_capacity(self, needed: int) -> None:
        """Grow vector storage geometrically when the current array is full."""
        
        if needed <= self._capacity:
            return

        new_capacity = max(1, self._capacity * 2)
        while new_capacity < needed:
            new_capacity *= 2

        grown = np.empty((new_capacity, self.dim), dtype=np.float32)
        grown[: self._count] = self._vectors[: self._count]
        self._vectors = grown
        self._capacity = new_capacity