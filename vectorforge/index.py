"""Public exact-search index API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vectorforge.metrics import score_many
from vectorforge.storage import JsonScalar, VectorStore
from vectorforge.topk import topk


@dataclass(frozen=True)
class Result:
    """One search result with its ID, ranking score, and metadata."""

    id: str
    score: float
    metadata: dict[str, JsonScalar]


class VectorIndex:
    """Vector store with exact brute-force search."""

    def __init__(self, dim: int, metric: str) -> None:
        self.dim = dim
        self.metric = metric
        self._store = VectorStore(dim, metric)
        

    def insert(self, id: str, vector: object,
               metadata: dict[str, JsonScalar] | None = None) -> int:
        """Insert one vector and return its row number."""
        
        return self._store.insert(id, vector, metadata)
    
    

    def bulk_insert(self, ids: list[str], vectors: object,
                    metadatas: list[dict[str, JsonScalar] | None] | None = None) -> list[int]:
        """Insert a batch atomically and return its row numbers."""
        
        return self._store.bulk_insert(ids, vectors, metadatas)
    
    

    def search(self, query: object, k: int = 10, method: str = "ivf",
               nprobe: int = 8, where: dict[str, Any] | None = None) -> list[Result]:
        """Search the index exactly, optionally filtering metadata first."""
        
        if k < 1:
            raise ValueError("k must be at least 1")
        
        if method not in {"exact", "ivf"}:
            raise ValueError("method must be 'exact' or 'ivf'")
        
        if method == "ivf":
            raise ValueError("IVF search is not available until Phase 3")
        
        
        query_array = np.asarray(query, dtype=np.float32)
        
        if query_array.shape != (self.dim,):
            raise ValueError(f"query must have shape ({self.dim},)")
        
        if not np.isfinite(query_array).all():
            raise ValueError("query must contain only finite values")
        
        if where is not None and not isinstance(where, dict):
            raise ValueError("where must be a mapping of metadata keys to values")
        
        
        rows = np.arange(self._store.count, dtype=np.int64)
        
        if where:
            eligible = [row for row, metadata in enumerate(self._store.metadata)
                        if all(key in metadata and metadata[key] in
                               (value if isinstance(value, list) else [value])
                               for key, value in where.items())]
            
            rows = np.asarray(eligible, dtype=np.int64)
            
            
        if len(rows) == 0:
            return []
        
        scores = score_many(query_array, self._store.vectors[rows], self.metric)
        
        selected = topk(scores, rows, k)
        
        score_by_row = {int(row): float(score) for row, score in zip(rows, scores)}
        
        return [Result(self._store.ids[int(row)], score_by_row[int(row)],
                       dict(self._store.metadata[int(row)])) for row in selected]
