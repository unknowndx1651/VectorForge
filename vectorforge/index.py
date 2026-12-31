from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from vectorforge.metrics import score_many
from vectorforge.ivf import IVFIndex
from vectorforge.storage import JsonScalar, VectorStore
from vectorforge.topk import topk

@dataclass(frozen=True)
class Result:
    id: str
    score: float
    metadata: dict[str, JsonScalar]


class VectorIndex:

    def __init__(self, dim: int, metric: str) -> None:
        
        self.dim = dim
        self.metric = metric
        self._store = VectorStore(dim, metric)
        self._ivf = IVFIndex(metric)
        

    def insert(self, id: str, vector: object,
               metadata: dict[str, JsonScalar] | None = None) -> int:
        
        row = self._store.insert(id, vector, metadata)
        
        if self._ivf.built:
            self._ivf.add_row(self._store.vectors[row], row)
            
        return row


    def bulk_insert(self, ids: list[str], vectors: object,
                    metadatas: list[dict[str, JsonScalar] | None] | None = None) -> list[int]:

        rows = self._store.bulk_insert(ids, vectors, metadatas)
        
        if self._ivf.built:
            for row in rows:
                self._ivf.add_row(self._store.vectors[row], row)
                
        return rows
    

    def build(self, nlist: int | None = None, seed: int = 42) -> None:
        self._ivf.build(self._store.vectors, nlist, seed)



    def search(self, query: object, k: int = 10, method: str = "ivf",
               nprobe: int = 8, where: dict[str, Any] | None = None) -> list[Result]:
        
        if k < 1:
            raise ValueError("k must be at least 1")
        
        if method not in {"exact", "ivf"}:
            raise ValueError("method must be 'exact' or 'ivf'")
        
        
        query_array = np.asarray(query, dtype=np.float32)
        
        if query_array.shape != (self.dim,):
            raise ValueError(f"query must have shape ({self.dim},)")
        
        if not np.isfinite(query_array).all():
            raise ValueError("query must contain only finite values")
        
        if where is not None and not isinstance(where, dict):
            raise ValueError("where must be a mapping of metadata keys to values")
        
        if method == "ivf":
            if not self._ivf.built:
                raise ValueError("IVF search requires build() first")
            
            if nprobe < 1:
                raise ValueError("nprobe must be at least 1")
            
            return self._search_ivf(query_array, k, min(nprobe, self._ivf.nlist), where)
        
        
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



    def _search_ivf(self, query: np.ndarray, k: int, nprobe: int,
                    where: dict[str, Any] | None) -> list[Result]:
        
        order = self._ivf.probe_order(query)
        filter_active = bool(where)
        probe_count = nprobe
        
        while True:
            rows = np.concatenate([self._ivf.lists[int(cluster)]
                                   for cluster in order[:probe_count]])
            
            if filter_active:
                rows = np.asarray([row for row in rows
                                   if all(key in self._store.metadata[int(row)] and
                                          self._store.metadata[int(row)][key] in
                                          (value if isinstance(value, list) else [value])
                                          for key, value in where.items())], dtype=np.int64)
                
                
            if not filter_active or len(rows) >= k or probe_count == self._ivf.nlist:
                break
            
            probe_count = min(probe_count * 2, self._ivf.nlist)
            
        if len(rows) == 0:
            return []
        
        scores = score_many(query, self._store.vectors[rows], self.metric)
        selected = topk(scores, rows, k)
        score_by_row = {int(row): float(score) for row, score in zip(rows, scores)}
        
        return [Result(self._store.ids[int(row)], score_by_row[int(row)],
                       dict(self._store.metadata[int(row)])) for row in selected]
