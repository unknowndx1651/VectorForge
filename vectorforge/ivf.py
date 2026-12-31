from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vectorforge.kmeans import assign, kmeans
from vectorforge.metrics import score_many

FloatArray = NDArray[np.float32]


class IVFIndex:

    def __init__(self, metric: str) -> None:
        self.metric = metric
        self.centroids: FloatArray | None = None
        self.lists: list[NDArray[np.int64]] = []
        self.seed = 42


    @property
    def built(self) -> bool:
        return self.centroids is not None


    @property
    def nlist(self) -> int:
        return len(self.lists)


    def build(self, vectors: FloatArray, nlist: int | None = None,
              seed: int = 42) -> None:
        
        count = len(vectors)
        
        if count == 0:
            raise ValueError("cannot build IVF on an empty index")
        
        if nlist is None:
            nlist = max(1, round(np.sqrt(count)))
            
        if not 1 <= nlist <= count:
            raise ValueError("nlist must be between 1 and the number of vectors")
        
        centroids = kmeans(vectors, nlist, seed, spherical=self.metric == "cosine")
        assignments = assign(vectors, centroids, self.metric)
        
        self.centroids = centroids
        self.lists = [np.flatnonzero(assignments == cluster).astype(np.int64)
                      for cluster in range(nlist)]
        self.seed = seed


    def add_row(self, vector: FloatArray, row: int) -> None:
           
        if self.centroids is None:
            return
        
        cluster = int(assign(vector[None, :], self.centroids, self.metric)[0])
        self.lists[cluster] = np.append(self.lists[cluster], np.int64(row))
        

    def probe_order(self, query: FloatArray) -> NDArray[np.int64]:
       
        if self.centroids is None:
            raise ValueError("IVF search requires build() first")
        
        scores = score_many(query, self.centroids, self.metric)
        
        return np.argsort(-scores, kind="stable").astype(np.int64)
