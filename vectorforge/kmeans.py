from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


def _squared_distances(points: FloatArray, centroids: FloatArray) -> FloatArray:
    
    result = np.empty((len(points), len(centroids)), dtype=np.float32)
    
    centroid_norms = np.sum(centroids * centroids, axis=1)
    
    for start in range(0, len(points), 8192):
        
        batch = points[start:start + 8192]
        
        distances = (np.sum(batch * batch, axis=1)[:, None]
                     - 2 * (batch @ centroids.T) + centroid_norms[None, :])
        
        np.maximum(distances, 0, out=distances)
        
        result[start:start + len(batch)] = distances
        
    return result


def _initial_centroids(points: FloatArray, k: int,
                       rng: np.random.Generator) -> FloatArray:
    
    chosen = [int(rng.integers(len(points)))]
    
    closest = _squared_distances(points, points[chosen])[:, 0]
    
    while len(chosen) < k:
        
        weights = closest.copy()
        weights[chosen] = 0
        total = float(weights.sum())
        
        if total == 0:
            next_row = next(row for row in range(len(points)) if row not in chosen)
            
        else:
            next_row = int(rng.choice(len(points), p=weights / total))
            if next_row in chosen:
                next_row = next(row for row in range(len(points)) if row not in chosen)
                
        chosen.append(next_row)
        closest = np.minimum(closest, _squared_distances(points, points[[next_row]])[:, 0])
        
    return points[chosen].copy()


def kmeans(vectors: FloatArray, nlist: int, seed: int = 42,
           spherical: bool = False) -> FloatArray:

    
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("vectors must be a non-empty matrix")
    
    if not 1 <= nlist <= len(vectors):
        raise ValueError("nlist must be between 1 and the number of vectors")
    
    points = np.asarray(vectors, dtype=np.float32)
    if spherical:
        points = points / np.linalg.norm(points, axis=1, keepdims=True)
        
        
    rng = np.random.default_rng(seed)
    sample_size = min(len(points), max(50 * nlist, 10000))
    sample_rows = rng.choice(len(points), size=sample_size, replace=False)
    sample = points[sample_rows]
    centroids = _initial_centroids(sample, nlist, rng)
    previous_inertia: float | None = None

    for _ in range(25):
        
        distances = _squared_distances(sample, centroids)
        assignments = np.argmin(distances, axis=1)
        minimum = distances[np.arange(len(sample)), assignments]
        counts = np.bincount(assignments, minlength=nlist)
        updated = np.zeros_like(centroids)
        np.add.at(updated, assignments, sample)
        nonempty = counts > 0
        updated[nonempty] /= counts[nonempty, None]
        empty = np.flatnonzero(~nonempty)
        
        if len(empty):
            farthest = np.argsort(-minimum, kind="stable")
            used: set[int] = set()
            
            for cluster, row in zip(empty, farthest):
                point = int(row)
                while point in used:
                    point += 1
                    if point == len(sample):
                        point = 0
                used.add(point)
                updated[cluster] = sample[point]
                
        if spherical:
            norms = np.linalg.norm(updated, axis=1, keepdims=True)
            updated /= np.maximum(norms, np.finfo(np.float32).tiny)
            
        inertia = float(minimum.sum())
        centroids = updated
        
        if previous_inertia is not None:
            relative_change = abs(previous_inertia - inertia) / max(abs(previous_inertia), 1e-12)
            if relative_change < 1e-4:
                break
            
        previous_inertia = inertia
        
    return centroids.astype(np.float32, copy=False)


def assign(points: FloatArray, centroids: FloatArray, metric: str) -> NDArray[np.int64]:
    
    if metric == "cosine":
        normalized = points / np.linalg.norm(points, axis=1, keepdims=True)
        centers = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
        return np.argmax(normalized @ centers.T, axis=1).astype(np.int64)
    
    if metric == "dot":
        return np.argmin(_squared_distances(points, centroids), axis=1).astype(np.int64)
    
    return np.argmin(_squared_distances(points, centroids), axis=1).astype(np.int64)
