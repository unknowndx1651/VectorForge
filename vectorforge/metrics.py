import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


def dot_product(query: FloatArray, vectors: FloatArray) -> FloatArray:
    return vectors @ query


def euclidean_distance(query: FloatArray, vectors: FloatArray) -> FloatArray:
    differences = vectors - query
    return -np.sqrt(np.sum(differences * differences, axis=1))


def cosine_similarity(query: FloatArray, vectors: FloatArray) -> FloatArray:
    query_norm = np.linalg.norm(query)
    vector_norms = np.linalg.norm(vectors, axis=1)
        
    if query_norm == 0 or np.any(vector_norms == 0):
        raise ValueError("cosine similarity is undefined for zero vectors")
        
    return (vectors @ query) / (vector_norms * query_norm)


mapping = {
    "dot" : dot_product,
    "euclidean" : euclidean_distance,
    "cosine" : cosine_similarity
}


def score_many(query: FloatArray, vectors: FloatArray, metric: str) -> FloatArray:
    
    if query.ndim != 1:
        raise ValueError("query must be a one-dimensional vector")
    
    if vectors.ndim != 2 or vectors.shape[1] != query.shape[0]:
        raise ValueError("vectors must be a matrix matching the query dimension")
    
    if metric not in {"cosine", "euclidean", "dot"}:
        raise ValueError("metric must be 'cosine', 'euclidean', or 'dot'")

    if not np.isfinite(query).all() or not np.isfinite(vectors).all():
        raise ValueError("query and vectors must contain only finite values")
    
    return mapping[metric](query= query, vectors= vectors)