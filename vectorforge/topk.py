
import numpy as np
from numpy.typing import NDArray


def topk(scores: NDArray[np.floating], rows: NDArray[np.integer], k: int) -> NDArray[np.int64]:
    """Return row IDs for the best K scores, breaking ties by row number."""
    
    if k < 1:
        raise ValueError("k must be at least 1")
    
    if scores.ndim != 1 or rows.ndim != 1 or scores.shape != rows.shape:
        raise ValueError("scores and rows must be one-dimensional arrays of equal length")
    
    if len(scores) == 0:
        return np.empty(0, dtype=np.int64)
    
    take = min(k, len(scores))
    
    if take == len(scores):
        candidates = np.arange(len(scores))
        
    else:
        partition = np.argpartition(scores, len(scores) - take)
        threshold = scores[partition[len(scores) - take]]
        candidates = np.flatnonzero(scores >= threshold)
        
    order = np.lexsort((rows[candidates], -scores[candidates]))
    return rows[candidates[order[:take]]].astype(np.int64, copy=False)
