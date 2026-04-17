import numpy as np

def mcross(v: np.ndarray) -> np.ndarray:
    """Compute the cross-product matrix of a 3D vector.
    Args:
        v (numpy.ndarray): A 3x1 vector.
    Returns:
        numpy.ndarray: A 3x3 cross-product matrix."""
    
    v = v.reshape((-1,1))
    cross_matrix = np.array([[0, -v[2, 0], v[1, 0]],
                             [v[2, 0], 0, -v[0, 0]],
                             [-v[1, 0], v[0, 0], 0]])
    return cross_matrix