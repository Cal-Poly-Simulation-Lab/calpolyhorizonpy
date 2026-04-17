import numpy as np
from .utilities import mcross

def q_circ_dot_m(q: np.ndarray) -> np.ndarray:
    """Compute the circle dot product matrix of a quaternion.
    Args:
        q (numpy.ndarray): A 4x1 quaternion vector [epsilon; eta] = [e1; e2; e3; eta].  
    Returns:
        numpy.ndarray: A 4x4 circle dot product matrix."""
    epsilon = q[0:3, 0]
    eta = q[3, 0]

    circ_dot_matrix = np.zeros((4, 4))

    circ_dot_matrix[0:3, 0:3] = eta * np.eye(3) + mcross(epsilon)
    circ_dot_matrix[0:3, 3] = epsilon
    circ_dot_matrix[3, 0:3] = -epsilon.T
    circ_dot_matrix[3, 3] = eta

    return circ_dot_matrix

def q_circ_cross_m(q: np.ndarray) -> np.ndarray:
    """Compute the circle cross product matrix of a quaternion.
    Args:
        q (numpy.ndarray): A 4x1 quaternion vector [epsilon; eta] = [e1; e2; e3; eta].  
    Returns:
        numpy.ndarray: A 4x4 circle cross product matrix."""
    epsilon = q[0:3, 0]
    eta = q[3, 0]

    circ_cross_matrix = np.zeros((4, 4))

    circ_cross_matrix[0:3, 0:3] = eta * np.eye(3) - mcross(epsilon)
    circ_cross_matrix[0:3, 3] = epsilon
    circ_cross_matrix[3, 0:3] = -epsilon.T
    circ_cross_matrix[3, 3] = eta

    return circ_cross_matrix

def q_conj(q: np.ndarray) -> np.ndarray:
    """Computes and returns the conjugate of the quaternion q.
    """
    return [-q[0:2, 0], q[3, 0]]

def q_circ_dot(p: np.array, q: np.array) -> np.array:
    """Computes the quaternion product of p and q in the Hamiltonian sense."""
    
    eps_q = q[0:3]
    eta_q = q[3]
    eps_p = p[0:3]
    eta_p = p[3]

    r  = np.vstack((eta_p*eps_q + eta_q*eps_p + mcross(eps_p)@eps_q, eta_p*eta_q - eps_p.T@eps_q))
    return r

def q_circ_cross(p: np.array, q: np.array) -> np.array:
    """Computes the quaternion product of p and q in the Rotaions sense."""
    
    eps_q = q[0:3]
    eta_q = q[3]
    eps_p = p[0:3]
    eta_p = p[3]

    r = np.vstack((eta_p*eps_q + eta_q*eps_p - mcross(eps_p)@eps_q, eta_p*eta_q - eps_p.T@eps_q))
    return r