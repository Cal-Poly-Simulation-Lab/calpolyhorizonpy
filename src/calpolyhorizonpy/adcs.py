import numpy as np
from calpolyhorizonpy.rotations import q_2_dcm, dcm_2_quat

def q_method(Sa: np.ndarray, Sb: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Compute the optimal quaternion using Davenport's Q method.
    Args:
        Sa (numpy.ndarray): 3xN matrix of reference vectors in the inertial frame.
        Sb (numpy.ndarray): 3xN matrix of corresponding vectors in the body frame.
        sigma (numpy.ndarray): N-dimensional vector of weights for each vector pair.
    Returns:
        numpy.ndarray: A 4x1 quaternion vector [epsilon; eta] = [e1; e2; e3; eta]."""
    
    B = Sb @ np.diag(sigma) @ Sa.T
    #for i in range(sigma.size):
    #    B += 1/sigma[i]**2 * np.outer(Sb[:, i], Sa[:, i])

    k22 = np.trace(B)
    k12 = np.array([[B[1, 2] - B[2, 1]], [B[2, 0] - B[0, 2]], [B[0, 1] - B[1, 0]]])
    k11 = B + B.T - k22 * np.eye(3)
     
    K = np.zeros((4, 4))
    K[0:3, 0:3] = k11
    K[0:3, 3] = k12.flatten()
    K[3, 0:3] = k12.flatten()
    K[3, 3] = k22
    
    eigenvalues, eigenvectors = np.linalg.eig(K)
    max_index = np.argmax(eigenvalues)
    
    q_optimal = eigenvectors[:, max_index]
    
    if q_optimal[3] < 0:
        q_optimal = -q_optimal

    return q_optimal.reshape((4, 1))

def triad(Sa: np.ndarray, Sb: np.ndarray) -> np.ndarray:
    """Compute the optimal quaternion using the TRIAD method.
    Args:
        Sa (numpy.ndarray): 3xN matrix of reference vectors in the inertial frame.
        Sb (numpy.ndarray): 3xN matrix of corresponding vectors in the body frame.
    Returns:
        numpy.ndarray: A 4x1 quaternion vector [epsilon; eta] = [e1; e2; e3; eta]."""
    
    # Construct the DCM from the two sets of vectors
    C_ba = Sb @ np.linalg.pinv(Sa)
    
    # Convert the DCM to a quaternion
    q_optimal = dcm_2_quat(C_ba)
    
    return q_optimal.reshape((4, 1))