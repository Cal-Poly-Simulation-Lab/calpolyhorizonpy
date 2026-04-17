import numpy as np
from .utilities import mcross

def Cx(theta: float) -> np.ndarray:
    """Rotation matrix around the X-axis by angle theta (in radians).
    Args:
        theta (float): Rotation angle in radians.
    Returns:
        numpy.ndarray: A 3x3 rotation matrix."""
    
    return np.array([[1, 0, 0],
                        [0, np.cos(theta), np.sin(theta)],
                        [0, -np.sin(theta), np.cos(theta)]])

def Cy(theta: float) -> np.ndarray:
    """Rotation matrix around the Y-axis by angle theta (in radians).
    Args:
        theta (float): Rotation angle in radians.
    Returns:
        numpy.ndarray: A 3x3 rotation matrix."""
    
    return np.array([[np.cos(theta), 0, -np.sin(theta)],
                        [0, 1, 0],
                        [np.sin(theta), 0, np.cos(theta)]])

def Cz(theta: float) -> np.ndarray:
    """Rotation matrix around the Z-axis by angle theta (in radians).
    Args:
        theta (float): Rotation angle in radians.
    Returns:
        numpy.ndarray: A 3x3 rotation matrix."""
    
    return np.array([[np.cos(theta), np.sin(theta), 0],
                        [-np.sin(theta), np.cos(theta), 0],
                        [0, 0, 1]])

def dcm_2_EulerAngles(C: np.ndarray, sequence: str = "321") -> np.ndarray:
    """Convert a rotation matrix to roll-pitch-yaw angles.
    Args:
        C (numpy.ndarray): A 3x3 rotation matrix.
        sequence (str): The Euler angle sequence (e.g., "321", "123"). Only "321" is implemented.
    Returns:
        numpy.ndarray: A 3x1 vector of roll-pitch-yaw angles in radians."""
    try:
        assert sequence == "321", "Only '321' sequence is implemented."
    except AssertionError as e:
        print(e)
        return None
    
    E = np.zeros((3, 1))

    E[0, 0] = np.arctan2(C[1, 2], C[2, 2])
    E[1, 0] = -np.arcsin(C[0, 2])
    E[2, 0] = np.arctan2(C[0, 1], C[0, 0])

    return E

def dcm_2_quat(C: np.ndarray, conversion_method: str="Simple") -> np.ndarray:
    """Convert a rotation matrix to a quaternion.
    Args:
        C (numpy.ndarray): A 3x3 rotation matrix.
        conversion_method (str, optional): Method to use for conversion. Options are "Simple", "Stanley", "Slightly Advanced". Defaults to "Simple".
    Returns:
        numpy.ndarray: A 4x1 quaternion vector [epsilon, eta] = [e1; e2; e3; eta].
        Some people use the quaternion representation [q1; q2; q3; q4] where q4 is the scalar part."""

    if conversion_method not in ["Simple", "Stanley", "Slightly Advanced"]:
        conversion_method = "Simple"
        
    q = np.zeros((4, 1))
    tr = np.trace(C)
    sqrt_tr_p1 = np.sqrt(tr + 1.0)
    two_sqrt_tr_p1 = 2.0 * sqrt_tr_p1
    # Basic Method from de Ruiter
    match conversion_method:
        case "Simple":    
            q[0,0] = (C[1,2] - C[2,1]) / two_sqrt_tr_p1
            q[1,0] = (C[2,0] - C[0,2]) / two_sqrt_tr_p1
            q[2,0] = (C[0,1] - C[1,0]) / two_sqrt_tr_p1
            q[3,0] = 0.5 * sqrt_tr_p1
        case "Stanley":
            # Advanced Method from the Aerospace Toolbox - Stanley Method

            if tr > 0:
                q[0, 0] = (C[1, 2] - C[2, 1]) / two_sqrt_tr_p1
                q[1, 0] = (C[2, 0] - C[0, 2]) / two_sqrt_tr_p1
                q[2, 0] = (C[0, 1] - C[1, 0]) / two_sqrt_tr_p1
                q[3, 0] = 0.5 * sqrt_tr_p1
            else:
                d = np.diag(C)
                if (d[1] > d[0]) and (d[1] > d[2]):
                    # max value at C(1,1)
                    sqrt_diag_p1 = np.sqrt(d[1] - d[0] - d[2] + 1.0)

                    q[2, 1] = 0.5 * sqrt_diag_p1

                    if sqrt_diag_p1 != 0:
                        sqrt_diag_p1 = 0.5 / sqrt_diag_p1

                    q[0, 0] = (C[2, 0] - C[0, 2]) * sqrt_diag_p1
                    q[1, 0] = (C[0, 1] + C[1, 0]) * sqrt_diag_p1
                    q[3, 0] = (C[1, 2] + C[2, 1]) * sqrt_diag_p1
                elif d[2] > d[0]:
                    # max value at C(2,2)
                    sqrt_diag_p1 = np.sqrt(d[2] - d[0] - d[1] + 1.0)

                    q[3, 0] = 0.5 * sqrt_diag_p1

                    if sqrt_diag_p1 != 0:
                        sqrt_diag_p1 = 0.5 / sqrt_diag_p1

                    q[0, 0] = (C[0, 1] - C[1, 0]) * sqrt_diag_p1
                    q[1, 0] = (C[2, 0] + C[0, 2]) * sqrt_diag_p1
                    q[2, 0] = (C[1, 2] + C[2, 1]) * sqrt_diag_p1
                else:
                    # max value at C(0,0)
                    sqrt_diag_p1 = np.sqrt(d[0] - d[1] - d[2] + 1.0)

                    q[1, 0] = 0.5 * sqrt_diag_p1

                    if sqrt_diag_p1 != 0:
                        sqrt_diag_p1 = 0.5 / sqrt_diag_p1

                    q[0, 0] = (C[1, 2] - C[2, 1]) * sqrt_diag_p1
                    q[1, 0] = (C[0, 1] + C[1, 0]) * sqrt_diag_p1
                    q[2, 0] = (C[2, 0] + C[0, 2]) * sqrt_diag_p1
        case "Slightly Advanced":
            # Slightly Advanced from de Ruiter with tolerance check on eta
            
            eta = sqrt_tr_p1 / 2.0
            if abs(eta) > 0.00001:
                q[0, 0] = (C[1, 2] - C[2, 1]) / (4.0 * eta)
                q[1, 0] = (C[2, 0] - C[0, 2]) / (4.0 * eta)
                q[2, 0] = (C[0, 1] - C[1, 0]) / (4.0 * eta)
                q[3, 0] = eta
            else:
                aeps1 = np.sqrt((C[0, 0] + 1.0) / 2.0)
                aeps2 = np.sqrt((C[1, 1] + 1.0) / 2.0)
                aeps3 = np.sqrt((C[2, 2] + 1.0) / 2.0)
                q[3, 0] = 0.0

                if aeps1 > 0:
                    q[0, 0] = aeps1
                    q[1, 0] = np.sign(C[0, 1]) * aeps2
                    q[2, 0] = np.sign(C[0, 2]) * aeps3
                elif aeps2 > 0:
                    q[0, 0] = np.sign(C[0, 1]) * aeps1
                    q[1, 0] = aeps2
                    q[2, 0] = np.sign(C[1, 2]) * aeps3
                else:
                    q[0, 0] = np.sign(C[0, 2]) * aeps1
                    q[1, 0] = np.sign(C[1, 2]) * aeps2
                    q[2, 0] = aeps3
        case _:
            raise ValueError("Invalid conversion method specified.")

    return q

def q_2_dcm(q: np.ndarray) -> np.ndarray:
    """Convert a quaternion into a rotation matrix.
    Args:"""
    eta = q[3]
    epsilon = q[0:3]

    dcm = (2*eta**2 - 1)*np.eye(3) + 2*np.outer(epsilon, epsilon) - 2*eta * mcross(epsilon)

    return dcm

def q_2_euler_angles(q: np.ndarray) -> np.ndarray:
    """"""
    dcm = q_2_dcm(q)

    return dcm_2_EulerAngles(dcm)