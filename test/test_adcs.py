import numpy as np
import calpolyhorizonpy.adcs as adcs
from calpolyhorizonpy.rotations import Cx, Cy, Cz, q_2_euler_angles

rng = np.random.default_rng(42)  # Set a fixed seed for reproducibility

def test_q_method():
    """
    Docstring for test_q_method
    """
    # Define reference vectors in the inertial frame (Sa)
    Sa1 = rng.standard_normal((3, 1))
    Sa1 /= np.linalg.norm(Sa1)  # Normalize the vector
    Sa2 = rng.standard_normal((3, 1))
    Sa2 /= np.linalg.norm(Sa2)  # Normalize the vector
    Sa = np.hstack((Sa1, Sa2))

    # Define a known random rotation in roll, pitch, yaw
    roll = rng.uniform(-np.pi/2, np.pi/2)
    pitch = rng.uniform(-np.pi/2, np.pi/2)
    yaw = rng.uniform(-np.pi/2, np.pi/2)
    C_ba = Cx(roll) @ Cy(pitch) @ Cz(yaw)

    # Determine corresponding vectors in the body frame (Sb)
    Sb = C_ba @ Sa

    # Define weights for each vector pair (sigma)
    sigma = np.array([1, 1])

    # Compute the optimal quaternion using the q_method
    q_optimal = adcs.q_method(Sa, Sb, sigma)

    # Expected quaternion for a 45-degree rotation around the Z-axis
    expected_q = np.array([[0.51932381], [0.13419022], [-0.6000419], [0.59350272]])

    r, p, y = q_2_euler_angles(q_optimal)

    assert np.isclose(r, roll, atol=1e-6), f"Expected roll: {roll}, got: {r}"
    assert np.isclose(p, pitch, atol=1e-6), f"Expected pitch: {pitch}, got: {p}"
    assert np.isclose(y, yaw, atol=1e-6), f"Expected yaw: {yaw}, got: {y}"
    assert np.allclose(q_optimal.flatten(), expected_q.flatten(), atol=1e-6), "q_method did not return the expected quaternion."

def test_triad():
    """"""
