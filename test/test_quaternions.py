import numpy as np
import calpolyhorizonpy.quaternions as quats

def test_q_circ_dot_any():
    p = np.array([[1], [2], [3], [4]])
    q = np.array([[5], [6], [7], [8]])
    result = quats.q_circ_dot(p, q)
    expected = np.array([[24], [48], [48], [-6]])
    assert np.allclose(result, expected), "q_circ_dot test failed."

def test_g_circ_dot_unit():
    eps_p = np.array([[.1], [.2], [.3]])
    eta_p = np.sqrt(1 - np.linalg.norm(eps_p)**2)
    p = np.vstack((eps_p, eta_p))
    eps_q = np.array([[-.2], [.15], [-.4]])
    eta_q = np.sqrt(1 - np.linalg.norm(eps_q)**2)
    q = np.vstack((eps_q, eta_q))
    result = quats.q_circ_dot(p, q)
    expected = np.array([[-0.22229640], [0.29545619], [-0.05141685], [0.92771021]])
    assert np.allclose(np.linalg.norm(result), 1.0), "g_circ_dot unit norm test failed."
    assert np.allclose(result, expected), "g_circ_dot test failed."

def test_q_circ_cross():

    p = np.array([[1], [2], [3], [4]])
    q = np.array([[5], [6], [7], [8]])
    result = quats.q_circ_cross(p, q)
    expected = np.array([[32], [32], [56], [-6]])
    assert np.allclose(result, expected), "q_circ_cross test failed."

def test_g_circ_cross_unit():
    eps_p = np.array([[.1], [.2], [.3]])
    eta_p = np.sqrt(1 - np.linalg.norm(eps_p)**2)
    p = np.vstack((eps_p, eta_p))
    eps_q = np.array([[-.2], [.15], [-.4]])
    eta_q = np.sqrt(1 - np.linalg.norm(eps_q)**2)
    q = np.vstack((eps_q, eta_q))
    result = quats.q_circ_dot(p, q)
    expected = np.array([[-0.22229640], [0.29545619], [-0.05141685], [0.92771021]])
    assert np.allclose(np.linalg.norm(result), 1.0), "g_circ_dot unit norm test failed."
    assert np.allclose(result, expected), "g_circ_dot test failed."