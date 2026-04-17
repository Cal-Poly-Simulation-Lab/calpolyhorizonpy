import calpolyhorizonpy as cph
import numpy as np

mu = 398601.0  # km^3/s^2

def test_coe_2_rv():
    """
    Docstring for test_coe_2_rv
    """
    h = 55759.0  # Example specific angular momentum in km^2/s
    e = 0.001     # Example eccentricity
    RAAN = 10 * np.pi / 180.0  # Example right ascension of ascending node in radians
    i = 42 * np.pi / 180.0     # Example inclination in radians
    omega = 22 * np.pi / 180 # Example argument of perigee in radians
    theta = 0.0 # Example true anomaly in radians

    r, v = cph.coe_2_rv(h, e, RAAN, i, omega, theta)
    r_expected = np.array([[6738.314966859649], [3390.844480393680], [1953.186903663684]])
    v_expected = np.array([[-3.496064919637341], [4.390177668072180], [4.439501843428395]])
    
    assert np.allclose(r, r_expected), "Position vector r is incorrect."
    assert np.allclose(v, v_expected), "Velocity vector v is incorrect."

def test_coe_2_rv_shape():
    """
    Docstring for test_coe_2_rv
    """
    h = 8000.0  # Example specific angular momentum in km^2/s
    e = 0.1     # Example eccentricity
    RAAN = np.pi / 4  # Example right ascension of ascending node in radians
    i = np.pi / 6     # Example inclination in radians
    omega = np.pi / 3 # Example argument of perigee in radians
    theta = np.pi / 2 # Example true anomaly in radians

    r, v = cph.coe_2_rv(h, e, RAAN, i, omega, theta)

    assert r.shape == (3,1), "Position vector r should be a 3-element array."
    assert v.shape == (3,1), "Velocity vector v should be a 3-element array."

    # Additional checks can be added here based on expected values