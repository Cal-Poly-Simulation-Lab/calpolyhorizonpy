import numpy as np
from numpy import sin, cos
from calpolyhorizonpy.rotations import Cx, Cy, Cz

_mu = 398601.0  # km^3/s^2
_Re = 6378.137  # km
_f = 1 / 298.257223563  # Earth's flattening factor

def coe_2_rv(h: float, e: float, RAAN: float, i: float, omega: float, theta: float, mu = _mu) -> np.ndarray:
    """ Convert classical orbital elements to position and velocity vectors.
    Args:
        h (float): Specific angular momentum (km^2/s).
        e (float): Eccentricity.
        RAAN (float): Right ascension of ascending node (radians).
        i (float): Inclination (radians).
        omega (float): Argument of perigee (radians).
        theta (float): True anomaly (radians).
        mu (float, optional): Standard gravitational parameter (km^3/s^2). Defaults to Earth's mu.
    Returns:
        r (numpy.ndarray): Position vector in inertial frame (3x1).
        v (numpy.ndarray): Velocity vector in inertial frame (3x1).
    """
    r = h**2/mu/(1 + e*cos(theta))
    r_pqw = np.array([[r*cos(theta)], [r*sin(theta)], [0]])
    v_pqw = mu/h*np.array([[-sin(theta)], [e + cos(theta)], [0]])

    R = Cz(RAAN).T @ Cx(i).T @ Cz(omega).T

    r = R @ r_pqw
    v = R @ v_pqw

    return r, v

def civilian_time_2_local_sidereal(civilian_time: float, longitude: float) -> float:
    """ Convert civilian time to local sidereal time.
    Args:
        civilian_time (float): Civililian time in hours.
        longitude (float): Longitude in degrees (positive east).
    Returns:
        lst (float): Local sidereal time in hours.
    """
    gst = (18.697374558 + 24.06570982441908 * civilian_time) % 24
    lst = (gst + longitude / 15) % 24
    return lst

def eci_2_lla(r_eci: np.ndarray, JD: float) -> tuple:
    """ Convert ECI coordinates to latitude, longitude, and altitude.
    Args:
        r_eci (numpy.ndarray): Position vector in ECI frame (3x1).
        JD (float): Julian Date.
    Returns:
        lla (numpy.ndarray): Latitude (radians), Longitude (radians), Altitude (km).
    """
    J0 = np.floor(JD + 0.5) - 0.5
    UT = (JD - J0) * 24.0
    T0 = (J0 - 2451545.0) / 36525.0
    c = [100.4606184, 36000.77004, 0.000387933, -2.583e-8, 360.98564724]
    g0 = c[0] + c[1]*T0 + c[2]*T0**2 + c[3]*T0**3
    g0 = g0 - 360.0 * np.floor(g0 / 360.0)
    gst = g0 + c[4]*UT/24.0
    gst = gst - 360.0 * np.floor(gst / 360.0)
    theta = np.deg2rad(gst)

    r_norm = np.linalg.norm(r_eci)
    r = r_eci/np.linalg.norm(r_eci)
    dec = np.arcsin(r[2, 0])
    lat = np.arctan(np.tan(dec)/(1-_f)**2)
    alt = _Re * (r_norm/_Re - (1-_f)/(np.sqrt(1-_f*(2 - _f)*np.cos(dec)**2)))

    ra = np.arctan2(r[1, 0], r[0, 0])
    lon = np.atan2(sin(ra - theta), cos(ra - theta))

    lat = np.rad2deg(lat)
    lon = np.rad2deg(lon)

    return (lat, lon, alt)

def lla_2_eci(lat: float, lon: float, alt: float, JD: float) -> np.ndarray:
    """ Convert latitude, longitude, and altitude to ECI coordinates.
    Args:
        lat (float): Latitude in degrees.
        lon (float): Longitude in degrees.
        alt (float): Altitude in km.
        JD (float): Julian Date.
    Returns:
        r_eci (numpy.ndarray): Position vector in ECI frame (3x1).
    """

    pass