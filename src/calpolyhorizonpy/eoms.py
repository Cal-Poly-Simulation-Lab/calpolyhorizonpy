import numpy as np
from numpy.linalg import norm, inv
from numpy import sin, cos, arctan2, arcsin
from .utilities import mcross

"""A class used to hold various Equations of Motion (EOMs) for different scenarios for use with scipy.ivp_solve.
Each EOM is defined as a static method within this class. The methods take in time t, state vector y, and any additional parameters as needed,
and return the derivative of the state vector dx/dt."""


def MSD(t, x):
    """Simulate the dynamics of a Mass Spring Damper system
    Args:   t (float): Current time.
            x (numpy.ndarray): Current state vector [position, velocity].
    Returns: numpy.ndarray: A 2x1 vector of derivatives [velocity, acceleration].
    """
    pos, vel = x
    return [vel, -pos - vel]

def pendulum(t, x):
    """Simulate the dynamics of a simple pendulum.
    Args:   t (float): Current time.
            x (numpy.ndarray): Current state vector [theta, omega].
    Returns: numpy.ndarray: A 2x1 vector of derivatives [dtheta/dt, domega/dt]."""

    g = 9.81
    theta, omega = x
    return [omega, -g*np.sin(theta)]

def eulers(t: float, x: np.ndarray, J: np.ndarray, T: np.ndarray = None) -> np.ndarray:
    """ Simulate rigid body rotational dynamics using Euler's equations.
    Args:
        t (float): Current time.
        x (numpy.ndarray): Current angular velocity vector [omega_x, omega_y, omega_z].
        J (numpy.ndarray): Inertia matrix (3x3).
        T (numpy.ndarray, optional): External torque vector (3x1). Defaults to None.
    Returns:
        numpy.ndarray: A 3x1 vector of angular accelerations [domega_x/dt, domega_y/dt, domega_z/dt]."""

    if T is None:
        T = np.zeros((3,))

    omega = x
    domega_dt = inv(J) @ (T - np.cross(omega, J @ omega)).T
    return [domega_dt[0], domega_dt[1], domega_dt[2]]

def space_craft_attitude(t: float, x: np.ndarray, J: np.ndarray, T: np.ndarray = None) -> np.ndarray:
    """ Simulate spacecraft attitude dynamics using Euler's equations.
    Args:
        t (float): Current time.
        x (numpy.ndarray): Current state vector [omega_x, omega_y, omega_z, q0, q1, q2, q3] = [omega, q] = [omega, epsilon, eta].
        J (numpy.ndarray): Inertia matrix (3x3).
        T (numpy.ndarray, optional): External torque vector (3x1). Defaults to None.
    Returns:
        numpy.ndarray: A 7x1 vector of derivatives [domega_x/dt, domega_y/dt, domega_z/dt, dq0/dt, dq1/dt, dq2/dt, dq3/dt]."""

    if T is None:
        T = np.zeros((3,))

    omega = x[0:3]
    q = x[3:7]
    eps = q[0:3]
    eta = q[3]

    # Compute angular accelerations using Euler's equations
    domega_dt = inv(J) @ (T - np.cross(omega, J @ omega)).T

    # Compute quaternion derivatives
    d_eps = 0.5*(eta * np.eye(3) + mcross(q[1:4])) @ omega
    d_eta = -0.5 * eps.T @ omega
    q_dot = 0.5 * np.array([
        -q[1]*omega[0] - q[2]*omega[1] - q[3]*omega[2],
         q[0]*omega[0] + q[2]*omega[2] - q[3]*omega[1],
         q[0]*omega[1] - q[1]*omega[2] + q[3]*omega[0],
         q[0]*omega[2] + q[1]*omega[1] - q[2]*omega[0]
    ])
    return np.hstack((d_eps, d_eta))
    #return [domega_dt[0], domega_dt[1], domega_dt[2], q_dot[0], q_dot[1], q_dot[2], q_dot[3]]

def two_body(t: float, x: np.ndarray, mu: float) -> np.ndarray:
    """ Simulate two-body orbital dynamics.
    Args:
        t (float): Current time.
        x (numpy.ndarray): Current state vector [rx, ry, rz, vx, vy, vz].
        mu (float): Standard gravitational parameter of the central body.
    Returns:
        numpy.ndarray: A 6x1 vector of derivatives [vx, vy, vz, ax, ay, az]."""

    r = x[0:3]
    v = x[3:6]

    r_norm = np.linalg.norm(r)
    a = -mu * r / r_norm**3

    return [v[0], v[1], v[2], a[0], a[1], a[2]]