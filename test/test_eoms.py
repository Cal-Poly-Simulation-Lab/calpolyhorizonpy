import numpy as np
from scipy.integrate import solve_ivp
import calpolyhorizonpy.eoms as eoms
import plotly.graph_objects as go


def test_MSD():
    """Test the Mass-Spring-Damper (MSD) system dynamics."""
    t0 = 0.0
    tf = 10.0
    x0 = np.array([1.0, 0.0])  # Initial state for MSD

    result = solve_ivp(fun=lambda t, x: eoms.MSD(t, x), t_span=(t0, tf), y0=x0, method='RK45', rtol=1e-6)
    time = result.t
    pos = result.y[0]
    vel = result.y[1]

    # Check if the position and velocity are within expected ranges (example checks)
    assert np.all(pos <= 1.0), "Position exceeds expected maximum."
    assert np.all(vel <= 1.0), "Velocity exceeds expected maximum."

def test_euler():
    """Test the Euler's equations for rotational dynamics."""
    t0 = 0.0
    tf = 5400.0
    results = solve_ivp(fun = eoms.eulers, t_span = (t0, tf), y0 = np.array([[0.01], [0.02], [0.03]]).flatten(), args = (np.diag([2.0, 3.0, 4.0]), None), method='RK45', rtol=1e-6)
    time = results.t
    omega_x = results.y[0]
    omega_y = results.y[1]
    omega_z = results.y[2]
    #fig = go.Figure()
    #fig.add_trace(go.Scatter(x=time, y=omega_x, mode='lines', name='Omega X'))
    #fig.add_trace(go.Scatter(x=time, y=omega_y, mode='lines', name='Omega Y'))
    #fig.add_trace(go.Scatter(x=time, y=omega_z, mode='lines', name='Omega Z'))
    #fig.update_layout(title='Euler\'s Equations Response', xaxis_title='Time (s)', yaxis_title='Angular Velocity')
    #ig.show()
    print("EOMs test completed successfully.")