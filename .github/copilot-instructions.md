# Copilot Instructions for CalPoly Horizon Python

## Project Overview
**CalPoly Horizon Python** is an aerospace engineering math library developed at Cal Poly SLO for ADCS (Attitude Determination and Control Systems) projects and the Horizon Simulation Framework. It provides core mathematical tools for orbital mechanics, attitude dynamics, and coordinate transformations.

## Architecture & Key Modules

### Core Components
- **`rotations.py`**: Elementary DCM (Direction Cosine Matrix) rotation functions (`Cx`, `Cy`, `Cz` for X/Y/Z-axis rotations) and conversion utilities (DCM to Euler angles, DCM to quaternions with multiple conversion methods: "Simple", "Stanley", "Slight Advanced")
- **`quaternions.py`**: Quaternion algebra operations including circle dot/cross product matrices, quaternion products (Hamiltonian and rotation sense), and conjugation
- **`eoms.py`**: Equations of Motion class with static methods for various dynamics scenarios (Mass-Spring-Damper, pendulum, Euler equations for rotational dynamics, two-body orbital mechanics)
- **`orbits.py`**: Orbital mechanics conversions (COEs to position/velocity vectors using rotation matrices from `rotations.py`)
- **`utilities.py`**: Helper functions like `mcross()` for skew-symmetric cross-product matrices

### Data Flow Pattern
The library chains mathematical transformations: **orbital state vectors** → **coordinate transformations** (rotation matrices/quaternions) → **dynamics propagation** (EOMs). For example, orbit conversions use `Cz`, `Cx` rotations to transform from perifocal (PQW) to inertial frames.

## Essential Developer Patterns

### 1. **Coordinate System Conventions**
- Quaternion format: `[epsilon; eta]` = `[e1; e2; e3; eta]` where `eta` is the scalar part (note: some aerospace literature uses `[q1; q2; q3; q4]`)
- Rotation matrices: Elementary rotations (`Cx`, `Cy`, `Cz`) multiply in order of application (right-to-left in matrix form)
- Angular velocity: Represented as 3x1 vectors; Euler equations use inertia tensor `J` (3x3)

### 2. **NumPy Matrix Operations**
- All functions return `np.ndarray` with explicit shapes (e.g., 3x1, 4x4, 6x1)
- Use `np.cross()` for vector cross-products; leverage `mcross()` for skew-symmetric matrices in quaternion algebra
- Standard gravitational parameter `mu` defaults to Earth's value (398601.0 km³/s²) in orbital functions

### 3. **Static Method Pattern**
`EOMs` class uses static methods (not class methods) for physics simulations—they take `(t, x, ...)` signature suitable for `scipy.integrate.solve_ivp()`. This pattern keeps equation solvers decoupled from simulation state.

### 4. **Testing Approach**
Tests in `test/test_rotations.py` use `np.allclose()` for floating-point comparisons (critical for trigonometric functions) and follow naming convention `test_<FunctionName>()`.

## Build & Development Workflow

### Setup
```bash
pip install -e .  # Installs in editable mode with numpy>=2.3 dependency
```

### Testing
```bash
pytest test/  # Run all tests; alternatively specific test file: pytest test/test_rotations.py
```

### Package Configuration
- Build system: Hatchling (via `pyproject.toml`)
- Only dependency: NumPy (≥2.3)
- Module imports: Use relative imports within package (e.g., `from rotations import Cx` or absolute `import calpolyhorizonpy as cph` for external use)

## Critical Code Patterns to Preserve

1. **Rotation Matrix Conversions**: The `dcm_2_quat()` function shows multiple robust conversion methods—use "Stanley" for production code (handles numerical edge cases) vs. "Simple" for clarity
2. **Matrix Dimensions**: Always ensure compatibility in matrix chains (e.g., `R @ r_pqw` requires matching dimensions)
3. **Quaternion Algebra**: Circle dot/cross products encode different quaternion multiplication conventions—context determines which to use

## Common Pitfalls & Notes

- **Import paths**: `rotations.py` imports `utilities` without package prefix; verify relative imports when refactoring
- **Missing implementations**: `graphics.py` is empty and `orbits.py` has incomplete `coe_2_rv()` function—these are expansion areas
- **Trigonometric stability**: DCM-to-Euler conversions use `arctan2()` and `arcsin()` which can have singularities; Stanley method in quaternion conversion handles these cases
- **Default parameters**: `two_body()` EOM hardcodes Earth `mu` unless overridden; `eulers()` defaults torque to zero if not provided

## When Contributing

- Add docstrings matching the existing NumPy-style format (Args, Returns sections)
- Update corresponding test functions when modifying conversion methods
- Preserve the static method pattern for EOMs
- Document orbital/rotational conventions in function docstrings (angle units in radians, quaternion format, DCM orientation)
