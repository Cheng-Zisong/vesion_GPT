# UAV-ISAC-MEC HPPO/SOCP — Phase 1 & Phase 2

This project implements the **flight-physics plant** and a **Phase-I initial-trajectory generator** for the new 180 s, K=3 TeX model.

## Source-of-truth rule

- `config/baseline_k3.yaml` transcribes the new TeX parameter table.
- The user's MD implementation note is treated only as a software-organization/interface reference.
- The previous R113 MATLAB project is used only as an implementation reference for numerical patterns; the new 13-state equations and new TeX BEMT calibration are implemented here.
- The initial stationary-hover state is the explicit user-approved convention: zero translational velocity, zero Euler angles, and zero Euler-angle rates. Initial yaw is set to zero as the neutral convention.

## Implemented modules

- `flight/bemt.py`: equivalent axial BEMT blade-element loads, induced-velocity momentum closure, hover reference-scale calibration, motor current/voltage/power.
- `flight/dynamics.py`: exact 13-state TeX dynamics, control-to-rotor map, hover initialization.
- `flight/integrator.py`: TRUE-BEMT piecewise-constant-control integration.
- `flight/trajectory_initializer.py`: shortest target visitation order, smooth spline reference path, feedback-based Phase-I control generation, TRUE-BEMT rotor allocation.
- `flight/validation.py`: terminal, altitude, attitude, motor-speed, propulsion-energy, and approximate target-proximity diagnostics.

## Install and run

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/generate_initial_trajectory.py
```

Outputs are written to `results/`:

- `initial_trajectory.csv`
- `initial_control_seed_highres.csv`
- `trajectory_at_scheduler_grid.csv` (91 samples, including n=0, for P1 trajectory/channel handoff)
- `initial_trajectory_and_seed.npz`
- `initial_trajectory_metrics.json`
- `initial_trajectory_topdown.png`
- `initial_trajectory_constraints.png`

## Important interpretation

The V21 Phase-I controller uses a 1.0 s sample-and-hold seed grid (180 intervals over 180 s), exactly matching the P2 fine control grid and the 1 s scheduler boundaries. No lossy seed resampling is allowed. P2 may first optimize 36 grouped low-frequency control increments, but TRUE-BEMT replay and the stored seed remain on the full 180-interval grid.

The 97 m target radius is only the optimistic horizontal-coverage reference discussed in the TeX. It is not an ISAC SOCP feasibility certificate. This phase does not solve the ISAC SOCP, does not certify the fixed P1 service plan, and does not certify the full energy budget including RF and UAV CPU energy. `Eprop` is flight propulsion energy only.

## Numerical settings

Gauss-Legendre radial quadrature order, ODE tolerances, controller sampling interval, path speed profile, and Phase-I feedback gains are numerical/algorithmic settings. They do not replace or modify the TeX physical parameters. The physical BEMT and flight parameters remain centralized in `config/baseline_k3.yaml`.
