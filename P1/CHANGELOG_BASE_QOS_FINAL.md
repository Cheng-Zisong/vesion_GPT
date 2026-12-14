# Final base-QoS simplification

- Removed `kappa_xi`, `xi_hat`, `xi_max` bracketing/bisection, and the QoS operating-mode switch.
- Communication-only and sensing-only now use the exact base-QoS minimum-power closed form.
- Every joint communication+sensing candidate now requires one base-QoS SOCP solve.
- SOCP table feature schema changed to `[chi, Ptx, C, s_1,...,s_K]`.
- K=3 HPPO observation dimension changed from 96 to 88.
- Old SOCP tables/checkpoints are intentionally rejected by the final environment.
- `reserve_fraction=0.20` remains the explicit P1-to-P2 RF-power headroom.
- Added `docs/QOS_OPERATING_POINT_ABLATION.md` with the recorded three-way P1/P2 evidence motivating this final design.
