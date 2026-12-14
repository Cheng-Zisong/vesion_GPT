# UAV-ISAC-MEC HPPO — P1 final base-QoS implementation

## One-command production run

The complete P1 workflow is now the default entry point. From the project root, run:

```bash
python run_p1.py
```

This single command creates one `results/<YYYYMMDD_HHMMSS>/` directory, builds the fixed-base-QoS SOCP table there, and then trains the 400-update Hybrid PPO using that exact table. All artifacts from the same experiment remain in that one timestamped directory.

The baseline config supplies the defaults (`400` updates, `32` episodes/update, seed `2026`). Common overrides are:

```bash
python run_p1.py --seed 2026 --updates 400 --episodes-per-update 32 --device cpu --backend auto
```

On Windows, the equivalent launchers are `RUN_P1.bat` and `RUN_P1.ps1`.

The lower-level scripts `scripts/build_socp_table.py` and `scripts/train_p1b.py` are retained for debugging, solver validation, and partial reruns; they are no longer required for the normal production workflow.


This repository is the final P1 implementation after removing the historical QoS operating-point multiplier. The physical layer now uses a single rule:

- communication-only: exact minimum-power closed form at the base communication QoS;
- sensing-only: exact minimum-power closed form at the base sensing QoS;
- joint communication+sensing: one minimum-power SOCP at the base communication and sensing QoS;
- a response is feasible only if its physical post-check passes and the required transmit power is no larger than the reserved P1 budget `P_res=(1-reserve_fraction)Pmax`.

There is no `xi_max` search, no `kappa_xi`, and no `xi_hat` operating point in the final algorithm.

## Mathematical source of truth

The code follows the revised base-QoS manuscript in `docs/source/UAV_ISAC_MEC_HPPO_SOCP_BASE_QOS_NO_XI_REV5.tex`:

- exact Euler/body-frame geometry;
- non-normalized UPA steering vectors;
- UAV-BS LoS channel and monostatic sensing channel;
- communication/sensing SINRs with cross-interference in joint ISAC;
- base communication QoS `gamma_c_base` and base sensing QoS `gamma_s_base`;
- minimum-power physical-layer response;
- communication/radar service-rate conversion;
- P1 reserved power `P_res < Pmax`, with the unused power headroom reserved for P2 recourse.

## P1-A physical-layer table

For `c in {0,1}` and `kappa in {0,...,K}`:

`action_index = c*(K+1) + kappa`.

- `(0,0)`: silent, zero power/service;
- `(1,0)`: communication-only, closed-form minimum-power response;
- `(0,k)`: target-`k` sensing-only, closed-form minimum-power response;
- `(1,k)`: joint communication and target-`k` sensing, one two-beam SOCP.

For `K=3`, `N=90`, the full table has 720 entries. Only the `N*K=270` joint candidates require numerical SOCP solves. The previous repeated `xi_max` bracketing/bisection loop has been removed.

The per-action neural-network feature is now

`[feasible, P_tx, C, s_1, ..., s_K]`.

For `K=3`, removing `xi_max` from the observation reduces the P1-B observation dimension from 96 to 88. Old 96-dimensional checkpoints and old SOCP tables are intentionally incompatible with this version.

## Solver backend

The production joint solver remains CVXPY + CLARABEL with dimensionless beam variables, noise-normalized channels, and an independent post-check in the original physical units. CPLEX/MOSEK remain optional cross-validation backends; CasADi/IPOPT remains a development fallback.

The previous full-table CLARABEL/CPLEX/IPOPT comparison validated the scaled physical formulation, but it was generated before the final base-QoS simplification. Re-run `scripts/cross_validate_socp_backends.py` when producing final paper provenance for this version.

## Why the QoS multiplier was removed

The previous three-way experiment compared:

1. base QoS (`xi=1`),
2. uniform `kappa_xi=0.1`,
3. joint-only `kappa_xi=0.1`.

The experiment showed that the uniform rule greatly over-provisioned communication-only capacity while providing essentially no deterministic completion-time gain. The joint-only variant removed most of that waste, but its final system-level advantage over the base-QoS design was small and not sufficiently robust to justify the additional operating-point parameter and repeated SOCP search. The final code therefore uses base QoS only and leaves the cross-slot energy/time tradeoff to HPPO.

Exact recorded numbers and the final design decision are documented in `docs/QOS_OPERATING_POINT_ABLATION.md`.

## Empty-queue communication mask

The final action mask now removes all `c=1` actions when the UAV processing queue is empty at the beginning of a slot. Under the implemented same-slot causality, newly sensed bits arrive only after the current slot's local/offload service, so a communication action cannot offload any data from an empty start-of-slot queue. Such actions are strictly redundant and only waste RF energy.

This mask does **not** force positive offload whenever `c=1` and the queue is nonempty; HPPO may still decide to process locally or choose a very small offload fraction. It only removes the provably useless empty-queue communication case.

## Timestamped result storage

Generated artifacts are stored under

```text
results/YYYYMMDD_HHMMSS/
```

The fixed trajectory/reference files are kept under `data/` rather than mixed with run outputs. A typical full run contains:

```text
results/20261118_221500/
├── run_manifest.json
├── socp_table.npz
├── socp_table_summary.csv
├── socp_table_report.md
├── ppo_training_progress.csv
├── ppo_training_log.csv
├── p1b_training_summary.json
├── p1_plan_best.csv
├── p1_plan_best.json
├── p1_plan_best.npz
├── p1_plan_deterministic.csv
├── deterministic_eval.json
├── ppo_reward_convergence.png
├── ppo_feasibility_rate.png
└── checkpoints/
```

`build_socp_table.py` creates a fresh timestamped directory by default. `train_p1b.py` automatically finds the newest timestamped run containing `socp_table.npz` and writes the PPO artifacts back into that same directory.

## Build and train

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Build a quick table smoke test:

```bash
python scripts/build_socp_table.py --max-slots 3
```

Build the full production table (creates `results/<timestamp>/`):

```bash
python scripts/build_socp_table.py
```

Run tests:

```bash
pytest -q
```

Run P1-B smoke test using the newest full table:

```bash
python scripts/smoke_test_p1b.py
```

Run full HPPO training. By default this reuses the newest timestamped SOCP-table run directory:

```bash
python scripts/train_p1b.py --updates 400 --episodes-per-update 32 --seed 2026 --device cpu
```

You can also pin a particular run explicitly with `--table` and `--results-dir`.

## Important compatibility note

Historical flat-path artifacts such as `results/socp_table.npz` and `results/p1b/...` are no longer used by default. Rebuild the SOCP table and retrain P1-B under the 88-dimensional observation and the empty-queue communication mask before using outputs as final paper results.

See `docs/P1_A_VALIDATION.md`, `docs/P1_B_VALIDATION.md`, and `docs/QOS_OPERATING_POINT_ABLATION.md`.