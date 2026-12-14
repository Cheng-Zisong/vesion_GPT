# Changelog — empty-queue communication mask and timestamped results

## 1. Empty-queue communication mask

The P1 ISAC action mask now enforces the implemented same-slot causality more tightly. If the UAV queue at the beginning of slot `n` satisfies

\[
\sum_k Q_k^{\rm U}[n] \le \varepsilon_Q,
\]

all actions with `c=1` are masked for that slot.

Reason: newly sensed bits are appended only after the current slot's local/offload service, so an empty start-of-slot UAV queue cannot produce a positive offload amount during that slot. A communication-only or joint communication+sensing action in that state is therefore strictly redundant relative to the corresponding `c=0` action and only consumes RF energy.

The environment also asserts against manually injecting a `c=1` action in this state. Training/evaluation diagnostics now report `empty_queue_communication_slots`, which should be zero for policies using `action_context()`.

This change does not force positive offload when the queue is nonempty; the continuous/local-compute decisions remain under HPPO control.

## 2. Timestamped run storage

Generated outputs now use

```text
results/YYYYMMDD_HHMMSS/
```

instead of the historical flat `results/socp_table.npz` and `results/p1b/` layout.

- `scripts/build_socp_table.py` creates a fresh timestamped run by default.
- `scripts/train_p1b.py` finds the newest run containing `socp_table.npz` and writes PPO outputs back to that same run directory.
- `scripts/smoke_test_p1b.py`, `scripts/plot_socp_table.py`, and `scripts/export_deterministic_plan.py` also default to the newest compatible timestamped run.
- fixed trajectory/reference files were moved from `results/` to `data/`.
- `run_manifest.json` records the table/config/trajectory/run provenance.

## 3. Previous QoS-ablation conclusion retained

The prior three-way QoS operating-point experiment and the reason for deleting `xi_max`, `xi_hat`, and `kappa_xi` remain documented in `docs/QOS_OPERATING_POINT_ABLATION.md`. This change does not reintroduce any QoS multiplier; the physical layer remains the base-QoS minimum-power design.

## One-command P1 pipeline

A root-level `run_p1.py` entry point now creates one timestamped run directory, builds the base-QoS SOCP table, and immediately trains Hybrid PPO against that exact table. Normal production use therefore requires only `python run_p1.py`; the two lower-level scripts remain available for debugging and partial reruns.
