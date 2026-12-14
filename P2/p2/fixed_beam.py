"""Fixed-beam ISAC SINR evaluation and analytic geometry gradients for Paper 20 P2.

In Paper 20 (V32), precoding belongs exclusively to P1.  P2 strictly freezes
both the P1 task-service plan and the complex precoding matrices
W = {w_c[n], w_s[n]}_{n=1}^N, minimizes pure BEMT propulsion energy E_prop(T),
and enforces the communication and sensing base-QoS SINR thresholds as explicit
fixed-beam path constraints with exact analytic gradients (Eqs. 3.30-3.36).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


def rotation(phi: float, theta: float, psi: float) -> np.ndarray:
    sp, cp_ = np.sin(phi), np.cos(phi)
    st, ct = np.sin(theta), np.cos(theta)
    ss, cs = np.sin(psi), np.cos(psi)
    return np.array(
        [
            [cs * ct, cs * st * sp - ss * cp_, cs * st * cp_ + ss * sp],
            [ss * ct, ss * st * sp + cs * cp_, ss * st * cp_ - cs * sp],
            [-st, ct * sp, ct * cp_],
        ],
        dtype=float,
    )


def rotation_and_derivs(phi: float, theta: float, psi: float) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    sp, cp_ = np.sin(phi), np.cos(phi)
    st, ct = np.sin(theta), np.cos(theta)
    ss, cs = np.sin(psi), np.cos(psi)
    R = np.array(
        [
            [cs * ct, cs * st * sp - ss * cp_, cs * st * cp_ + ss * sp],
            [ss * ct, ss * st * sp + cs * cp_, ss * st * cp_ - cs * sp],
            [-st, ct * sp, ct * cp_],
        ],
        dtype=float,
    )
    dR_dphi = np.array(
        [
            [0.0, cs * st * cp_ + ss * sp, -cs * st * sp + ss * cp_],
            [0.0, ss * st * cp_ - cs * sp, -ss * st * sp - cs * cp_],
            [0.0, ct * cp_, -ct * sp],
        ],
        dtype=float,
    )
    dR_dtheta = np.array(
        [
            [-cs * st, cs * ct * sp, cs * ct * cp_],
            [-ss * st, ss * ct * sp, ss * ct * cp_],
            [-ct, -st * sp, -st * cp_],
        ],
        dtype=float,
    )
    dR_dpsi = np.array(
        [
            [-ss * ct, -ss * st * sp - cs * cp_, -ss * st * cp_ + cs * sp],
            [cs * ct, cs * st * sp - ss * cp_, cs * st * cp_ + ss * sp],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    return R, (dR_dphi, dR_dtheta, dR_dpsi)


class FixedP1WithBeams:
    """Frozen P1 service plan paired with its fixed complex precoding matrices W."""

    def __init__(self, plan_csv: str | Path, cfg: dict, beams_npz: str | Path | None = None):
        self.cfg = cfg
        self.plan_csv = Path(plan_csv)
        self.df = pd.read_csv(self.plan_csv)
        n = int(cfg["scenario"]["N"])
        K = len(cfg["scenario"]["targets"])
        mt = int(np.prod(cfg["isac"]["Mt_xy"]))
        if len(self.df) != n:
            raise ValueError(f"Expected {n} P1 rows, received {len(self.df)}")
        self.sensing = np.column_stack([self.df[f"sensing_{k}_bits"].to_numpy(float) for k in range(1, K + 1)])
        self.offload = np.column_stack([self.df[f"offload_{k}_bits"].to_numpy(float) for k in range(1, K + 1)])
        self.local = np.column_stack([self.df[f"local_{k}_bits"].to_numpy(float) for k in range(1, K + 1)])
        self.times = self.df["time_start_s"].to_numpy(float)
        if not np.allclose(self.times, np.arange(n) * float(cfg["scenario"]["delta"])):
            raise ValueError(
                f"P1 plan time grid does not match configured scheduler delta={cfg['scenario']['delta']} s"
            )
        if np.any(self.sensing < 0) or np.any(self.offload < 0) or np.any(self.local < 0):
            raise ValueError("Negative P1 service quantities")
        if np.any((self.sensing > 1e-6).sum(axis=1) > 1):
            raise ValueError("More than one sensing target in P1 slot")

        mec = cfg["mec"]
        self.Ecpu = float(mec["kappa_U"] * mec["FU"] ** 2 * np.sum(self.local * np.asarray(mec["nu"])[None, :]))

        # Active indicators: strictly match P1 exported activation flags (c, kappa)
        # when present so P1 and P2 share identical active sets and RF energy;
        # fall back to positive-service indicators only for legacy CSVs without c/kappa.
        if "c" in self.df.columns and "kappa" in self.df.columns:
            c_col = self.df["c"].to_numpy(int)
            kappa_col = self.df["kappa"].to_numpy(int)
            self.delta_c = (c_col != 0).astype(bool)
            self.sense_target = np.where(kappa_col > 0, kappa_col - 1, -1).astype(int)
            self.delta_s = (self.sense_target >= 0).astype(bool)
        else:
            self.delta_c = (np.sum(self.offload, axis=1) > 1e-6).astype(bool)
            self.sense_target = np.array(
                [int(np.argmax(self.sensing[i])) if np.any(self.sensing[i] > 1e-6) else -1 for i in range(n)],
                dtype=int,
            )
            self.delta_s = (self.sense_target >= 0).astype(bool)

        # Optional BS edge-computing plan for full dual-queue validation.
        if all(f"bs_{k}_bits" in self.df.columns for k in range(1, K + 1)):
            self.bs_compute = np.column_stack([self.df[f"bs_{k}_bits"].to_numpy(float) for k in range(1, K + 1)])
        else:
            self.bs_compute = None

        # Load frozen complex precoding matrices W = {w_c[n], w_s[n]}.
        npz_path = Path(beams_npz) if beams_npz is not None else self.plan_csv.with_suffix(".npz")
        if not npz_path.is_file():
            raise FileNotFoundError(
                f"Fixed-beam P2 requires P1 precoding vectors in {npz_path} "
                "(pass --beams or ensure p1_plan_best.npz sits next to p1_plan_best.csv)."
            )
        self.beams_npz = npz_path
        z = np.load(npz_path, allow_pickle=False)
        if "w_c" not in z.files or "w_s" not in z.files:
            raise ValueError(f"NPZ archive {npz_path} does not contain 'w_c' and 'w_s' beam arrays")
        wc_raw = np.asarray(z["w_c"], dtype=np.complex128)
        ws_raw = np.asarray(z["w_s"], dtype=np.complex128)
        if wc_raw.shape != (n, mt) or ws_raw.shape != (n, mt):
            raise ValueError(
                f"Beam array shape mismatch: expected ({n}, {mt}), got w_c={wc_raw.shape}, w_s={ws_raw.shape}"
            )
        self.w_c_raw = wc_raw
        self.w_s_raw = ws_raw
        # Effective beams match active service indicators delta_c[n] and S_n.
        self.w_c = np.where(self.delta_c[:, None], wc_raw, 0.0 + 0.0j)
        self.w_s = np.where(self.delta_s[:, None], ws_raw, 0.0 + 0.0j)
        self.p_rf_w = (
            np.sum(np.abs(self.w_c) ** 2, axis=1).real
            + np.sum(np.abs(self.w_s) ** 2, axis=1).real
        ).astype(float)
        self.E_RF_J = float(float(cfg["scenario"]["delta"]) * float(np.sum(self.p_rf_w)))
        self.p_rf_plan_w = (
            self.df["P_tx_W"].to_numpy(float) if "P_tx_W" in self.df.columns else self.p_rf_w.copy()
        )


@dataclass
class FixedBeamEval:
    gamma_c: np.ndarray
    gamma_s: np.ndarray
    gamma_c_req: np.ndarray
    gamma_s_req: np.ndarray
    comm_active: np.ndarray
    sense_active: np.ndarray
    comm_ok: bool
    sense_ok: bool
    sinr_ok: bool
    min_comm_margin: float
    min_sense_margin: float
    min_comm_rel_margin: float
    min_sense_rel_margin: float
    min_sinr_rel_margin: float
    grad_z_c: np.ndarray | None = None
    grad_z_s: np.ndarray | None = None


class FixedBeamISAC:
    """Explicit fixed-beam SINR evaluator & exact analytic geometry gradient engine."""

    _SINR_RTOL = 1e-6

    def __init__(self, cfg: dict, plan: FixedP1WithBeams):
        self.cfg = cfg
        self.plan = plan
        self.p = cfg["isac"]
        self.sc = cfg["scenario"]
        self.c = 299792458.0
        self.lam = self.c / float(self.p["fc"])
        self.beta = float(self.p["Gt"]) * float(self.p["Gb"]) * (self.lam / (4.0 * np.pi * float(self.p["d0"]))) ** 2
        self.pref = float(self.p["Gt"]) * float(self.p["Gr"]) * self.lam ** 2 / (4.0 * np.pi) ** 3
        self.sigma_c = float(np.sqrt(1.380649e-23 * float(self.p["T0"]) * float(self.p["Bc"])))
        self.sigma_s = float(np.sqrt(1.380649e-23 * float(self.p["T0"]) * float(self.p["Bs"])))
        self.gamma_c_base_dB = float(self.p.get("gamma_c_base_dB", -2.0))
        self.gamma_s_base_dB = float(self.p.get("gamma_s_base_dB", -3.0))
        self.gamma_c_base = float(10.0 ** (self.gamma_c_base_dB / 10.0))
        self.gamma_s_base = float(10.0 ** (self.gamma_s_base_dB / 10.0))

        # Precompute per-slot required SINR thresholds.
        n = len(plan.times)
        self.gamma_c_req = np.zeros(n, dtype=float)
        self.gamma_s_req = np.zeros(n, dtype=float)
        for i in range(n):
            d = self.threshold_details(i)
            self.gamma_c_req[i] = d["gamma_c_required"]
            self.gamma_s_req[i] = d["gamma_s_required"]

    def threshold_details(self, n: int) -> dict:
        delta = float(self.sc["delta"])
        bits = float(self.plan.offload[n].sum())
        sense = self.plan.sensing[n]
        k = int(self.plan.sense_target[n])
        k_opt = None if k < 0 else k

        c_on = bool(self.plan.delta_c[n])
        gc_srv = float(np.expm1(np.log(2.0) * bits / (delta * float(self.p["Bc"])))) if bits > 1e-6 else 0.0
        gs_srv = (
            float(
                np.expm1(
                    np.log(2.0) * 2.0 * float(self.p["radar_pulse"]) * float(sense[k])
                    / (delta * float(self.p["radar_duty"]))
                )
                / float(self.p["zeta_r"])
            )
            if (k_opt is not None and float(sense[k]) > 1e-6)
            else 0.0
        )
        gc_req = max(self.gamma_c_base, gc_srv) if c_on else 0.0
        gs_req = max(self.gamma_s_base, gs_srv) if k_opt is not None else 0.0
        return {
            "target_index_0based": k_opt,
            "offload_bits": bits,
            "sensing_bits": 0.0 if k_opt is None else float(sense[k]),
            "gamma_c_service": gc_srv,
            "gamma_s_service": gs_srv,
            "gamma_c_base": self.gamma_c_base,
            "gamma_s_base": self.gamma_s_base,
            "gamma_c_required": float(gc_req),
            "gamma_s_required": float(gs_req),
        }

    def threshold_audit(self) -> pd.DataFrame:
        rows = []
        for n in range(len(self.plan.times)):
            d = self.threshold_details(n)
            rows.append(
                {
                    "slot": n + 1,
                    "time_s": float(self.plan.times[n]),
                    "sensing_target": 0 if d["target_index_0based"] is None else int(d["target_index_0based"]) + 1,
                    "offload_bits": d["offload_bits"],
                    "sensing_bits": d["sensing_bits"],
                    "gamma_c_service": d["gamma_c_service"],
                    "gamma_c_base": d["gamma_c_base"],
                    "gamma_c_required": d["gamma_c_required"],
                    "gamma_s_service": d["gamma_s_service"],
                    "gamma_s_base": d["gamma_s_base"],
                    "gamma_s_required": d["gamma_s_required"],
                    "fixed_beam_power_W": float(self.plan.p_rf_w[n]),
                }
            )
        return pd.DataFrame(rows)

    def _steering_and_jac(
        self, q: np.ndarray, angles: np.ndarray, point: np.ndarray, shape: list[int] | tuple[int, int],
        need_grad: bool,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None]:
        direction = np.asarray(point, dtype=float) - q
        r = float(np.linalg.norm(direction))
        dhat = direction / r
        mx = np.arange(int(shape[0]), dtype=float)
        my = np.arange(int(shape[1]), dtype=float)
        d = float(self.p["spacing"])

        if not need_grad:
            R = rotation(*angles)
            body = R.T @ dhat
            ax = np.exp(-2j * np.pi * d * mx * body[0])
            ay = np.exp(-2j * np.pi * d * my * body[1])
            return r, direction, np.kron(ay, ax), None

        R, dRs = rotation_and_derivs(*angles)
        body = R.T @ dhat
        d_body = np.zeros((3, 6), dtype=float)
        d_body[:, :3] = R.T @ (-(np.eye(3) - np.outer(dhat, dhat)) / r)
        for idx_a in range(3):
            d_body[:, 3 + idx_a] = dRs[idx_a].T @ dhat
        ax = np.exp(-2j * np.pi * d * mx * body[0])
        ay = np.exp(-2j * np.pi * d * my * body[1])
        vec = np.kron(ay, ax)
        dvec_dux = np.kron(ay, (-2j * np.pi * d * mx) * ax)
        dvec_duy = np.kron((-2j * np.pi * d * my) * ay, ax)
        dvec_dz = np.outer(dvec_dux, d_body[0]) + np.outer(dvec_duy, d_body[1])
        return r, direction, vec, dvec_dz

    def _comm_channel(self, geom_n: np.ndarray, need_grad: bool) -> tuple[np.ndarray, np.ndarray | None]:
        q = np.asarray(geom_n[:3], dtype=float)
        ang = np.asarray(geom_n[3:], dtype=float)
        p = self.p
        rb, dir_b, ab, dab_dz = self._steering_and_jac(q, ang, self.sc["bs"], p["Mt_xy"], need_grad)
        sb = float(np.sqrt(self.beta * (float(p["d0"]) / rb) ** float(p["alpha"]))) / self.sigma_c
        hb = sb * ab
        if not need_grad:
            return hb, None
        assert dab_dz is not None
        dhb_dz = sb * dab_dz
        dhb_dz[:, :3] += (0.5 * float(p["alpha"]) / (rb ** 2) * dir_b)[None, :] * hb[:, None]
        return hb, dhb_dz

    def _sense_channel(self, geom_n: np.ndarray, k: int, need_grad: bool) -> tuple[np.ndarray, np.ndarray | None]:
        q = np.asarray(geom_n[:3], dtype=float)
        ang = np.asarray(geom_n[3:], dtype=float)
        p = self.p
        rk, dir_k, ak, dak_dz = self._steering_and_jac(q, ang, self.sc["targets"][k], p["Mt_xy"], need_grad)
        mr = float(np.prod(p["Mr_xy"]))
        eta = self.pref * float(p["rcs"][k]) / (rk ** 4)
        sk = float(np.sqrt(eta * mr)) / self.sigma_s
        gb = sk * ak
        if not need_grad:
            return gb, None
        assert dak_dz is not None
        dgb_dz = sk * dak_dz
        dgb_dz[:, :3] += (2.0 / (rk ** 2) * dir_k)[None, :] * gb[:, None]
        return gb, dgb_dz

    def evaluate(self, geom: np.ndarray, need_grad: bool = False) -> FixedBeamEval:
        """Evaluate fixed-beam SINRs (and optionally exact analytic 6D gradients)."""
        geom = np.asarray(geom, dtype=float)
        N = len(geom)
        gamma_c = np.zeros(N, dtype=float)
        gamma_s = np.zeros(N, dtype=float)
        grad_z_c = np.zeros((N, 6), dtype=float) if need_grad else None
        grad_z_s = np.zeros((N, 6), dtype=float) if need_grad else None

        delta_c = self.plan.delta_c
        sense_target = self.plan.sense_target
        delta_s = self.plan.delta_s
        wc_all = self.plan.w_c
        ws_all = self.plan.w_s

        for n in range(N):
            c_on = bool(delta_c[n])
            k = int(sense_target[n])
            s_on = k >= 0
            if not c_on and not s_on:
                continue
            z_n = geom[n]
            wc = wc_all[n]
            ws = ws_all[n]

            if c_on:
                hb, dhb_dz = self._comm_channel(z_n, need_grad)
                ac = np.vdot(hb, wc)  # h_tilde^H w_c
                sc_val = float((ac * np.conj(ac)).real)
                if s_on:
                    as_c = np.vdot(hb, ws)  # h_tilde^H w_s
                    ic_val = float((as_c * np.conj(as_c)).real) + 1.0
                else:
                    as_c = 0.0j
                    ic_val = 1.0
                gc_val = sc_val / ic_val
                gamma_c[n] = gc_val
                if need_grad:
                    assert dhb_dz is not None and grad_z_c is not None
                    # Eq. (662): (2/I_c) Re{ (dh/dz)^H w_c (w_c^H h) } - (2*gamma_c/I_c) Re{ (dh/dz)^H w_s (w_s^H h) }
                    term_sig = 2.0 / ic_val * ((dhb_dz.conj().T @ wc) * np.conj(ac)).real
                    if s_on:
                        term_int = (2.0 * gc_val / ic_val) * ((dhb_dz.conj().T @ ws) * np.conj(as_c)).real
                        grad_z_c[n] = term_sig - term_int
                    else:
                        grad_z_c[n] = term_sig

            if s_on:
                gb, dgb_dz = self._sense_channel(z_n, k, need_grad)
                bs = np.vdot(gb, ws)  # g_tilde^H w_s
                ss_val = float((bs * np.conj(bs)).real)
                if c_on:
                    bc_s = np.vdot(gb, wc)  # g_tilde^H w_c
                    is_val = float((bc_s * np.conj(bc_s)).real) + 1.0
                else:
                    bc_s = 0.0j
                    is_val = 1.0
                gs_val = ss_val / is_val
                gamma_s[n] = gs_val
                if need_grad:
                    assert dgb_dz is not None and grad_z_s is not None
                    # Eq. (669): (2/I_s) Re{ (dg/dz)^H w_s (w_s^H g) } - (2*delta_c*gamma_s/I_s) Re{ (dg/dz)^H w_c (w_c^H g) }
                    term_sig = 2.0 / is_val * ((dgb_dz.conj().T @ ws) * np.conj(bs)).real
                    if c_on:
                        term_int = (2.0 * gs_val / is_val) * ((dgb_dz.conj().T @ wc) * np.conj(bc_s)).real
                        grad_z_s[n] = term_sig - term_int
                    else:
                        grad_z_s[n] = term_sig

        tol = self._SINR_RTOL
        if np.any(delta_c):
            c_req = self.gamma_c_req[delta_c]
            c_val = gamma_c[delta_c]
            comm_ok = bool(np.all(np.isfinite(c_val)) and np.all(c_val >= c_req * (1.0 - tol)))
            min_comm_margin = float(np.min(c_val - c_req))
            min_comm_rel = float(np.min((c_val - c_req) / np.maximum(c_req, 1e-12)))
        else:
            comm_ok = True
            min_comm_margin = float("inf")
            min_comm_rel = float("inf")

        if np.any(delta_s):
            s_req = self.gamma_s_req[delta_s]
            s_val = gamma_s[delta_s]
            sense_ok = bool(np.all(np.isfinite(s_val)) and np.all(s_val >= s_req * (1.0 - tol)))
            min_sense_margin = float(np.min(s_val - s_req))
            min_sense_rel = float(np.min((s_val - s_req) / np.maximum(s_req, 1e-12)))
        else:
            sense_ok = True
            min_sense_margin = float("inf")
            min_sense_rel = float("inf")

        min_sinr_rel = min(min_comm_rel, min_sense_rel)
        return FixedBeamEval(
            gamma_c=gamma_c,
            gamma_s=gamma_s,
            gamma_c_req=self.gamma_c_req,
            gamma_s_req=self.gamma_s_req,
            comm_active=delta_c,
            sense_active=delta_s,
            comm_ok=comm_ok,
            sense_ok=sense_ok,
            sinr_ok=bool(comm_ok and sense_ok),
            min_comm_margin=min_comm_margin,
            min_sense_margin=min_sense_margin,
            min_comm_rel_margin=min_comm_rel,
            min_sense_rel_margin=min_sense_rel,
            min_sinr_rel_margin=min_sinr_rel,
            grad_z_c=grad_z_c,
            grad_z_s=grad_z_s,
        )
