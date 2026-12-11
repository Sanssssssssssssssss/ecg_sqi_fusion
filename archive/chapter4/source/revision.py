from __future__ import annotations

import json
import math
import shutil
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedKFold

from src.supplemental_transformer_experiments.sqi12_gapfill import run as sqi12

from .common import Paths, dry, ensure_dirs, write_json


K = 383
NATIVE_CAP = math.floor(0.35 * K)
PARTICLES = 64
BOOTSTRAPS = 500
SELECTION_SEEDS = (20260876, 20260877, 20260878)
AUDIT_FOLDS = 2
SUPPORT_BINS = tuple(sqi12.SUPPORT_BINS)
SUPPORT_CAPACITY_MARGIN = 32
SMC_SELECTOR_KERNEL_VERSION = "terminal_v2"


@dataclass(frozen=True)
class SMCConfig:
    k: int = K
    native_min: int = 0
    native_cap: int = NATIVE_CAP
    native_donor_min: int = 0
    native_donor_cap: int = 1
    particles: int = PARTICLES
    bootstraps: int = BOOTSTRAPS
    ess_fraction: float = 0.50
    mutation_fraction: float = 0.08
    mutation_proposals: int = 2
    max_beta_increment: float = 0.20
    terminal_rtol: float = 1e-4
    terminal_patience: int = 8
    terminal_max_sweeps: int = 32
    max_stages: int = 64


def _revision_root(paths: Paths) -> Path:
    return paths.out / "revision_v2"


def _seta_root(paths: Paths) -> Path:
    return _revision_root(paths) / "seta"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _largest_remainder(values: pd.Series, total: int) -> dict[str, int]:
    counts = values.astype(str).value_counts().reindex(SUPPORT_BINS, fill_value=0).astype(float)
    raw = counts / counts.sum() * int(total)
    out = raw.apply(math.floor).astype(int)
    order = (raw - out).sort_values(ascending=False).index.tolist()
    for name in order[: int(total - out.sum())]:
        out.loc[name] += 1
    return {str(k): int(v) for k, v in out.items()}


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    return [
        c
        for c in sqi12.feature_cols(frame)
        if c not in {"pool_index", "poor_anchor_record_id", "carrier_record_id"}
    ]


def _robust_arrays(target: pd.DataFrame, pool: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return sqi12.robust_z_against(target, pool, cols)


def _distance_terms(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    qa = np.moveaxis(np.nanpercentile(a, [10, 50, 90], axis=-2), 0, -2)
    qb = np.moveaxis(np.nanpercentile(b, [10, 50, 90], axis=-2), 0, -2)
    return np.stack(
        [
            np.nanmean(np.abs(np.nanmean(a, axis=-2) - np.nanmean(b, axis=-2)), axis=-1),
            np.nanmean(np.abs(np.nanstd(a, axis=-2) - np.nanstd(b, axis=-2)), axis=-1),
            np.nanmean(np.abs(qa - qb), axis=(-2, -1)),
        ],
        axis=-1,
    )


def calibrate_energy(target_z: np.ndarray, *, seed: int, bootstraps: int = BOOTSTRAPS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(target_z)
    left_indices = rng.integers(0, n, size=(bootstraps, n))
    right_indices = rng.integers(0, n, size=(bootstraps, n))
    terms = np.concatenate(
        [
            _distance_terms(target_z[left_indices[start : start + 32]], target_z[right_indices[start : start + 32]])
            for start in range(0, bootstraps, 32)
        ],
        axis=0,
    )
    scale = np.nanmedian(terms, axis=0)
    return np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1e-8).astype(np.float32)


def energy_numpy(selected_z: np.ndarray, target_z: np.ndarray, scale: np.ndarray) -> np.ndarray:
    target = np.broadcast_to(target_z, (selected_z.shape[0],) + target_z.shape)
    return np.sum(_distance_terms(selected_z, target) / scale[None, :], axis=1)


def energy_torch(pool_z: np.ndarray, particles: np.ndarray, target_z: np.ndarray, scale: np.ndarray, device: str) -> np.ndarray:
    dev = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    z = torch.as_tensor(pool_z, dtype=torch.float32, device=dev)
    idx = torch.as_tensor(particles, dtype=torch.long, device=dev)
    selected = z[idx]
    target = torch.as_tensor(target_z, dtype=torch.float32, device=dev)
    mu = (selected.mean(1) - target.mean(0)).abs().mean(1)
    sigma = (selected.std(1, unbiased=False) - target.std(0, unbiased=False)).abs().mean(1)
    q = torch.quantile(selected, torch.tensor([0.1, 0.5, 0.9], device=dev), dim=1)
    tq = torch.quantile(target, torch.tensor([0.1, 0.5, 0.9], device=dev), dim=0)
    qdist = (q - tq[:, None, :]).abs().mean((0, 2))
    terms = torch.stack([mu, sigma, qdist], dim=1)
    out = (terms / torch.as_tensor(scale, dtype=torch.float32, device=dev)[None, :]).sum(1)
    return out.detach().cpu().numpy().astype(np.float64)


def _patient_key(row: pd.Series) -> str | None:
    if str(row.get("candidate_type", "")) != "ptb12_morph":
        return None
    value = pd.to_numeric(pd.Series([row.get("ptb_patient_id")]), errors="coerce").iloc[0]
    return str(int(value)) if np.isfinite(value) and int(value) >= 0 else f"ecg:{row.get('ptb_ecg_id')}"


def validate_subset(indices: np.ndarray, pool: pd.DataFrame, quotas: dict[str, int], cfg: SMCConfig) -> None:
    if len(indices) != cfg.k or len(np.unique(indices)) != cfg.k:
        raise ValueError(f"selection must contain {cfg.k} unique rows")
    chosen = pool.iloc[np.asarray(indices, dtype=int)]
    native = chosen["candidate_type"].astype(str).eq("seta_native_morph")
    if int(native.sum()) < cfg.native_min:
        raise ValueError(f"native minimum not met: {int(native.sum())} < {cfg.native_min}")
    if int(native.sum()) > cfg.native_cap:
        raise ValueError(f"native cap exceeded: {int(native.sum())} > {cfg.native_cap}")
    native_counts = chosen.loc[native, "source_record_id"].astype(str).value_counts()
    if len(native_counts) and int(native_counts.max()) > cfg.native_donor_cap:
        raise ValueError("native donor cap exceeded")
    if cfg.native_donor_min:
        all_native_donors = set(pool.loc[pool["candidate_type"].astype(str).eq("seta_native_morph"), "source_record_id"].astype(str))
        if any(int(native_counts.get(donor, 0)) < cfg.native_donor_min for donor in all_native_donors):
            raise ValueError("native donor minimum not met")
    patients = [_patient_key(row) for _, row in chosen.iterrows()]
    patients = [p for p in patients if p is not None]
    if len(patients) != len(set(patients)):
        raise ValueError("PTB patient reused")
    got = chosen["lead_support_bin"].astype(str).value_counts().to_dict()
    if any(int(got.get(name, 0)) != int(want) for name, want in quotas.items()):
        raise ValueError(f"support quotas differ: got={got}, want={quotas}")


def _diversity_constraints(pool: pd.DataFrame, cfg: SMCConfig) -> tuple[list[np.ndarray], list[float], list[float]]:
    n = len(pool)
    rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []
    native = pool["candidate_type"].astype(str).eq("seta_native_morph")
    rows.append(native.to_numpy(dtype=float))
    lower.append(float(cfg.native_min))
    upper.append(float(cfg.native_cap))
    for _, idx in pool.loc[native].groupby(pool.loc[native, "source_record_id"].astype(str)).groups.items():
        row = np.zeros(n, dtype=float)
        row[np.asarray(list(idx), dtype=int)] = 1.0
        rows.append(row)
        lower.append(float(cfg.native_donor_min))
        upper.append(float(cfg.native_donor_cap))
    patient_keys = pd.Series([_patient_key(row) for _, row in pool.iterrows()], index=pool.index)
    for _, idx in patient_keys.dropna().groupby(patient_keys.dropna()).groups.items():
        row = np.zeros(n, dtype=float)
        row[np.asarray(list(idx), dtype=int)] = 1.0
        rows.append(row)
        lower.append(0.0)
        upper.append(1.0)
    return rows, lower, upper


def strict_support_quotas(pool: pd.DataFrame, desired: dict[str, int], cfg: SMCConfig) -> dict[str, int]:
    """Validate the frozen largest-remainder quotas without silently changing them."""
    quotas = {str(name): int(desired.get(name, 0)) for name in SUPPORT_BINS}
    if sum(quotas.values()) != cfg.k:
        raise ValueError(f"strict support quotas must sum to K={cfg.k}: {quotas}")
    random_feasible_subset(pool, quotas, cfg, np.random.default_rng(0))
    return quotas


def random_feasible_subset(pool: pd.DataFrame, quotas: dict[str, int], cfg: SMCConfig, rng: np.random.Generator) -> np.ndarray:
    n = len(pool)
    rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []
    support = pool["lead_support_bin"].astype(str)
    for name in SUPPORT_BINS:
        rows.append(support.eq(name).to_numpy(dtype=float))
        lower.append(float(quotas[name]))
        upper.append(float(quotas[name]))
    diversity_rows, diversity_lower, diversity_upper = _diversity_constraints(pool, cfg)
    rows.extend(diversity_rows)
    lower.extend(diversity_lower)
    upper.extend(diversity_upper)
    result = milp(
        c=rng.random(n),
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(csr_matrix(np.stack(rows)), np.asarray(lower), np.asarray(upper)),
        options={"presolve": True, "time_limit": 20.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"no feasible constrained subset: {result.message}")
    out = np.flatnonzero(result.x > 0.5).astype(np.int64)
    validate_subset(out, pool, quotas, cfg)
    return out


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    positions = (rng.random() + np.arange(len(weights))) / len(weights)
    return np.searchsorted(np.cumsum(weights), positions, side="right").astype(np.int64)


def _mutate_particle(indices: np.ndarray, pool: pd.DataFrame, cfg: SMCConfig, rng: np.random.Generator) -> np.ndarray:
    out = indices.copy()
    selected = set(map(int, out))
    ctype = pool["candidate_type"].astype(str).to_numpy()
    donor = pool["source_record_id"].astype(str).to_numpy()
    patient = np.asarray([_patient_key(row) for _, row in pool.iterrows()], dtype=object)
    support_values = pool["lead_support_bin"].astype(str).to_numpy()
    native_n = int(np.sum(ctype[out] == "seta_native_morph"))
    native_counts = pd.Series(donor[out][ctype[out] == "seta_native_morph"]).value_counts().to_dict()
    used_patients = set(p for p in patient[out] if p is not None)
    swaps = max(4, int(round(cfg.mutation_fraction * cfg.k)))
    for pos in rng.choice(len(out), size=min(swaps, len(out)), replace=False):
        old = int(out[pos])
        support = support_values[old]
        candidates = np.flatnonzero(support_values == support)
        new = int(rng.choice(candidates))
        if new in selected:
            continue
        old_native = ctype[old] == "seta_native_morph"
        old_patient = patient[old]
        selected.remove(old)
        if old_native:
            native_n -= 1
            native_counts[donor[old]] -= 1
        if old_patient is not None:
            used_patients.remove(old_patient)
        new_native = ctype[new] == "seta_native_morph"
        new_patient = patient[new]
        valid = not (new_native and (native_n >= cfg.native_cap or native_counts.get(donor[new], 0) >= cfg.native_donor_cap))
        valid &= not (old_native and native_counts.get(donor[old], 0) < cfg.native_donor_min and donor[new] != donor[old])
        valid &= not (not new_native and native_n < cfg.native_min)
        valid &= not (new_patient is not None and new_patient in used_patients)
        if valid:
            selected.add(new)
            out[pos] = new
            if new_native:
                native_n += 1
                native_counts[donor[new]] = native_counts.get(donor[new], 0) + 1
            if new_patient is not None:
                used_patients.add(new_patient)
        else:
            selected.add(old)
            if old_native:
                native_n += 1
                native_counts[donor[old]] = native_counts.get(donor[old], 0) + 1
            if old_patient is not None:
                used_patients.add(old_patient)
    quotas = pool.iloc[indices]["lead_support_bin"].astype(str).value_counts().reindex(SUPPORT_BINS, fill_value=0).astype(int).to_dict()
    validate_subset(out, pool, quotas, cfg)
    return out


def _next_beta(beta: float, weights: np.ndarray, energy: np.ndarray, target_ess: float) -> float:
    def ess(value: float) -> float:
        logw = np.log(np.maximum(weights, 1e-300)) - (value - beta) * energy
        w = np.exp(logw - np.max(logw))
        w /= w.sum()
        return float(1.0 / np.sum(w * w))

    if ess(1.0) >= target_ess:
        return 1.0
    lo, hi = beta, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ess(mid) < target_ess:
            hi = mid
        else:
            lo = mid
    return max(beta + 1e-6, min(1.0, lo))


def smc_select(
    target: pd.DataFrame,
    pool: pd.DataFrame,
    *,
    seed: int,
    device: str = "cuda",
    cfg: SMCConfig = SMCConfig(),
    calibration_seed: int | None = None,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for revised SMC but is unavailable")
    cols = _feature_columns(pool)
    target_z, pool_z = _robust_arrays(target, pool, cols)
    calibration_seed = int(SELECTION_SEEDS[0] + 17 if calibration_seed is None else calibration_seed)
    scale = calibrate_energy(target_z, seed=calibration_seed, bootstraps=cfg.bootstraps)
    desired_quotas = _largest_remainder(target["lead_support_bin"], cfg.k)
    quotas = strict_support_quotas(pool, desired_quotas, cfg)
    rng = np.random.default_rng(seed)
    base = random_feasible_subset(pool, quotas, cfg, rng)
    particles_list = [base]
    for _ in range(cfg.particles - 1):
        particles_list.append(random_feasible_subset(pool, quotas, cfg, rng))
    particles = np.stack(particles_list)
    weights = np.full(cfg.particles, 1.0 / cfg.particles, dtype=np.float64)
    beta = 0.0
    best_energy = float("inf")
    best_particle = base.copy()
    trace: list[dict[str, Any]] = []

    def update_best(energy: np.ndarray) -> None:
        nonlocal best_energy, best_particle
        current_best = int(np.argmin(energy))
        if float(energy[current_best]) < best_energy:
            best_energy = float(energy[current_best])
            best_particle = particles[current_best].copy()

    def mutate(beta_value: float) -> tuple[np.ndarray, int, int, int]:
        accepted = attempted = accepted_moves = 0
        for _ in range(cfg.mutation_proposals):
            proposals = np.stack([_mutate_particle(particle, pool, cfg, rng) for particle in particles])
            old_e = energy_torch(pool_z, particles, target_z, scale, device)
            new_e = energy_torch(pool_z, proposals, target_z, scale, device)
            moved = np.any(proposals != particles, axis=1)
            accept = np.log(rng.random(cfg.particles)) < (-beta_value * (new_e - old_e))
            particles[accept] = proposals[accept]
            accepted += int(accept.sum())
            accepted_moves += int(np.sum(accept & moved))
            attempted += int(len(accept))
        return energy_torch(pool_z, particles, target_z, scale, device), accepted, attempted, accepted_moves

    stage = 0
    for _ in range(cfg.max_stages):
        energy = energy_torch(pool_z, particles, target_z, scale, device)
        update_best(energy)
        beta_next = min(
            _next_beta(beta, weights, energy, cfg.ess_fraction * cfg.particles),
            beta + cfg.max_beta_increment,
            1.0,
        )
        logw = np.log(np.maximum(weights, 1e-300)) - (beta_next - beta) * energy
        weights = np.exp(logw - np.max(logw))
        weights /= weights.sum()
        ess = float(1.0 / np.sum(weights * weights))
        resampled = bool(ess <= cfg.ess_fraction * cfg.particles + 1e-6)
        if resampled:
            particles = particles[_systematic_resample(weights, rng)]
            weights.fill(1.0 / cfg.particles)
        energy, accepted, attempted, accepted_moves = mutate(beta_next)
        update_best(energy)
        composition = pool.iloc[best_particle]["candidate_type"].astype(str).value_counts().to_dict()
        phase = "terminal_entry" if beta_next >= 1.0 - 1e-12 else "anneal"
        trace.append(
            {
                "stage": stage,
                "phase": phase,
                "beta": float(beta_next),
                "temperature": float(1.0 / max(beta_next, 1e-12)),
                "ess": ess,
                "resampled": int(resampled),
                "energy_min": float(energy.min()),
                "energy_mean": float(energy.mean()),
                "best_energy": best_energy,
                "terminal_sweep": 0,
                "stagnant_sweeps": 0,
                "mutation_acceptance": float(accepted / max(attempted, 1)),
                "mutation_accepted": int(accepted),
                "mutation_accepted_moves": int(accepted_moves),
                "mutation_attempted": int(attempted),
                "native_fraction": float(composition.get("seta_native_morph", 0) / cfg.k),
                "donor_coverage": int(pool.iloc[best_particle]["source_record_id"].astype(str).nunique()),
                **{f"best_source_{k}": int(v) for k, v in composition.items()},
            }
        )
        stage += 1
        beta = beta_next
        if beta >= 1.0 - 1e-12:
            break
    else:
        raise RuntimeError("SMC exceeded the independent annealing-stage budget before beta=1")
    if beta < 1.0 - 1e-12:
        raise RuntimeError("adaptive SMC did not reach beta=1")

    material_best = best_energy
    stagnant_sweeps = 0
    terminal_moves: list[int] = []
    terminal_converged = False
    terminal_sweeps = 0
    for terminal_sweeps in range(1, cfg.terminal_max_sweeps + 1):
        previous_best = best_energy
        energy, accepted, attempted, accepted_moves = mutate(1.0)
        update_best(energy)
        sweep_improvement_abs = max(0.0, previous_best - best_energy)
        sweep_improvement_rel = sweep_improvement_abs / max(1.0, abs(previous_best))
        material_improvement = max(0.0, material_best - best_energy) / max(1.0, abs(material_best))
        if material_improvement > cfg.terminal_rtol:
            material_best = best_energy
            stagnant_sweeps = 0
        else:
            stagnant_sweeps += 1
        terminal_moves.append(int(accepted_moves))
        composition = pool.iloc[best_particle]["candidate_type"].astype(str).value_counts().to_dict()
        trace.append(
            {
                "stage": stage,
                "phase": "terminal",
                "beta": 1.0,
                "temperature": 1.0,
                "ess": float(1.0 / np.sum(weights * weights)),
                "resampled": 0,
                "energy_min": float(energy.min()),
                "energy_mean": float(energy.mean()),
                "best_energy": best_energy,
                "sweep_improvement_abs": sweep_improvement_abs,
                "sweep_improvement_rel": sweep_improvement_rel,
                "terminal_sweep": int(terminal_sweeps),
                "stagnant_sweeps": int(stagnant_sweeps),
                "mutation_acceptance": float(accepted / max(attempted, 1)),
                "mutation_accepted": int(accepted),
                "mutation_accepted_moves": int(accepted_moves),
                "mutation_attempted": int(attempted),
                "native_fraction": float(composition.get("seta_native_morph", 0) / cfg.k),
                "donor_coverage": int(pool.iloc[best_particle]["source_record_id"].astype(str).nunique()),
                **{f"best_source_{k}": int(v) for k, v in composition.items()},
            }
        )
        stage += 1
        if stagnant_sweeps >= cfg.terminal_patience:
            if sum(terminal_moves[-cfg.terminal_patience :]) == 0:
                trace[-1]["stop_reason"] = "degenerate_no_moves"
                raise RuntimeError("SMC terminal phase had no accepted non-self moves in the patience window")
            trace[-1]["stop_reason"] = "objective_stable"
            terminal_converged = True
            break
    if not terminal_converged:
        trace[-1]["stop_reason"] = "terminal_max_sweeps"
        raise RuntimeError("SMC reached beta=1 but terminal objective did not stabilize")
    selected = best_particle
    validate_subset(selected, pool, quotas, cfg)
    meta = {
        "selector_kernel_version": SMC_SELECTOR_KERNEL_VERSION,
        "config": asdict(cfg),
        "seed": seed,
        "calibration_seed": calibration_seed,
        "device": device,
        "particle_initialization": "independent constraint-matched MILP draws",
        "feature_count": len(cols),
        "energy_scale": {"mean": float(scale[0]), "std": float(scale[1]), "quantile": float(scale[2])},
        "support_quotas": quotas,
        "desired_support_quotas": desired_quotas,
        "final_energy": best_energy,
        "terminal_converged": True,
        "terminal_stop_reason": "objective_stable",
        "terminal_sweeps": terminal_sweeps,
        "source_counts": pool.iloc[selected]["candidate_type"].astype(str).value_counts().to_dict(),
        "native_donor_count": int(pool.iloc[selected].loc[lambda d: d["candidate_type"].eq("seta_native_morph"), "source_record_id"].astype(str).nunique()),
        "ptb_patient_count": int(pool.iloc[selected].loc[lambda d: d["candidate_type"].eq("ptb12_morph"), "ptb_patient_id"].nunique()),
    }
    return selected, pd.DataFrame(trace), _jsonable(meta)


def _base_data(paths: Paths) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame]:
    root = paths.seta / "data"
    protocol = pd.read_csv(root / "protocol_gapfill.csv")
    signals = np.load(root / "signals.npz", allow_pickle=True)["X"].astype(np.float32)
    pool = pd.read_csv(root / "candidate_pool.csv")
    pool_x = np.load(root / "candidate_pool_signals.npz", allow_pickle=True)["X"].astype(np.float32)
    features = pd.read_csv(root / "features.csv")
    return protocol, signals, pool, pool_x, features


def _rebuild_noise(
    split: pd.DataFrame,
    original_x: np.ndarray,
    poor_indices: np.ndarray,
    acceptable_indices: np.ndarray,
    *,
    seed: int,
    n: int = 120,
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    _, support_bin, support_z = sqi12.lead_support(original_x, original_x[acceptable_indices])
    rows: list[dict[str, Any]] = []
    signals: list[np.ndarray] = []
    chosen_acceptable = rng.choice(acceptable_indices, size=min(n, len(acceptable_indices)), replace=False)
    for copy_i, global_i in enumerate(chosen_acceptable):
        poor_i = int(rng.choice(poor_indices))
        bin_name = str(support_bin[poor_i])
        leads = sqi12.support_leads(support_z[poor_i], bin_name, rng)
        signals.append(sqi12.noise_style(original_x[int(global_i)], rng, leads=None if bin_name == "severe" else leads))
        rows.append(
            {
                "record_id": f"{split.iloc[int(global_i)].record_id}__anchor_only_v1_noise_s{seed}_{copy_i}",
                "source_record_id": str(split.iloc[int(global_i)].record_id),
                "candidate_type": "noise_style",
                "target_support_bin": bin_name,
                "lead_localized": int(bin_name != "severe"),
                "ptb_ecg_id": "",
                "ptb_patient_id": "",
                "style_anchor_record_id": str(split.iloc[poor_i].record_id),
                "poor_anchor_record_id": str(split.iloc[poor_i].record_id),
                "carrier_record_id": str(split.iloc[int(global_i)].record_id),
            }
        )
    x = np.stack(signals).astype(np.float32)
    frame = pd.concat([pd.DataFrame(rows), sqi12.feature_frame(x)], axis=1)
    frame["lead_support_count"], frame["lead_support_bin"], _ = sqi12.lead_support(x, original_x[acceptable_indices])
    return frame, x


def _rebuild_native(
    split: pd.DataFrame,
    original_x: np.ndarray,
    poor_indices: np.ndarray,
    acceptable_indices: np.ndarray,
    *,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Rebuild native-derived candidates without touching the audit half."""
    rng = np.random.default_rng(seed)
    _, support_bin, support_z = sqi12.lead_support(original_x, original_x[acceptable_indices])
    rows: list[dict[str, Any]] = []
    signals: list[np.ndarray] = []
    for global_i in np.asarray(poor_indices, dtype=int):
        source_id = str(split.iloc[int(global_i)].record_id)
        for copy_i in range(4):
            source = original_x[int(global_i)]
            source_features = sqi12.feature_row(source)
            bin_name = str(support_bin[int(global_i)])
            artifact = (
                sqi12.saturation_morph(source, rng)
                if source_features["median_rms"] > 40.0
                and source_features["median_ptp"] < 1.0
                and source_features["median_diff95"] < 0.05
                else sqi12.native_morph(source, rng)
            )
            carrier_id = ""
            lead_localized = 0
            if bin_name in {"subtle", "mid"}:
                carrier_i = int(rng.choice(acceptable_indices))
                carrier_id = str(split.iloc[carrier_i].record_id)
                leads = sqi12.support_leads(support_z[int(global_i)], bin_name, rng)
                artifact = sqi12.localized_lead_artifact(original_x[carrier_i], artifact, leads, rng)
                lead_localized = 1
            signals.append(np.asarray(artifact, dtype=np.float32))
            rows.append(
                {
                    "record_id": f"{source_id}__anchor_only_v1_native_s{seed}_{copy_i}",
                    "source_record_id": source_id,
                    "candidate_type": "seta_native_morph",
                    "target_support_bin": bin_name,
                    "lead_localized": lead_localized,
                    "ptb_ecg_id": "",
                    "ptb_patient_id": "",
                    "style_anchor_record_id": source_id,
                    "poor_anchor_record_id": source_id,
                    "carrier_record_id": carrier_id,
                }
            )
    x = np.stack(signals).astype(np.float32)
    frame = pd.concat([pd.DataFrame(rows), sqi12.feature_frame(x)], axis=1)
    frame["lead_support_count"], frame["lead_support_bin"], _ = sqi12.lead_support(
        x, original_x[acceptable_indices]
    )
    return frame, x


def _folds(features: pd.DataFrame, seed: int) -> pd.Series:
    train_original = features["split"].eq("train") & features["generated"].astype(int).eq(0)
    frame = features.loc[train_original, ["record_id", "y", "lead_support_bin"]].copy()
    strata = frame["y"].astype(str) + "_" + frame["lead_support_bin"].astype(str)
    # Rare acceptable strata are still large enough; fall back to class only if a future dataset is smaller.
    if strata.value_counts().min() < AUDIT_FOLDS:
        strata = frame["y"].astype(str)
    fold = pd.Series(-1, index=features.index, dtype=int)
    skf = StratifiedKFold(n_splits=AUDIT_FOLDS, shuffle=True, random_state=seed)
    for k, (_, audit) in enumerate(skf.split(frame, strata)):
        fold.loc[frame.index[np.asarray(audit)]] = k
    return fold


def _candidate_pool_for_fold(
    split: pd.DataFrame,
    original_x: np.ndarray,
    anchor_acceptable_idx: np.ndarray,
    anchor_poor_idx: np.ndarray,
    *,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    native, native_x = _rebuild_native(
        split,
        original_x,
        anchor_poor_idx,
        anchor_acceptable_idx,
        seed=seed + 101,
    )
    noise, noise_x = _rebuild_noise(
        split,
        original_x,
        anchor_poor_idx,
        anchor_acceptable_idx,
        seed=seed + 2903,
    )
    out = pd.concat([native, noise], ignore_index=True, sort=False)
    out["pool_index"] = np.arange(len(out), dtype=int)
    return out, np.concatenate([native_x, noise_x], axis=0).astype(np.float32)


def _support_unique_capacity(pool: pd.DataFrame, support_bin: str) -> int:
    sub = pool.loc[pool["lead_support_bin"].astype(str).eq(str(support_bin))]
    native = sub.loc[sub["candidate_type"].astype(str).eq("seta_native_morph"), "source_record_id"].astype(str).nunique()
    patients = {_patient_key(row) for _, row in sub.loc[sub["candidate_type"].astype(str).eq("ptb12_morph")].iterrows()}
    noise = sub.loc[sub["candidate_type"].astype(str).eq("noise_style"), "source_record_id"].astype(str).nunique()
    return int(native + len(patients - {None}) + noise)


def _expand_fold_pool_for_strict_quotas(
    split: pd.DataFrame,
    original_x: np.ndarray,
    anchor_poor_idx: np.ndarray,
    anchor_acceptable_idx: np.ndarray,
    pool: pd.DataFrame,
    pool_x: np.ndarray,
    desired: dict[str, int],
    *,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Add anchor-only PTB candidates until every frozen quota has 32-group slack."""
    required = {name: int(desired[name]) + SUPPORT_CAPACITY_MARGIN for name in SUPPORT_BINS}
    initial_capacity = {name: _support_unique_capacity(pool, name) for name in SUPPORT_BINS}
    if all(initial_capacity[name] >= required[name] for name in SUPPORT_BINS):
        try:
            strict_support_quotas(pool, desired, SMCConfig())
            return pool, pool_x, {
                "candidate_generation": "strict_anchor_only_v1",
                "expanded": False,
                "added": 0,
                "support_capacity_margin": SUPPORT_CAPACITY_MARGIN,
                "required_unique_capacity": required,
                "initial_unique_capacity": initial_capacity,
                "final_unique_capacity": initial_capacity,
                "strict_quotas": desired,
            }
        except RuntimeError:
            pass
    rng = np.random.default_rng(seed)
    _, original_support_bin, original_support_z = sqi12.lead_support(
        original_x, original_x[np.asarray(anchor_acceptable_idx, dtype=int)]
    )
    poor_by_bin = {
        name: np.asarray([i for i in anchor_poor_idx if str(original_support_bin[int(i)]) == name], dtype=int)
        for name in SUPPORT_BINS
    }
    for name in SUPPORT_BINS:
        if len(poor_by_bin[name]) == 0:
            poor_by_bin[name] = np.asarray(anchor_poor_idx, dtype=int)
    used_patients = {
        key for _, row in pool.loc[pool["candidate_type"].astype(str).eq("ptb12_morph")].iterrows()
        if (key := _patient_key(row)) is not None
    }
    ptb = sqi12.ptb_rows(seed + 17, 100_000)
    ptb = ptb.dropna(subset=["filename_lr"]).copy()
    ptb["_patient_key"] = ptb.apply(
        lambda row: str(int(row.patient_id)) if pd.notna(row.patient_id) and int(row.patient_id) >= 0 else f"ecg:{int(row.ecg_id)}",
        axis=1,
    )
    ptb = ptb.loc[~ptb["_patient_key"].isin(used_patients)].drop_duplicates("_patient_key")
    ptb = ptb.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cursor = 0
    added_rows: list[dict[str, Any]] = []
    added_x: list[np.ndarray] = []
    attempts = 0
    while True:
        combined = pd.concat([pool, pd.DataFrame(added_rows)], ignore_index=True, sort=False) if added_rows else pool
        shortages = {
            name: max(0, required[name] - _support_unique_capacity(combined, name))
            for name in SUPPORT_BINS
        }
        if max(shortages.values()) == 0:
            try:
                strict_support_quotas(combined, desired, SMCConfig())
                break
            except RuntimeError:
                pass
        target_bin = max(SUPPORT_BINS, key=lambda name: shortages[name])
        if shortages[target_bin] <= 0:
            # Cross-bin patient competition can remain even when marginal capacities pass.
            target_bin = max(SUPPORT_BINS, key=lambda name: int(desired[name]))
        generated_this_round = False
        while cursor < len(ptb):
            row = ptb.iloc[cursor]
            cursor += 1
            attempts += 1
            try:
                src = sqi12.load_ptb_125(str(row["filename_lr"]))
            except Exception:
                continue
            anchor_global = int(rng.choice(poor_by_bin[target_bin]))
            artifact = sqi12.align_like_target(src, original_x[anchor_global], rng)
            carrier_id = ""
            lead_localized = 0
            if target_bin in {"subtle", "mid"}:
                carrier_i = int(rng.choice(anchor_acceptable_idx))
                carrier_id = str(split.iloc[carrier_i]["record_id"])
                leads = sqi12.support_leads(original_support_z[anchor_global], target_bin, rng)
                artifact = sqi12.localized_lead_artifact(original_x[carrier_i], artifact, leads, rng)
                lead_localized = 1
            features = sqi12.feature_frame(np.asarray(artifact, dtype=np.float32)[None, ...]).iloc[0].to_dict()
            support_count, support_bin, _ = sqi12.lead_support(
                np.asarray(artifact, dtype=np.float32)[None, ...], original_x[np.asarray(anchor_acceptable_idx, dtype=int)]
            )
            patient = int(row.patient_id) if pd.notna(row.patient_id) else -1
            added_rows.append(
                {
                    "record_id": f"ptbxl_{int(row.ecg_id)}__anchor_only_v1_ptb_s{seed}",
                    "source_record_id": f"ptbxl_{int(row.ecg_id)}",
                    "candidate_type": "ptb12_morph",
                    "target_support_bin": target_bin,
                    "lead_localized": lead_localized,
                    "ptb_ecg_id": int(row.ecg_id),
                    "ptb_patient_id": patient,
                    "style_anchor_record_id": str(split.iloc[anchor_global]["record_id"]),
                    "poor_anchor_record_id": str(split.iloc[anchor_global]["record_id"]),
                    "carrier_record_id": carrier_id,
                    "lead_support_count": int(support_count[0]),
                    "lead_support_bin": str(support_bin[0]),
                    **features,
                }
            )
            added_x.append(np.asarray(artifact, dtype=np.float32))
            generated_this_round = True
            break
        if not generated_this_round:
            raise RuntimeError(f"strict support quotas remain infeasible after {attempts} anchor-only PTB attempts")
    out = pd.concat([pool, pd.DataFrame(added_rows)], ignore_index=True, sort=False)
    out["pool_index"] = np.arange(len(out), dtype=int)
    signals = np.concatenate([pool_x, np.stack(added_x).astype(np.float32)], axis=0) if added_x else pool_x
    final_capacity = {name: _support_unique_capacity(out, name) for name in SUPPORT_BINS}
    if any(final_capacity[name] < required[name] for name in SUPPORT_BINS):
        raise RuntimeError(f"support capacity margin was not reached: got={final_capacity}, need={required}")
    return out, signals, {
        "candidate_generation": "strict_anchor_only_v1",
        "expanded": bool(added_rows),
        "added": int(len(added_rows)),
        "attempts": int(attempts),
        "added_actual_support": pd.Series([row["lead_support_bin"] for row in added_rows]).value_counts().to_dict(),
        "support_capacity_margin": SUPPORT_CAPACITY_MARGIN,
        "required_unique_capacity": required,
        "initial_unique_capacity": initial_capacity,
        "final_unique_capacity": final_capacity,
        "strict_quotas": desired,
    }


def run_smc(paths: Paths, *, execute: bool, force: bool, seed: int, device: str) -> dict[str, Any]:
    if not execute:
        dry("revision-smc", paths)
        return {"step": "revision-smc", "skipped": True}
    ensure_dirs(paths)
    out = _seta_root(paths) / "smc_anchor_repair"
    summary_path = out / "summary.json"
    if summary_path.exists() and not force:
        cached_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            cached_summary.get("selector_kernel_version") == SMC_SELECTOR_KERNEL_VERSION
            and cached_summary.get("candidate_generation") == "strict_anchor_only_v1"
        ):
            return cached_summary
    out.mkdir(parents=True, exist_ok=True)
    run_seed = int(seed or 20260876)
    protocol, signals, pool, pool_x, features = _base_data(paths)
    split = pd.read_csv(paths.seta / "data" / "split_seed0_original.csv")
    original_n = len(split)
    original_x = signals[:original_n]
    fold = _folds(features, run_seed)
    cross_manifest = out / "cross_audit_manifest.csv"
    features.assign(revision_fold=fold).to_csv(cross_manifest, index=False)
    original_features = features.loc[features["generated"].astype(int).eq(0)].copy()
    results: list[dict[str, Any]] = []
    for audit_fold in range(AUDIT_FOLDS):
        original_fold = fold.reindex(original_features.index)
        anchor = original_features.index[(original_features["split"].eq("train")) & original_fold.ne(audit_fold)]
        anchor_poor_global = anchor[original_features.loc[anchor, "y"].astype(int).eq(0)]
        anchor_acc_global = anchor[original_features.loc[anchor, "y"].astype(int).eq(1)]
        target = original_features.loc[anchor_poor_global].reset_index(drop=True)
        anchor_support_count, anchor_support_bin, _ = sqi12.lead_support(
            original_x, original_x[anchor_acc_global.to_numpy(dtype=int)]
        )
        target["lead_support_count"] = anchor_support_count[anchor_poor_global.to_numpy(dtype=int)]
        target["lead_support_bin"] = anchor_support_bin[anchor_poor_global.to_numpy(dtype=int)]
        fold_dir = out / f"fold{audit_fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        expansion_path = fold_dir / "candidate_pool_expansion.json"
        reuse_pool = False
        if expansion_path.exists() and not force:
            try:
                reuse_pool = json.loads(expansion_path.read_text(encoding="utf-8")).get("candidate_generation") == "strict_anchor_only_v1"
            except (OSError, json.JSONDecodeError):
                pass
        if reuse_pool and (fold_dir / "candidate_pool.csv").exists() and (fold_dir / "candidate_pool_signals.npz").exists():
            fold_pool = pd.read_csv(fold_dir / "candidate_pool.csv")
            fold_pool_x = np.load(fold_dir / "candidate_pool_signals.npz")["X"].astype(np.float32)
        else:
            fold_pool, fold_pool_x = _candidate_pool_for_fold(
                split,
                original_x,
                anchor_acc_global.to_numpy(dtype=int),
                anchor_poor_global.to_numpy(dtype=int),
                seed=run_seed + audit_fold * 1009,
            )
        desired_quotas = _largest_remainder(target["lead_support_bin"], K)
        fold_pool, fold_pool_x, expansion = _expand_fold_pool_for_strict_quotas(
            split,
            original_x,
            anchor_poor_global.to_numpy(dtype=int),
            anchor_acc_global.to_numpy(dtype=int),
            fold_pool,
            fold_pool_x,
            desired_quotas,
            seed=run_seed + audit_fold * 1009 + 41_003,
        )
        fold_pool.to_csv(fold_dir / "candidate_pool.csv", index=False)
        np.savez_compressed(fold_dir / "candidate_pool_signals.npz", X=fold_pool_x)
        write_json(expansion_path, expansion)
        quotas = strict_support_quotas(fold_pool, desired_quotas, SMCConfig())
        for selection_seed in SELECTION_SEEDS:
            meta_path = fold_dir / f"smc_s{selection_seed}.json"
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            if meta_path.exists() and not force and cached_meta.get("selector_kernel_version") == SMC_SELECTOR_KERNEL_VERSION:
                meta = cached_meta
                results.append({"fold": audit_fold, "selection_seed": selection_seed, **meta})
                continue
            rng = np.random.default_rng(selection_seed + audit_fold * 10007)
            random_idx = random_feasible_subset(fold_pool, quotas, SMCConfig(), rng)
            selected, trace, meta = smc_select(
                target,
                fold_pool,
                seed=selection_seed + audit_fold * 10007,
                device=device,
                calibration_seed=SELECTION_SEEDS[0] + 17 + audit_fold * 1000,
            )
            stem = f"s{selection_seed}"
            pd.DataFrame({"pool_index": random_idx}).to_csv(fold_dir / f"random_{stem}.csv", index=False)
            write_json(
                fold_dir / f"random_{stem}.json",
                {
                    "fold": int(audit_fold),
                    "selection_seed": int(selection_seed),
                    "support_quotas": quotas,
                    "energy_read": False,
                    "candidate_pool": str(fold_dir / "candidate_pool.csv"),
                },
            )
            pd.DataFrame({"pool_index": selected}).to_csv(fold_dir / f"smc_{stem}.csv", index=False)
            trace.to_csv(fold_dir / f"smc_trace_{stem}.csv", index=False)
            write_json(meta_path, meta)
            results.append({"fold": audit_fold, "selection_seed": selection_seed, **meta})
    # Freeze one full-data selection before reading audit results.
    train_original = original_features["split"].eq("train")
    full_poor = original_features.loc[train_original & original_features["y"].astype(int).eq(0)].reset_index(drop=True)
    full_acc_idx = original_features.index[train_original & original_features["y"].astype(int).eq(1)].to_numpy(dtype=int)
    full_poor_idx = original_features.index[train_original & original_features["y"].astype(int).eq(0)].to_numpy(dtype=int)
    rebuilt_noise, rebuilt_noise_x = _rebuild_noise(split, original_x, full_poor_idx, full_acc_idx, seed=run_seed + 9901)
    non_noise = ~pool["candidate_type"].astype(str).eq("noise_style")
    final_pool = pd.concat([pool.loc[non_noise].copy(), rebuilt_noise], ignore_index=True, sort=False)
    final_pool["pool_index"] = np.arange(len(final_pool), dtype=int)
    final_pool_x = np.concatenate([pool_x[non_noise.to_numpy()], rebuilt_noise_x], axis=0).astype(np.float32)
    selected, trace, final_meta = smc_select(
        full_poor,
        final_pool,
        seed=SELECTION_SEEDS[0],
        device=device,
        calibration_seed=SELECTION_SEEDS[0] + 17 + 9000,
    )
    final_quotas = strict_support_quotas(final_pool, _largest_remainder(full_poor["lead_support_bin"], K), SMCConfig())
    random_idx = random_feasible_subset(final_pool, final_quotas, SMCConfig(), np.random.default_rng(SELECTION_SEEDS[0]))
    final_pool.to_csv(out / "final_candidate_pool.csv", index=False)
    np.savez_compressed(out / "final_candidate_pool_signals.npz", X=final_pool_x)
    pd.DataFrame({"pool_index": selected}).to_csv(out / "final_smc_selection.csv", index=False)
    pd.DataFrame({"pool_index": random_idx}).to_csv(out / "final_random_selection.csv", index=False)
    write_json(
        out / "final_random_selection.json",
        {
            "selection_seed": int(SELECTION_SEEDS[0]),
            "support_quotas": final_quotas,
            "energy_read": False,
            "candidate_pool": str(out / "final_candidate_pool.csv"),
        },
    )
    trace.to_csv(out / "final_smc_trace.csv", index=False)
    summary = {
        "step": "revision-smc",
        "selector_kernel_version": SMC_SELECTOR_KERNEL_VERSION,
        "candidate_generation": "strict_anchor_only_v1",
        "config": asdict(SMCConfig()),
        "selection_seeds": list(SELECTION_SEEDS),
        "audit_fold_seed": run_seed,
        "cross_audit_runs": len(results),
        "cross_audit": results,
        "final": final_meta,
        "hashes": {
            "cross_audit_manifest_sha256": _sha256(cross_manifest),
            "final_candidate_pool_sha256": _sha256(out / "final_candidate_pool.csv"),
            "final_smc_selection_sha256": _sha256(out / "final_smc_selection.csv"),
            "final_random_selection_sha256": _sha256(out / "final_random_selection.csv"),
        },
        "note": "native-derived <=35% is a pre-specified anti-collapse source constraint, not an estimated optimum",
    }
    write_json(summary_path, _jsonable(summary))
    print(json.dumps(_jsonable(summary["final"]), indent=2))
    return summary


def audit_anchor_only_provenance(paths: Paths, root: Path | None = None) -> dict[str, Any]:
    """Recompute fold provenance/support and reject any cross-audit candidate input."""
    root = Path(root or (_seta_root(paths) / "smc_anchor_repair"))
    manifest = pd.read_csv(root / "cross_audit_manifest.csv")
    split = pd.read_csv(paths.seta / "data" / "split_seed0_original.csv")
    base_signals = np.load(paths.seta / "data" / "signals.npz", allow_pickle=True)["X"].astype(np.float32)
    original_n = len(split)
    original_x = base_signals[:original_n]
    fold_rows: list[dict[str, Any]] = []
    def ids(values: pd.Series) -> pd.Series:
        return values.fillna("").astype(str).str.replace(r"\.0$", "", regex=True)

    for audit_fold in range(AUDIT_FOLDS):
        native_train = manifest["split"].eq("train") & manifest["generated"].astype(int).eq(0)
        anchor_mask = native_train & manifest["revision_fold"].ne(audit_fold)
        anchor_poor_idx = manifest.index[anchor_mask & manifest["y"].astype(int).eq(0)].to_numpy(dtype=int)
        anchor_acc_idx = manifest.index[anchor_mask & manifest["y"].astype(int).eq(1)].to_numpy(dtype=int)
        poor_ids = set(ids(manifest.loc[anchor_poor_idx, "record_id"]))
        acceptable_ids = set(ids(manifest.loc[anchor_acc_idx, "record_id"]))
        audit_ids = set(
            ids(manifest.loc[native_train & manifest["revision_fold"].eq(audit_fold), "record_id"])
        )
        fold_dir = root / f"fold{audit_fold}"
        pool = pd.read_csv(fold_dir / "candidate_pool.csv", low_memory=False)
        pool_x = np.load(fold_dir / "candidate_pool_signals.npz")["X"].astype(np.float32)
        if len(pool) != len(pool_x):
            raise RuntimeError(f"fold{audit_fold} candidate rows/signals differ")
        ctype = pool["candidate_type"].astype(str)
        native = ctype.eq("seta_native_morph")
        noise = ctype.eq("noise_style")
        ptb = ctype.eq("ptb12_morph")
        checks = {
            "native_source_anchor_poor": set(ids(pool.loc[native, "source_record_id"])) <= poor_ids,
            "native_style_anchor_poor": set(ids(pool.loc[native, "style_anchor_record_id"])) <= poor_ids,
            "noise_source_anchor_acceptable": set(ids(pool.loc[noise, "source_record_id"])) <= acceptable_ids,
            "noise_style_anchor_poor": set(ids(pool.loc[noise, "style_anchor_record_id"])) <= poor_ids,
            "ptb_style_anchor_poor": set(ids(pool.loc[ptb, "style_anchor_record_id"])) <= poor_ids,
        }
        carrier = ids(pool["carrier_record_id"])
        carrier_nonempty = set(carrier[carrier.ne("") & carrier.ne("nan")])
        checks["all_localized_carriers_anchor_acceptable"] = carrier_nonempty <= acceptable_ids
        provenance_columns = [
            name
            for name in ("source_record_id", "style_anchor_record_id", "poor_anchor_record_id", "carrier_record_id")
            if name in pool
        ]
        referenced = set()
        for column in provenance_columns:
            referenced.update(ids(pool[column]))
        referenced.discard("")
        checks["no_audit_half_record_referenced"] = not bool(referenced & audit_ids)
        support_count, support_bin, _ = sqi12.lead_support(pool_x, original_x[anchor_acc_idx])
        checks["support_count_recomputed_exact"] = bool(
            np.array_equal(support_count.astype(int), pd.to_numeric(pool["lead_support_count"]).to_numpy(dtype=int))
        )
        checks["support_bin_recomputed_exact"] = bool(
            np.array_equal(support_bin.astype(str), pool["lead_support_bin"].astype(str).to_numpy())
        )
        expansion = json.loads((fold_dir / "candidate_pool_expansion.json").read_text(encoding="utf-8"))
        capacity = {name: _support_unique_capacity(pool, name) for name in SUPPORT_BINS}
        checks["quota_plus_32_unique_capacity"] = all(
            capacity[name] >= int(expansion["strict_quotas"][name]) + SUPPORT_CAPACITY_MARGIN
            for name in SUPPORT_BINS
        )
        if not all(checks.values()):
            failed = [name for name, passed in checks.items() if not passed]
            raise RuntimeError(f"fold{audit_fold} anchor-only provenance audit failed: {failed}")
        fold_rows.append(
            {
                "fold": int(audit_fold),
                "anchor_poor_n": int(len(anchor_poor_idx)),
                "anchor_acceptable_n": int(len(anchor_acc_idx)),
                "audit_half_n": int(len(audit_ids)),
                "candidate_n": int(len(pool)),
                "candidate_source_counts": ctype.value_counts().to_dict(),
                "strict_quotas": expansion["strict_quotas"],
                "unique_capacity": capacity,
                "support_capacity_margin": SUPPORT_CAPACITY_MARGIN,
                "checks": checks,
            }
        )
    result = {
        "status": "valid_strict_anchor_only",
        "candidate_generation": "strict_anchor_only_v1",
        "folds": fold_rows,
        "forbidden_information": "audit-half acceptable/poor waveforms, labels beyond fold construction, predictions, losses, and test data",
    }
    write_json(root / "provenance_audit.json", result)
    return result


def run_seta(paths: Paths, *, execute: bool, force: bool, seed: int, device: str) -> dict[str, Any]:
    if not execute:
        dry("revision-seta", paths)
        return {"step": "revision-seta", "skipped": True}
    smc = run_smc(paths, execute=True, force=False, seed=seed, device=device)
    from .revision_audit import run as run_audit
    from .revision_seta import run as run_models

    audit = run_audit(paths, force=force)
    new_root = _seta_root(paths)
    models = run_models(paths, force=force, device=device)
    write_json(
        new_root / "model_reuse_audit.json",
        {
            "reused_whole_summary": False,
            "reason": "per-arm artifacts are reused only by their own runner; fixed synthetic is rebuilt from the current split",
        },
    )
    write_json(
        new_root / "model_artifact_manifest.json",
        {
            "reused_whole_summary": False,
            "artifacts": [
                {"path": str(path), "sha256": _sha256(path)}
                for path in sorted((new_root / "arms").rglob("*"))
                if path.is_file() and path.name in {"best_model.pt", "predictions.csv", "validation_only_rescue.json"}
            ],
        },
    )
    return {"step": "revision-seta", "smc": smc, "audit": audit, "models": models}


def run_but(paths: Paths, *, execute: bool, force: bool, seed: int, device: str) -> dict[str, Any]:
    if not execute:
        dry("revision-but", paths)
        return {"step": "revision-but", "skipped": True}
    from .revision_but import run as run_subject_cv

    return run_subject_cv(paths, force=force, seed=seed, device=device)


def run_but_full(paths: Paths, *, execute: bool, force: bool, seed: int, device: str) -> dict[str, Any]:
    if not execute:
        dry("revision-but-full", paths)
        return {"step": "revision-but-full", "skipped": True}
    from .revision_but import run_full

    return run_full(paths, force=force, seed=seed, device=device)


def run_but_sqi(paths: Paths, *, execute: bool, force: bool, seed: int, device: str) -> dict[str, Any]:
    if not execute:
        dry("revision-but-sqi", paths)
        return {"step": "revision-but-sqi", "skipped": True}
    from .revision_but import run_sqi_baselines

    return run_sqi_baselines(paths, force=force, seed=seed, device=device)


def run_but_sensitivity(paths: Paths, *, execute: bool, force: bool, seed: int, device: str) -> dict[str, Any]:
    if not execute:
        dry("revision-but-sensitivity", paths)
        return {"step": "revision-but-sensitivity", "skipped": True}
    from .revision_but import run_split_sensitivity

    return run_split_sensitivity(paths, force=force, seed=seed, device=device)


def run_but_window(
    paths: Paths,
    *,
    execute: bool,
    force: bool,
    seed: int,
    device: str,
    line: str = "both",
    stage: str = "all",
) -> dict[str, Any]:
    if not execute:
        dry("revision-but-window", paths)
        return {"step": "revision-but-window", "skipped": True}
    from .revision_but import run_window_v2

    return run_window_v2(paths, force=force, seed=seed, device=device, line=line, stage=stage)


def run_report(paths: Paths, *, execute: bool) -> dict[str, Any]:
    if not execute:
        dry("revision-report", paths)
        return {"step": "revision-report", "skipped": True}
    from .revision_report import run as build_report

    return build_report(paths)


def run_pipeline(paths: Paths, *, execute: bool, force: bool, seed: int, device: str) -> dict[str, Any]:
    if not execute:
        dry("revision-pipeline", paths)
        return {"step": "revision-pipeline", "skipped": True}
    but = run_but_window(
        paths, execute=True, force=force, seed=seed, device=device,
        line="both", stage="all",
    )
    smc = run_smc(paths, execute=True, force=force, seed=seed, device=device)
    seta = run_seta(paths, execute=True, force=False, seed=seed, device=device)
    report = run_report(paths, execute=True)
    return {"smc": smc, "seta": seta, "but": but, "report": report}
