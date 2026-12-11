from __future__ import annotations

import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from src.supplemental_transformer_experiments.chapter4_evidence.revision import (
    AUDIT_FOLDS,
    SELECTION_SEEDS,
    SMCConfig,
    SUPPORT_CAPACITY_MARGIN,
    _expand_fold_pool_for_strict_quotas,
    _rebuild_native,
    _robust_arrays,
    _support_unique_capacity,
    calibrate_energy,
    energy_numpy,
    random_feasible_subset,
    smc_select,
    strict_support_quotas,
    validate_subset,
)

from src.supplemental_transformer_experiments.chapter4_evidence.revision_but import (
    _but_random_subset,
    _but_smc_select,
    _minimal_but_donor_cap,
    _validate_but_subset,
)


def _synthetic_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for bin_name in ("subtle", "mid", "severe"):
        for i in range(12):
            ctype = ("seta_native_morph", "ptb12_morph", "noise_style")[i % 3]
            rows.append(
                {
                    "record_id": f"{bin_name}_{i}",
                    "source_record_id": f"donor_{bin_name}_{i}",
                    "candidate_type": ctype,
                    "ptb_patient_id": i + 1000 if ctype == "ptb12_morph" else np.nan,
                    "ptb_ecg_id": i + 2000 if ctype == "ptb12_morph" else np.nan,
                    "lead_support_bin": bin_name,
                    "f1": float(i),
                    "f2": float(i * i + len(rows)),
                }
            )
    pool = pd.DataFrame(rows)
    target = pd.DataFrame(
        {
            "record_id": [f"t{i}" for i in range(12)],
            "lead_support_bin": np.repeat(["subtle", "mid", "severe"], 4),
            "f1": np.linspace(1, 10, 12),
            "f2": np.linspace(2, 30, 12),
        }
    )
    return target, pool


def test_calibrated_energy_is_scale_invariant() -> None:
    rng = np.random.default_rng(3)
    target = rng.normal(size=(20, 4))
    selected = rng.normal(size=(3, 15, 4))
    feature_scale = np.asarray([0.1, 2.0, 10.0, 100.0])
    cols = [f"f{i}" for i in range(4)]
    tz, pz = _robust_arrays(pd.DataFrame(target, columns=cols), pd.DataFrame(selected[0], columns=cols), cols)
    tz2, pz2 = _robust_arrays(
        pd.DataFrame(target * feature_scale, columns=cols),
        pd.DataFrame(selected[0] * feature_scale, columns=cols),
        cols,
    )
    np.testing.assert_allclose(tz, tz2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pz, pz2, rtol=1e-6, atol=1e-6)
    scale = calibrate_energy(target, seed=9, bootstraps=80)
    base = energy_numpy(selected, target, scale)
    scaled = energy_numpy(
        selected * 10.0,
        target * 10.0,
        calibrate_energy(target * 10.0, seed=9, bootstraps=80),
    )
    np.testing.assert_allclose(base, scaled, rtol=1e-5, atol=1e-5)


def test_smc_constraints_and_seed_are_reproducible() -> None:
    target, pool = _synthetic_pool()
    cfg = SMCConfig(k=6, native_cap=2, particles=8, bootstraps=30, mutation_proposals=1, max_stages=8)
    quotas = {"subtle": 2, "mid": 2, "severe": 2}
    draw = random_feasible_subset(pool, quotas, cfg, np.random.default_rng(11))
    validate_subset(draw, pool, quotas, cfg)
    first, trace, meta = smc_select(target, pool, seed=12, device="cpu", cfg=cfg, calibration_seed=77)
    second, trace2, meta2 = smc_select(target, pool, seed=12, device="cpu", cfg=cfg, calibration_seed=77)
    _, _, other_seed_meta = smc_select(target, pool, seed=13, device="cpu", cfg=cfg, calibration_seed=77)
    np.testing.assert_array_equal(first, second)
    assert trace["beta"].is_monotonic_increasing
    assert trace.iloc[-1]["beta"] == 1.0
    assert len(trace) >= 5
    assert trace["beta"].diff().dropna().le(cfg.max_beta_increment + 1e-12).all()
    assert trace["best_energy"].is_monotonic_decreasing
    assert trace.iloc[-1]["stop_reason"] == "objective_stable"
    terminal = trace.loc[trace["phase"].eq("terminal")]
    assert terminal["beta"].eq(1.0).all()
    assert int(terminal["mutation_accepted_moves"].sum()) > 0
    assert len(trace) > cfg.max_stages
    assert int(trace["phase"].ne("terminal").sum()) <= cfg.max_stages
    assert meta["terminal_converged"] is True
    assert meta["calibration_seed"] == other_seed_meta["calibration_seed"] == 77
    assert meta["energy_scale"] == other_seed_meta["energy_scale"]
    assert meta == meta2
    pd.testing.assert_frame_equal(trace, trace2)


def test_revision_v2_budget_and_strict_quota_failure() -> None:
    assert AUDIT_FOLDS == 2
    assert SELECTION_SEEDS == (20260876, 20260877, 20260878)
    _, pool = _synthetic_pool()
    cfg = SMCConfig(k=11, native_cap=2)
    with np.testing.assert_raises(RuntimeError):
        strict_support_quotas(pool, {"subtle": 0, "mid": 0, "severe": 11}, cfg)


def test_but_minimum_donor_cap_and_random_draw_constraints() -> None:
    pool = pd.DataFrame(
        [
            {
                "candidate_type": "but_native_morph" if index % 4 == 0 else "ptb_morph",
                "support_bin": "medium_a" if index < 6 else "medium_b",
                "donor_group": f"subject_{index % 6}",
            }
            for index in range(12)
        ]
    )
    quotas = {"medium_a": 3, "medium_b": 3}
    cap = _minimal_but_donor_cap(pool, quotas, k=6, native_cap=2)
    selected = _but_random_subset(
        pool, quotas, k=6, native_cap=2, donor_cap=cap, rng=np.random.default_rng(4)
    )
    _validate_but_subset(selected, pool, quotas, k=6, native_cap=2, donor_cap=cap)
    assert cap == 1


def test_but_smc_terminal_trace_uses_post_mutation_energy() -> None:
    pool = pd.DataFrame(
        [
            {
                "record_id": f"p{index}",
                "candidate_type": "but_native_morph" if index % 5 == 0 else "ptb_morph",
                "support_bin": "medium_a",
                "donor_group": f"donor_{index}",
                "raw_rms": float(index) / 4.0,
            }
            for index in range(24)
        ]
    )
    anchor = pd.DataFrame(
        {"support_bin": ["medium_a"] * 8, "raw_rms": np.linspace(0.2, 3.2, 8)}
    )
    selected, trace, meta = _but_smc_select(
        anchor, pool, k=6, seed=17, device="cpu", calibration_seed=99
    )
    terminal = trace.loc[trace["phase"].eq("terminal")]
    improved = terminal["sweep_improvement_abs"].fillna(0).gt(0)
    assert improved.any()
    np.testing.assert_allclose(
        terminal.loc[improved, "energy_min"], terminal.loc[improved, "best_energy"], rtol=0, atol=1e-7
    )
    assert int(terminal["mutation_accepted_moves"].sum()) > 0
    assert trace["best_energy"].is_monotonic_decreasing
    assert trace.iloc[-1]["stop_reason"] == "objective_stable"
    assert meta["terminal_converged"] is True
    assert meta["calibration_seed"] == 99
    assert np.isclose(meta["final_energy"], trace.iloc[-1]["best_energy"])
    _validate_but_subset(
        selected,
        pool,
        meta["support_quotas"],
        k=6,
        native_cap=meta["native_cap"],
        donor_cap=meta["donor_cap"],
    )


def test_raw_audit_representation_contains_fixed_wavelet_and_template_features() -> None:
    from src.supplemental_transformer_experiments.chapter4_evidence.revision_audit import raw_audit_representation

    rng = np.random.default_rng(8)
    representation = raw_audit_representation(rng.normal(size=(4, 500, 2)).astype(np.float32))
    assert representation.shape[0] == 4
    assert representation.shape[1] > 90
    assert np.isfinite(representation).all()


def test_frozen_smc_selection_has_required_size_and_source_constraints() -> None:
    root = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision/seta/smc").resolve()
    pool = pd.read_csv(root / "final_candidate_pool.csv")
    selected = pd.read_csv(root / "final_smc_selection.csv")["pool_index"].to_numpy(int)
    cfg = SMCConfig()
    quotas = pool.iloc[selected]["lead_support_bin"].value_counts().to_dict()
    validate_subset(selected, pool, quotas, cfg)
    assert len(selected) == 383
    assert int(pool.iloc[selected]["candidate_type"].eq("seta_native_morph").sum()) <= 134

    for arm in ("random_draw", "revised_smc"):
        protocol = pd.read_csv(root.parent / "arms" / arm / "sqi" / "protocol.csv")
        held_out = protocol["split"].isin(["val", "test"])
        assert protocol.loc[held_out, "generated"].astype(int).eq(0).all()


def test_e31_head_is_query_mean_direct_softmax() -> None:
    from src.transformer_pipeline.data_v1_gapfill.support import run_event_factorized_sqi_conformer as evt
    from src.transformer_pipeline.data_v1_gapfill.support import run_gm_mechanism_repair_suite as gm

    gm.ACTIVE_CFG = {"gm_mode": "direct", "decision_query_fusion": "mean_direct3", "factor_contract": "mechanism"}
    model = gm.GMMechanismConformer(
        in_ch=8,
        factor_dim=len(evt.FACTOR_COLUMNS),
        width=16,
        layers=1,
        heads=4,
        use_queries=True,
        use_highres_fusion=True,
        use_local_supervision=True,
        use_artifact_aux=True,
        use_hierarchical_head=False,
    ).eval()
    captured: list[torch.Tensor] = []
    hook = model.query_mean_class_head.register_forward_hook(lambda _m, _i, out: captured.append(out.detach()))
    with torch.no_grad():
        out = model(torch.randn(2, 8, 256))
    hook.remove()
    assert len(captured) == 1
    torch.testing.assert_close(out["probs"], torch.softmax(captured[0], dim=1).clamp(1e-6, 1.0 - 1e-6))


def test_but_subject_splits_are_native_only_and_disjoint() -> None:
    from src.supplemental_transformer_experiments.chapter4_evidence.common import Paths
    from src.supplemental_transformer_experiments.chapter4_evidence.revision_but import _candidate_type, _sampler_expected_mass, build_splits

    output = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final").resolve()
    root, assignment, _ = build_splits(Paths(output), seed=20260876, force=False)
    assert {part: len(assignment[part]) for part in ("train", "val", "test")} == {"train": 9, "val": 3, "test": 3}
    assert len(set().union(*map(set, assignment.values()))) == 15
    frame = pd.read_csv(root / "fold0" / "original_region_atlas.csv", low_memory=False)
    held_out = frame["split"].isin(["val", "test"])
    assert _candidate_type(frame.loc[held_out]).eq("original_but").all()
    native = _candidate_type(frame).eq("original_but")
    subjects = {part: set(frame.loc[frame["split"].eq(part) & native, "record_id"].astype(str).str[:3]) for part in ("train", "val", "test")}
    assert subjects == {part: set(values) for part, values in assignment.items()}
    assert not subjects["train"] & subjects["val"]
    assert not subjects["train"] & subjects["test"]
    assert not subjects["val"] & subjects["test"]
    assert "111" not in subjects["test"]
    heldout_native = frame.loc[native & frame["split"].isin(["val", "test"])].copy()
    for split_name, part in heldout_native.groupby("split"):
        assert set(part["class_name"]) == {"good", "medium", "bad"}
        subject_share = part.groupby(part["record_id"].astype(str).str[:3]).size() / len(part)
        assert float(subject_share.max()) <= 0.55
    generated_train = frame.loc[frame["split"].eq("train") & ~_candidate_type(frame).eq("original_but")]
    assert generated_train["linked_donor_subject_id"].astype(str).isin(assignment["train"]).all()
    sampler = _sampler_expected_mass(frame, "class_subject_donor")
    np.testing.assert_allclose(list(sampler["class_mass"].values()), np.repeat(1.0 / 3.0, 3))
    assert np.isclose(sum(sampler["source_mass"].values()), 1.0)


def test_but_full_and_paper_single7_outputs_match_frozen_contract() -> None:
    root = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision/but/balanced_subject_holdout_v3")
    full = json.loads((root / "full_gate_summary.json").read_text(encoding="utf-8"))
    baseline = json.loads((root / "paper_single7_baselines" / "summary.json").read_text(encoding="utf-8"))
    freeze = json.loads((root / "exploratory_protocol_freeze.json").read_text(encoding="utf-8"))

    assert len(full["seed_metrics"]) == 6
    assert {row["seed"] for row in full["seed_metrics"]} == set(range(20260876, 20260882))
    assert full["ensemble"]["n"] == 408
    assert (root / "full_ensemble_predictions.npz").is_file()
    frozen_three = json.loads((root / "full_gate_summary_3seed_frozen.json").read_text(encoding="utf-8"))
    assert len(frozen_three["seed_metrics"]) == 3
    assert frozen_three["ensemble"]["accuracy"] == 384 / 408
    paired = json.loads((root / "paired_full3_vs_rbf_svm_audit" / "summary.json").read_text(encoding="utf-8"))
    assert paired["pair_outcomes"] == {
        "e31_only_correct": 35, "svm_only_correct": 20, "both_correct": 349, "both_wrong": 4
    }
    assert paired["net_by_subject"] == {"104": 5, "113": 8, "122": 2}
    assert paired["net_by_true_class"] == {"bad": 0, "good": 20, "medium": -5}
    assert baseline["input_audit"]["features"] == [
        "sqi_iSQI", "sqi_bSQI", "sqi_pSQI", "sqi_sSQI", "sqi_kSQI", "sqi_fSQI", "sqi_basSQI"
    ]
    assert baseline["input_audit"]["feature_dimension"] == 7
    assert baseline["input_audit"]["pseudo_84_expansion"] is False
    assert baseline["input_audit"]["test_rows"] == 408
    assert set(baseline["models"]) == {"rbf_svm", "lm_mlp"}
    assert freeze["further_split_or_protocol_search_allowed"] is False
    assert freeze["locked_training_contract"]["class_weighting"] is False


def test_but_split_sensitivity_is_count_only_frozen_and_paired() -> None:
    root = Path(
        "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision/but/split_sensitivity_seed20260876"
    )
    plan = json.loads((root / "split_plan.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert plan["model_seed"] == 20260876
    assert plan["model_outputs_used_for_selection"] is False
    assert [item["assignment"]["test"] for item in plan["splits"]] == [
        ["114", "123", "124"], ["103", "122", "125"], ["113", "114", "121"]
    ]
    for item in plan["splits"]:
        assignment = item["assignment"]
        assert len(set(assignment["train"]) | set(assignment["val"]) | set(assignment["test"])) == 15
        assert not set(assignment["train"]) & set(assignment["val"])
        assert not set(assignment["train"]) & set(assignment["test"])
        assert not set(assignment["val"]) & set(assignment["test"])
        assert len(item["manifest_sha256"]) == 64
        assert item["selection_audit"]["max_val_test_subject_share"] <= 0.55
    assert summary["accuracy_wins"] == {"full_e31": 3, "rbf_svm": 1, "ties": 0}
    assert set(summary["results"]) == {"balanced_v3_reference", "split_01", "split_02", "split_03"}
    comparison = pd.read_csv(root / "model_comparison.csv")
    assert len(comparison) == 8
    assert comparison.groupby("split")["n"].nunique().eq(1).all()
    for split_name, result in summary["results"].items():
        paired = pd.read_csv(root / "results" / split_name / "paired_window_predictions.csv")
        assert len(paired) == result["models"]["full_e31"]["test"]["n"]
        assert paired["idx"].is_unique


def test_but_window_level_recovery_has_native_tests_and_frozen_balance() -> None:
    root = Path(
        "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision/but/window_level_native_test_s20260876"
    )
    plan = json.loads((root / "protocol_plan.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert plan["model_outputs_used_for_selection"] is False
    assert plan["full_native_test_counts"] == {"good": 1053, "medium": 632, "bad": 164}
    assert plan["balanced_native_test_counts"] == {"good": 164, "medium": 164, "bad": 164}
    assert all(len(subjects) == 15 for subjects in plan["subjects_per_native_partition"].values())
    assert plan["smc_revision_status"].startswith("legacy v116")
    balanced = pd.read_csv(root / "balanced_test_indices.csv")
    assert len(balanced) == 492
    assert balanced["class_name"].value_counts().eq(164).all()
    comparison = pd.read_csv(root / "model_comparison.csv")
    assert len(comparison) == 10
    historical = summary["historical_reference"]
    assert historical["same_1849_label_order_as_rerun"] is True
    assert historical["full_native_test"]["accuracy"] == 1754 / 1849
    assert historical["balanced_native_test"]["accuracy"] == 473 / 492
    parity = summary["paper_parity_full_budget"]
    assert parity["training_rows_per_epoch"] == 24930
    assert parity["full_native_test"]["accuracy"] > summary["results"]["smc_augmented"]["models"]["rbf_svm"]["full_native_test"]["accuracy"]
    regression = summary["paper_parity_vs_historical"]
    assert regression["status"] == "MATERIAL_REGRESSION"
    assert regression["paired_window_bootstrap_ci95"][1] < 0


def test_threshold_bootstrap_and_regression_semantics() -> None:
    from src.supplemental_transformer_experiments.chapter4_evidence.revision_but import _subject_and_bootstrap
    from src.supplemental_transformer_experiments.chapter4_evidence.revision_report import _status
    from src.supplemental_transformer_experiments.chapter4_evidence.revision_seta import _binary_metrics, _sp95_threshold, _threshold

    y = np.asarray([0, 0, 0, 1, 1, 1])
    score = np.asarray([0.05, 0.10, 0.20, 0.45, 0.80, 0.95])
    threshold, _ = _threshold(y, score)
    metrics = _binary_metrics(y, score, threshold)
    assert metrics["confusion"] == [[3, 0], [0, 3]]
    sp95 = _sp95_threshold(y, score)
    assert _binary_metrics(y, score, sp95)["acceptable_recall"] >= 0.95
    assert _status(-0.02) == "MATERIAL_REGRESSION"
    assert _status(-0.005) == "SMALL_OR_UNCERTAIN_REGRESSION"

    rows = []
    for subject in ("101", "102", "103"):
        for label in (0, 1, 2):
            probs = np.full(3, 0.05)
            probs[label] = 0.90
            rows.append({"subject_id": subject, "y": label, "p_good": probs[0], "p_medium": probs[1], "p_bad": probs[2]})
    per_subject, bootstrap = _subject_and_bootstrap(pd.DataFrame(rows), repeats=2000)
    assert len(per_subject) == 3
    assert bootstrap["accuracy_ci95"] == [1.0, 1.0]


def test_transfer_recall_uses_independent_audit_specificity() -> None:
    from src.supplemental_transformer_experiments.chapter4_evidence.revision_audit import _transfer_metrics

    rng = np.random.default_rng(20260876)
    result = _transfer_metrics(
        rng.normal(0.0, 1.0, (80, 6)),
        rng.normal(3.0, 1.0, (80, 6)),
        rng.normal(0.2, 1.0, (80, 6)),
        rng.normal(2.5, 1.0, (40, 6)),
    )
    assert result["audit_acceptable_specificity"] >= 0.94
    assert "poor_recall_at_audit_sp95" in result
    assert "poor_recall_at_anchor_sp95" not in result


def test_seta_exact30_uses_fold_coverage_and_full_unique_donors() -> None:
    from src.supplemental_transformer_experiments.chapter4_evidence.seta_native30_full import (
        NATIVE_N,
        cross_audit_config,
        full_data_config,
    )

    fold = cross_audit_config()
    full = full_data_config()
    assert NATIVE_N == 115
    assert (fold.native_min, fold.native_cap, fold.native_donor_min, fold.native_donor_cap) == (115, 115, 1, 2)
    assert (full.native_min, full.native_cap, full.native_donor_min, full.native_donor_cap) == (115, 115, 0, 1)

    root = Path(
        "outputs/transformer/supplemental/chapter4_evidence_frozen_final/revision_v2/seta/smc_exact30_anchor_repair"
    )
    acceptance = json.loads((root / "acceptance.json").read_text(encoding="utf-8"))
    assert acceptance["status"] == "passed"
    assert all(acceptance["checks"].values())
    assert len(list(root.glob("fold*/smc_s*.csv"))) == 6
    assert len(list(root.glob("fold*/random_s*.csv"))) == 6
    assert len(pd.read_csv(root / "audit" / "seta_revision_cross_audit_raw.csv")) == 16
    assert len(pd.read_csv(root / "audit" / "seta_revision_cross_audit_84sqi.csv")) == 16


def test_seta_anchor_only_candidates_and_frozen_support_margin(monkeypatch) -> None:
    from src.supplemental_transformer_experiments.chapter4_evidence import revision

    def fixed_mid_support(signals: np.ndarray, _reference: np.ndarray):
        n = len(signals)
        return (
            np.full(n, 2, dtype=np.int16),
            np.full(n, "mid", dtype=object),
            np.tile(np.arange(12, dtype=np.float32), (n, 1)),
        )

    monkeypatch.setattr(revision.sqi12, "lead_support", fixed_mid_support)
    split = pd.DataFrame({"record_id": ["poor0", "poor1", "acc0", "acc1", "audit0", "audit1"]})
    signals = np.random.default_rng(7).normal(size=(6, 500, 12)).astype(np.float32)
    native, native_x = _rebuild_native(
        split,
        signals,
        np.asarray([0, 1]),
        np.asarray([2, 3]),
        seed=20260876,
    )
    assert native_x.shape == (8, 500, 12)
    assert set(native["source_record_id"]) == {"poor0", "poor1"}
    assert set(native["style_anchor_record_id"]) == {"poor0", "poor1"}
    assert set(native["carrier_record_id"]) <= {"acc0", "acc1"}
    assert native["record_id"].str.contains("anchor_only_v1").all()
    assert native["lead_support_bin"].eq("mid").all()

    duplicate_groups = pd.DataFrame(
        [
            {"candidate_type": "noise_style", "source_record_id": "noise0", "lead_support_bin": "mid"},
            {"candidate_type": "noise_style", "source_record_id": "noise0", "lead_support_bin": "mid"},
            {"candidate_type": "seta_native_morph", "source_record_id": "native0", "lead_support_bin": "mid"},
            {"candidate_type": "seta_native_morph", "source_record_id": "native0", "lead_support_bin": "mid"},
            {"candidate_type": "ptb12_morph", "source_record_id": "ptb0", "ptb_patient_id": 10, "lead_support_bin": "mid"},
            {"candidate_type": "ptb12_morph", "source_record_id": "ptb1", "ptb_patient_id": 10, "lead_support_bin": "mid"},
        ]
    )
    assert _support_unique_capacity(duplicate_groups, "mid") == 3

    quotas = {"subtle": 155, "mid": 49, "severe": 179}
    rows = []
    patient = 0
    for bin_name, quota in quotas.items():
        for _ in range(quota + SUPPORT_CAPACITY_MARGIN):
            rows.append(
                {
                    "record_id": f"ptb{patient}",
                    "source_record_id": f"ptb{patient}",
                    "candidate_type": "ptb12_morph",
                    "ptb_patient_id": patient,
                    "ptb_ecg_id": patient,
                    "lead_support_bin": bin_name,
                }
            )
            patient += 1
    roomy_pool = pd.DataFrame(rows)
    _, _, meta = _expand_fold_pool_for_strict_quotas(
        pd.DataFrame({"record_id": []}),
        np.empty((0, 1, 1), dtype=np.float32),
        np.asarray([], dtype=int),
        np.asarray([], dtype=int),
        roomy_pool,
        np.empty((len(roomy_pool), 1, 1), dtype=np.float32),
        quotas,
        seed=1,
    )
    assert meta["candidate_generation"] == "strict_anchor_only_v1"
    assert meta["support_capacity_margin"] == 32
    assert meta["required_unique_capacity"] == {
        name: quota + 32 for name, quota in quotas.items()
    }


def test_smc_diagnosis_exposes_search_space() -> None:
    from src.supplemental_transformer_experiments.chapter4_evidence.common import Paths
    from src.supplemental_transformer_experiments.chapter4_evidence.revision_report import _smc_space_diagnosis

    root = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final")
    diagnosis = _smc_space_diagnosis(Paths(root), root / "revision_v2" / "seta" / "smc")
    assert len(diagnosis) == 2
    assert diagnosis["severe_unique_capacity"].ge(diagnosis["severe_quota"]).all()
    assert diagnosis["implicit_native_ceiling_pct"].lt(35.0).all()
    assert diagnosis["resampling_events"].eq(0).all()


def test_revision_report_pending_invalid_and_but_audit_figure(tmp_path: Path) -> None:
    from src.supplemental_transformer_experiments.chapter4_evidence.common import (
        Paths,
        ensure_dirs,
        figure_export_path,
    )
    from src.supplemental_transformer_experiments.chapter4_evidence.revision_report import (
        INVALID_DESCENDANT_STATUS,
        _but_audit_figure,
        _but_smc_audit,
        _run_v2_report,
    )

    paths = Paths(tmp_path)
    result = _run_v2_report(paths)
    report = Path(result["report"]).read_text(encoding="utf-8")
    frozen = json.loads(Path(result["results"]).read_text(encoding="utf-8"))
    assert "strict anchor-only Set-A selector/audit is pending" in report
    assert "BUT revised-SMC independent audit is pending" in report
    assert frozen["seta_selector_audit_status"] == "pending"
    assert frozen["but_revised_smc_independent_audit"]["status"] == "pending"

    legacy_validation = (
        tmp_path / "revision_v2" / "but" / "revised_smc" / "audit_lineage_validation" / "input_validation.json"
    )
    legacy_validation.parent.mkdir(parents=True)
    legacy_validation.write_text(json.dumps({"status": INVALID_DESCENDANT_STATUS}), encoding="utf-8")
    result = _run_v2_report(paths)
    report = Path(result["report"]).read_text(encoding="utf-8")
    assert INVALID_DESCENDANT_STATUS in report
    assert "excluded from formal comparison" in report

    audit_root = tmp_path / "revision_v2" / "but" / "revised_smc_anchor_repair" / "audit"
    audit_root.mkdir(parents=True)
    (audit_root / "input_validation.json").write_text(json.dumps({"status": "valid"}), encoding="utf-8")
    (audit_root / "summary.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    filenames = (
        "but_revised_smc_distribution_audit.csv",
        "but_revised_smc_transfer_audit.csv",
        "but_revised_smc_selector_ledger.csv",
        "but_revised_smc_trace_ledger.csv",
    )
    for filename in filenames[:-1]:
        pd.DataFrame({"row": [1]}).to_csv(audit_root / filename, index=False)
    assert _but_smc_audit(paths)["status"] == "pending"
    pd.DataFrame({"row": [1]}).to_csv(audit_root / filenames[-1], index=False)
    assert _but_smc_audit(paths)["status"] == "complete"

    rows = []
    for class_name in ("medium", "bad"):
        for split in ("val", "test"):
            for method_index, construction in enumerate(("native_reference", "random", "smc")):
                for seed in (20260876, 20260877, 20260878):
                    rows.append(
                        {
                            "class_name": class_name,
                            "audit_split": split,
                            "construction": construction,
                            "selection_seed": seed,
                            "c2st_auc_mean": 0.55 + 0.03 * method_index,
                            "rbf_mmd_mean": 0.01 + 0.01 * method_index,
                            "swd_mean": 0.10 + 0.02 * method_index,
                            "delta_mmd_mean": 0.005 + 0.005 * method_index,
                        }
                    )
    ensure_dirs(paths)
    figure = _but_audit_figure(paths, {"status": "complete", "tables": {"distribution": rows}})
    assert figure and figure.exists()
    figure_base = figure.with_suffix("")
    assert figure_export_path(figure_base, "svg").exists()
    assert figure_export_path(figure_base, "pdf").exists()
    assert (paths.source_data / "fig_R4_but_revised_smc_audit.csv").exists()
