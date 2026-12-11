import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.supplemental_transformer_experiments.chapter4_evidence.revision_but import (
    _class_subject_donor_sampler,
    _model,
)
from src.supplemental_transformer_experiments.chapter4_evidence.but_frozen_anchor_models import (
    _passing_gate_seeds,
    _run_summary,
)


def test_class_subject_sampler_accepts_explicit_epoch_budget_without_changing_default() -> None:
    frame = pd.DataFrame(
        {
            "record_id": ["100001", "100001", "generated_1", "200001", "generated_2", "300001"],
            "linked_donor_subject_id": ["100", "100", "100", "200", "200", "300"],
            "v116_candidate_type": ["original_but", "original_but", "but_native_morph", "original_but", "but_native_morph", "original_but"],
        }
    )
    dataset = SimpleNamespace(frame=frame, y=np.asarray([0, 0, 0, 1, 1, 2]))
    assert len(_class_subject_donor_sampler(dataset, 7)) == len(frame)
    assert len(_class_subject_donor_sampler(dataset, 7, 24_930)) == 24_930


def test_gate_keeps_failures_but_selects_first_three_passing_seeds() -> None:
    attempted = [20260876, 20260877, 20260878, 20260879]
    accuracies = dict(zip(attempted, [0.93, 0.929, 0.911, 0.925]))
    assert _passing_gate_seeds(attempted, accuracies)[:3] == [20260876, 20260877, 20260879]


def test_stage_summary_preserves_completed_model_stage(tmp_path) -> None:
    path = tmp_path / "summary.json"
    path.write_text('{"e31":{"seeds":[1,2,3]}}', encoding="utf-8")
    merged = _run_summary(path, "baselines", {"status": "passed"})
    assert merged["e31"]["seeds"] == [1, 2, 3]
    assert merged["stage"] == "baselines"


def test_matched_resnet_and_conformer_use_direct_three_class_outputs() -> None:
    device = torch.device("cpu")
    full, full_meta = _model("class_only", 8, device)
    cnn, cnn_meta = _model("cnn", 8, device)
    plain, plain_meta = _model("plain_cnn", 8, device)
    assert abs(cnn_meta["params"] - full_meta["params"]) / full_meta["params"] <= 0.10
    assert abs(plain_meta["params"] - full_meta["params"]) / full_meta["params"] <= 0.10
    assert full(torch.zeros(1, 8, 256))["logits"].shape == (1, 3)
    assert cnn(torch.zeros(1, 8, 256))["logits"].shape == (1, 3)
    assert plain(torch.zeros(1, 8, 256))["logits"].shape == (1, 3)


def test_clean_report_contains_final_model_tables_without_obsolete_sections() -> None:
    root = Path("outputs/transformer/supplemental/chapter4_evidence_frozen_final")
    report = (root / "reports/chapter4_revision_experiment_report.md").read_text(encoding="utf-8")
    acceptance = json.loads(
        (root / "reports/chapter4_revision_report_acceptance.json").read_text(encoding="utf-8")
    )
    chart_map = json.loads((root / "reports/chapter4_revision_chart_map.json").read_text(encoding="utf-8"))
    if "### Corrected BUT Full E31 schedule diagnostic" in report:
        active = chart_map["active_model_sources"]
        assert report.isascii()
        assert all(
            heading not in report
            for heading in (
                "Post-hoc exploratory Conformer tuning",
                "Second-stage auxiliary-half sensitivity",
                "Plain-CNN diagnostic",
            )
        )
        assert "#### Descriptive ablation appendix" in report
        assert not any(
            f"table_M{number}_" in path
            for path in active.values()
            for number in range(8, 15)
        )
        for table in ("table_M4_but_seed_mean_sd.csv", "table_M5_but_ensemble_confusions.csv"):
            models = pd.read_csv(root / "figures/source_data" / table)["model"]
            assert models.eq("Corrected Full E31").sum() == 1
            assert models.eq("Matched 1D ResNet (paired seeds)").sum() == 1
            assert not models.str.contains("Legacy").any()
        if acceptance["status"] == "passed":
            assert {
                "but_corrected_e31_schedule_validation",
                "but_corrected_e31_schedule_formal",
                "seta_architecture_seed_metrics",
                "seta_architecture_summary",
                "seta_three_model_paired_statistics",
                "seta_four_construction_svm",
                "but_paired_statistics",
                "but_optimizer_sensitivity",
                "but_dropout_sensitivity",
                "seta_posthoc_weighted_ensemble_gate",
                "but_local_noise_raw",
                "but_local_noise_summary",
                "but_local_noise_selection",
                "but_local_noise_examples",
            } <= set(active)
            assert all(acceptance["checks"].values())
            assert set(
                pd.read_csv(root / "figures/source_data/table_M1_seta_models.csv")[
                    "model"
                ]
            ) == {
                "Full E31",
                "Plain CNN",
                "Matched 1D ResNet",
                "Selected-five RBF-SVM",
                "84-SQI LM-MLP",
            }
            assert set(pd.read_csv(root / "figures/source_data/table_M15_but_e31_schedule_validation.csv")) == {
                "role", "candidate", "learning_rate", "epochs", "lr_scheduler", "seed",
                "best_validation_balanced_accuracy", "best_epoch", "selected_for_formal",
                "test_accessed", "checkpoint_sha256", "train_log_sha256",
            }
            assert "ensemble_exact_counts" in pd.read_csv(
                root / "figures/source_data/table_M18_seta_architecture_summary.csv"
            )
            assert len(
                pd.read_csv(root / "figures/source_data/table_M19_seta_paired_statistics.csv")
            ) == 12
            assert len(
                pd.read_csv(root / "figures/source_data/table_M20_seta_four_construction_svm.csv")
            ) == 4
            assert len(
                pd.read_csv(root / "figures/source_data/table_M21_but_paired_statistics.csv")
            ) == 4
            optimizer = pd.read_csv(
                root / "figures/source_data/table_M22_but_optimizer_sensitivity.csv"
            )
            assert len(optimizer) == 1
            assert optimizer.iloc[0]["passes_validation_gate"] in {False, "False"}
            weighted = pd.read_csv(
                root / "figures/source_data/table_M23_seta_weighted_ensemble_gate.csv"
            )
            assert len(weighted) == 1
            assert weighted.iloc[0]["candidate_count"] == 36
            assert weighted.iloc[0]["eligible_to_replace_equal_weight"] in {
                False,
                "False",
            }
            dropout = pd.read_csv(
                root / "figures/source_data/table_M24_but_dropout_sensitivity.csv"
            )
            assert len(dropout) == 1
            assert dropout.iloc[0]["baseline_actual_dropout"] == 0.08
            assert dropout.iloc[0]["candidate_actual_dropout"] == 0.12
            assert dropout.iloc[0]["passes_validation_gate"] in {False, "False"}
            assert chart_map["active_model_figures"] == [
                str(
                    (
                        root
                        / "figures/fig_M19_but_corrected_local_noise_counterfactual.png"
                    ).resolve()
                )
            ]
            frozen = json.loads(
                (root / "reports/chapter4_revision_results.json").read_text(
                    encoding="utf-8"
                )
            )
            assert frozen["seta_remaining_statistics"]["status"] == "passed"
            assert frozen["but_paired_statistics"]["status"] == "passed"
            assert frozen["but_optimizer_sensitivity"]["status"] == "gate_failed"
            assert frozen["but_optimizer_sensitivity"]["current_model_replaced"] is False
            assert frozen["but_dropout_sensitivity"]["status"] == "gate_failed"
            assert frozen["but_dropout_sensitivity"]["current_model_replaced"] is False
            assert frozen["but_corrected_local_noise_counterfactual"]["status"] == "passed"
            assert frozen["seta_posthoc_weighted_ensemble"]["status"] == "gate_failed"
            assert frozen["seta_posthoc_weighted_ensemble"][
                "equal_weight_primary_replaced"
            ] is False
        else:
            assert acceptance["status"] in {
                "pending_corrected_e31_schedule",
                "pending_seta_architecture",
            }
            assert "Pending:" in report
        return
    assert "historical" not in report.lower()
    assert "Matched 1D ResNet" in report and "native_poor_recall" in report
    assert chart_map["active_model_figures"] == []
    assert all("table_M" in path for path in chart_map["active_model_sources"].values())

    tuning_root = root / "revision_v2/but/frozen_anchor_exact30_models/conformer_tuning_v1"
    artifacts = [
        tuning_root / "validation_sweep.json",
        tuning_root / "comparison_summary.json",
        tuning_root / "frozen_checkpoint_manifest.json",
    ]
    tuning_complete = all(path.exists() for path in artifacts) and [
        json.loads(path.read_text(encoding="utf-8")).get("status") for path in artifacts
    ] == ["passed", "passed", "frozen"]
    tuning_keys = {
        "but_conformer_validation_sweep",
        "but_conformer_tuning_seed_metrics",
        "but_conformer_tuning_ensembles",
        "but_conformer_tuning_rescues",
    }
    if tuning_complete:
        comparison = json.loads(artifacts[1].read_text(encoding="utf-8"))
        expected = {20260882, 20260883, 20260884}
        assert "### Post-hoc exploratory Conformer tuning" in report
        assert "Test labels were not used for learning-rate tuning or checkpoint selection" in report
        assert "Matched 1D ResNet (fixed) | 20260882 | 0.000150" in report
        assert "extended_10_to_15_epochs" in report
        assert tuning_keys <= set(chart_map["active_model_sources"])
        assert {int(row["seed"]) for row in comparison["conformer"]["runs"]} == expected
        assert {int(row["seed"]) for row in comparison["resnet_fixed_baseline"]["runs"]} == expected
        assert set(pd.read_csv(root / "figures/source_data/table_M8_but_conformer_validation_sweep.csv")) == {
            "candidate", "learning_rate", "weight_decay", "tuning_seed",
            "best_validation_balanced_accuracy", "best_epoch", "selected",
            "test_accessed_during_selection", "checkpoint_sha256", "train_log_sha256",
        }
        assert set(pd.read_csv(root / "figures/source_data/table_M9_but_conformer_tuning_seed_metrics.csv")) == {
            "model", "seed", "learning_rate", "accuracy", "macro_f1", "balanced_accuracy",
            "good_recall", "medium_recall", "bad_recall", "confusion_matrix",
            "checkpoint_sha256", "prediction_sha256", "best_epoch",
        }
        assert set(pd.read_csv(root / "figures/source_data/table_M10_but_conformer_tuning_ensembles.csv")) == {
            "model", "result_scope", "learning_rate", "accuracy", "macro_f1",
            "balanced_accuracy", "good_recall", "medium_recall", "bad_recall",
            "confusion_matrix",
        }
        assert set(pd.read_csv(root / "figures/source_data/table_M13_but_conformer_tuning_rescues.csv")) == {
            "model", "seed", "validation_only_rescue", "best_epoch", "optimizer_steps",
        }
        auxiliary_artifacts = [
            tuning_root / "auxiliary_half_validation.json",
            tuning_root / "auxiliary_half_checkpoint_manifest.json",
            tuning_root / "auxiliary_half_comparison.json",
        ]
        auxiliary_started = any(path.exists() for path in auxiliary_artifacts)
        auxiliary_complete = all(path.exists() for path in auxiliary_artifacts) and [
            json.loads(path.read_text(encoding="utf-8")).get("status")
            for path in auxiliary_artifacts
        ] == ["passed", "frozen", "passed"]
        auxiliary_keys = {
            "but_auxiliary_half_validation_gate",
            "but_auxiliary_half_seed_ensemble",
        }
        if auxiliary_complete:
            validation = json.loads(auxiliary_artifacts[0].read_text(encoding="utf-8"))
            auxiliary = json.loads(auxiliary_artifacts[2].read_text(encoding="utf-8"))
            assert acceptance["auxiliary_half_status"] == "passed"
            assert "#### Second-stage auxiliary-half sensitivity" in report
            assert "post-test exploratory" in report
            assert "mean medium recall changed by -2.22 points" in report
            assert np.isclose(validation["validation_delta"], 0.0010607401550760676)
            assert {
                int(row["seed"])
                for row in auxiliary["auxiliary_half_conformer"]["runs"]
            } == expected
            assert auxiliary_keys <= set(chart_map["active_model_sources"])
            assert set(pd.read_csv(root / "figures/source_data/table_M11_but_auxiliary_half_validation_gate.csv")) == {
                "scope", "selection_data", "test_evaluated", "seed", "learning_rate",
                "weight_decay", "factor_weight", "local_weight", "artifact_weight",
                "subtype_weight", "frozen_lr_baseline_validation_balanced_accuracy",
                "auxiliary_half_validation_balanced_accuracy", "validation_delta",
                "passes_validation_gate", "best_epoch", "checkpoint_sha256",
                "train_log_sha256",
            }
            assert set(pd.read_csv(root / "figures/source_data/table_M12_but_auxiliary_half_seed_ensemble.csv")) == {
                "model", "result_scope", "seed", "learning_rate", "accuracy", "macro_f1",
                "balanced_accuracy", "good_recall", "medium_recall", "bad_recall",
                "confusion_matrix", "checkpoint_sha256", "prediction_sha256", "best_epoch",
            }
        elif auxiliary_started:
            assert acceptance["status"] == "pending_auxiliary_half"
            assert "#### Second-stage auxiliary-half sensitivity" not in report
            assert not (auxiliary_keys & set(chart_map["active_model_sources"]))
        else:
            assert acceptance["status"] == "passed"

        plain_path = tuning_root / "plain_cnn_comparison.json"
        plain_started = plain_path.exists()
        plain_complete = plain_started and json.loads(
            plain_path.read_text(encoding="utf-8")
        ).get("status") == "passed"
        if plain_complete:
            plain = json.loads(plain_path.read_text(encoding="utf-8"))
            source = pd.read_csv(
                root / "figures/source_data/table_M14_but_plain_cnn_diagnostic.csv"
            )
            assert acceptance["status"] == (
                "pending_auxiliary_half"
                if auxiliary_started and not auxiliary_complete
                else "passed"
            )
            assert acceptance["plain_cnn_status"] == "passed"
            assert "#### Plain-CNN diagnostic" in report
            assert "a difference of +0.036 percentage points" in report
            assert "(+0.487 points)" in report
            assert "but_plain_cnn_diagnostic" in chart_map["active_model_sources"]
            assert {int(row["seed"]) for row in plain["plain_cnn"]["runs"]} == expected
            assert set(source) == {
                "model", "result_scope", "seed", "parameter_count",
                "reference_conformer_parameter_count", "accuracy", "macro_f1",
                "balanced_accuracy", "good_recall", "medium_recall", "bad_recall",
                "confusion_matrix", "checkpoint_sha256", "prediction_sha256", "best_epoch",
            }
            assert set(source["parameter_count"]) == {1083715}
        elif plain_started:
            assert acceptance["status"] == "pending_plain_cnn"
            assert "#### Plain-CNN diagnostic" not in report
            assert "but_plain_cnn_diagnostic" not in chart_map["active_model_sources"]
    elif tuning_root.exists():
        assert acceptance["status"] == "pending_tuning"
        assert "### Post-hoc exploratory Conformer tuning" not in report
        assert not (tuning_keys & set(chart_map["active_model_sources"]))
    else:
        assert acceptance["status"] == "passed"
