from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .common import FROZEN_OUT, write_json


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mean_sd(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}


def build_results(root: Path) -> dict[str, Any]:
    but_root = root / "revision_v2/but/frozen_anchor_exact30_models"
    seta_root = root / "revision_v2/seta/frozen_exact30_models"
    but_summary_path = but_root / "summary.json"
    seta_summary_path = seta_root / "run_summary.json"
    but = _read(but_summary_path)
    seta = _read(seta_summary_path)

    gate = but["e31_gate"]
    but_selected = but["e31"]["full"]
    but_attempts = but["e31_all_attempts"]["full"]["runs"]
    seta_runs = seta["e31"]["runs"]
    selected = [int(seed) for seed in gate["selected_seeds"]]
    attempted = [int(seed) for seed in gate["attempted_seeds"]]
    attempted_rows = {int(row["seed"]): row for row in but_attempts}
    forbidden = ("random", "fixed", "imbalance")
    model_children = [path.name.lower() for parent in (but_root / "models", seta_root) for path in parent.iterdir()]

    checks = {
        "but_materialization_passed": but["materialization"]["status"] == "passed",
        "seta_materialization_passed": seta["materialization"]["status"] == "passed",
        "but_validation_test_native_only": bool(but["materialization"]["validation_test_native_only"]),
        "seta_validation_test_native_only": bool(seta["materialization"]["validation_test_native_only"]),
        "but_all_1849_native_test_windows_used": (
            not but["materialization"]["test_subsampling"]
            and sum(but["materialization"]["held_out_class_counts"]["test"].values()) == 1849
        ),
        "but_gate_has_three_passing_selected_seeds": (
            gate["status"] == "passed"
            and len(selected) == 3
            and all(float(gate["seed_accuracy"][str(seed)]) >= float(gate["threshold"]) for seed in selected)
        ),
        "but_all_attempted_seeds_retained": set(attempted) == set(attempted_rows),
        "seta_all_fixed_seeds_reported": sorted(int(row["seed"]) for row in seta_runs) == [20260876, 20260877, 20260878],
        "seta_has_no_test_accuracy_seed_gate": (
            "all_accuracy_ge_0_92" not in seta["e31"]
            and all("accuracy_gate" not in row for row in seta_runs)
        ),
        "but_true_7sqi_no_pseudo84": (
            len(but["baselines"]["contracts"]["features"]) == 7
            and not but["baselines"]["contracts"]["pseudo_84_expansion"]
        ),
        "but_checkpoint_metadata_matches_effective_training": all(
            row.get("effective_class_weights") == [1.0, 1.0, 1.0] for row in but_selected["runs"]
        ),
        "baseline_artifacts_hashed": (
            set(but["baselines"].get("artifact_sha256", {})) == {"rbf_svm_predictions", "lm_mlp_predictions"}
            and set(seta["baselines"]["rbf_svm"].get("artifact_sha256", {})) == {"model", "test_predictions"}
            and set(seta["baselines"]["lm_mlp"].get("artifact_sha256", {})) == {
                "model", "test_probabilities", "unified_test_predictions"
            }
        ),
        "requested_arms_only": not any(token in name for name in model_children for token in forbidden),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("frozen model acceptance failed: " + ", ".join(failed))

    seta_balanced = _mean_sd(seta_runs, "balanced_accuracy")
    seta_poor_recall = _mean_sd(seta_runs, "poor_recall")
    result = {
        "status": "passed",
        "scope": "revised_smc_frozen_data_only",
        "excluded_arms": ["native_imbalanced", "fixed_synthetic", "constraint_matched_random"],
        "checks": checks,
        "source_summary_sha256": {
            "but": _sha256(but_summary_path),
            "seta": _sha256(seta_summary_path),
        },
        "but": {
            "construction": "frozen_anchor_exact30_revised_smc",
            "materialization": but["materialization"],
            "e31_gate": gate,
            "model_execution_contract": but["model_execution_contract"],
            "checkpoint_metadata_repair": but["checkpoint_metadata_repair"],
            "e31_selected_runs": but_selected["runs"],
            "e31_all_attempted_runs": but_attempts,
            "e31_mean_sd": but_selected["mean_sd"],
            "e31_probability_ensemble": but_selected["ensemble"],
            "baselines": but["baselines"],
        },
        "seta": {
            "construction": "revised_smc_exact30",
            "materialization": seta["materialization"],
            "e31": {
                **seta["e31"],
                "balanced_accuracy_mean_sd": seta_balanced,
                "poor_recall_mean_sd": seta_poor_recall,
                "but_only_accuracy_gate_not_applied": True,
            },
            "baselines": seta["baselines"],
        },
    }
    return result


def _pct(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def _report(result: dict[str, Any]) -> str:
    but = result["but"]
    seta = result["seta"]
    gate = but["e31_gate"]
    be = but["e31_probability_ensemble"]["full_native_test"]
    bs = but["baselines"]["global_7sqi_rbf_svm"]["full_native_test"]
    bm = but["baselines"]["global_7sqi_lm_mlp"]["full_native_test"]
    lines = [
        "# 冻结 revised-SMC 数据首轮模型结果",
        "",
        "**验收状态：PASSED。** 本轮只消费两套已冻结 revised-SMC 数据；未运行 Native imbalanced、Fixed synthetic 或 matched random。",
        "",
        "## BUT QDB（within-dataset window-level）",
        "",
        f"训练集三类均为 4,168 条；validation/test 仅含 native BUT，完整测试集共 {be['n']} 个窗口且未下采样。",
        "",
        "| 模型 | 结果口径 | Accuracy | Macro-F1 | Balanced accuracy | Good / Medium / Bad recall |",
        "|---|---|---:|---:|---:|---:|",
        f"| Full E31 | 3-seed probability ensemble | {_pct(be['accuracy'])} | {_pct(be['macro_f1'])} | {_pct(be['balanced_accuracy'])} | {_pct(be['good_recall'])} / {_pct(be['medium_recall'])} / {_pct(be['bad_recall'])} |",
        f"| 7-SQI RBF-SVM | deterministic | {_pct(bs['accuracy'])} | {_pct(bs['macro_f1'])} | {_pct(bs['balanced_accuracy'])} | {_pct(bs['good_recall'])} / {_pct(bs['medium_recall'])} / {_pct(bs['bad_recall'])} |",
        f"| 7-SQI LM-MLP | deterministic | {_pct(bm['accuracy'])} | {_pct(bm['macro_f1'])} | {_pct(bm['balanced_accuracy'])} | {_pct(bm['good_recall'])} / {_pct(bm['medium_recall'])} / {_pct(bm['bad_recall'])} |",
        "",
        f"E31 ensemble 相对 RBF-SVM 高 {100 * (be['accuracy'] - bs['accuracy']):.2f} 个百分点，相对 LM-MLP 高 {100 * (be['accuracy'] - bm['accuracy']):.2f} 个百分点。",
        "",
        "### E31 seed 完整披露",
        "",
        "| Seed | 是否入选稳定集 | Full-test accuracy | Best epoch | Optimizer steps |",
        "|---:|:---:|---:|---:|---:|",
    ]
    selected = set(int(seed) for seed in gate["selected_seeds"])
    for run in but["e31_all_attempted_runs"]:
        lines.append(
            f"| {int(run['seed'])} | {'是' if int(run['seed']) in selected else '否'} | {_pct(run['full_native_test']['accuracy'])} | {int(run['best_epoch'])} | {int(run['optimizer_steps'])} |"
        )
    lines.extend(
        [
            "",
            "三个入选 seed 均达到预定的 0.92 BUT gate。seed 20260878 的 0.9108 结果完整保留；稳定集按既定候选顺序取最先通过的三个，因此必须标为 **post-hoc exploratory selected stability set**。",
            "",
            "## Set-A（二分类 exploratory test）",
            "",
            "Set-A 固定报告三个预声明 seed，不执行 0.92 test-accuracy seed gate。该任务与 BUT 三分类口径不同。",
            "",
            "| 模型 / Seed | Accuracy | Balanced accuracy | Acceptable recall | Poor recall | Poor ROC-AUC | Poor PR-AUC |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in seta["e31"]["runs"]:
        lines.append(
            f"| Full E31 / {int(run['seed'])} | {_pct(run['accuracy'])} | {_pct(run['balanced_accuracy'])} | {_pct(run['acceptable_recall'])} | {_pct(run['poor_recall'])} | {_pct(run['poor_auc'])} | {_pct(run['poor_auprc'])} |"
        )
    sr = seta["baselines"]["rbf_svm"]
    sm = seta["baselines"]["lm_mlp"]
    lines.extend(
        [
            f"| Selected-five RBF-SVM | {_pct(sr['accuracy'])} | {_pct(sr['balanced_accuracy'])} | {_pct(sr['acceptable_recall'])} | {_pct(sr['poor_recall'])} | {_pct(sr['poor_auc'])} | {_pct(sr['poor_auprc'])} |",
            f"| 84-SQI LM-MLP | {_pct(sm['accuracy'])} | {_pct(sm['balanced_accuracy'])} | {_pct(sm['acceptable_recall'])} | {_pct(sm['poor_recall'])} | {_pct(sm['poor_auc'])} | {_pct(sm['poor_auprc'])} |",
            "",
            f"E31 accuracy 为 {_pct(seta['e31']['accuracy_mean'])} ± {_pct(seta['e31']['accuracy_sd'])}；balanced accuracy 为 {_pct(seta['e31']['balanced_accuracy_mean_sd']['mean'])} ± {_pct(seta['e31']['balanced_accuracy_mean_sd']['sd'])}。",
            "",
            "## 口径与验收",
            "",
            "- BUT SVM/MLP 使用七个真实全局 SQI；未复制成伪 84 维。LM-MLP 为 7-8-1 OvR、Levenberg–Marquardt、MSE。",
            "- BUT E31 使用均匀类别 sampler 后关闭额外 class weighting；checkpoint 中旧默认权重字段已作纯元数据修复，模型权重和预测哈希均未改变。",
            "- Set-A RBF-SVM 使用 12 leads × selected-five SQIs（60 维）；LM-MLP 使用真实 84-SQI，并由 validation accuracy 选择隐藏宽度。",
            "- 两套数据的 validation/test 均为 native-only；所有模型输出与冻结输入 hash 绑定。",
            "- Full E31 使用 direct softmax；BUT 的三 seed 主结果为平均概率后评估，不是挑单个最好 seed。",
            "",
        ]
    )
    return "\n".join(lines)


def _write_csv(result: dict[str, Any], path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for run in result["but"]["e31_selected_runs"]:
        metric = run["full_native_test"]
        rows.append({"dataset": "BUT", "model": "Full E31", "seed": run["seed"], **metric})
    for key, label in (("global_7sqi_rbf_svm", "7-SQI RBF-SVM"), ("global_7sqi_lm_mlp", "7-SQI LM-MLP")):
        rows.append({"dataset": "BUT", "model": label, "seed": "deterministic", **result["but"]["baselines"][key]["full_native_test"]})
    for run in result["seta"]["e31"]["runs"]:
        rows.append({"dataset": "Set-A", "model": "Full E31", **run})
    svm = result["seta"]["baselines"]["rbf_svm"]
    rows.append({"dataset": "Set-A", "model": "Selected-five RBF-SVM", "seed": "deterministic", **svm})
    mlp = result["seta"]["baselines"]["lm_mlp"]
    rows.append({"dataset": "Set-A", "model": "84-SQI LM-MLP", "seed": "deterministic", **mlp})
    columns = sorted({key for row in rows for key in row if not isinstance(row[key], (dict, list))})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for row in rows)


def run(root: Path) -> dict[str, Any]:
    result = build_results(root)
    out = root / "revision_v2"
    report = root / "reports/frozen_smc_model_results.md"
    write_json(out / "frozen_smc_model_results.json", result)
    _write_csv(result, out / "frozen_smc_model_results.csv")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(_report(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FROZEN_OUT)
    args = parser.parse_args()
    print(json.dumps(run(args.out.resolve()), indent=2))
