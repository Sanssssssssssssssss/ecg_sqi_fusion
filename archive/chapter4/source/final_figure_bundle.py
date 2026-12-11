from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from .common import FROZEN_OUT, figure_export_path


FIGURES = {
    "D3": "fig_D3_seta_ours_vs_paper_em_ma_distribution",
    "D4": "fig_D4_but_medium_bad_gapfill_distribution",
    "M1": "fig_M1_seta_model_performance",
    "M20": "fig_M20_seta_roc_pr_curves",
    "M2": "fig_M2_but_model_comparison",
    "M3": "fig_M3_but_good_medium_boundary_audit",
    "M4": "fig_M4_but_mlp_error_conformer_correct_examples",
    "M19": "fig_M19_but_corrected_local_noise_counterfactual",
}
FORMATS = ("png", "svg", "pdf", "tiff")
TABLE_ROWS = {8: 4, 9: 4, 10: 5, 11: 7}
FORBIDDEN_VISIBLE_LABELS = (
    "E31",
    "smc_gapfill",
    "fixed_synthetic",
    "quota_draw",
    "native_imbalanced",
    "synthesis",
    "original BUT",
    "original acceptable",
    "original unacceptable",
    "Revised SMC",
    "revised SMC",
    "revised-SMC",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _manifest_paths(root: Path) -> dict[str, Path]:
    source = root / "figures" / "source_data"
    return {
        "D3": source / "fig_D3_seta_ours_vs_paper_em_ma_distribution_manifest.json",
        "D4": source / "fig_D4_but_medium_bad_gapfill_distribution_input_manifest.json",
        "M1": source / "fig_M1_seta_model_performance_manifest.json",
        "M20": source / "fig_M20_seta_roc_pr_curves_manifest.json",
        "M2": source / "fig_M2_but_model_comparison_input_manifest.json",
        "M3": source / "fig_M3_but_good_medium_boundary_audit_input_manifest.json",
        "M4": source / "fig_M4_but_mlp_error_conformer_correct_examples_input_manifest.json",
        "M19": root / "revision_v2" / "but" / "corrected_local_noise_counterfactual" / "corrected_local_noise_hash_manifest.json",
    }


def _listed_output_hashes_valid(manifest: dict[str, Any]) -> bool:
    outputs = manifest.get("outputs", {})
    if isinstance(outputs, list):
        entries = ((Path(row["path"]), row["sha256"]) for row in outputs)
    elif isinstance(outputs, dict):
        entries = ((Path(path), digest) for path, digest in outputs.items())
    else:
        return False
    found = False
    for path, expected in entries:
        found = True
        if not path.exists() or _sha256(path) != expected:
            return False
    return found


def _confusion_total(value: str) -> int:
    matrix = json.loads(value)
    return int(sum(sum(int(cell) for cell in row) for row in matrix))


def _visible_svg_text(path: Path) -> str:
    root = ET.parse(path).getroot()
    return " ".join(
        "".join(element.itertext())
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "text"
    )


def _table_contract(root: Path) -> dict[str, Any]:
    source = root / "figures" / "source_data"
    paths = {
        8: source / "table_8_seta_construction_audit.csv",
        9: source / "table_9_but_distribution_audit.csv",
        10: source / "table_10_seta_model_comparison.csv",
        11: source / "table_11_but_model_comparison.csv",
    }
    frames = {number: pd.read_csv(path) for number, path in paths.items()}
    row_counts = {number: len(frame) for number, frame in frames.items()}
    table10, table11 = frames[10], frames[11]
    seta_n = [_confusion_total(value) for value in table10["exact_counts"].astype(str)]
    but_n = [_confusion_total(value) for value in table11["confusion_counts"].astype(str)]
    table10_sd = [column for column in table10 if column.endswith("_seed_sd")]
    table11_sd = [column for column in table11 if column.endswith("_between_seed_sd")]
    deterministic10 = table10["result_scope"].astype(str).eq("deterministic")
    deterministic11 = table11["deterministic"].astype(str).str.lower().eq("true")
    target_status = table11.set_index("model").loc[["Class-only Conformer", "Raw-only Conformer"], "source_status"].astype(str).to_dict()
    checks = {
        "table_row_counts": row_counts == TABLE_ROWS,
        "seta_n_149": seta_n == [149] * len(table10),
        "but_n_1849": table11["n_test"].astype(int).eq(1849).all() and but_n == [1849] * len(table11),
        "no_deterministic_fake_sd": table10.loc[deterministic10, table10_sd].isna().all().all() and table11.loc[deterministic11, table11_sd].isna().all().all(),
        "table11_ablation_seed_aligned": all(value == "seed_aligned" for value in target_status.values()),
    }
    return {
        "paths": {str(number): str(path.resolve()) for number, path in paths.items()},
        "hashes": {str(number): _sha256(path) for number, path in paths.items()},
        "row_counts": row_counts,
        "seta_confusion_totals": seta_n,
        "but_confusion_totals": but_n,
        "table11_target_status": target_status,
        "checks": {key: bool(value) for key, value in checks.items()},
    }


def validate(root: Path = FROZEN_OUT, *, allow_pending: bool = False) -> dict[str, Any]:
    figures = root / "figures"
    figure_details: dict[str, Any] = {}
    for figure_id, base in FIGURES.items():
        files = {fmt: figure_export_path(figures / base, fmt) for fmt in FORMATS}
        present = all(path.exists() and path.stat().st_size > 1000 for path in files.values())
        svg_text = files["svg"].read_text(encoding="utf-8") if present else ""
        svg_editable = present and "<text" in svg_text
        visible_svg_text = _visible_svg_text(files["svg"]) if present else ""
        png_dpi: tuple[float, float] | None = None
        tiff_dpi: tuple[float, float] | None = None
        if present:
            with Image.open(files["png"]) as image:
                raw_dpi = image.info.get("dpi")
                if raw_dpi:
                    png_dpi = (float(raw_dpi[0]), float(raw_dpi[1]))
            with Image.open(files["tiff"]) as image:
                raw_dpi = image.info.get("dpi")
                if raw_dpi:
                    tiff_dpi = (float(raw_dpi[0]), float(raw_dpi[1]))
        png_300 = png_dpi is not None and all(299.0 <= value <= 301.0 for value in png_dpi)
        tiff_600 = tiff_dpi is not None and min(tiff_dpi) >= 599.0
        figure_details[figure_id] = {
            "base": base,
            "files": {
                fmt: {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size}
                for fmt, path in files.items()
                if path.exists()
            },
            "formats_present": present,
            "editable_svg_text": svg_editable,
            "contains_internal_e31_label": "E31" in visible_svg_text,
            "png_dpi": list(png_dpi) if png_dpi else None,
            "png_300dpi": png_300,
            "tiff_dpi": list(tiff_dpi) if tiff_dpi else None,
            "tiff_600dpi": tiff_600,
        }

    all_svg_label_offenders = {
        path.name: [token for token in FORBIDDEN_VISIBLE_LABELS if token in _visible_svg_text(path)]
        for path in sorted((figures / "svg").glob("*.svg"))
    }
    all_svg_label_offenders = {name: tokens for name, tokens in all_svg_label_offenders.items() if tokens}

    manifest_details: dict[str, Any] = {}
    for figure_id, path in _manifest_paths(root).items():
        exists = path.exists()
        manifest = json.loads(path.read_text(encoding="utf-8")) if exists else {}
        manifest_details[figure_id] = {
            "path": str(path.resolve()),
            "sha256": _sha256(path) if exists else None,
            "exists": exists,
            "listed_output_hashes_valid": exists and _listed_output_hashes_valid(manifest),
        }

    tables = _table_contract(root)
    checks = {
        "eight_figure_bases": len(figure_details) == 8,
        "all_32_exports_present": all(value["formats_present"] for value in figure_details.values()),
        "all_svg_text_editable": all(value["editable_svg_text"] for value in figure_details.values()),
        "all_public_model_names": all(not value["contains_internal_e31_label"] for value in figure_details.values()),
        "all_exported_svg_public_labels": not all_svg_label_offenders,
        "all_png_300dpi": all(value["png_300dpi"] for value in figure_details.values()),
        "all_tiff_600dpi": all(value["tiff_600dpi"] for value in figure_details.values()),
        "all_individual_manifests_linked": all(value["exists"] for value in manifest_details.values()),
        "all_individual_manifest_outputs_hash_valid": all(value["listed_output_hashes_valid"] for value in manifest_details.values()),
        **tables["checks"],
    }
    checks = {key: bool(value) for key, value in checks.items()}
    pending = []
    if not checks["table11_ablation_seed_aligned"]:
        pending.append("Table 11 Class-only Conformer and Raw-only Conformer must use source_status=seed_aligned")
    hard_failures = [key for key, passed in checks.items() if not passed and key != "table11_ablation_seed_aligned"]
    strict_failure = hard_failures or (pending and not allow_pending)
    status = "failed" if strict_failure else ("preflight_pending" if pending else "passed")
    result = {
        "status": status,
        "mode": "preflight" if allow_pending else "strict",
        "allow_pending": allow_pending,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "figure_bases": figure_details,
        "all_svg_label_offenders": all_svg_label_offenders,
        "individual_figure_manifests": manifest_details,
        "tables": tables,
        "checks": checks,
        "pending": pending,
        "hard_failures": hard_failures,
    }
    _atomic_json(root / "figures" / "source_data" / "active_figure_manifest.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FROZEN_OUT)
    parser.add_argument("--allow-pending", action="store_true", help="preflight only; does not relax figure, hash, n, or SD checks")
    args = parser.parse_args()
    result = validate(args.out, allow_pending=args.allow_pending)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] in {"passed", "preflight_pending"} else 1)
