# Chapter 4 working files

The main research entry points live under
[`src/supplemental_transformer_experiments/chapter4_evidence/`](../../src/supplemental_transformer_experiments/chapter4_evidence/).
This directory preserves the separate local revision work and its evidence
notes. The [submitted report](../../Report/Report.pdf) establishes the results
used in the thesis. The notes describe additional protocols and hypotheses.

| Location | Purpose |
|---|---|
| [source/](source/) | Revision, ablation, figure, schematic, and animation scripts |
| [tests/](tests/) | Tests written for those scripts and frozen run outputs |
| [stashed-source.patch](stashed-source.patch) | Six edited source files from the July 2026 stash |
| [local-figure-edits.patch](local-figure-edits.patch) | The later working edits to common figure helpers and renderers |
| [notes/](notes/) | Construction, evaluation, and later diagnostic notes |
| [diagrams/netron/](diagrams/netron/) | ONNX graphs and rendered Set-A and BUT architecture views |

## Recreate a working tree

Use a separate checkout based on commit `46de2b7`. Copy the Python files
from `source/` into `src/supplemental_transformer_experiments/chapter4_evidence/`
and from `tests/` into the project `tests/`. The archived scripts use the
original package path for relative imports.

Run `git apply --check` against the source patch you need before applying it.
The stashed patch was saved against `d7ccd17`, and its source hunks also
apply to `46de2b7`. The later figure patch shares hunks with the stashed
version in `common.py` and `figures.py`. Apply the later patch to the base
when recreating local figure work, or compare those hunks when combining the
revisions. Some tests import the stashed Set-A functions, and others read
the frozen run outputs.

## Evidence paths

- The frozen figure and revision scripts expect
  `outputs/transformer/supplemental/chapter4_evidence_frozen_final/`.
- v116/E31 work uses `outputs/transformer/v116_e31/`. The historical native
  region atlas and BUT and PTB-XL support caches can be restored under its
  `analysis/good_medium_geometry_repair/` directory.
- The classical scripts read `outputs/sqi_paper_aligned/` and the raw-data
  layout in [the data guide](../../DATA_AVAILABILITY.md). The personal backup
  preserves those paths and the original local archives. Check
  `historical_support_exact` in the audit before claiming exact replay.
- Original figures from record-level audits, split atlases, per-window
  predictions, and derived waveforms follow the offline data recovery path.
