# Project archive

The software, tests, Docker definitions, CI, and website are all in this
repository. Commit [`396ee6c`][submission] identifies the GitHub copy of the
submitted report and executive summary. Earlier revisions remain available
through the Git history.

| Material | Location |
|---|---|
| Native inference and Docker | [Quick start](../docs/quickstart.md), [container guide](../docker/inference/README.md), [model catalogue](../docs/models.md) |
| Experiments and clean checkout controller | [Reproduction guide](../REPRODUCIBILITY.md), [controller](../reproduce/README.md), [expected outputs](../reproduce/expected_outputs.json) |
| Chapter 4 working code, figure utilities, and tests | [Chapter 4 archive](chapter4/README.md) |
| Historical architecture and results notes | [Conformer architecture](chapter4/CONFORMER_ALGORITHM.md), [Chapter 4 notes](chapter4/notes/), [classical and waveform reports](benchmark-notes/), [earlier benchmarks](earlier-benchmarks/) |
| PTB-XL and Uformer research presentations | [Presentations and build scripts](presentations/README.md) |
| Historical model artifacts | [Research archive release][release] |
| Thesis source and figure exports | [Private LaTeX repository][latex] |

## Restore the code

```sh
git clone https://github.com/Sanssssssssssssssss/ecg_sqi_fusion.git
cd ecg_sqi_fusion
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -e ".[test,docs]"
python -m pytest -q tests
python -m src.ecg_sqi_inference verify-bundles
mkdocs build --strict
```

Python 3.11 is the CI reference. The archived Windows environment was Python
3.10.0 with PyTorch 2.5.1+cu121, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3,
scikit-learn 1.7.2, WFDB 4.3.1, and wfdb-qrs-kit 0.1.0. See the
[environment inventory](environment-windows.txt) for the tested versions and
[the detector guide](../docs/wfdb_qrs_kit.md) for external executables.
Docker definitions and dependency files supply the runtime on a new machine.

## Earlier Git revisions

The original local tag names map to the commits below. Some early commits
contain old experiment artifacts. Use the current tree for a data-free
checkout, or pass `--depth=1` to limit the initial download to that tree.

| Local tag | Commit |
|---|---|
| `runnable-node-2026-05-07` | [`d489a17`](https://github.com/Sanssssssssssssssss/ecg_sqi_fusion/commit/d489a1769173b3569f3a684408ae2fe3fe120a71) |
| `pre-transformer-data-rework-2026-05-10` | [`7011e25`](https://github.com/Sanssssssssssssssss/ecg_sqi_fusion/commit/7011e25c14da081a84ee84f385bab7f32c888c02) |
| `pre-e6b-balanced-2026-05-11` | [`c147d7a`](https://github.com/Sanssssssssssssssss/ecg_sqi_fusion/commit/c147d7a55162f806bf2dc74ccd196acf8d0f09f1) |
| `data-v1.0` | [`9a185d7`](https://github.com/Sanssssssssssssssss/ecg_sqi_fusion/commit/9a185d7c4cc73f132f900d54e9eb00a900f71dc7) |

## Restore data and research artifacts

The [data guide](../docs/data_availability.md) lists the upstream datasets.
The exact v116 replay requires the historical support artifacts described in
the [reproduction guide](../docs/reproduction.md). A personal offline copy
preserves the original `data/`, `outputs/`, local experiment archives,
environments, repository metadata, and uncommitted source.
See [Chapter 4](chapter4/README.md) for the paths needed for replay.

The [research archive release][release] contains the historical model files.
Download the archives and `SHA256SUMS.txt` to verify them. To use a checkpoint
with an archived script, extract the relevant ZIP from the ECG checkout root
to restore its original relative path. `model-files.csv` lists those paths,
files, sizes, and SHA-256 digests.

[submission]: https://github.com/Sanssssssssssssssss/ecg_sqi_fusion/commit/396ee6cf19777cf295cc50f028e1be3b579b9298
[release]: https://github.com/Sanssssssssssssssss/ecg_sqi_fusion/releases/tag/research-archive-2026-12-12
[latex]: https://github.com/Sanssssssssssssssss/latexforecg
