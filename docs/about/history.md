Release notes
=============

The CellScanner version is set in `cellscanner/scripts/__init__.py`. It is shown in the GUI title and
by `cellscanner --version`, and it is recorded in the `run_parameters.yml` and
`training_parameters.yml` files of every run, so you can always tell which version produced a result.

Earlier releases are listed on [GitHub](https://github.com/msysbio/CellScanner/tags).


## Unreleased

### Installation

- CellScanner is now a Python package: `pip install -e ".[gui]"` (or `pip install -e .` for the command line
  only, without PyQt5) installs it with the commands `cellscanner` and `cellscanner-gui`; `python -m cellscanner`
  works too. Running `python cellscanner/CellscannerCLI.py` or `python cellscanner/Cellscanner.py` from the
  repository still works.
- Without an output folder, results now go to the folder the CLI is run from, and to `CellScanner_results` in the
  home folder for the GUI, instead of CellScanner's code folder.
- `keras` is pinned below 3.16, which cannot save models with numpy 1.26.
- Docker: the image installs CellScanner as a package; run the CLI in it with `cellscanner -c …`
  (instead of `python CellscannerCLI.py -c …`); the GUI is its default command.

### Fixed

- CLI: training no longer crashes when `gating` is `false` (the training stains were left unset).
- CLI: a species listed in several `directory` entries keeps the files of all of them; before, only the
  last entry's files were used.
- CLI: a `directory` entry whose number of `species_names` differs from its number of files now stops
  with a clear message, instead of silently dropping the extra files or names.

- `requirements.txt` pins `keras` below 3.16 (`>=3.5.0,<3.16`): a fresh installation got Keras 3.16, whose
  `model.save()` fails with numpy 1.26, so training never finished. Existing installations with an earlier
  Keras 3 keep theirs.
- `requirements.txt` pins `pynndescent==0.6.0` and `numba==0.68.0`, which UMAP uses for its nearest-neighbour
  search: unpinned, fresh installations got newer versions that change the embedding, and so the counts,
  with the same seed.
- CLI: reusing a model with uncertainty filtering on and no threshold no longer crashes; the threshold suggested
  when the model was trained (its `training_parameters.yml`) is used.
- Two runs in the same minute no longer share a `Prediction_<date>_<time>` folder, which overwrote files and mixed
  the merged tables.
- CLI on Windows: output redirected to a file no longer stops training on the Keras progress bar.

These issues were found by ZhouXJCDC while preparing the batch-analysis runner proposed in PR #40.

### Added

- CLI: **sample sheets**: a CSV with the columns `file`, `kind` and `species` (`--samples`, or `samples:` in
  `config.yml`) instead of the directory blocks, checked row by row before running.
- CLI: **batch runs** (`--batch samples.csv --group-by …`): one model per group of a sample sheet and per species
  combination of its co-cultures, each in its own folder, with `batch_status.csv`; a failing group does not stop
  the others.
- CLI: `--dry-run` to check the inputs and show what would run, `--set name=value` to change settings
  for one run, and `--output` for the results folder.
- `--predict-blanks` / `predict_blanks`: predict the blank files too, as a control; blank events assigned to
  a species estimate false positives.
- `--only GROUP …` to run or rerun selected groups of a batch.
- A batch analysis tutorial, with example settings, a sample-sheet template and a ready sample sheet for the
  test files in `Testfiles/batch/`.
- With uncertainty filtering, counts without it are also saved (`unfiltered_counts.csv`,
  `merged_unfiltered_counts.csv`), from the same run.
- `config_used.yml` now holds the configuration actually used, including `--set` changes and sample-sheet files.

- **Misclassification correction** (`--correct` / `correction`): the co-cultures' composition corrected with the
  recall rates of reference monocultures predicted with the same model (adjusted classify-and-count), written as
  `corrected_composition.csv` and `recall_matrix.csv` next to the unchanged counts, with warnings when it is unreliable.
  Held-out reference monocultures can be given as `reference_files` or as `reference` rows in a sample sheet.
  Based on the correction developed and validated by ZhouXJCDC.

Sample sheets, batch runs and the batch tutorial are based on the batch-analysis runner and tutorial by ZhouXJCDC (PR #40),
who also corrected the number of nearest neighbours in the CLI tutorial (49, not 50) and a path in `Testfiles/README.md`.


## 2.1.0


### Results change compared to 2.0

- **Gated training used the wrong events.** With gating on, training kept debris and dead events
  instead of live cells. Models trained with gating on 2.0.x should be retrained.
- **Suggested uncertainty threshold.** It is now computed with the natural log (matching the entropy
  used for predictions) and chosen as the most accurate threshold that keeps at least 80% of the
  validation events; the previous search always returned the strictest cut-off.
  The full curve is saved as `model/uncertainty_threshold_curve.csv`.
- **Random seed.** Runs are now reproducible (`seed` in `config.yml`, "Random seed" in the GUI,
  default 42), so results differ from earlier unseeded runs.

### Fixed

- Only one stain (e.g. SYBR green only) can be used for gating, in the GUI and the CLI.
- A gate that does not split a file is a warning instead of an error; gating that removes every
  event of a file still stops the run.
- Extra stains accept `greater_than` / `less_than` as documented (they were treated as `<`).
- The CLI runs without PyQt5 installed.
- CLI: the requested 3D plot axes are used; `0` / `false` settings are respected; `umap_min_dist`
  is read (its `config.yml` entry now uses `value:`).
- Co-culture channels are matched to the ones the model was trained on.
- Prediction counts store `0` instead of empty values; `Blank` is reported as a single count (#29).
- Merged heterogeneity results are aligned by species.
- A class left with fewer than 2 events after nearest-neighbour filtering stops training with a
  clear message (it was silently dropped, or failed with an unclear error).
- `.fcs` files without a `Time` column are no longer skipped in the GUI.
- Training statistics: fold count and best fold were swapped.
- Training messages no longer call monoculture files "probably a blank" when they are not gated.

### Added

- `run_parameters.yml` in each Prediction folder, and `training_parameters.yml` in the model folder,
  recording the settings of each run; the CLI also keeps a copy of its config as `config_used.yml`.
- Version tracking (`cellscanner/scripts/__init__.py`, `--version`, GUI title, docs).
- Installation docs for Windows from the source code and with Docker, and a CLI tutorial.
- `exclude_channels` (CLI) / "Exclude channels from model inputs" (GUI): channels the model does not use
  as inputs, while gating can still use them. Useful for channels whose values the training never sees in
  full, e.g. the dead-cell stain when training is gated on live cells. A note during training suggests it
  when the dead-cell training stain is still a model input.
- A warning when gating is on but only the prediction stains are set, as training then uses all
  monoculture events, including debris and dead cells.
- The `config.yml` template gates the training data with the same stains as the prediction step
  (`FITC-A > 10000`, `PerCP-H > 2000000`) and no longer points `prev_trained_model` to a model that does
  not exist yet.

### Removed

- The Windows `.exe` (PyInstaller) build instructions and the code that supported it;
  on Windows, run CellScanner from the source code or with Docker.

### Docker

- Based on `python:3.12-slim`, matching the tested Python version (the code now needs Python 3.11
  or newer); the image is tagged and labelled with the CellScanner version, runs the CLI as well as
  the GUI, and works as a non-root user.
- `requirements.txt`: fixed the invalid `PyQt5>==5.15.11` specifier that broke `pip install`.
