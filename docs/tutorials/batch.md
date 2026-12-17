
Batch analysis with a sample sheet
============

## Introduction

A [command line](./cli.md) run trains one model on one set of monocultures and blanks, and predicts co-cultures with it.
An experiment often has many such combinations: several species mixes, inoculation conditions and time points,
each with its own references. A **batch run** analyses all of them from a single **sample sheet**,
a CSV file with one row per `.fcs` file:

1. It splits the co-cultures into **groups**, by the columns you choose (e.g. time point and condition)
   and by their combination of species.
2. For each group, it trains one model on the matching monocultures and blanks and predicts all co-culture replicates
   of that group, in a folder of its own.
3. It runs the groups one after the other, records which ones finished, and continues when one fails.

Before anything is trained, the sheet is checked: missing files, incomplete or invalid labels, co-cultures without
matching monocultures or blanks, and rows listed twice are reported, together with the groups that will be run.

This tutorial is based on the batch-analysis runner and tutorial contributed by ZhouXJCDC.

### What you need

- CellScanner, installed as described in [Installation](./install.md), with its `cellscanner` conda environment.
- From the repository's `Testfiles/batch` folder:

| File | Purpose |
|---|---|
| `settings.yml` | the analysis settings used for every group: the GUI defaults, with uncertainty filtering on, gating off, and the blanks predicted as a control |
| `samples_template.csv` | an example of a completed sample sheet |

The commands below are written for a terminal on Linux or macOS, or the **Anaconda Prompt** on Windows,
run from the root folder of the CellScanner repository with the environment activated:

```bash
conda activate cellscanner
python cellscanner/CellscannerCLI.py --version
```

On Windows, write paths with `\` (e.g. `cellscanner\CellscannerCLI.py`).


## Prepare your data and settings

Keep each experiment in its own folder, e.g. `experiments/experiment01/`, with a `data` folder for its `.fcs` files.
Copy into `data` the **monocultures** of every species and condition, the **co-cultures** and the **blanks** (cell-free medium);
subfolders are fine. Copy `settings.yml` and `samples_template.csv` from `Testfiles/batch` next to it.

Files that are predicted together must have different file names, even in different subfolders,
because CellScanner names its outputs after the file name: the check stops with an error otherwise.


## Create the sample sheet

Start from `samples_template.csv`, or from a new table with these columns, and add one row per `.fcs` file.
Open it in Excel if you like: if everything appears in one column, use **Data > Text to Columns > Delimited > Comma**,
and save it as **CSV UTF-8 (comma delimited)**. Sheets that Excel saves with semicolons are read too.

| Column | What to enter |
|---|---|
| `file` | path of the `.fcs` file; a relative path starts from the folder of the sample sheet |
| `kind` | `mono` (monoculture), `coculture`, `blank`, or `skip` to leave the file out |
| `species` | one species for a monoculture; the species of a co-culture separated by `+`, e.g. `A+B`; empty for a blank |
| `timepoint`, `condition`, … | any columns you want to group by, e.g. `T0`, `T24` and `C1`, `C2`. Use `*` for a blank (or monoculture) that serves all groups |
| `notes` and other columns | optional: what a condition means, where a blank comes from; they are kept but not used |

Only `file`, `kind` and `species` are required; you name and choose the grouping columns.
`B+A` is the same combination as `A+B`. Labels must match exactly, including upper and lower case.

A completed sheet looks like this (`samples_template.csv` has the same example for two conditions):

```text
file,timepoint,kind,species,condition,notes
data/blank_1.fcs,T0,blank,,*,
data/A_C1_1.fcs,T0,mono,A,C1,
data/B_C1_1.fcs,T0,mono,B,C1,
data/AB_C1_1.fcs,T0,coculture,A+B,C1,
data/AB_C1_2.fcs,T0,coculture,A+B,C1,
```

### How the groups are formed

With `--group-by timepoint condition`, every distinct **time point + condition + species combination** of the co-cultures is one group, with one model:

- the model of an `A+B` group is trained on all `A` and `B` monocultures with the same time point and condition,
  and an `A+B+C` group on those of `A`, `B` and `C`; all replicates are used;
- the blanks of a group are those with the same time point and condition, or `*` in those columns;
- all co-culture replicates of the group are predicted with its model, and, with `predict_blanks` on (as in `settings.yml`), its blanks too.

Each file contributes up to `umap_events` events (1000 by default) to the training,
so a species with more monoculture replicates contributes more events.
Do not list copies of the same measurement: they repeat the same events and bias the nearest-neighbour filtering.
Check that monocultures, co-cultures and blanks were stained and measured with comparable cytometer settings:
the check looks at the labels, not at the measurements.

To use a blank from another time point, e.g. a T24 blank for T48, list it with `timepoint` `T48` and note its origin in `notes`.
Compare the medium, staining, acquisition settings and background of both time points first.


## Check the sample sheet

```bash
python cellscanner/CellscannerCLI.py -c experiments/experiment01/settings.yml \
    --batch experiments/experiment01/samples.csv --group-by timepoint condition --dry-run
```

This checks the sheet and lists the groups with their number of files. It trains nothing.
For the repository's test files (see *Try it on the test files* below) it prints:

```text
1 group(s) from Testfiles/batch/samples_test48.csv, grouped by timepoint, condition
  T48__C1__BH+BT+FP+RI: 4 monocultures, 1 co-cultures, 1 blanks
Dry run: nothing was trained. Remove --dry-run to run the batch.
```

Compare the groups and counts with your plate layout. A group's name, such as `T48__C1__BH+BT+FP+RI`,
is what you use to rerun only that group (see *Rerun selected groups* below).


## Run the analysis

Remove `--dry-run` and give a results folder:

```bash
python cellscanner/CellscannerCLI.py -c experiments/experiment01/settings.yml \
    --batch experiments/experiment01/samples.csv --group-by timepoint condition \
    --output experiments/experiment01/results
```

The sheet is checked again, then each group is trained and predicted in turn, with its name printed as `=== group ===`;
training a group takes a few minutes. When a group fails, the error is shown and the run continues with the next group.

With uncertainty filtering (on in `settings.yml`), events the model cannot assign with confidence are counted as `Unknown`,
with the cutoff chosen during training (see *Prediction settings* in the [CLI tutorial](./cli.md)).
The counts without this filtering are saved too, from the same run.


## Results

Every run creates a new folder `Batch_<date>_<time>` in the results folder, printed at the start, with one subfolder per group:

```text
results/Batch_2026-12-17_12-53-00/
├── batch_status.csv
├── samples_used.csv
└── T48__C1__BH+BT+FP+RI/
    ├── config.yml
    ├── model/
    │   ├── trained_model.keras, scaler.pkl, label_encoder.pkl
    │   ├── model_statistics.csv, uncertainty_threshold_curve.csv
    │   ├── umap_Before_filtering.html, umap_After_filtering.html
    │   └── training_parameters.yml
    └── Prediction_17-12-2026_12-55/
        ├── merged_prediction_counts.csv, merged_unfiltered_counts.csv
        ├── coculture1_48h_100_prediction_counts.csv (and _unfiltered_counts.csv, _raw_predictions.csv, a 3D plot)
        ├── control_RCM_48h_100_prediction_counts.csv (the blank, predicted as a control)
        ├── heterogeneity_results/, uncertainty_counts/
        └── run_parameters.yml, config_used.yml
```

| File | What it tells you |
|---|---|
| `batch_status.csv` | one row per group: `finished` or `failed`, with the error |
| `samples_used.csv` | a copy of the sample sheet used in this run |
| `<group>/config.yml` | the configuration of the group: its files and all settings |
| `<group>/error.log` | for a failed group: the full error |
| `<group>/model/` | the trained model and its quality: `model_statistics.csv` (confusion matrix, precision, recall, suggested uncertainty threshold) and `umap_After_filtering.html`, see *Output* in the [CLI tutorial](./cli.md) |
| `<group>/Prediction_<date>/merged_prediction_counts.csv` | the counts per class for every predicted file of the group |
| `<group>/Prediction_<date>/merged_unfiltered_counts.csv` | the same without uncertainty filtering |

`merged_prediction_counts.csv` has one column per predicted file. The group's **blanks are predicted too** and have their own column:
they show how much of the medium background is classified as cells. They are not an independent test,
because the same blank files were used to train the model. Leave their columns out when you compute species proportions.
For the test files:

```text
,coculture1_48h_100,control_RCM_48h_100
Blank,8120,10100
RI,27785,43
BT,2382,76
BH,352,22
FP,295,255
Unknown,11066,649
```

Here 91% of the blank's events are classified as `Blank`, and 22% of the co-culture's events are `Unknown`.

Before you use the counts, look at the confusion matrix, the number of training events kept per class
(`Entries kept per class after NN filtering`, printed during the run),
the predictions of the blanks and the share of `Unknown` events.
Report the share of `Unknown` events together with the proportions, and say whether the proportions include `Blank` and `Unknown`.


## Settings

All groups use the settings file given with `-c`:

| Setting | In `settings.yml` |
|---|---|
| uncertainty filtering | on, cutoff chosen during training (`filter_out_uncertain`) |
| blank / non-blank neighbour thresholds | 20 / 25 of the 49 nearest neighbours (`nn_blank`, `nn_non_blank`) |
| line gating | off (`gating`) |
| blanks predicted as a control | on (`predict_blanks`) |
| events sampled per file | 1000 (`umap_events`) |
| UMAP neighbours, minimum distance | 50, 0.0 |
| scaling constant | 150 |
| folds, epochs, batch size, early stopping patience | 0, 50, 32, 10 |
| random seed | 42 |
| channels left out of the model | none (`exclude_channels`) |
| channels of the 3D plots | FSC-A, SSC-A, FITC-A (the first three channels if these are not in the files) |

The parameters are explained in *The configuration file* of the [CLI tutorial](./cli.md).
Edit your copy of `settings.yml`, or change a setting for one run with `--set`, e.g. `--set nn_blank=10`.
If you turn on gating, set the stains for both training and prediction.
Each group's `config.yml` records the settings that were actually used.


## Rerun selected groups

Read the group's `error.log` first. To rerun some groups, give their names after `--only`, separated by spaces,
and use a new results folder:

```bash
python cellscanner/CellscannerCLI.py -c settings.yml --batch samples.csv --group-by timepoint condition \
    --only T48__C1__BH+BT+FP+RI --output results_rerun
```

A common failure is a class left with almost no events after the nearest-neighbour filtering, with a message like
`After nearest-neighbour filtering, too few entries are left for {'Blank': 0}`.
For blanks, it means that too few blank events have at least 20 blank events among their 49 nearest neighbours:
the blank files have few events, or they overlap with the cells.
Look at the blank files and the UMAP plot first; more (different) blank measurements can help.
If a lower threshold is justified, set it explicitly and note why:

```bash
python cellscanner/CellscannerCLI.py -c settings.yml --batch samples.csv --group-by timepoint condition \
    --only T48__C1__BH+BT+FP+RI --set nn_blank=10 --output results_blank10
```

`--set nn_non_blank=…` does the same for the non-blank threshold. CellScanner never lowers a threshold by itself.
Keep the folders of the original run and of the reruns, and note which run you use for each group.


## Options

| Option | Meaning |
|---|---|
| `-c FILE` | the settings (configuration) file |
| `--batch FILE` | the sample sheet; runs one model per group |
| `--group-by COLUMN ...` | sample-sheet columns that define the groups |
| `--dry-run` | check the sheet and list the groups, without training |
| `--output FOLDER` | where the `Batch_<date>_<time>` folder of a run is created |
| `--only GROUP ...` | run only these groups, by the names the dry run prints |
| `--set NAME=VALUE` | change a setting for this run, e.g. `--set nn_blank=10`; repeatable |
| `--predict-blanks` | also predict the blanks as a control (already on in `settings.yml`) |

`python cellscanner/CellscannerCLI.py --help` lists all options.


## Try it on the test files

The repository's `Testfiles` folder has one monoculture of each of four species, a blank and a co-culture of the four, all at 48 hours.
`Testfiles/batch/samples_test48.csv` is a ready sample sheet for them:

```text
file,timepoint,kind,species,condition,notes
../BH_mono_48h_100.fcs,T48,mono,BH,C1,
../BT_mono_48h_100.fcs,T48,mono,BT,C1,
../FP_mono_48h_100.fcs,T48,mono,FP,C1,
../RI_mono_48h_100.fcs,T48,mono,RI,C1,
../coculture1_48h_100.fcs,T48,coculture,BH+BT+FP+RI,C1,
../control_RCM_48h_100.fcs,T48,blank,,*,RCM medium
```

The paths start from the sheet's own folder, hence the `../`. Check and run it:

```bash
python cellscanner/CellscannerCLI.py -c Testfiles/batch/settings.yml --batch Testfiles/batch/samples_test48.csv \
    --group-by timepoint condition --dry-run
python cellscanner/CellscannerCLI.py -c Testfiles/batch/settings.yml --batch Testfiles/batch/samples_test48.csv \
    --group-by timepoint condition --output results_test48
```


## Troubleshooting

| Message or situation | What to do |
|---|---|
| `Sample sheet row N: .fcs file not found: ...` | correct the path in that row, or put the file back; relative paths start from the sample sheet's folder |
| `Sample sheet row N: ...` (other) | complete or correct that row: `kind`, `species`, or a duplicate row |
| `Group ...: no monocultures for [...]` or `no blanks` | a co-culture has no monoculture (or blank) with the same species and group values: check spelling and labels |
| `co-culture files share a file name` | rename one of the files and update the sample sheet |
| `Several groups get the same name` | make the group values distinct (e.g. avoid `_` or special characters that are replaced in names) |
| `--only: unknown group(s)` | use the names exactly as the dry run prints them |
| `too few entries are left for {...}` | see *Rerun selected groups* |
| `Channel provided for gating ... not present` | the gating channel names in the settings do not match the files of that group |
| TensorFlow messages about oneDNN or CUDA, or a UMAP warning that `n_jobs` is overridden by `random_state` | for information only; the fixed seed makes UMAP run single-threaded |
| many `Unknown` events in all samples | check how well the model separates the classes, the uncertainty cutoff, and whether monocultures and co-cultures were measured in the same way |
| on Windows, activating the environment fails when the user name has accented or non-ASCII characters | run the environment's Python directly, e.g. `"%USERPROFILE%\anaconda3\envs\cellscanner\python.exe" cellscanner\CellscannerCLI.py ...` (`conda env list` shows where it is) |
