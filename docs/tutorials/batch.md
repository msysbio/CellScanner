
Batch analysis with a sample sheet
============

## Introduction

The [command line interface](./cli.md) runs one analysis per configuration file: one set of monocultures and blanks,
one model, and the co-cultures predicted with it.
An experiment often has many of these combinations: several species mixes, inoculation conditions and time points,
each with its own references.
`cellscanner_batch.py` runs all of them from a single **sample sheet**, a CSV file with one row per `.fcs` file:

1. It groups the co-cultures by **time point + species combination + condition**.
2. For each group, it writes a CellScanner configuration with the matching monocultures and blanks,
   trains one model and predicts all co-culture replicates of that group.
3. It runs the groups one after the other, records which ones succeeded, and keeps going when one fails.

Before anything is trained, the sheet is checked: missing files, incomplete or invalid labels, co-cultures without
matching monocultures or blanks, and files listed twice are reported, together with the list of groups that will be run.

This page uses the **Anaconda Prompt** on Windows. The script runs unchanged on macOS and Linux;
see *macOS and Linux* at the end for the few differences in the commands.

### What you need

- CellScanner 2.1 or later, installed as described in [Installation](./install.md), with its `cellscanner` conda environment.
  You do not need to activate the environment for the commands below.
- The three files of the batch runner, in the repository's `examples/batch_analysis` folder:

| File | Purpose |
|---|---|
| `cellscanner_batch.py` | the batch runner |
| `settings.yml` | the analysis settings used for every group (the defaults of the GUI, with uncertainty filtering on) |
| `samples_template.csv` | an example of a completed sample sheet |


## Set up a working folder

Open the **Anaconda Prompt** and tell it where CellScanner's Python and the CellScanner repository are.
`PYCS` is the `python.exe` of the `cellscanner` environment and `CSREPO` is the folder you cloned (or unzipped) CellScanner into;
they are two different places.
These are the locations for a default Anaconda installation and a repository cloned in your user folder:

```bat
set "PYCS=%USERPROFILE%\anaconda3\envs\cellscanner\python.exe"
set "CSREPO=%USERPROFILE%\CellScanner"
"%PYCS%" "%CSREPO%\cellscanner\CellscannerCLI.py" --version
```

The last command should print `CellScanner 2.1.0` (or later).
If it reports that a path or file cannot be found, correct the two `set` lines: `conda env list` shows where the
`cellscanner` environment is (with Miniforge or Miniconda it is under `miniforge3` or `miniconda3`), and `PYCS` is
that folder followed by `\python.exe`.
Running the environment's `python.exe` directly means the environment does not need to be activated,
which also avoids activation problems when the user folder name contains accented or other non-ASCII characters.

Next, create a working folder with a `data` and a `results` folder, and copy the batch runner into it:

```bat
mkdir "%USERPROFILE%\CellScanner_work"
cd /d "%USERPROFILE%\CellScanner_work"
mkdir data results
copy "%CSREPO%\examples\batch_analysis\*" .
```

`set` variables only last for the window they were typed in. Whenever you open a new Anaconda Prompt, repeat the two `set` lines
and `cd /d "%USERPROFILE%\CellScanner_work"`.


## Add your data

Choose a name for the dataset and the time point it was measured at, and create a folder for its `.fcs` files.
Use letters, numbers and underscores in the name.

```bat
set "DATASET=experiment01_T0"
set "TIMEPOINT=T0"
mkdir "data\%DATASET%"
explorer "data\%DATASET%"
```

Copy into that folder the **monocultures** of every species and condition you want to predict, the **co-cultures**,
and the **blanks** (cell-free medium). Subfolders are fine.
Files that are predicted together must have different file names, even when they are in different subfolders,
because CellScanner names its prediction outputs after the file name: the runner stops with an error otherwise.

Keep each experiment in its own dataset folder, sample sheet and results folder.
A dataset with several time points is fine: you give each file its time point in the sample sheet.


## Create the sample sheet

List all `.fcs` files of the dataset in a new sample sheet:

```bat
"%PYCS%" cellscanner_batch.py --make-manifest "data\%DATASET%" --manifest "samples_%DATASET%.csv" --timepoint "%TIMEPOINT%"
```

This creates `samples_experiment01_T0.csv` with one row per file (subfolders included), the file paths and the time point filled in.
**You complete the `kind`, `species` and `condition` columns.**
An existing sample sheet is never overwritten: to list a changed folder again, give a new name, such as `samples_experiment01_T0_v2.csv`,
and use that name in the commands that follow.

### Recognising labels from file names

If your file names follow the pattern below, add `--guess-labels` to the command above to fill in the labels for you.
The part up to the well position (e.g. `01-Well-B2_`) is ignored; names without a well position are read as a whole.
Upper and lower case do not matter:

| File name ends in | `kind` | `species` | `condition` |
|---|---|---|---|
| `BT_C1.fcs`, `BT_C2.fcs`, `BT_C3.fcs`, ... | `mono` | `BT` | `C1`, `C2`, `C3`, ... |
| `MG_BH_C1.fcs` or `MG+BH_C1.fcs` | `coculture` | `MG+BH` | `C1` |
| `B.fcs` or `BLANK.fcs` | `blank` | | `*` |
| `BT.01.fcs`, `BT_01.fcs` (older naming) | `mono` | `BT` | `C1` |
| `BT_cal.fcs` (older naming) | `mono` | `BT` | `C2` |

Rows the runner cannot recognise are left empty for you to fill in, and the command reports how many there are.
**Check every guessed label**: a typo in a file name (RI instead of MG) makes a co-culture use the wrong monocultures.

### Fill in the columns

Open the sample sheet in Excel. If everything appears in one column, use **Data > Text to Columns > Delimited > Comma**.
Save it as **CSV UTF-8 (comma delimited)** with the `.csv` extension; sheets that Excel saves with semicolons are read too.
Close the file in Excel before you run the analysis.
Keep the column headings as they are.

| Column | What to enter |
|---|---|
| `file` | path of the `.fcs` file; a relative path starts from the folder of the sample sheet. Keep the generated path unless you moved the file. |
| `timepoint` | the time point, e.g. `T0`, `T24`, `T48`. Co-cultures use the monocultures and blanks of the same time point. |
| `kind` | `mono` (monoculture), `coculture`, `blank`, or `skip` to leave the file out |
| `species` | one species for a monoculture; the species of a co-culture separated by `+`, e.g. `A+B`; empty for a blank |
| `condition` | your label for the condition, e.g. `C1`, `C2`. For a blank, `*` means it is used for every condition of its time point. |
| `source_timepoint` | optional: where a blank really comes from, when it is used for another time point (see below). It is only recorded. |
| `notes` | optional: what a condition means, an acquisition batch, why a blank is shared |

Species names are converted to upper case, and `B+A` is the same combination as `A+B`.
Time point and condition labels must match exactly, including upper and lower case.
What a condition means is up to you, for instance `C1` = inoculated at OD600 0.01 and
`C2` = inoculated at a calibrated cell number; write it down in `notes` or in your lab notebook.
Avoid `_` in species, time point and condition labels if two groups could then end up with the same name: the runner tells you when this happens.

A completed sheet looks like this (`samples_template.csv` has the same example for two conditions):

```text
file,timepoint,kind,species,condition,source_timepoint,notes
data/experiment01_T0/blank_1.fcs,T0,blank,,*,T0,
data/experiment01_T0/A_C1_1.fcs,T0,mono,A,C1,T0,
data/experiment01_T0/B_C1_1.fcs,T0,mono,B,C1,T0,
data/experiment01_T0/AB_C1_1.fcs,T0,coculture,A+B,C1,T0,
data/experiment01_T0/AB_C1_2.fcs,T0,coculture,A+B,C1,T0,
```

### How the groups are formed

Every distinct **time point + species combination + condition** of the co-cultures is one group, with one model:

- the model of an `A+B` group is trained on all `A` and `B` monocultures with the same time point and condition,
  and an `A+B+C` group on those of `A`, `B` and `C`; all replicates are used;
- the blanks of a group are those with the same time point and either the same condition or `*`;
- all co-culture replicates of the group are predicted with its model, together with its blanks.

Each file contributes up to `umap_events` events (1000 by default) to the training,
so a species with more monoculture replicates contributes more events.
Do not list copies of the same measurement: they repeat the same events and bias the nearest-neighbour filtering.
Check that monocultures, co-cultures and blanks were stained and measured with comparable cytometer settings:
the runner checks the labels, not the measurements.

To use a blank from another time point, say a T24 blank for T48, set its `timepoint` to `T48`, its `source_timepoint` to `T24`,
and give the reason in `notes`. Compare the medium, staining, acquisition settings and background of both time points first.


## Check the sample sheet

```bat
"%PYCS%" cellscanner_batch.py --manifest "samples_%DATASET%.csv" --repo "%CSREPO%"
```

This checks the sheet, lists the groups with their number of files, and the settings that will be used. It trains nothing.
For the test files of the repository (see *Try it on the test files* below) it prints:

```text
T48__BH_BT_FP_RI__C1: 4 monocultures, 1 co-cultures, 1 blanks
1 models; 1 prediction runs; blank threshold 20, cell threshold 25; filtering on.
Uncertainty cutoff: chosen during training; line gating: False; settings file: C:\Users\you\CellScanner_work\settings.yml
CellScanner: 2.1.0 (C:\Users\you\CellScanner)
References match timepoint and condition. Confirm compatible acquisition settings and appropriate blanks.
Validation complete. Add --output RESULTS_FOLDER --run to analyse.
```

Compare the groups and counts with your plate layout. A group's name, such as `T48__BH_BT_FP_RI__C1`,
is what you use to rerun only that group (see *Rerun selected groups* below).


## Run the analysis

```bat
"%PYCS%" cellscanner_batch.py --manifest "samples_%DATASET%.csv" --repo "%CSREPO%" --output "results\%DATASET%" --run
```

The sheet is checked again, then each group is trained and predicted in turn. The window shows one line per step,
with the log file where the details go; training a group takes a few minutes, during which nothing new is printed.
When a group fails, the end of its log is shown and the runner continues with the next group.
Wait until the prompt (`>`) returns.

By default, predictions use **uncertainty filtering**: events the model cannot assign with confidence are counted as `Unknown`,
with the cutoff CellScanner chose when training the model (see *Prediction settings* in the [CLI tutorial](./cli.md)).
To also get the counts without this filtering, add `--filtering both`:
each model is then trained once, predicts with filtering, and is reused to predict the same files without filtering.


## Results

Every run creates a new folder `results\<dataset>\batch_<date>_<time>`, printed at the start of the run,
with one subfolder per group (its name plus a short code). For the test files:

```text
results\test48\batch_20261214_222029_941434\
├── status.csv
├── manifest_used.csv
└── T48__BH_BT_FP_RI__C1_b353e5c1\
    └── filtered\
        ├── config.yml
        ├── analysis.log
        ├── model\
        │   ├── trained_model.keras, scaler.pkl, label_encoder.pkl
        │   ├── model_statistics.csv, uncertainty_threshold_curve.csv
        │   ├── umap_Before_filtering.html, umap_After_filtering.html
        │   └── training_parameters.yml
        └── Prediction_14-12-2026_22-21\
            ├── merged_prediction_counts.csv
            ├── coculture1_48h_100_prediction_counts.csv (and _raw_predictions.csv, a 3D plot)
            ├── control_RCM_48h_100_prediction_counts.csv (and _raw_predictions.csv, a 3D plot)
            ├── heterogeneity_results\, uncertainty_counts\
            └── run_parameters.yml, config_used.yml
```

| File | What it tells you |
|---|---|
| `status.csv` | one row per group and mode: exit code `0` means it finished, any other code that it failed (see the log); `SKIPPED` is an unfiltered run left out because the filtered run of the group failed |
| `manifest_used.csv` | the rows of the sample sheet used in this run, with full paths |
| `filtered/config.yml` | the CellScanner configuration of the group: files and all settings |
| `filtered/analysis.log` | everything CellScanner printed, including any error |
| `filtered/model/` | the trained model and its quality: `model_statistics.csv` (confusion matrix, precision, recall, suggested uncertainty threshold) and `umap_After_filtering.html`, see *Output* in the [CLI tutorial](./cli.md) |
| `filtered/Prediction_<date>/merged_prediction_counts.csv` | the counts per class for every predicted file of the group |
| `unfiltered/` | the same for the predictions without uncertainty filtering (only with `--filtering both`) |

`merged_prediction_counts.csv` has one column per predicted file. The group's **blanks are predicted too** and have their own column:
they show how much of the medium background is classified as cells, but they are not an independent test,
because the same blank files were used to train the model. Leave their columns out when you compute species proportions.
For the test files:

```text
,coculture1_48h_100,control_RCM_48h_100
Blank,8504,10500
RI,29705,43
BT,2951,118
BH,385,27
FP,168,140
Unknown,8287,317
```

Here 94% of the blank's events are classified as `Blank`, and 17% of the co-culture's events are `Unknown`.

Before you use the counts, look at the confusion matrix, the number of training events kept per class
(`Entries kept per class after NN filtering` in `analysis.log`), the predictions of the blanks and the share of `Unknown` events. Report the share of `Unknown` events together with the proportions,
and say whether the proportions include `Blank` and `Unknown`.



## Settings

All groups use the settings in `settings.yml`, so the results do not depend on the `config.yml` of the repository:

| Setting | Default |
|---|---|
| uncertainty filtering | on, cutoff chosen during training (`filter_out_uncertain`) |
| blank / non-blank neighbour thresholds | 20 / 25 of the 49 nearest neighbours (`nn_blank`, `nn_non_blank`) |
| line gating | off (`gating`) |
| events sampled per file | 1000 (`umap_events`) |
| UMAP neighbours, minimum distance | 50, 0.0 |
| scaling constant | 150 |
| folds, epochs, batch size, early stopping patience | 0, 50, 32, 10 |
| random seed | 42 |
| channels left out of the model | none (`exclude_channels`) |
| channels of the 3D plots | FSC-A, SSC-A, FITC-A (the first three channels if these are not in the files) |

The parameters are explained in *The configuration file* of the [CLI tutorial](./cli.md).
To change a setting, copy `settings.yml`, edit the copy and add `--settings "my_settings.yml"` to the commands.
The runner fills in the file lists, the output folders and the model to reuse itself;
`filter_out_uncertain` must stay on (use `--filtering both` for unfiltered counts), but you can set its `threshold`.
If you turn on gating, set the stains for both training and prediction.
The `config.yml` of each group records the settings that were actually used.


## Rerun selected groups

Read the group's `analysis.log` first. To rerun some groups, give their names after `--only`, separated by spaces,
and use a new results folder:

```bat
"%PYCS%" cellscanner_batch.py --manifest "samples_%DATASET%.csv" --repo "%CSREPO%" --output "results\%DATASET%_rerun" --only T48__BH_BT_FP_RI__C1 --run
```

A common failure is a class left with almost no events after the nearest-neighbour filtering;
the log then ends with a message like
`After nearest-neighbour filtering, too few entries are left for {'Blank': 0}`.
For blanks, it means that too few blank events have at least 20 blank events among their 49 nearest neighbours:
the blank files have few events, or they overlap with the cells.
Look at the blank files and the UMAP plot first; more (different) blank measurements can help.
If a lower threshold is justified, set it explicitly and note why:

```bat
"%PYCS%" cellscanner_batch.py --manifest "samples_%DATASET%.csv" --repo "%CSREPO%" --output "results\%DATASET%_blank10" --only T48__BH_BT_FP_RI__C1 --blank-neighbors 10 --run
```

`--cell-neighbors` does the same for the non-blank threshold. The runner never lowers a threshold by itself.
Keep the folders of the original run and of the reruns, and note which run you use for each group.


## Options

| Option | Meaning |
|---|---|
| `--make-manifest FOLDER` | list the `.fcs` files of `FOLDER` (and its subfolders) in a new sample sheet; needs `--manifest` and `--timepoint` |
| `--manifest FILE` | the sample sheet |
| `--timepoint T` | the time point written into a new sample sheet |
| `--guess-labels` | with `--make-manifest`: fill in labels from the file names |
| `--repo FOLDER` | the CellScanner repository (default: `CellScanner` in your user folder) |
| `--run` | train and predict; without it the sheet is only checked |
| `--output FOLDER` | where the `batch_<date>_<time>` folder of a run is created |
| `--filtering on` / `both` | predictions with uncertainty filtering only (default), or with and without |
| `--only GROUP ...` | run only these groups, by the names the check prints |
| `--blank-neighbors N`, `--cell-neighbors N` | override `nn_blank` / `nn_non_blank` (0 to 49) |
| `--settings FILE` | another settings file (default: `settings.yml` next to the script) |

`"%PYCS%" cellscanner_batch.py --help` lists them as well.


## Try it on the test files

The repository's `Testfiles` folder has one monoculture of each of four species, a blank and a co-culture of the four, all at 48 hours.
To run them through the batch runner, copy them into a dataset folder and create a sample sheet:

```bat
set "DATASET=test48"
mkdir "data\%DATASET%"
copy "%CSREPO%\Testfiles\*.fcs" "data\%DATASET%"
"%PYCS%" cellscanner_batch.py --make-manifest "data\%DATASET%" --manifest "samples_%DATASET%.csv" --timepoint T48
```

and complete it as follows:

```text
file,timepoint,kind,species,condition,source_timepoint,notes
data/test48/BH_mono_48h_100.fcs,T48,mono,BH,C1,T48,
data/test48/BT_mono_48h_100.fcs,T48,mono,BT,C1,T48,
data/test48/coculture1_48h_100.fcs,T48,coculture,BH+BT+FP+RI,C1,T48,
data/test48/control_RCM_48h_100.fcs,T48,blank,,*,T48,RCM medium
data/test48/FP_mono_48h_100.fcs,T48,mono,FP,C1,T48,
data/test48/RI_mono_48h_100.fcs,T48,mono,RI,C1,T48,
```

Then check the sheet and run it as above.


## Troubleshooting

| Message or situation | What to do |
|---|---|
| `is not recognized as an internal or external command` or `The system cannot find the path specified` | correct `PYCS` (see *Set up a working folder*) |
| `can't open file ... cellscanner_batch.py` | go to the working folder with `cd /d "%USERPROFILE%\CellScanner_work"`, and check that the script was copied there |
| `CellScannerCLI.py was not found inside ...` | correct `CSREPO` |
| `... holds CellScanner 2.0 (the main branch)` | update CellScanner to 2.1 or later; while 2.1 is only on the `dev` branch, run `git checkout dev` inside the repository |
| `File exists: 'samples_....csv'` | give the new sample sheet another name |
| `Manifest row N: missing FCS file ...` | correct the path in that row, or put the file back; relative paths start from the sample sheet's folder |
| `missing references [...] or blanks` | a co-culture has no monoculture (or blank) with the same species, time point and condition: check spelling and labels |
| `prediction files share a basename` | rename one of the files and update the sample sheet |
| `Different groups share the ID ...` | remove `_` from the species, time point or condition labels involved |
| `too few entries are left for {...}` in a log | see *Rerun selected groups* |
| `ValueError: NoneType copy mode not allowed` in a log, when the model is saved | the installed Keras is too new for numpy 1.26: run `"%PYCS%" -m pip install "keras==3.5.0"` and rerun |
| TensorFlow messages about oneDNN, or a UMAP warning that `n_jobs` is overridden by `random_state` | for information only; the fixed seed makes UMAP run single-threaded |
| many `Unknown` events in all samples | check how well the model separates the classes, the uncertainty cutoff, and whether monocultures and co-cultures were measured in the same way |


## macOS and Linux

The runner and the sample sheet are the same. In a terminal, the commands differ only in how variables and paths are written:

```bash
PYCS=~/miniconda3/envs/cellscanner/bin/python
CSREPO=~/CellScanner
DATASET=experiment01_T0
"$PYCS" cellscanner_batch.py --manifest "samples_$DATASET.csv" --repo "$CSREPO" --output "results/$DATASET" --run
```

Sample sheets created on one system work on the others, as their paths use `/`.
