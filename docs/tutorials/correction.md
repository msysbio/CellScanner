
Correcting for misclassification
============

## Introduction

A model trained on monocultures does not recognise every event of its own species: a share of each species is predicted as
another species. In a co-culture this biases the counts in a predictable direction. A species that the model recognises
poorly is undercounted, and a rare species collects the events the model wrongly assigns to it, so it is usually overcounted.

These error rates can be measured by predicting monocultures with the same model, and the co-culture counts can be corrected for them.
With `--correct`, CellScanner does this after the prediction. Your counts are not changed: the corrected composition is an additional table.

This feature is based on the misclassification correction developed and validated by ZhouXJCDC.

### The method

Predicting a monoculture of species {math}`j` gives the share of its events labelled as each species {math}`i`: the **recall matrix**
{math}`C`, with the recalls of the species on its diagonal. If a co-culture has the true composition {math}`\pi`, the expected shares
of the predicted labels are {math}`q = C\pi`. The correction solves this for {math}`\pi` with non-negative least squares, and rescales
the result to sum to 1. This is the adjusted classify-and-count estimator (Forman, 2008).
For two species X and Y, with recalls {math}`r_X` and {math}`r_Y` and an observed fraction {math}`f` of X, it is

```{math}
p_X = \frac{f - (1 - r_Y)}{r_X + r_Y - 1}, \quad \text{limited to } [0, 1].
```

Only species events are used: `Blank` and `Unknown` are left out of both the recalls and the co-culture counts, and with gating
so are `<species>_debris` events (`<species>_live` and `<species>_dead` are added up). The corrected counts are the corrected
fractions times the number of species events of the sample.

### When the correction holds

The correction assumes that an event is misclassified as often in the co-culture as in its monoculture. Check these points:

- **Overlapping species.** When the species overlap in the measured channels, the error rates in a mixture can differ from those
  in the monocultures, and the correction can overshoot. In a validation with mixtures of known composition, the correction
  brought the error of most species pairs below one percentage point, but overshot for a pair whose cells overlap.
  Validate it on mixtures of known composition for your species.
- **Monocultures grown alongside.** Cells growing together can change their cytometric profile, and so do cultures grown at another
  time. Use monocultures grown and measured together with the co-cultures, at the same time point.
- **Species that are hard to tell apart.** The closer {math}`r_X + r_Y` is to 1, the more the correction amplifies
  counting noise: by {math}`1 / (r_X + r_Y - 1)` for two species. CellScanner reports this factor and warns above 2.
- **Recalls from training files.** Monoculture files that the model was trained on give optimistic recalls, so the correction
  is too small. Where you can, measure extra monoculture wells that are used for the correction only (*references*, below).
- **The same settings.** The monocultures must be predicted with the same model, uncertainty filter and threshold,
  and gating as the co-cultures. CellScanner does this by predicting them in the same run.

When you report corrected compositions, report the raw counts and the recall matrix with them.


## Running the correction

Add `--correct` to a command line run, or set `correction: value: true` in the configuration file:

```bash
python cellscanner/CellscannerCLI.py -c my_config.yml --correct
```

CellScanner then also predicts a **reference** monoculture of every species of the model, with the same model and settings
as the co-cultures, and corrects the composition of every co-culture. The references are:

- the files listed under `reference_files` in the configuration file (same structure as `species_files`), or the rows with
  `kind` set to `reference` in a [sample sheet](./cli.md): monoculture wells kept out of training, used for the correction only;
- for species without reference files, their training monocultures, with a warning that their recalls are optimistic.

With a previously trained model (`prev_trained_model`), give reference files for every species: the training monocultures are not read then.

In a sample sheet, references look like this:

```text
file,kind,species,condition
data/BT_A.fcs,mono,BT,C1
data/BT_C.fcs,reference,BT,C1
data/RI_A.fcs,mono,RI,C1
data/RI_C.fcs,reference,RI,C1
```

In [batch runs](./batch.md), references are assigned to groups like monocultures: by the grouping columns, or to all groups with `*`.

```bash
python cellscanner/CellscannerCLI.py -c settings.yml --batch samples.csv --group-by timepoint condition --correct
```

Reference and co-culture files need distinct file names, as their outputs are named after them.


### After predicting in the GUI

The GUI does not offer the correction, but you can apply it to its predictions. In **Run Prediction**, select a reference
monoculture of every species together with your co-cultures, so that they are predicted with the same model and settings.
The `merged_prediction_counts.csv` of the Prediction folder then has a column per file, named after the file without `.fcs`.
Run the correction on it with the Python of your CellScanner environment, giving the monoculture column(s) of each species
and the co-cultures to correct:

```python
import pandas as pd
from cellscanner.scripts.correction import run_correction

counts = pd.read_csv("Prediction_<date>/merged_prediction_counts.csv", index_col=0).fillna(0)
references = {"BT": [counts["BT_mono_C"]], "RI": [counts["RI_mono_C"]]}  # one entry per species of the model
samples = {"coculture_A": counts["coculture_A"]}                         # the co-cultures to correct

table, matrix, warnings = run_correction(samples, references)
table.to_csv("corrected_composition.csv", index=False)
matrix.to_csv("recall_matrix.csv")
print(*warnings, sep="\n")
```

List several columns for a species with replicate monocultures (their events are pooled). With uncertainty filtering on,
use the counts of the same filtering for the references and the co-cultures.

## Results

The `Prediction_<date>` folder then also has:

| File | Content |
|---|---|
| `corrected_composition.csv` | per co-culture and species: observed count and fraction, corrected fraction and count, and the noise amplification |
| `recall_matrix.csv` | the recall matrix: one column per reference monoculture, one row per predicted species |
| `correction_references.csv` | for each species, whether its references are held-out or training files, and which files |
| `correction_warnings.txt` | the warnings below, if any |
| `…_unfiltered.csv`, `…_unfiltered.txt` | the same for the counts without uncertainty filtering, when filtering is on |

The references are predicted like the other files, so they also have their own counts and a column in `merged_prediction_counts.csv`;
leave their columns out when you use the merged table. In a batch run, the batch folder has a `corrected_composition.csv`
with all groups together.

### Two well-separated species

For the tutorial files, with replicates A and B of each species used for training and replicate C as held-out references,
the recall matrix is

```text
predicted as,BT,RI
BT,0.9886,0.01684
RI,0.0114,0.98316
```

The species are well separated (noise amplification 1.03), and the correction changes the co-cultures little:
BT goes from 62.17% to 62.24% of the species events. With the training files as references, the recalls are slightly
higher (0.987 and 0.981 here) and CellScanner warns that they are optimistic.

Even with recalls this high, a **rare species** is clearly overcounted: it collects the misclassified events of the
dominant one. Mixing the predicted counts of the held-out replicates at known proportions (possible because each event is
classified on its own) and correcting them with the recalls of the training replicates gives:

| True BT | Observed BT | Corrected BT |
|---|---|---|
| 1% | 2.66% | 0.77% |
| 5% | 6.54% | 4.78% |
| 20% | 21.12% | 19.85% |
| 50% | 50.27% | 49.98% |
| 95% | 94.00% | 95.17% |

Such in-silico mixtures only test the arithmetic and the transfer of recalls between replicates: they contain monoculture events,
so they cannot show changes in the cells when species grow together.

### A case where the correction does not hold

For the four species of the test files, with the training files as references:

```text
predicted as,BH,BT,FP,RI
BH,0.39074,0.05648,0.0254,0.02761
BT,0.35095,0.77894,0.60314,0.05318
FP,0.13438,0.11678,0.31112,0.02095
RI,0.12394,0.0478,0.06034,0.89827
```

```text
sample,species,observed_count,observed_fraction,corrected_fraction,corrected_count,noise_amplification
coculture1_48h_100,BH,352,0.01142,0.0,0,6.072
coculture1_48h_100,BT,2382,0.0773,0.02574,793,6.072
coculture1_48h_100,FP,295,0.00957,0.0,0,6.072
coculture1_48h_100,RI,27785,0.9017,0.97426,30021,6.072
```

The model recognises BH and FP poorly (recalls 0.39 and 0.31; 60% of the FP monoculture is predicted as BT), so counting noise
is amplified 6-fold, and BH and FP are corrected to 0. CellScanner warns:

```text
WARNING (correction, counts): species are hard to tell apart: counting noise is amplified 6.1-fold (recalls BH 0.391, BT 0.779, FP 0.311, RI 0.898).
WARNING (correction, counts): coculture1_48h_100: corrected to 0 for BH, FP; the observed mixture does not match the monoculture recalls.
```

In such a case, report the raw counts and improve the separation of the species (more events, other channels, gating)
rather than the correction. The test files only show how the correction runs: the true composition of their co-culture is unknown.


## Warnings

| Warning | Meaning |
|---|---|
| `species are hard to tell apart: counting noise is amplified N-fold` | the recalls are close to chance; the corrected values are uncertain. Above 2 |
| `the reference of X has only N species events` | fewer than 1000 events of the reference monocultures were classified as a species: the recalls are imprecise |
| `recalls of X come from the monocultures the model was trained on` | no held-out references for X: the recalls are optimistic and the correction too small |
| `X: corrected to 0 for Y` | the observed composition lies outside what the recalls can produce; the assumptions above probably do not hold for this sample |
| `needs reference monocultures for every species of the model` (error) | add reference files, or training monocultures, for the species named |


## Reference

Forman, G. Quantifying counts and costs via classification. *Data Mining and Knowledge Discovery* 2008; 17: 164–206.
