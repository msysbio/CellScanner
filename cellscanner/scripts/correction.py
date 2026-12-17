"""
Correction of species proportions for misclassification, using the recall rates of monocultures.

A model trained on monocultures does not recognise every event of its own species. Predicting monocultures with the
same model and settings as the co-cultures gives the recall matrix C, where C[i, j] is the share of monoculture j's
events labelled i. The observed label fractions q of a co-culture satisfy q = C * pi; the corrected composition pi is
the non-negative least-squares solution, rescaled to sum to 1 (adjusted classify-and-count; Forman, 2008).
With two species this is p = (f - (1 - r_other)) / (r_species + r_other - 1).

Only species events are used: Blank and Unknown are left out, and with gating so are <species>_debris events
(<species>_live and <species>_dead are added up).

Based on the misclassification correction by ZhouXJCDC (proposed alongside msysbio/CellScanner#40).

Forman, G. Quantifying counts and costs via classification. Data Mining and Knowledge Discovery 2008; 17: 164-206.
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

#: noise amplification (||C^-1||, i.e. 1 / (r1 + r2 - 1) for two species) above which results are flagged
AMPLIFICATION_WARNING = 2.0
#: references with fewer species events than this are flagged
MIN_REFERENCE_EVENTS = 1000


def species_counts(counts: pd.Series, species: list) -> pd.Series:
    """
    Events per species in one column of CellScanner counts (as in ``prediction_counts.csv``).
    Blank, Unknown and ``<species>_debris`` rows are left out; ``<species>_live`` and ``<species>_dead`` are added up.
    """
    out = {}
    for name in species:
        rows = [row for row in counts.index if row in (name, f"{name}_live", f"{name}_dead")]
        out[name] = float(counts[rows].sum()) if rows else 0.0
    return pd.Series(out)


def recall_matrix(references: dict) -> tuple[pd.DataFrame, pd.Series]:
    """
    The recall matrix from the counts of reference monocultures.

    :param references: ``{species: [counts Series of each reference file of that species]}``
    :return: C (rows: predicted species, columns: monoculture species) and the species events of each reference
    """
    species = list(references)
    columns, totals = {}, {}
    for name, count_list in references.items():
        events = sum(species_counts(c, species) for c in count_list)
        totals[name] = float(events.sum())
        if totals[name] == 0:
            raise ValueError(f"The reference monocultures of {name} have no events classified as a species.")
        columns[name] = events / totals[name]
    matrix = pd.DataFrame(columns, index=species)[species]
    matrix.index.name = "predicted as"
    matrix.columns.name = "monoculture"
    return matrix, pd.Series(totals)


def amplification(matrix: pd.DataFrame) -> float:
    """How much counting noise in the observed fractions is amplified: ||C^-1|| (max row sum); inf if singular."""
    try:
        return float(np.abs(np.linalg.inv(matrix.to_numpy())).sum(axis=1).max())
    except np.linalg.LinAlgError:
        return float("inf")


def correct(observed: pd.Series, matrix: pd.DataFrame) -> pd.Series:
    """Corrected fractions (>= 0, summing to 1) from the observed species counts of a sample."""
    q = (observed / observed.sum()).to_numpy()
    pi, _ = nnls(matrix.to_numpy(), q)
    if pi.sum() == 0:
        raise ValueError("The correction gave zero for every species.")
    return pd.Series(pi / pi.sum(), index=matrix.index)


def run_correction(samples: dict, references: dict, sources: dict | None = None):
    """
    Corrects the composition of co-culture samples.

    :param samples: ``{sample name: counts Series}`` of the co-cultures to correct
    :param references: ``{species: [counts Series of its reference monocultures]}``; one entry per species of the model
    :param sources: optional ``{species: description}`` of where its references come from, for the warnings
    :return: (corrected composition as a long table, recall matrix, list of warnings)
    """
    species = list(references)
    if len(species) < 2:
        raise ValueError("The correction needs at least two species.")
    warnings = []
    matrix, totals = recall_matrix(references)
    factor = amplification(matrix)
    if factor > AMPLIFICATION_WARNING:
        warnings.append(
            f"species are hard to tell apart: counting noise is amplified {factor:.1f}-fold "
            f"(recalls {', '.join(f'{s} {matrix.loc[s, s]:.3f}' for s in species)})."
        )
    for name, total in totals.items():
        if total < MIN_REFERENCE_EVENTS:
            warnings.append(f"the reference of {name} has only {int(total)} species events.")
    if sources:
        trained = [s for s in species if sources.get(s) == "training"]
        if trained:
            warnings.append(
                f"recalls of {', '.join(trained)} come from the monocultures the model was trained on, which gives "
                "optimistic recalls and too small a correction; add held-out monocultures as 'reference' samples."
            )

    rows = []
    for sample, counts in samples.items():
        observed = species_counts(counts, species)
        total = observed.sum()
        if total == 0:
            warnings.append(f"{sample} has no events classified as a species; left out.")
            continue
        corrected = correct(observed, matrix)
        clipped = [s for s in species if corrected[s] == 0 and observed[s] > 0]
        if clipped:
            warnings.append(
                f"{sample}: corrected to 0 for {', '.join(clipped)}; "
                "the observed mixture does not match the monoculture recalls."
            )
        for name in species:
            rows.append(
                {
                    "sample": sample,
                    "species": name,
                    "observed_count": int(round(observed[name])),
                    "observed_fraction": round(observed[name] / total, 5),
                    "corrected_fraction": round(float(corrected[name]), 5),
                    "corrected_count": int(round(float(corrected[name]) * total)),
                    "noise_amplification": round(factor, 3),
                }
            )
    return pd.DataFrame(rows), matrix, warnings
