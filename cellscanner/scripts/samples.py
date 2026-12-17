"""
Sample sheets: a CSV listing the input .fcs files, used instead of the directory blocks of config.yml,
and the grouping of a sample sheet for batch runs (one model per group).

Based on the batch-analysis runner by ZhouXJCDC (msysbio/CellScanner#40).

A sample sheet needs the columns ``file``, ``kind`` and ``species``:

- ``file``: path to the .fcs file, absolute or relative to the sample sheet's folder;
- ``kind``: ``blank``, ``mono`` (monoculture), ``coculture``, ``reference`` (a monoculture used only for the
  misclassification correction, not for training), or ``skip`` to ignore the row;
- ``species``: one species for a monoculture or reference, two or more separated by ``+`` for a co-culture,
  empty for a blank.

Any other columns (e.g. ``timepoint``, ``condition``, ``notes``) are kept and can be used to group samples.
In a grouping column, ``*`` marks a blank or monoculture shared by all groups.
"""

import csv
import os
import re
from pathlib import Path

REQUIRED_COLUMNS = ("file", "kind", "species")
KINDS = ("blank", "mono", "coculture", "reference")
SHARED = "*"


def read_samples(path):
    """
    Reads and checks a sample sheet.

    :param path: Path to the CSV file
    :return: A list of dicts with ``file`` (absolute Path), ``kind``, ``species`` (sorted tuple)
             and every other column of the sheet as a string
    :raises ValueError: If a row is incomplete or inconsistent, or a file is missing
    """
    path = Path(path).expanduser().resolve()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        text = handle.read()
    if not text.strip():
        raise ValueError(f"The sample sheet {path} is empty.")
    # Excel saves CSV with semicolons in some locales
    first_line = text.splitlines()[0]
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    columns = [c.strip() for c in reader.fieldnames or []]
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"Sample sheet {path}: missing column(s) {missing}; it needs {list(REQUIRED_COLUMNS)}.")

    samples, seen = [], set()
    for line, raw in enumerate(reader, 2):
        if None in raw:
            raise ValueError(f"Sample sheet row {line}: more values than columns; check the separators.")
        row = {k.strip(): (v or "").strip() for k, v in raw.items()}
        if not any(row.values()):
            continue
        kind = row["kind"].lower()
        if kind == "skip":
            continue
        if kind not in KINDS:
            raise ValueError(f"Sample sheet row {line}: kind must be one of {list(KINDS)} or 'skip', not {row['kind']!r}.")
        if not row["file"]:
            raise ValueError(f"Sample sheet row {line}: enter an .fcs file.")
        file = Path(row["file"]).expanduser()
        if not file.is_absolute():
            file = path.parent / file
        file = file.resolve()
        if not file.is_file() or file.suffix.lower() != ".fcs":
            raise ValueError(f"Sample sheet row {line}: .fcs file not found: {file}")

        species = tuple(sorted(s.strip() for s in row["species"].split("+") if s.strip()))
        if kind == "blank" and species:
            raise ValueError(f"Sample sheet row {line}: leave species empty for a blank.")
        if kind in ("mono", "reference") and len(species) != 1:
            raise ValueError(f"Sample sheet row {line}: a {kind} sample needs exactly one species.")
        if kind == "coculture" and (len(species) < 2 or len(set(species)) != len(species)):
            raise ValueError(
                f"Sample sheet row {line}: a co-culture needs two or more different species, separated by '+'."
            )

        extras = {k: v for k, v in row.items() if k not in REQUIRED_COLUMNS}
        identity = (os.path.normcase(str(file)), kind, tuple(sorted(extras.items())))
        if identity in seen:
            raise ValueError(f"Sample sheet row {line}: duplicate of an earlier row.")
        seen.add(identity)
        samples.append({"file": file, "kind": kind, "species": species, **extras})
    if not samples:
        raise ValueError(f"The sample sheet {path} lists no samples.")
    return samples


def directory_entries(samples, with_species=False):
    """
    Converts samples to the ``directories`` structure of config.yml (one entry per folder).

    :param samples: Samples as returned by :func:`read_samples`
    :param with_species: Add ``species_names`` (for monocultures)
    """
    directories = {}
    for sample in sorted(samples, key=lambda s: str(s["file"])):
        folder = sample["file"].parent.as_posix()
        entry = directories.setdefault(folder, {"path": folder, "filenames": []})
        entry["filenames"].append(sample["file"].name)
        if with_species:
            entry.setdefault("species_names", []).append(sample["species"][0])
    return {"directories": [{"directory": entry} for entry in directories.values()]}


def apply_samples(conf, samples):
    """
    Replaces the blank, monoculture and co-culture inputs of a configuration with those of a sample sheet.
    """
    by_kind = {kind: [s for s in samples if s["kind"] == kind] for kind in KINDS}
    conf["blank_files"] = directory_entries(by_kind["blank"])
    conf["species_files"] = directory_entries(by_kind["mono"], with_species=True)
    conf["coculture_files"] = directory_entries(by_kind["coculture"])
    if by_kind["reference"]:
        conf["reference_files"] = directory_entries(by_kind["reference"], with_species=True)
    else:
        conf.pop("reference_files", None)
    return conf


def group_samples(samples, group_by=()):
    """
    Splits a sample sheet into batch groups, each trained and predicted separately.

    Samples are first split by the values of the ``group_by`` columns. Within each part, every combination of
    species found among the co-cultures becomes a group, with the monocultures of exactly those species and the
    part's blanks. Blanks and monocultures with ``*`` in a grouping column are shared by all parts. Reference
    monocultures (for the misclassification correction) are assigned like monocultures.

    :param samples: Samples as returned by :func:`read_samples`
    :param group_by: Names of the columns to group by
    :return: A list of (group_id, samples of the group), sorted by group id
    :raises ValueError: If a column is missing, or a group lacks monocultures or blanks
    """
    group_by = list(group_by)
    for column in group_by:
        if any(column not in s for s in samples):
            raise ValueError(f"Group column {column!r} is not in the sample sheet.")

    def key(sample):
        return tuple(sample[c] for c in group_by)

    def matches(sample, part):
        return all(sample[c] in (SHARED, value) for c, value in zip(group_by, part))

    parts = sorted({key(s) for s in samples if s["kind"] == "coculture"})
    if not parts:
        raise ValueError("The sample sheet lists no co-cultures.")

    groups = []
    for part in parts:
        cocultures = [s for s in samples if s["kind"] == "coculture" and key(s) == part]
        blanks = [s for s in samples if s["kind"] == "blank" and matches(s, part)]
        for combination in sorted({s["species"] for s in cocultures}):
            label = ", ".join(f"{c}={v}" for c, v in zip(group_by, part)) or "all samples"
            mixtures = [s for s in cocultures if s["species"] == combination]
            references = [
                s for s in samples if s["kind"] == "mono" and matches(s, part) and s["species"][0] in combination
            ]
            correction_refs = [
                s for s in samples if s["kind"] == "reference" and matches(s, part) and s["species"][0] in combination
            ]
            missing = sorted(set(combination) - {s["species"][0] for s in references})
            if missing:
                raise ValueError(f"Group {label}, {'+'.join(combination)}: no monocultures for {missing}.")
            if not blanks:
                raise ValueError(f"Group {label}, {'+'.join(combination)}: no blanks.")
            names = [s["file"].stem.casefold() for s in mixtures]
            if len(set(names)) != len(names):
                raise ValueError(
                    f"Group {label}, {'+'.join(combination)}: co-culture files share a file name, so their results "
                    "would overwrite each other. Give them distinct file names."
                )
            group_id = "__".join([*part, "+".join(combination)])
            group_id = re.sub(r"[^A-Za-z0-9+_.-]", "_", group_id)
            groups.append((group_id, references + correction_refs + blanks + mixtures))

    ids = [g[0] for g in groups]
    clashes = sorted({i for i in ids if ids.count(i) > 1})
    if clashes:
        raise ValueError(f"Several groups get the same name {clashes}; make the group values distinct.")
    return groups
