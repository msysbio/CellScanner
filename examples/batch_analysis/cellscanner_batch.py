"""Reusable CellScanner batch analysis. Run with --help for commands."""
import argparse
import copy
import csv
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

FIELDS = ('file', 'timepoint', 'kind', 'species', 'condition')
OPTIONAL_FIELDS = ('source_timepoint', 'notes')


def guess_labels(filename):
    """Guess (kind, species, condition) from a plate-reader filename; ('', '', '') if unsure.

    Recognised endings after the well position (e.g. 01-Well-B2_):
      SPECIES_C1, SPECIES_C2, ... -> that condition (separator required before C)
      SPECIES.01 / SPECIES_01     -> C1   (legacy lab naming)
      SPECIES_cal / SPECIEScal    -> C2   (legacy lab naming)
      B / BLANK                   -> blank shared by all conditions (*)
    Species are separated by _ or +. A bare trailing C is not accepted, because it
    cannot be told apart from a species code ending in C (EC, ABC, ...).
    """
    label = re.sub(r'^.*?Well-[A-Za-z]+\d+_?', '', Path(filename).stem, flags=re.I)
    if label.upper() in ('B', 'BLANK'):
        return 'blank', '', '*'
    match = re.fullmatch(r'(.+?)[_.-](C\d+)', label, flags=re.I)
    if match:
        species_label, condition = match.group(1), match.group(2).upper()
    else:
        match = re.fullmatch(r'(.+?)_?(\.01|01|cal)', label, flags=re.I)
        if not match:
            return '', '', ''
        species_label, suffix = match.groups()
        condition = 'C2' if suffix.lower() == 'cal' else 'C1'
    species = [part.upper() for part in re.split(r'[+_]', species_label) if part]
    if not species or any(not re.fullmatch(r'[A-Z][A-Z0-9-]*', part) for part in species):
        return '', '', ''
    kind = 'mono' if len(species) == 1 else 'coculture'
    return kind, '+'.join(species), condition


def make_manifest(folder, manifest, timepoint, guess=False):
    files = sorted(path for path in folder.rglob('*') if path.is_file() and path.suffix.lower() == '.fcs')
    if not files:
        raise ValueError(f'No FCS files found in {folder}')
    manifest.parent.mkdir(parents=True, exist_ok=True)
    unknown = 0
    with manifest.open('x', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS + OPTIONAL_FIELDS)
        writer.writeheader()
        for path in files:
            kind, species, condition = guess_labels(path.name) if guess else ('', '', '')
            unknown += not bool(kind)
            # Forward slashes keep the sheet usable on Windows, macOS and Linux alike.
            try:
                file_path = Path(os.path.relpath(path.resolve(), manifest.resolve().parent)).as_posix()
            except ValueError:  # different drive on Windows: keep the absolute path
                file_path = path.resolve().as_posix()
            row = dict(zip(FIELDS, (file_path, timepoint, kind, species, condition)))
            row['source_timepoint'] = timepoint
            row['notes'] = ''
            writer.writerow(row)
    print(f'Created {manifest}: {len(files)} files; {unknown} rows need labels.')
    print('Review every label before analysis. Unknown naming schemes can be entered manually.')


def read_manifest(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        sample = handle.read(8192)
        handle.seek(0)
        # Excel may save CSV using semicolons on Dutch-language Windows.
        if not sample.strip():
            raise ValueError('The sample sheet is empty.')
        delimiter = ';' if sample.splitlines()[0].count(';') >= 4 else ','
        reader = csv.DictReader(handle, delimiter=delimiter)
        if not set(FIELDS) <= set(reader.fieldnames or []):
            raise ValueError(f'Manifest must have columns {FIELDS}')
        rows = list(reader)
    samples = []
    seen = set()
    for line, row in enumerate(rows, 2):
        if not any((value or '').strip() for value in row.values() if isinstance(value, str)):
            continue
        if None in row or any(row.get(field) is None for field in FIELDS):
            raise ValueError(f'Manifest row {line}: check CSV columns and separators.')
        kind = row['kind'].strip().lower()
        if kind == 'skip':
            continue
        if not row['file'].strip():
            raise ValueError(f'Manifest row {line}: enter an FCS filename.')
        file = Path(row['file'].strip()).expanduser()
        if not file.is_absolute():
            file = path.parent / file
        file = file.resolve()
        timepoint = row['timepoint'].strip()
        condition = row['condition'].strip()
        species = tuple(sorted(part.strip().upper() for part in row['species'].split('+') if part.strip()))
        if kind not in ('blank', 'mono', 'coculture') or not timepoint or not condition:
            raise ValueError(f'Manifest row {line}: complete kind, timepoint and condition.')
        if kind == 'mono' and len(species) != 1:
            raise ValueError(f'Manifest row {line}: a monoculture needs one species.')
        if kind == 'coculture' and (len(species) < 2 or len(set(species)) != len(species)):
            raise ValueError(f'Manifest row {line}: a co-culture needs two or more distinct species separated by +.')
        if kind != 'blank' and condition == '*':
            raise ValueError(f'Manifest row {line}: * is reserved for shared blanks.')
        if kind == 'blank' and species:
            raise ValueError(f'Manifest row {line}: leave species empty for a blank.')
        if not file.is_file() or file.suffix.lower() != '.fcs':
            raise ValueError(f'Manifest row {line}: missing FCS file {file}')
        identity = (os.path.normcase(str(file)), timepoint, condition)
        if identity in seen:
            raise ValueError(f'Manifest row {line}: duplicate input file.')
        seen.add(identity)
        samples.append({'file': file, 'timepoint': timepoint, 'condition': condition, 'kind': kind, 'species': species,
                        'source_timepoint': (row.get('source_timepoint') or '').strip(),
                        'notes': (row.get('notes') or '').strip()})
    return samples


def directory_entries(samples, with_species=False):
    directories = {}
    for sample in sorted(samples, key=lambda row: str(row['file'])):
        file = sample['file']
        entry = directories.setdefault(file.parent.as_posix(), {'path': file.parent.as_posix(), 'filenames': []})
        entry['filenames'].append(file.name)
        if with_species:
            entry.setdefault('species_names', []).append(sample['species'][0])
    return {'directories': [{'directory': entry} for entry in directories.values()]}


def group_samples(samples):
    groups = {}
    for sample in samples:
        if sample['kind'] == 'coculture':
            key = (sample['timepoint'], sample['species'], sample['condition'])
            groups.setdefault(key, []).append(sample)
    if not groups:
        raise ValueError('No co-cultures in the manifest.')
    jobs = []
    for (timepoint, species, condition), mixtures in sorted(groups.items()):
        references = [row for row in samples if row['kind'] == 'mono' and row['timepoint'] == timepoint and row['condition'] == condition and row['species'][0] in species]
        blanks = [row for row in samples if row['kind'] == 'blank' and row['timepoint'] == timepoint and row['condition'] in ('*', condition)]
        missing = set(species) - {row['species'][0] for row in references}
        if missing or not blanks:
            raise ValueError(f'{timepoint}, {species}, {condition}: missing references {sorted(missing)} or blanks.')
        if len({os.path.normcase(str(row['file'])) for row in blanks}) != len(blanks):
            raise ValueError(f'{timepoint}, {species}, {condition}: the same blank is assigned more than once.')
        prediction_names = [row['file'].stem.casefold() for row in mixtures + blanks]
        if len(set(prediction_names)) != len(prediction_names):
            raise ValueError(f'{timepoint}, {species}, {condition}: prediction files share a basename. Give their copies distinct filenames and update the sample sheet to prevent overwritten results.')
        group_id = f'{timepoint}__{"_".join(species)}__{condition}'
        jobs.append((group_id, references, blanks, mixtures))
    ids = [job[0] for job in jobs]
    clashes = sorted({group_id for group_id in ids if ids.count(group_id) > 1})
    if clashes:
        raise ValueError(f'Different groups share the ID {clashes}, because a species, timepoint or condition label '
                         'contains "_". Rename those labels (for example with "-") so every group ID is unique.')
    return jobs


def find_cellscanner(repo):
    """Return (version, problem) for the CellScanner folder given with --repo; problem is None when usable."""
    if (repo / 'cellscanner' / 'CellscannerCLI.py').is_file():
        init = repo / 'cellscanner' / 'scripts' / '__init__.py'
        text = init.read_text(encoding='utf-8', errors='replace') if init.is_file() else ''
        match = re.search(r'__version__\s*=\s*["\']([^"\']+)', text)
        return (match.group(1) if match else 'unknown version'), None
    if (repo / 'CellscannerCLI.py').is_file():
        return None, (f'{repo} holds CellScanner 2.0 (the main branch). This runner needs 2.1 or later: '
                      'run "git checkout dev" inside that folder.')
    return None, f'CellScannerCLI.py was not found inside {repo}. Set --repo to your CellScanner folder.'


def worker(repo, config_path):
    sys.path.insert(0, str(repo.resolve() / 'cellscanner'))
    from CellscannerCLI import CellScannerCLI
    from scripts.helpers import Stain
    scanner = CellScannerCLI(argparse.Namespace(config=str(config_path.resolve())))
    # The installed CLI overwrites repeated species labels across directories.
    # Merge those references so samples may safely live in several folders.
    if scanner.model is None:
        config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        merged = {}
        for item in config['species_files']['directories']:
            directory = item['directory']
            for name, species in zip(directory['filenames'], directory['species_names']):
                merged.setdefault(species, []).append(str(Path(directory['path']) / name))
        scanner.all_species = merged
    # With gating off, CellScanner 2.1 leaves the training stains as None, which its
    # training code cannot read. Empty stains mean "no gating".
    if not scanner.gating:
        scanner.stain1_train = Stain(None, None, None)
        scanner.stain2_train = Stain(None, None, None)
    if scanner.model is None:
        scanner.train_model()
    scanner.predict_coculture()


def uncertainty_threshold(template):
    """The filtered run's cutoff from settings.yml: None (chosen during training), -1 or a number >= 0."""
    entry = template.get('filter_out_uncertain') or {}
    if entry.get('value') is not True:
        raise ValueError('settings: keep filter_out_uncertain.value set to true. The filtered run always filters; '
                         'add --filtering both to also predict without filtering.')
    threshold = entry.get('threshold')
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                                  or (threshold < 0 and threshold != -1)):
        raise ValueError('settings: filter_out_uncertain.threshold must be empty (null), -1 or a number >= 0.')
    return threshold


def prepare(template, jobs, output, blank_threshold, nonblank_threshold, filtering='both'):
    threshold = uncertainty_threshold(template)
    prepared = []
    for group_id, references, blanks, mixtures in jobs:
        safe_name = re.sub(r'[^A-Za-z0-9_.-]', '_', group_id)[:100]
        safe_name += '_' + hashlib.sha256(group_id.encode()).hexdigest()[:8]
        group_dir = output / safe_name
        filtered = group_dir / 'filtered'
        unfiltered = group_dir / 'unfiltered'
        filtered.mkdir(parents=True, exist_ok=False)
        config = copy.deepcopy(template)
        config['blank_files'] = directory_entries(blanks)
        config['species_files'] = directory_entries(references, with_species=True)
        config['coculture_files'] = directory_entries(mixtures + blanks)
        config['nn_blank'] = {'value': blank_threshold}
        config['nn_non_blank'] = {'value': nonblank_threshold}
        config['prev_trained_model'] = {'path': None}
        config['output_directory'] = {'path': filtered.resolve().as_posix()}
        config['filter_out_uncertain'] = {'value': True, 'threshold': threshold}
        on_path = filtered / 'config.yml'
        on_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=False), encoding='utf-8')
        off_path = None
        if filtering == 'both':
            unfiltered.mkdir(parents=True, exist_ok=False)
            config['prev_trained_model'] = {'path': (filtered / 'model').resolve().as_posix()}
            config['output_directory'] = {'path': unfiltered.resolve().as_posix()}
            config['filter_out_uncertain'] = {'value': False, 'threshold': None}
            off_path = unfiltered / 'config.yml'
            off_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=False), encoding='utf-8')
        prepared.append((group_id, on_path, off_path))
    return prepared


def execute(repo, prepared, output):
    environment = os.environ.copy()
    prefix = Path(sys.executable).parent
    environment['PATH'] = os.pathsep.join([str(prefix), str(prefix / 'Library/bin'), str(prefix / 'Scripts'), environment.get('PATH', '')])
    # Unbuffered output keeps analysis.log current while a group runs and complete if it crashes.
    environment.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    failed = False
    with (output / 'status.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['group', 'mode', 'exit_code', 'log'])
        for group_id, on_path, off_path in prepared:
            modes = [('filtered', on_path)]
            if off_path is not None:
                modes.append(('unfiltered', off_path))
            for mode, config_path in modes:
                log_path = config_path.parent / 'analysis.log'
                print(f'Running {group_id}, {mode}. Log: {log_path}', flush=True)
                with log_path.open('w', encoding='utf-8') as log:
                    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--repo', str(repo.resolve()), '--worker', str(config_path.resolve())], env=environment, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
                writer.writerow([group_id, mode, result.returncode, str(log_path)])
                handle.flush()
                print(f'{group_id}, {mode}: {"FAILED" if result.returncode else "finished"}', flush=True)
                if result.returncode:
                    failed = True
                    print(log_path.read_text(encoding='utf-8', errors='replace')[-2500:], flush=True)
                    if mode == 'filtered' and off_path is not None:
                        writer.writerow([group_id, 'unfiltered', 'SKIPPED', 'Training/filtered run failed'])
                        handle.flush()
                    break
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--make-manifest', type=Path, metavar='DATA_FOLDER')
    parser.add_argument('--manifest', required=False, type=Path, help='CSV sample list')
    parser.add_argument('--timepoint', help='Timepoint for a new manifest, e.g. T0 or T48')
    parser.add_argument('--guess-labels', action='store_true', help='Optional filename recognition: _C1/_C2/... become that condition; legacy .01/_01 become C1 and _cal becomes C2; _B/_BLANK are blanks. Always review guesses.')
    parser.add_argument('--output', type=Path, help='Parent folder for dated analysis runs')
    parser.add_argument('--run', action='store_true', help='Execute analysis after validation')
    parser.add_argument('--filtering', choices=('both', 'on'), default='on', help='Uncertainty-filtered predictions only (default), or both ON and OFF')
    parser.add_argument('--only', nargs='+', help='Exact group IDs printed by the validation command')
    parser.add_argument('--blank-neighbors', type=int, help='Override the blank-neighbour setting (bundled default 20)')
    parser.add_argument('--cell-neighbors', type=int, help='Override the non-blank setting (bundled default 25)')
    parser.add_argument('--repo', type=Path, default=Path.home() / 'CellScanner')
    parser.add_argument('--settings', type=Path, default=Path(__file__).resolve().with_name('settings.yml'), help='Settings file; defaults to settings.yml next to this script')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.repo, args.worker)
        return 0
    if args.make_manifest:
        if not args.manifest or not args.timepoint:
            parser.error('--make-manifest requires --manifest and --timepoint')
        make_manifest(args.make_manifest, args.manifest, args.timepoint, args.guess_labels)
        return 0
    if not args.manifest:
        parser.error('Provide --manifest, or use --make-manifest to create one.')
    template = yaml.safe_load(args.settings.read_text(encoding='utf-8'))
    if not isinstance(template, dict):
        parser.error('Settings must be a YAML mapping.')
    blank_threshold = args.blank_neighbors if args.blank_neighbors is not None else template['nn_blank']['value']
    cell_threshold = args.cell_neighbors if args.cell_neighbors is not None else template['nn_non_blank']['value']
    if not (isinstance(blank_threshold, int) and isinstance(cell_threshold, int) and 0 <= blank_threshold <= 49 and 0 <= cell_threshold <= 49):
        parser.error('Neighbour thresholds must be between 0 and 49.')
    samples = read_manifest(args.manifest.resolve())
    jobs = group_samples(samples)
    if args.only:
        unknown = set(args.only) - {job[0] for job in jobs}
        if unknown:
            parser.error(f'Unknown group IDs: {sorted(unknown)}')
        jobs = [job for job in jobs if job[0] in args.only]
    for group_id, references, blanks, mixtures in jobs:
        print(f'{group_id}: {len(references)} monocultures, {len(mixtures)} co-cultures, {len(blanks)} blanks')
    predictions_per_model = 2 if args.filtering == 'both' else 1
    cutoff = uncertainty_threshold(template)
    print(f'{len(jobs)} models; {predictions_per_model * len(jobs)} prediction runs; blank threshold {blank_threshold}, cell threshold {cell_threshold}; filtering {args.filtering}.')
    print(f'Uncertainty cutoff: {"chosen during training" if cutoff is None else cutoff}; line gating: {template["gating"]["value"]}; settings file: {args.settings.resolve()}')
    version, problem = find_cellscanner(args.repo)
    print(f'CellScanner: {version or "not usable"} ({args.repo.resolve()})')
    print('References match timepoint and condition. Confirm compatible acquisition settings and appropriate blanks.')
    if not args.run:
        if problem:
            print(f'WARNING: {problem}')
        print('Validation complete. Add --output RESULTS_FOLDER --run to analyse.')
        return 0
    if not args.output:
        parser.error('--run requires --output')
    if problem:
        parser.error(problem)
    output = args.output.resolve() / ('batch_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'manifest_used.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS + OPTIONAL_FIELDS)
        writer.writeheader()
        for sample in samples:
            row = dict(sample, file=str(sample['file']), species='+'.join(sample['species']))
            writer.writerow(row)
    prepared = prepare(template, jobs, output, blank_threshold, cell_threshold, args.filtering)
    print(f'Results: {output}', flush=True)
    return execute(args.repo, prepared, output)


if __name__ == '__main__':
    if '--worker' in sys.argv:
        # A CellScanner run: let any error print its full traceback into the group's analysis.log.
        sys.exit(main())
    try:
        sys.exit(main())
    except (ValueError, FileExistsError, FileNotFoundError, yaml.YAMLError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
