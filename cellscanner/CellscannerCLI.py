#!/usr/bin/env python
"""
CellScanner Command Line Interface main class.

Besides using CellScanner throught its GUI, you may use it through a CLI.
To this end, you should first complete a [`config.yml`](../config.yml) file, providing the necessary parameters.
"""
import argparse
import os
import shutil
import sys

import fcsparser
import yaml

# When this file is run directly (python cellscanner/CellscannerCLI.py), make the cellscanner package importable;
# installed with pip, the `cellscanner` command needs no such step.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cellscanner.scripts import __version__  # noqa: E402


class CellScannerCLI:

    def __init__(self, args, conf=None):
        """
        :param args: Command line arguments: ``config`` and, optionally, ``set`` (overrides) and ``samples``
        :param conf: Configuration to use instead of reading ``args.config`` (used by batch runs)
        """
        # Initialize model-related attributes
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.conf = args.config
        self.container = os.getcwd() == "/app"

        # Load config file, apply command-line overrides and, if given, the sample sheet
        if conf is None:
            conf = load_yaml(args.config)
            apply_overrides(conf, getattr(args, "set", None))
            apply_cli_options(conf, args)
        self.samples_file = getattr(args, "samples", None) or (conf.get("samples") or {}).get("path")
        if self.samples_file:
            from cellscanner.scripts.samples import apply_samples, read_samples

            apply_samples(conf, read_samples(self.samples_file))
        self.conf_dict = conf

        # Load CellScanner features
        from cellscanner.scripts.helpers import load_model_from_files

        # Output dir; in the container, results go to the mounted /media unless a path is given
        outdir = (conf.get("output_directory") or {}).get("path")
        if outdir is not None:
            self.output_dir = outdir
        elif self.container:
            self.output_dir = "/media"
        else:
            # Without an output_directory, results go to the folder the command is run from
            self.output_dir = os.getcwd()

        # PREVIOUSLY TRAINED MODEL
        self.prev_trained_model = get_param_value("prev_trained_model", conf)
        self.cs_uncertainty_threshold = None
        if self.prev_trained_model is not None:
            print("Loading model from files..")
            self.model, self.scaler, self.le = load_model_from_files(self.prev_trained_model)
            self.scaling_constant = get_param_value("scaling_constant", conf)
            # The threshold suggested when this model was trained, used if filter_out_uncertain has no threshold
            self.cs_uncertainty_threshold = load_suggested_threshold(self.prev_trained_model)

        # TRAINING NEW MODEL
        else:
            # Blank files
            blanks_dir = conf.get("blank_files").get("directories")
            self.blank_files = parse_dicts(blanks_dir, entity="blank_files")

            # Species files
            species_directories = conf.get("species_files").get("directories")
            self.all_species_files, self.all_species = parse_dicts(
                species_directories,
                entity="species_files",
                names="species_names"
            )

            # Training parameters
            self.events = get_param_value("umap_events", conf)
            self.n_neighbors = get_param_value("n_neighbors", conf)
            self.umap_min_dist = get_param_value("umap_min_dist", conf)
            self.nn_blank = get_param_value("nn_blank", conf)
            self.nn_non_blank = get_param_value("nn_non_blank", conf)
            self.folds = get_param_value("folds", conf)
            self.epochs = get_param_value("epochs", conf)
            self.batch_size = get_param_value("batch_size", conf)
            self.early_stopping_patience = get_param_value("early_stopping_patience", conf)
            self.scaling_constant = get_param_value("scaling_constant", conf)
            self.seed = conf.get("seed", {}).get("value", 42)  # older configs have no seed entry
            self.exclude_channels = (conf.get("exclude_channels") or {}).get("value") or []

        # Coculture files
        coc_directories = conf.get("coculture_files").get("directories")
        self.coculture_files = parse_dicts(coc_directories, "coculture_files")
        self.mixture_files = set(self.coculture_files)  # the co-cultures proper, without blanks or references

        # Misclassification correction: monocultures predicted only to measure the recalls
        self.correction = bool((conf.get("correction") or {}).get("value"))
        self.reference_files = {}
        reference_dirs = (conf.get("reference_files") or {}).get("directories")
        if reference_dirs:
            _, self.reference_files = parse_dicts(reference_dirs, "reference_files", "species_names")
        if self.correction and self.prev_trained_model is not None and not self.reference_files:
            raise ValueError(
                "The correction with a previously trained model needs reference monocultures (reference_files, or "
                "'reference' rows in a sample sheet), as the training monocultures are not read."
            )

        # Optionally predict the blanks too, as a control: events assigned to a species estimate false positives
        if (conf.get("predict_blanks") or {}).get("value"):
            if self.prev_trained_model is not None:
                raise ValueError("predict_blanks needs the blank files, which are only read when training a model.")
            self.coculture_files = set(self.coculture_files) | set(self.blank_files)
            names = [os.path.splitext(os.path.basename(f))[0].casefold() for f in self.coculture_files]
            if len(set(names)) != len(names):
                raise ValueError("With predict_blanks, blank and co-culture files need distinct file names.")

        # Prediction parameters
        self.x_axis = get_param_value("x_axis", conf)
        self.y_axis = get_param_value("y_axis", conf)
        self.z_axis = get_param_value("z_axis", conf)
        self.filter_out_uncertain = get_param_value("filter_out_uncertain", conf)
        if self.filter_out_uncertain:
            self.uncertainty_threshold = conf.get("filter_out_uncertain", {}).get("threshold")
        else:
            self.uncertainty_threshold = None
        if (
            self.filter_out_uncertain and self.uncertainty_threshold is None
            and self.prev_trained_model is not None and self.cs_uncertainty_threshold is None
        ):
            raise ValueError(
                "filter_out_uncertain has no threshold and the model folder has no suggested threshold "
                "(training_parameters.yml). Give filter_out_uncertain.threshold, or -1 for half of the maximum entropy."
            )

        # Gating parameters
        self.gating = get_param_value("gating", conf)
        # Without gating, stains are empty (channel None), which means "no gate" downstream
        from cellscanner.scripts.helpers import Stain

        self.stain1_train = self.stain2_train = Stain(channel=None, sign=None, value=None)
        self.stain1_predict = self.stain2_predict = Stain(channel=None, sign=None, value=None)
        self.extra_stains = None
        if self.gating:

            # Training
            self.stain1_train = get_stain_params("stain1_train", conf)
            self.stain2_train = get_stain_params("stain2_train", conf)

            # Predict
            self.stain1_predict = get_stain_params("stain1_predict", conf)
            self.stain2_predict = get_stain_params("stain2_predict", conf)

            # Extra stains for predict
            self.extra_stains = get_extra_stains(conf)

            self._channel_sannity_check()

            # Training stains are separate from the prediction ones; warn if only the latter are set
            if (
                self.prev_trained_model is None
                and self.stain1_train.channel is None
                and self.stain2_train.channel is None
            ):
                print(
                    "WARNING: Gating is on but no training stains are set: the model will be trained on all "
                    "monoculture events, including debris and dead cells. Set stain1_train / stain2_train "
                    "to train on live cells only."
                )

    def _channel_sannity_check(self):
        """
        Checks whether a channel provided by the user is actually amont those on the .fcs files.
        """
        basic_stains = [self.stain1_train, self.stain2_train, self.stain1_predict, self.stain2_predict]

        if self.prev_trained_model is None:
            _, data_df = fcsparser.parse(list(self.blank_files)[0], reformat_meta=True)
        else:
            _, data_df = fcsparser.parse(list(self.coculture_files)[0], reformat_meta=True)

        all_channels = data_df.columns

        for stain in basic_stains:
            if stain.channel is not None and stain.channel not in all_channels:
                raise ValueError(f"Channel provided for gating {stain.channel} not present in the .fcs files provided.")

        for stain in self.extra_stains:
            if stain not in all_channels:
                raise ValueError(f"Channel provided for gating {stain} not present in the .fcs files provided.")

        print("Valid channel names.")

    def train_model(self):
        """
        A wrapper for the main training model - related CellScanner functions.
        """
        from cellscanner.scripts.apply_umap import process_files
        from cellscanner.scripts.nn import prepare_for_training, train_neural_network

        print("\nAbout to preprocess input files.")
        cleaned_data = process_files(
            n_events = self.events, umap_n_neighbors=self.n_neighbors,
            umap_min_dist=self.umap_min_dist, nonblank_threshold=self.nn_non_blank,
            blank_threshold=self.nn_blank, species_files_names_dict=self.all_species,
            blank_files=self.blank_files, working_directory=self.output_dir,
            stain_1=self.stain1_train, stain_2=self.stain2_train,
            seed=self.seed,
            exclude_channels=self.exclude_channels,
        )
        print("Files processed. Preparing for training:")
        X_whitened, y_categorical, self.scaler, self.le = prepare_for_training(
            cleaned_data=cleaned_data,
            scaler=self.scaler,
            le=self.label_encoder,
            scaling_constant=self.scaling_constant,
            working_directory=self.output_dir
        )
        print("Read to train the model..")
        self.model, self.cs_uncertainty_threshold = train_neural_network(
            fold_count=self.folds,
            epochs=self.epochs,
            batch_size=self.batch_size,
            patience=self.early_stopping_patience,
            X=X_whitened,
            y=y_categorical,
            species_names=self.le.classes_,
            working_directory=self.output_dir,
            seed=self.seed
        )
        print("Model complete!")

    def predict_coculture(self):
        """
        A wrapper for the running prediction step - related CellScanner functions.
        In case where several co-culture files have been provided (samples), CellScanner makes its prediction per sample
        and in the end merges them in a single file.
        """
        from cellscanner.scripts.helpers import merge_prediction_results, time_based_dir
        from cellscanner.scripts.run_prediction import predict

        print("About to start predicting co-culture profiles.")

        if not all([self.model, self.scaler, self.le]):
            raise ValueError("Please ensure a trained model, scaler, and label encoder are provided before predicting cocultures.")

        prediction_files = set(self.coculture_files)
        references, sources = {}, {}
        if self.correction:
            references, sources = self._correction_references()
            prediction_files |= {f for files in references.values() for f in files}
            names = [os.path.splitext(os.path.basename(f))[0].casefold() for f in prediction_files]
            if len(set(names)) != len(names):
                raise ValueError("For the correction, reference monocultures and co-cultures need distinct file names.")

        multiple_cocultures = True if len(prediction_files) > 1 else False
        self.predict_dir = time_based_dir(
            prefix="Prediction",
            base_path=self.output_dir,
            multiple_cocultures=multiple_cocultures
        )
        os.makedirs(self.predict_dir, exist_ok=True)

        # Keep the configuration used, with any overrides and sample sheet applied, next to the predictions
        with open(os.path.join(self.predict_dir, "config_used.yml"), "w") as f:
            yaml.safe_dump(self.conf_dict, f, sort_keys=False)
        if self.samples_file:
            shutil.copy(self.samples_file, os.path.join(self.predict_dir, "samples_used.csv"))

        for sample_file in sorted(prediction_files):

            sample_id = os.path.basename(sample_file)
            sample, _ = os.path.splitext(sample_id)

            _, data_df = fcsparser.parse(sample_file, reformat_meta=True)

            if 'Time' in data_df.columns:
                data_df = data_df.drop(columns=['Time'])

            # Fall back to the first three channels unless all three requested axes exist
            if not {self.x_axis, self.y_axis, self.z_axis} <= set(data_df.columns):
                self.x_axis, self.y_axis, self.z_axis = data_df.columns[:3]

            # Get thresholds for uncertainty filtering
            if self.filter_out_uncertain and self.uncertainty_threshold is None:
                self.uncertainty_threshold = self.cs_uncertainty_threshold

            # Define common parameters
            predict_params = {
                "sample": sample,
                "model": self.model,
                "scaler": self.scaler,
                "label_encoder": self.le,
                "data_df": data_df,
                "predict_dir": self.predict_dir,
                "x_axis_combo": self.x_axis,
                "y_axis_combo": self.y_axis,
                "z_axis_combo": self.z_axis,
                "gating": self.gating,
                "scaling_constant": self.scaling_constant,
                "filter_out_uncertain": self.filter_out_uncertain,
                "uncertainty_threshold": self.uncertainty_threshold,
                "model_dir": self.prev_trained_model or os.path.join(self.output_dir, "model"),
            }
            # Add specific parameters based on gating
            if self.gating:
                predict_params.update({
                    "stain1": self.stain1_predict,
                    "stain2": self.stain2_predict,
                    "extra_stains": self.extra_stains
                })

            # Call predict function; df is the prediction dataframe after entropy filtering if step is applied
            predict(**predict_params)

        if multiple_cocultures:

            print("Merge prediction of all samples into a single file.")
            merge_prediction_results(self.predict_dir, "prediction")
            if self.filter_out_uncertain:
                merge_prediction_results(self.predict_dir, "unfiltered")

            print("Merge prediction and uncertainties single file.")
            merge_prediction_results(self.predict_dir, "uncertainty")

        if self.correction:
            self._write_correction(references, sources)

    def _correction_references(self):
        """
        Reference monocultures for the recalls of each species of the model: the held-out reference files if given
        for that species, otherwise its training monocultures.

        :return: ``{species: [files]}`` and ``{species: "held-out" | "training"}``
        """
        species = [c for c in self.le.classes_ if c != "Blank"]
        training = getattr(self, "all_species", None) or {}
        references, sources = {}, {}
        for name in species:
            if self.reference_files.get(name):
                references[name], sources[name] = sorted(self.reference_files[name]), "held-out"
            elif training.get(name):
                references[name], sources[name] = sorted(training[name]), "training"
        missing = [name for name in species if name not in references]
        if missing:
            raise ValueError(f"The correction needs reference monocultures for every species of the model; none for {missing}.")
        return references, sources

    def _write_correction(self, references, sources):
        """Corrects the co-cultures' composition for misclassification and writes the tables next to the counts."""
        import pandas as pd

        from cellscanner.scripts.correction import run_correction

        def counts_of(file, kind):
            stem = os.path.splitext(os.path.basename(file))[0]
            return pd.read_csv(os.path.join(self.predict_dir, f"{stem}_{kind}.csv"), index_col=0)["count"]

        kinds = [("prediction_counts", "")]
        if self.filter_out_uncertain:
            kinds.append(("unfiltered_counts", "_unfiltered"))
        pd.DataFrame(
            [{"species": s, "source": sources[s], "files": ";".join(os.path.basename(f) for f in files)}
             for s, files in references.items()]
        ).to_csv(os.path.join(self.predict_dir, "correction_references.csv"), index=False)

        self.correction_tables = {}
        for kind, suffix in kinds:
            samples = {os.path.splitext(os.path.basename(f))[0]: counts_of(f, kind) for f in sorted(self.mixture_files)}
            refs = {s: [counts_of(f, kind) for f in files] for s, files in references.items()}
            table, matrix, warnings = run_correction(samples, refs, sources)
            table.to_csv(os.path.join(self.predict_dir, f"corrected_composition{suffix}.csv"), index=False)
            matrix.round(5).to_csv(os.path.join(self.predict_dir, f"recall_matrix{suffix}.csv"))
            if warnings:
                with open(os.path.join(self.predict_dir, f"correction_warnings{suffix}.txt"), "w") as f:
                    f.write("\n".join(warnings) + "\n")
            label = "unfiltered counts" if suffix else "counts"
            print(f"Corrected composition ({label}): {os.path.join(self.predict_dir, f'corrected_composition{suffix}.csv')}")
            for warning in warnings:
                print(f"WARNING (correction, {label}): {warning}")
            self.correction_tables[suffix or "filtered"] = table


def apply_overrides(conf: dict, overrides: list | None):
    """
    Applies ``--set`` overrides to a configuration. ``name=value`` sets the parameter's ``value``;
    ``name.key=value`` sets another key of it (e.g. ``stain1_train.value=5000``, ``output_directory.path=out``).
    Values are read as YAML, so numbers, true/false, null and lists ([PerCP-H, PerCP-A]) work.
    """
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects name=value, not {item!r}.")
        name, raw = item.split("=", 1)
        name, _, key = name.strip().partition(".")
        if name not in conf:
            raise ValueError(f"--set {item}: {name!r} is not a parameter of the configuration file.")
        entry = conf[name] if isinstance(conf[name], dict) else {}
        entry[key or "value"] = yaml.safe_load(raw)
        conf[name] = entry


def apply_cli_options(conf: dict, args):
    """Applies the --output and --predict-blanks options to a configuration."""
    if getattr(args, "output", None):
        conf["output_directory"] = {"path": args.output}
    if getattr(args, "predict_blanks", False):
        conf["predict_blanks"] = {"value": True}
    if getattr(args, "correct", False):
        conf["correction"] = {"value": True}


def run_batch(args):
    """
    Batch run: splits a sample sheet into groups and trains and predicts each group separately,
    in its own folder. A failing group is reported and the next one runs.

    :return: 0 if every group finished, 1 otherwise
    """
    import copy
    import csv
    import traceback
    from datetime import datetime

    from cellscanner.scripts.samples import apply_samples, group_samples, read_samples

    base = load_yaml(args.config)
    apply_overrides(base, args.set)
    apply_cli_options(base, args)
    if (base.get("prev_trained_model") or {}).get("path"):
        raise ValueError("Batch runs train one model per group: leave prev_trained_model empty.")
    samples = read_samples(args.batch)
    groups = group_samples(samples, args.group_by)
    if args.only:
        unknown = sorted(set(args.only) - {g[0] for g in groups})
        if unknown:
            raise ValueError(f"--only: unknown group(s) {unknown}; the groups are {[g[0] for g in groups]}.")
        groups = [g for g in groups if g[0] in args.only]

    print(f"{len(groups)} group(s) from {args.batch}" + (f", grouped by {', '.join(args.group_by)}" if args.group_by else ""))
    for group_id, members in groups:
        counts = {k: sum(m["kind"] == k for m in members) for k in ("mono", "coculture", "blank", "reference")}
        refs = f", {counts['reference']} references" if counts["reference"] else ""
        print(f"  {group_id}: {counts['mono']} monocultures, {counts['coculture']} co-cultures, {counts['blank']} blanks{refs}")
    if args.dry_run:
        print("Dry run: nothing was trained. Remove --dry-run to run the batch.")
        return 0

    outdir = (base.get("output_directory") or {}).get("path") or ("/media" if os.getcwd() == "/app" else ".")
    batch_dir = os.path.abspath(os.path.join(outdir, "Batch_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")))
    os.makedirs(batch_dir)
    shutil.copy(args.batch, os.path.join(batch_dir, "samples_used.csv"))
    print(f"Results: {batch_dir}")

    failed = 0
    corrected = []
    with open(os.path.join(batch_dir, "batch_status.csv"), "w", newline="") as status_file:
        status = csv.writer(status_file)
        status.writerow(["group", "status", "monocultures", "cocultures", "blanks", "folder", "error"])
        for group_id, members in groups:
            group_dir = os.path.join(batch_dir, group_id)
            os.makedirs(group_dir)
            conf = copy.deepcopy(base)
            conf.pop("samples", None)
            apply_samples(conf, members)
            conf["output_directory"] = {"path": group_dir}
            conf["prev_trained_model"] = {"path": None}
            config_path = os.path.join(group_dir, "config.yml")
            with open(config_path, "w") as f:
                yaml.safe_dump(conf, f, sort_keys=False)

            print(f"\n=== {group_id} ===")
            error = ""
            try:
                cs = CellScannerCLI(argparse.Namespace(config=config_path), conf=conf)
                cs.train_model()
                cs.predict_coculture()
                for mode, table in (getattr(cs, "correction_tables", None) or {}).items():
                    corrected.append(table.assign(group=group_id, counts=mode))
            except Exception as e:
                failed += 1
                error = f"{type(e).__name__}: {e}"
                with open(os.path.join(group_dir, "error.log"), "w") as f:
                    f.write(traceback.format_exc())
                print(f"Group {group_id} failed: {error} (details in {group_dir}/error.log)")
            finally:
                # Free the TensorFlow state of this group's model before the next one
                try:
                    from tensorflow.keras import backend

                    backend.clear_session()
                except Exception:
                    pass
            counts = [sum(m["kind"] == k for m in members) for k in ("mono", "coculture", "blank")]
            status.writerow([group_id, "failed" if error else "finished", *counts, group_dir, error])
            status_file.flush()

    if corrected:
        import pandas as pd

        table = pd.concat(corrected, ignore_index=True)
        table[["group", "counts"] + [c for c in table.columns if c not in ("group", "counts")]].to_csv(
            os.path.join(batch_dir, "corrected_composition.csv"), index=False
        )
    print(f"\n{len(groups) - failed} of {len(groups)} group(s) finished; see {batch_dir}/batch_status.csv")
    return 1 if failed else 0


def load_yaml(yaml_file: str):
    """
    Load a yaml file

    :param yaml_file: path to the YAML file
    :return: A ``dict`` with the YAML file parameters
    :rtype: dict
    """
    with open(yaml_file, 'r') as f:
        try:
            config = yaml.safe_load(f)
            return config
        except yaml.YAMLError as exc:
            print(f"Error in configuration file: {exc}")
            sys.exit(1)


def parse_dicts(dir_list: [dict], entity: str, names: str=None):
    """
    Processes a list of directory info to extract file paths and optionally map them to names.
    If ``names`` is provided, returns a ``tuple`` including a set of file paths and a dictionary with the labels assigned as keys
    and their corresponding files as values.
    Otherwise, returns only the set of file paths.

    :param dir_list: List containing directory info, each with 'path' and 'filenames'.
    :param entity: The entity being processed (e.g., "species_files").
    :param names  The key to map filenames to names (labels). If omitted, only file paths are returned.

    :return all_files: A set of file paths
    :rtype: set
    :retur all_maps: A dictionary mapping names to file paths.
    :rtype: dict
    """
    all_files = set()
    if names:
        all_maps = {}

    for dir in dir_list:

        case_dir = dir["directory"]

        # Get pathway
        case_dir_path = case_dir["path"]
        if case_dir_path is None:
            raise ValueError(f"Please specify path for the {entity} in the configuration file.")
        if case_dir_path[0] == "~":
            case_dir_path = os.path.expanduser(case_dir_path)

        # Get filenames
        filenames = case_dir.get("filenames")
        if filenames is None:
            filenames = os.listdir(case_dir_path)
        files = [os.path.join(case_dir_path, x) for x in filenames]

        # Map filenames to labels
        if names:
            species_names = case_dir[names]
            if species_names is None:
                raise ValueError(f"""
                    Please provide {entity} in your configuration file.
                    Make sure you have as many filenames as {entity} and have the names
                    in the same order as their corresponding filenames so CellScanner can map them."""
                )

            if len(species_names) != len(files):
                raise ValueError(
                    f"{entity} in {case_dir_path}: {len(files)} files but {len(species_names)} {names}. "
                    f"Give one name per file, in the same order as the filenames."
                )

            # Add the files of this directory to each species' list; a species can span several directories
            for name, file in zip(species_names, files):
                all_maps.setdefault(name, []).append(file)

        # Update filenames set with filenames of running directory
        all_files.update(files)

    return (all_files, all_maps) if names else all_files


def load_suggested_threshold(model_dir: str):
    """
    Uncertainty threshold suggested when the model in ``model_dir`` was trained, as saved in its
    ``training_parameters.yml``; ``None`` if the file or the entry is missing (models from older versions).
    """
    path = os.path.join(model_dir, "training_parameters.yml")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("suggested_uncertainty_threshold")


def get_param_value(param: str, conf: dict):
    """
    Get values of a specific parameter from the YAML configuration file

    :param param: Parameter to get their value
    :param conf: Parameters as loaded from the YAML file
    """
    # Only fall back to the default when a key is truly empty, so 0 / False are kept
    entry = conf.get(param) or {}
    v = next((entry[k] for k in ("value", "name", "path") if entry.get(k) is not None), None)
    if v is None:
        v = entry.get("default")
    if v is None and param not in ["prev_trained_model"]:
        raise ValueError(f"Provide a value to the {param} parameter, or set back the default value based on the config.yml template.")
    return v


def get_extra_stains(conf: dict):
    """
    Get extra stains provided by the user

    :return: A dictionary with channel name as key and a set with the sign, threshold and label of the stain as their value
    """
    extra_stains = {}
    extras = conf.get("extra_stains").get("stains")
    for stain in  extras:
        channel = stain.get("channel")
        sign = stain.get("sign")
        threshold = stain.get("value")
        label = stain.get("label")
        if all(x is not None for x in (channel, sign, threshold, label)):
            extra_stains[channel]  = (sign, threshold, label)
    return extra_stains


def get_stain_params(stain: str, conf: dict):
    """
    Build a Stain instance based on the configuration file.

    :param stain: Stain entry on the config.yaml file; it can take one of the following values:
    ``stain1_train``, ``stain2_train``, ``stain1_predict``, ``stain2_predict``, ``extra_stains``
    :param conf: A dictionary with channel name as key and a set with the sign, threshold and label of the stain as their value
    """
    # Get params from the yaml file
    params = conf.get(stain)
    channel = params.get("channel")
    sign = params.get("sign")
    value = params.get("value")
    return build_stain(stain, channel, sign, value)


def build_stain(stain: str, channel: str, sign: str, value: int):
    """
    Builds a :class:`Stain`  based on the user's settings, as loaded by the :func:`get_stain_params`

    :param stain: Stain name as mentioned in the configuration YAML file to in process
    :param channel: Name of the channel
    :param channel: Sign of the relationship needs to hold; can be either ``>``, ``<`` in the GUI version,
    or ``higher_than``, ``lower_than`` in the CLI
    :param value: Threshold of the channel value
    """
    from cellscanner.scripts.helpers import Stain

    # Check if all stain params are there
    if not all([sign, value]) and channel is not None:
        missing = [k for k, v in {"channel": channel, "sign": sign, "value": value}.items() if v is None]
        raise ValueError(f"Please provide {' and '.join(missing)} for {stain}.")

    elif channel is None:
        return Stain(channel=None, sign=None, value=None)

    return Stain(channel=channel, sign=sign, value=value)


def main():
    """Entry point of the ``cellscanner`` command."""
    parser = argparse.ArgumentParser(description="CellScanner Command Line Interface")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to the configuration file (.yml)")
    parser.add_argument("--version", "-v", action="version", version=f"CellScanner {__version__}")
    parser.add_argument(
        "--samples", help="Sample sheet (CSV with file, kind, species) listing the input files, instead of the "
        "blank_files / species_files / coculture_files blocks of the configuration file",
    )
    parser.add_argument(
        "--batch", metavar="SAMPLES_CSV",
        help="Batch run: train and predict one model per group of this sample sheet, each in its own folder",
    )
    parser.add_argument(
        "--group-by", nargs="+", default=[], metavar="COLUMN",
        help="With --batch: sample-sheet columns that define the groups (e.g. timepoint condition); "
        "within a group, each species combination of the co-cultures gets its own model",
    )
    parser.add_argument(
        "--only", nargs="+", metavar="GROUP",
        help="With --batch: run only these groups, by the names a --dry-run prints (e.g. to rerun failed groups)",
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="NAME=VALUE",
        help="Override a configuration value, e.g. --set seed=7 or --set stain1_train.value=5000; repeatable",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Check the inputs and show what would run, without training"
    )
    parser.add_argument(
        "--output", "-o", metavar="FOLDER", help="Folder for the results; overrides output_directory"
    )
    parser.add_argument(
        "--correct", action="store_true",
        help="Also correct the co-cultures' composition for misclassification, using the recalls of reference "
        "monocultures predicted with the same model (see the correction tutorial)",
    )
    parser.add_argument(
        "--predict-blanks", action="store_true",
        help="Also predict the blank files, as a control: blank events assigned to a species estimate false positives",
    )

    # Parse the arguments
    args = parser.parse_args()
    if (args.group_by or args.only) and not args.batch:
        parser.error("--group-by and --only need --batch")
    if args.batch and args.samples:
        parser.error("use either --batch or --samples")

    # Output redirected to a file on Windows uses a legacy code page, which cannot write the
    # Keras progress bar; replace such characters instead of stopping the run
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    print(f"CellScanner v{__version__}")
    if args.batch:
        try:
            sys.exit(run_batch(args))
        except (ValueError, FileNotFoundError) as e:
            sys.exit(f"ERROR: {e}")

    try:
        cs = CellScannerCLI(args)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"ERROR: {e}")

    if args.dry_run:
        if cs.model is None:
            print(f"Would train on {len(cs.blank_files)} blank file(s) and monocultures of "
                  + ", ".join(f"{sp} ({len(files)} files)" for sp, files in cs.all_species.items()))
        else:
            print(f"Would use the trained model in {cs.prev_trained_model}")
        print(f"Would predict {len(cs.coculture_files)} co-culture file(s); results in {cs.output_dir}")
        if cs.correction:
            held_out = sorted(cs.reference_files)
            print("Correction: recalls from held-out references for " + (", ".join(held_out) or "no species")
                  + "; other species use their training monocultures")
        print("Dry run: nothing was trained. Remove --dry-run to run.")
        sys.exit(0)

    if cs.model is None:
        cs.train_model()

    cs.predict_coculture()


if __name__ == "__main__":
    main()
