"""
Line gating, if asked, is applied to remove entries corresponding to dead and/or debris cells.
Remaining entries from all .fcs files are combined.
UMAP is then applied to reduce dimensionality of the data.
Nearest Neighbors are calculated and a filtering step is applied where only entries whose neighbours have the same label
are kept for the training of the Neural Network step.
"""

import os
from datetime import datetime
from typing import TYPE_CHECKING

import fcsparser
import numpy as np
import pandas as pd
import umap
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import __version__
from .helpers import Stain, apply_gating, save_run_parameters
from .illustrations import umap_plot
from .nn import prepare_for_training

if TYPE_CHECKING:
    from .TrainingModel import TrainModelPanel  # Import only for static type checkers


def process_file(
    file: str,
    species_name: str,
    n_events: int,
    stain_1: Stain,
    stain_2: Stain,
    model_dir: str,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Processes import .fcs files by first gating (if asked) and then sampling their entries
    to only keep a subset of them for the training step.

    :param file: Path to the .fcs file
    :param species_name: Name of the species corresponding to the .fcs file
    :param n_events: Number of entries of the .fcs file to keep for model training
    :param stain_1: User parameters for the (live/dead) staining
    :param stain_2: User parammeters for the (cells/debris) staining
    :param model_dir: Path for model-related output files to be saved
    :param seed: Random seed for sampling the entries, for reproducible runs

    :return: The gated (if asked) and sampled entries of the .fcs file to be used for the model training
    """
    _, df = fcsparser.parse(file, reformat_meta=True)
    if "Time" in df.columns:
        df = df.drop(columns=["Time"])  # Remove Time column

    if stain_1.channel is None and stain_2.channel is None:
        if species_name == "Blank":
            print(f"Blank file, used without gating: {file}")
        else:
            print(f"No training gating for {species_name}; all events can be used: {file}")

    else:
        print(f"Gating file: {file}")

        # Apply gating
        with open(os.path.join(model_dir, "gating_input_data.txt"), "a") as f:
            # Writing species name and original number of entries
            f.write(f"species name: {species_name}\n")
            f.write(f"original number of entries: {df.shape}\n")

            # Apply gating process
            try:
                gated_df, _ = apply_gating(df, stain_1, stain_2)
                print(f"Gating performed fine for file: {file}")
            except Exception as e:
                e.add_note(
                    f"Error applying gating for species {species_name}, file {file}: {e}"
                )
                raise

            # Print and write columns to the file
            f.write(f"df.columns: {df.columns.tolist()}\n")
            f.write(f"gated_df.columns: {gated_df.columns.tolist()}\n")

            # Apply gating for stain 1 if channel is not None: keep cells, drop debris
            if isinstance(stain_1, Stain) and stain_1.channel:
                gating_condition = gated_df["cell"] == True
                gating_condition = gating_condition.reindex(df.index, fill_value=False)
                df = df[gating_condition]

                f.write(f"number of entries after gating for stain1: {df.shape}\n")

            # Apply gating for stain 2 if channel is not None: keep live, drop dead
            if isinstance(stain_2, Stain) and stain_2.channel:
                gating_condition = gated_df["dead"] == False
                gating_condition = gating_condition.reindex(df.index, fill_value=False)
                df = df[gating_condition]

                f.write(f"number of entries after gating for stain2: {df.shape}\n")

            if df.empty:
                raise ValueError(
                    f"Gating removed every event of {file} ({species_name}). "
                    "Please check the gating thresholds."
                )
            print(f"{species_name}: {len(df)} events kept after gating.")

    # Keep a subset of the entries for the training part
    sampled_df = df.sample(n=min(n_events, len(df)), random_state=seed)
    sampled_df["Species"] = species_name

    return sampled_df


def process_files(TrainPanel: "TrainModelPanel" = None, **kwargs):
    """
    This function behaves differently depending on how it is called:
    - When used from the GUI, it receives an instance of :class:`TrainPanel`.
    - When used from the CLI, it receives a set of keyword arguments provided through the config.yml file.

    The function applies process_file(), in both blank and monoculture .fcs files.
    It then merges the filtered entries in a single df which transforms using the StandardScaler() to apply UMAP.

    :param TrainPanel: An instance of the :class:`TrainPanel` when called from the GUI.
    :param kwargs: User parameter settings as keyword arguments when called from the CLI.

    :return: In case of the CLI, the filtered entries are returned (``cleaned_df``).
    """
    gui = False
    if type(TrainPanel).__name__ == "TrainModelPanel":
        # Imported here so that the CLI, which never takes this branch, does not need PyQt5
        from .GUIhelpers import get_stains_from_panel

        # Read parameters from the GUI
        params = {
            "n_events": int(TrainPanel.event_combo.currentText()),
            "umap_n_neighbors": int(
                TrainPanel.umap_nneighbors_combo.combo.currentText()
            ),
            "umap_min_dist": float(TrainPanel.umap_mindist_combo.combo.currentText()),
            "nonblank_threshold": int(TrainPanel.nn_nonblank_combo.combo.currentText()),
            "blank_threshold": int(TrainPanel.nn_blank_combo.combo.currentText()),
            "species_files_names_dict": TrainPanel.file_panel.species_files,
            "blank_files": TrainPanel.file_panel.blank_files,
            "working_directory": TrainPanel.file_panel.working_directory,
            "seed": TrainPanel.seed.spin_box.value(),
            "exclude_channels": [
                c.strip()
                for c in TrainPanel.exclude_channels_input.text().split(",")
                if c.strip()
            ],
        }

        # NOTE (Haris Zafeiropoulos, 2025-03-31):
        # If gating is not been clicked at all, stain_1 and stain_2 will be blank stains
        stain_1, stain_2 = get_stains_from_panel(TrainPanel)

        gui = True

    else:
        # Read parameters from kwargs
        required_keys = [
            "n_events",
            "umap_n_neighbors",
            "umap_min_dist",
            "blank_files",
            "blank_threshold",
            "nonblank_threshold",
            "species_files_names_dict",
            "working_directory",
            "stain_1",
            "stain_2",
        ]
        params = {key: kwargs[key] for key in required_keys}
        params["seed"] = kwargs.get("seed")
        params["exclude_channels"] = kwargs.get("exclude_channels") or []
        stain_1, stain_2 = params["stain_1"], params["stain_2"]

    # A missing stain (None) means "no gate", like an empty one
    stain_1 = stain_1 if stain_1 is not None else Stain(channel=None, sign=None, value=None)
    stain_2 = stain_2 if stain_2 is not None else Stain(channel=None, sign=None, value=None)

    # Extract parameters into variables for later use
    n_events = params["n_events"]
    umap_n_neighbors = params["umap_n_neighbors"]
    umap_min_dist = params["umap_min_dist"]
    nonblank_threshold = params["nonblank_threshold"]
    blank_threshold = params["blank_threshold"]
    species_files_names_dict = params["species_files_names_dict"]
    blank_files = params["blank_files"]
    working_directory = params["working_directory"]
    seed = params["seed"]
    exclude_channels = params["exclude_channels"]
    model_dir = os.path.join(working_directory, "model")
    os.makedirs(model_dir, exist_ok=True)

    # gating_input_data.txt is appended to once per input file; start it fresh for each run
    gating_log = os.path.join(model_dir, "gating_input_data.txt")
    if os.path.exists(gating_log):
        os.remove(gating_log)

    # Keep track of the training settings next to the model; later training steps add to this file
    training_params_file = os.path.join(model_dir, "training_parameters.yml")
    if os.path.exists(training_params_file):
        os.remove(training_params_file)
    save_run_parameters(
        training_params_file,
        {
            "cellscanner_version": __version__,
            "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "interface": "GUI" if gui else "CLI",
            **{k: v for k, v in params.items() if k not in ("stain_1", "stain_2")},
            "stain1_train": stain_1,
            "stain2_train": stain_2,
        },
    )

    # Build a map between the species name and their index on the key list
    label_map = {
        species_name: idx
        for idx, species_name in enumerate(species_files_names_dict.keys())
    }
    # Add Blanks as the last ones
    label_map["Blank"] = len(label_map)

    # Process files for all species dynamically
    all_species_dataframes = []
    for species_name, species_files in species_files_names_dict.items():
        species_dataframes = []
        for sp_file in species_files:
            try:
                species_dataframes.append(
                    process_file(
                        file=sp_file,
                        species_name=species_name,
                        n_events=n_events,
                        stain_1=stain_1,
                        stain_2=stain_2,
                        model_dir=model_dir,
                        seed=seed,
                    )
                )
            except Exception as e:
                e.add_note(f"Error while processing species file {species_name}: {e}")
                raise

        all_species_dataframes.append(species_dataframes)

    # Process blanks
    blank_dataframes = []
    blank_stain = Stain(channel=None, sign=None, value=None)
    for blank_file in sorted(blank_files):  # sorted: the CLI passes a set, whose order varies between runs
        try:
            blank_dataframes.append(
                process_file(
                    file=blank_file,
                    species_name="Blank",
                    n_events=n_events,
                    stain_1=blank_stain,
                    stain_2=blank_stain,
                    model_dir=model_dir,
                    seed=seed,
                )
            )
        except Exception as e:
            e.add_note(f"Error while processing blank file {blank_file}: {e}")
            raise

    # Combine data
    print("Build unified dataframe")
    combined_df = pd.concat(
        [
            df
            for species_dataframes in all_species_dataframes
            for df in species_dataframes
        ]
        + blank_dataframes
    )

    # Training keeps only live cells, so the model never sees the dead-cell stain at the values dead cells have
    if (
        isinstance(stain_2, Stain)
        and stain_2.channel
        and stain_2.channel not in exclude_channels
    ):
        print(
            f"NOTE: Training removes dead cells with {stain_2.channel}, so the model never sees the values dead cells "
            f"have in this channel, yet it uses it as an input. It can make sense to exclude channels the training "
            f"never sees in full, e.g. exclude_channels: [{stain_2.channel}] (and its -A/-H counterpart)."
        )

    # Channels excluded from the model inputs (e.g. stain channels) are left out of UMAP and training;
    # gating above still used them. The scaler records the remaining channels, so prediction uses the same ones.
    if exclude_channels:
        missing = [c for c in exclude_channels if c not in combined_df.columns]
        if missing:
            raise ValueError(
                f"Channels to exclude not found in the .fcs files: {missing}. "
                f"Available channels: {[c for c in combined_df.columns if c != 'Species']}"
            )
        combined_df = combined_df.drop(columns=exclude_channels)
        if combined_df.shape[1] < 2:
            raise ValueError("No channels left for training after excluding channels.")
        print(f"Channels excluded from the model inputs: {exclude_channels}")

    columns_to_plot = combined_df.columns.difference(
        ["Species"]
    ).tolist()  # All column names except of those in the list
    data_subset = combined_df[columns_to_plot].values

    # -----------------------------------------------
    # Implement dimensionality reduction using UMAP
    # -----------------------------------------------

    print("Run UMAP...")

    # Scale: (x - u) / s
    scaled_data_subset = StandardScaler().fit_transform(data_subset)

    # Init a reducer based on user's settings
    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=umap_n_neighbors,
        min_dist=umap_min_dist,
        random_state=seed,  # NOTE: a fixed random_state makes UMAP run single-threaded
    )

    # Run UMAP: Fit and transform the data
    embedding = reducer.fit_transform(scaled_data_subset)

    mapped_labels = combined_df["Species"].map(label_map).values

    # Nearest Neighbors filtering
    print("Instantiate the Nearest Neighbors Model")
    nn = NearestNeighbors(n_neighbors=50)

    print("Fit the Model to the Data")
    nn.fit(embedding)

    print("Find Nearest Neighbors")
    _, indices = nn.kneighbors(embedding)

    # Entries are parsed and indices of those that the one of the following cases applies are kept:
    # If the point is NOT "Blank", keeps it only if enough neighbors have the same label (nonblank_threshold).
    # If the point IS "Blank", keeps it only if enough neighbors are also "Blank" (blank_threshold).
    indices_to_keep = []
    for i in range(len(embedding)):
        neighbor_labels = mapped_labels[indices[i][1:]] if len(indices[i]) > 1 else []
        if mapped_labels[i] != label_map["Blank"]:
            nonblank_neighbors = np.sum(neighbor_labels == mapped_labels[i])
            if nonblank_neighbors >= nonblank_threshold:
                indices_to_keep.append(i)
        else:
            blank_neighbors = np.sum(neighbor_labels == label_map["Blank"])
            if blank_neighbors >= blank_threshold:
                indices_to_keep.append(i)

    # Only entries kept after NN filtering are kept to be used for the training of the NN model
    cleaned_data = combined_df.iloc[indices_to_keep]

    # A class left with (almost) no entries is either silently dropped from the model or breaks
    # the stratified train/validation split, so stop here with an explicit message
    kept_counts = cleaned_data["Species"].value_counts()
    print(f"Entries kept per class after NN filtering: {kept_counts.to_dict()}")
    too_few = {
        name: int(kept_counts.get(name, 0))
        for name in label_map
        if kept_counts.get(name, 0) < 2
    }
    if too_few:
        raise ValueError(
            f"After nearest-neighbour filtering, too few entries are left for {too_few}. "
            f"Entries kept per class: {kept_counts.to_dict()}. "
            "Try lowering the non-blank/blank neighbour thresholds, increasing the number of events, "
            "or revisiting the gating thresholds."
        )

    # Plot UMAP before filtering
    umap_plot(combined_df, embedding, model_dir, "Before", None)

    # Plot UMAP after filtering
    umap_plot(cleaned_data, embedding, model_dir, "After", indices_to_keep)
    print("Data processing and UMAP filtering successful.")

    # Exit function based on interface
    if gui:
        TrainPanel.cleaned_data = cleaned_data
        prepare_for_training(TrainPanel)

    return cleaned_data
