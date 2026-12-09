"""Use the existing V12 fit and score functions with the frozen recipe."""

from pathlib import PurePosixPath

import numpy as np

from common import LEGACY
from word_audio import WORD_IDS, FeatureConfig
from word_hmm import EMConfig, HMMConfig, fit_recognizer
from word_v4 import Recipe
from word_v10 import Trial
from word_v11 import Norm, _normalize_train
from word_v12 import (
    MapConfig, _fit_cluster_models, _fit_options, _normalization, _normalize_input,
    _raw, _scores, _train_clusters, fit_clusters,
)

NAME = "v12"
SOURCE_FILES = tuple(LEGACY / name for name in (
    "word_hmm.py", "word_v10.py", "word_v11.py", "word_v12.py", "word_lexicon.py",
))


def recipe(protocol):
    config = protocol["baseline"]
    return Recipe(FeatureConfig(**protocol["feature"]), HMMConfig(7, config["trial"]["n_mixes"]),
                  EMConfig(**config["em"]), config["require_final_state"])


def fit(train, protocol, jobs):
    config = protocol["baseline"]
    spec = MapConfig(**config["map"])
    trial = Trial(**config["trial"])
    training_recipe = recipe(protocol)
    norm = Norm(**config["normalization"])
    features, stats = _normalize_train(train, norm)
    normalization = _normalization(norm, config["minimum_folder_wavs"], stats)
    common = fit_recognizer(features, train["word_id"], training_recipe.hmm, training_recipe.em,
                            **_fit_options(train, trial, normalization, jobs))
    common.require_final_state = training_recipe.final_state
    clusters = fit_clusters(train, spec.k)
    assignments = _train_clusters(train, clusters)
    scaled = [common.scaler.transform(sequence) for sequence in features]
    adapted = _fit_cluster_models(common, scaled, train["word_id"], assignments,
                                  spec, training_recipe, trial, jobs)
    return {"common": common, "adapted": adapted}


def banks(model):
    common = model["common"]
    adapted = model["adapted"]
    return {**{f"cluster{key}": group for key, group in adapted.items()}, "global": common.models}


def input_features(model, part):
    folders = [PurePosixPath(name).parent.as_posix() for name in part["file"]]
    return _normalize_input(_raw(part), folders, model["common"].normalization)


def score(model, part):
    names_and_models = banks(model)
    if any(tuple(group) != WORD_IDS for group in names_and_models.values()):
        raise ValueError("A model bank does not use the canonical word order.")
    features = input_features(model, part)
    common = model["common"]
    per_bank = np.stack([_scores(common, group, features) for group in names_and_models.values()])
    return {"bank_names": np.asarray(tuple(names_and_models)), "bank_scores": per_bank,
            "scores": per_bank.max(axis=0)}
