"""R04 data, initial parameters, and training-only hard-negative metadata."""

from dataclasses import dataclass
from pathlib import Path

from joblib import load
import numpy as np
import torch

from common import digest, inference_part, read_json
from r01_inputs import FOLDS, inner_record, outer_record
from r02_inputs import locations, read_inner_model
from r03_features import feature_path
from r03_inputs import next_group
from r04_engine import tensors
import v12
from word_audio import WORD_IDS
from word_v11 import Norm, _normalize_train


@dataclass
class Samples:
    x: torch.Tensor
    lengths: torch.Tensor
    sizes: np.ndarray
    truth: torch.Tensor
    speaker: np.ndarray
    file: tuple

    def batch(self, rows):
        width = int(self.sizes[rows].max())
        return self.x[rows, :width], self.lengths[rows], self.truth[rows]


def pack(sequences, part, device, dtype):
    sizes = np.asarray([len(seq) for seq in sequences])
    array = np.zeros((len(sizes), int(sizes.max()), sequences[0].shape[-1]))
    for i, seq in enumerate(sequences):
        array[i,:len(seq)] = seq
    return Samples(torch.as_tensor(array, dtype=dtype, device=device), torch.as_tensor(sizes, device=device),
                   sizes, torch.as_tensor(part["word_id"].astype(np.int64) - 1, device=device),
                   part["speaker"], part["file"])


def prepared_train(record, model, protocol, device):
    part = record["train"]
    features, _ = _normalize_train(part, Norm(**protocol["baseline"]["normalization"]))
    return pack([model["common"].scaler.transform(s) for s in features], part, device, torch.float32)


def prepared_validation(record, model, device, dtype):
    part = record["validation"]
    features = v12.input_features(model, inference_part(part))
    return pack([model["common"].scaler.transform(s) for s in features], part, device, dtype)


def find_r03(output, requested):
    if requested is not None:
        return requested.resolve()
    options = [p for p in (output / "r03" / "runs").glob("*") if (p / "summary.csv").is_file()]
    if len(options) != 1:
        raise ValueError("Select one complete R03 run with --r03.")
    return options[0]


def resolve(args, require_graph=True):
    protocol, baseline, paths, feature_id, calibration, p06, provenance, inner_models = locations(args)
    r03 = find_r03(args.output, args.r03) if require_graph else None
    if r03 is not None:
        info = read_json(r03 / "manifest.json")
        feature = args.output / "r03" / "features" / info["features"]
        if info["folds"] != list(FOLDS) or read_json(feature / "manifest.json")["baseline"] != read_json(
            baseline / "manifest.json",
        )["run_id"]:
            raise ValueError("R03 and R04 refer to different baseline folds.")
    else:
        feature = None
    return protocol, baseline, paths, feature_id, calibration, p06, provenance, inner_models, r03, feature


def partition(resolved, fold, inner):
    _, baseline, paths, feature_id, calibration, p06, provenance, inner_models, _, _ = resolved
    if inner:
        record, scores, info = inner_record(calibration, fold)
        model_path = inner_models / f"fold{fold}"
        model = read_inner_model(model_path, info)
        params = model_path / "parameters.npz"
    else:
        record, scores, score_id = outer_record(paths[fold-1], fold, feature_id, baseline)
        bundle = baseline / f"fold{fold}" / "model.joblib"
        verified = provenance["folds"][fold-1]
        if digest(bundle) != verified["model_sha256"] or score_id != verified["scores_sha256"]:
            raise ValueError("P06 and frozen outer score manifest disagree.")
        model = load(bundle)
        params = p06 / f"fold{fold}" / "parameters.npz"
    return record, scores, model, tensors(params, WORD_IDS), digest(params)


def graph_and_difficulty(resolved, record, fold, inner, device):
    _, _, _, _, _, _, _, _, r03, feature_root = resolved
    calibration = next_group(fold)
    names = [g for g in FOLDS if g != fold and (not inner or g != calibration)]
    excluded = (fold, calibration) if inner else (fold,)
    graph_path = r03 / f"fold{fold}" / ("inner/inner_graph.npz" if inner else "outer_train_graph.npz")
    with np.load(graph_path, allow_pickle=False) as graph:
        counts, weights, graph_files = graph["counts"], graph["weights"], set(graph["file_id"])
        speaker = set(graph["speakers"])
    train = record["train"]
    expected_files = {f for f, kind in zip(train["file"], train["copy_type"], strict=True) if kind == "orig"}
    if speaker != set(train["speaker"]) or expected_files != graph_files or counts.sum() != len(expected_files):
        raise ValueError("R03 confusion graph must contain only this fold's optimization speakers.")
    if (not np.allclose(weights, weights.T) or np.any(np.diag(weights)!=0)
            or (weights<0).any() or not np.isfinite(weights).all()):
        raise ValueError("Invalid confusion graph.")
    difficulty = {}
    for group in names:
        path = feature_path(feature_root, (*excluded, group), group)
        if read_json(path.with_suffix(".json"))["features_sha256"] != digest(path):
            raise ValueError("OOF difficulty feature cache failed integrity check.")
        with np.load(path, allow_pickle=False) as data:
            truth, utterance = data["truth"] - 1, data["file_id"]
            scores = data["scores"]
            rows = np.arange(len(scores))
            target = scores[rows, truth].copy()
            scores[rows, truth] = -np.inf
            margins = (scores.max(axis=1) - target) / data["frames"]
            difficulty.update(zip(utterance, margins, strict=True))
    if set(difficulty) != expected_files:
        raise ValueError("Hard sampling OOF rows do not match training originals.")
    margins = np.asarray([difficulty[key] for key in train["file"]])
    sample_weights = np.ones(len(margins))
    for person in sorted(speaker):
        own = train["speaker"] == person
        cutoff = np.quantile(margins[own], .75)
        sample_weights[own & (margins >= cutoff)] = 3.
    return torch.as_tensor(weights, device=device, dtype=torch.float32), sample_weights, digest(graph_path)


def batches(speaker, size, mode, difficulty, seed):
    rng = np.random.default_rng(seed)
    if mode == "B1":
        order = rng.permutation(len(speaker))
    else:
        groups = [np.flatnonzero(speaker == value) for value in sorted(set(speaker))]
        if len(set(map(len, groups))) != 1:
            raise ValueError("Speaker-balanced schedule expects the frozen balanced corpus.")
        decks = []
        for indices in groups:
            if mode == "B2":
                decks.append(rng.permutation(indices))
            else:
                prob = difficulty[indices] / difficulty[indices].sum()
                decks.append(rng.choice(indices, size=len(indices), replace=True, p=prob))
        matrix = np.stack(decks, axis=1)
        order = matrix[:, rng.permutation(len(groups))].ravel()
    return [order[i:i+size] for i in range(0, len(order), size)]
