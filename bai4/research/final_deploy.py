"""Recognize a new Bài 4 WAV directory using the final checkpoint."""

import argparse
from pathlib import Path
import re

from joblib import load
import matplotlib
matplotlib.use("Agg")
import numpy as np
from scipy.stats import norm

from common import digest, read_json, write_csv, write_json
import final_scoring as scoring
from word_audio import WORD_IDS, extract_features, filename_label, wav_paths
from word_evaluation import export_evaluation


MODES = ("inductive", "online", "batch")


def load_checkpoint(path):
    manifest = path.with_suffix(".json")
    info = read_json(manifest)
    if digest(path) != info["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 differs from its manifest.")
    model = load(path)
    if model["format"] != "bai4-final-v1" or tuple(model["labels"]) != WORD_IDS or set(model["policies"]) != set(MODES):
        raise ValueError("Unsupported final checkpoint format.")
    return model, info


def bank_with_neural(model, neural, sequences):
    # PyTorch is loaded only for a checkpoint using the F1 neural residual.
    import torch
    from r04_data import pack
    from r04_engine import BankedHMM
    from r05_inputs import parameters
    from r08_emission import Residual, Trial, cache, score

    torch.set_num_threads(1)
    engine = BankedHMM(parameters(model), "M0", device="cpu", dtype=torch.float32)
    net = Residual(Trial(**neural["trial"]), engine.valid)
    net.load_state_dict({key: torch.from_numpy(value) for key, value in neural["state"].items()})
    n = len(sequences)
    blind = {"word_id": np.zeros(n, dtype=int), "speaker": np.zeros(n), "file": tuple(range(n))}
    samples = pack(sequences, blind, "cpu", torch.float32)
    return score(engine, net.eval(), cache(engine, samples))


def predict(bundle, raw, speakers, order, mode):
    policy = bundle["policies"][mode]
    method = policy["method"]
    model = bundle["models"][policy["acoustic"]]
    x = scoring.normalize(raw, model, speakers, order, mode)
    lengths = np.asarray([len(s) for s in x])
    points = bank_with_neural(model, policy["neural"], x) if method == "F1" else scoring.banks(model, x)
    if mode == "inductive":
        return scoring.equal_fusion(points, lengths, policy["bank_scale"]), np.zeros(len(x), dtype=bool)
    needs_expert = method in ("F4", "F5")
    if method in ("F3", "F4", "F5"):
        adjusted = scoring.relative_batch_adapt(model, x, points, speakers, order, policy["batch_quantile"])
    else:
        adjusted = scoring.adapted(model, x, points, speakers, order, mode, policy["adaptation"])
    scores, changed = adjusted[:2]
    scores = scores.max(1)
    if method == "F2":
        value = np.log(lengths)[:, None]
        prior = policy["duration"]
        scores = scores / lengths[:, None] + policy["beta"] * (norm.logpdf(value, prior["log_mean"], prior["log_std"]) - value)
    if needs_expert:
        from final_batch import expert_score, features, raw_features
        from numba import get_num_threads, set_num_threads

        set_num_threads(min(4, get_num_threads()))
        tables = features(model, adjusted[2], adjusted[0], raw_features(raw, policy["medoids"]))
        scores = expert_score(policy["expert"], tables)
    return scores, changed


def speaker_group(path):
    if path.parent != Path("."):
        return path.parent.as_posix().casefold()
    # Standalone WAVs may be unlabelled. Only extract an optional speaker prefix.
    stem = re.sub(r"\d{2}$", "", path.stem)
    return stem.casefold() or "speaker"


def folder_order(paths, manifest):
    if manifest is None:
        return np.arange(len(paths))
    listed = [Path(line.strip()).as_posix() for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    expected = [p.as_posix() for p in paths]
    if len(listed) != len(expected) or set(listed) != set(expected):
        raise ValueError("Arrival list must include each relative WAV path exactly once.")
    ranks = {path: i for i, path in enumerate(listed)}
    return np.asarray([ranks[f] for f in expected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", choices=MODES, default="inductive")
    parser.add_argument("--arrival", type=Path, help="One relative WAV path per line, in acquisition order.")
    parser.add_argument("--unlabeled", action="store_true", help="Write predictions for WAVs without teacher labels.")
    args = parser.parse_args()
    bundle, info = load_checkpoint(args.model)
    paths = wav_paths(args.test_dir)
    relative = [p.relative_to(args.test_dir) for p in paths]
    speaker = np.asarray([speaker_group(p) for p in relative])
    order = folder_order(relative, args.arrival)
    raw = [extract_features(path, bundle["feature_config"]) for path in paths]
    scores, used = predict(bundle, raw, speaker, order, args.protocol)
    labels, predictions = bundle["labels"], np.asarray(WORD_IDS)[scores.argmax(1)]
    data = {"protocol": args.protocol, "method": bundle["policies"][args.protocol]["method"],
            "checkpoint_sha256": info["checkpoint_sha256"], "wav_count": len(paths), "adapted_wavs": int(used.sum())}
    if args.unlabeled:
        write_csv(args.output_dir / "test_predictions.csv", [
            {"file": p.as_posix(), "predicted_id": f"{word:02d}", "predicted_label": labels[word]}
            for p, word in zip(relative, predictions, strict=True)])
    else:
        reference = [filename_label(path) for path in paths]
        matrix = export_evaluation(args.output_dir, relative, reference, predictions, labels, "test")
        correct, total = int(np.trace(matrix)), int(matrix.sum())
        data.update({"correct": correct, "accuracy": correct / total, "accuracy_percent": 100 * correct / total})
    write_json(args.output_dir / "test_metrics.json", data)
    print(f"{args.protocol} · {data['method']} · {len(paths)} WAV · {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
