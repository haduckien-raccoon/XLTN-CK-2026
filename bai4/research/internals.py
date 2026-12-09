"""Export HMM parameters and analyze state usage on held-out WAVs."""

from joblib import load
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from common import digest, inference_part, read_json, write_csv, write_json, write_npz
from word_audio import FeatureConfig
from word_v11 import Norm, _normalize_train

PARAMETERS = ("means", "covars", "weights", "transmat", "startprob")
CHANNELS = ("global_reference", "best_reference", "best_prediction")
OCCUPANCY_THRESHOLD = 0.01


def export_parameters(path, model_banks):
    arrays = {}
    for name, models in model_banks.items():
        for word, model in models.items():
            if model.covariance_type != "diag":
                raise ValueError("Expected diagonal GMM covariances.")
            prefix = f"{name}__word{word:02d}__"
            arrays.update({prefix + key: getattr(model, key + "_") for key in PARAMETERS})
    write_npz(path, **arrays)


def cross_word_neighbors(models, fold, labels):
    states = [(word, state) for word, model in models.items() for state in range(model.n_components)]
    means, variances = [], []
    for word, state in states:
        model = models[word]
        weights = model.weights_[state]
        mean = weights @ model.means_[state]
        variance = weights @ (model.covars_[state] + (model.means_[state] - mean) ** 2)
        means.append(mean)
        variances.append(variance)
    means, variances = np.asarray(means), np.asarray(variances)
    # Symmetric KL of the moment-matched diagonal Gaussians, averaged over MFCC dimensions.
    delta = means[:, None, :] - means[None, :, :]
    left, right = variances[:, None, :], variances[None, :, :]
    symmetric_kl = 0.25 * (left / right + right / left - 2 + delta**2 * (1 / left + 1 / right)).mean(axis=2)
    words = np.asarray([word for word, _ in states])
    symmetric_kl[words[:, None] == words[None, :]] = np.inf
    closest = symmetric_kl.argmin(axis=1)
    euclidean = cdist(means, means)
    rows = [
        {"fold": fold, "word_id": word, "word": labels[word], "state": state,
         "neighbor_word_id": states[j][0], "neighbor_word": labels[states[j][0]],
         "neighbor_state": states[j][1], "mutual": bool(closest[j] == i),
         "symmetric_kl_per_dimension": float(symmetric_kl[i, j]), "mean_euclidean": float(euclidean[i, j])}
        for i, ((word, state), j) in enumerate(zip(states, closest, strict=True))
    ]
    return rows, float(np.median(symmetric_kl[np.isfinite(symmetric_kl)]))


def align(model, frames):
    score, posterior = model.score_samples(frames)
    viterbi_score, path = model.decode(frames, algorithm="viterbi")
    emissions = model._compute_log_likelihood(frames)
    if (not np.isfinite([score, viterbi_score]).all() or not np.isfinite(emissions).all()
            or not np.allclose(posterior.sum(axis=1), 1.0) or not np.isin(np.diff(path), (0, 1)).all()):
        raise ValueError("Invalid Viterbi path, posterior or emission scores.")
    return score, viterbi_score, path, posterior, emissions


def export_frames(target, validation, model, scores, method, fold, hop_ms):
    model_banks = method.banks(model)
    bank_names = scores["bank_names"]
    gold = scores["truth"]
    pred = scores["words"][scores["scores"].argmax(axis=1)]
    best_by_word = scores["bank_scores"].argmax(axis=0)
    lengths = scores["frames"]
    offsets = np.r_[0, np.cumsum(lengths)]
    max_states = max(hmm.n_components for models in model_banks.values() for hmm in models.values())
    shape = (len(CHANNELS), offsets[-1], max_states)
    posteriors, emissions = np.full(shape, np.nan), np.full(shape, np.nan)
    alignments = np.empty(shape[:2], dtype=np.int16)
    words = np.stack([gold, gold, pred])
    banks = np.stack([
        np.full(len(gold), "global"), bank_names[best_by_word[np.arange(len(gold)), gold - 1]],
        bank_names[best_by_word[np.arange(len(gold)), pred - 1]],
    ])
    states = np.empty_like(words)
    log_likelihood, viterbi_score = np.empty_like(words, dtype=float), np.empty_like(words, dtype=float)
    durations, occupancies = [], []
    features = method.input_features(model, inference_part(validation))
    common = model["common"]
    stopped_before_last = np.zeros(len(CHANNELS), dtype=int)
    with threadpool_limits(limits=1):
        for row, sequence in enumerate(features):
            frames = common.scaler.transform(sequence)
            sl = slice(offsets[row], offsets[row + 1])
            cache = {}
            for c, name in enumerate(CHANNELS):
                bank, word = str(banks[c, row]), int(words[c, row])
                hmm = model_banks[bank][word]
                key = (bank, word)
                if key not in cache:
                    cache[key] = align(hmm, frames)
                score, best, path, posterior, emission = cache[key]
                cached = scores["bank_scores"][np.flatnonzero(bank_names == bank)[0], row, word - 1]
                if not np.isclose(score, cached, rtol=0, atol=1e-7):
                    raise ValueError("Alignment likelihood differs from the V12 score cache.")
                states[c, row] = hmm.n_components
                stopped_before_last[c] += path[-1] != hmm.n_components - 1
                log_likelihood[c, row], viterbi_score[c, row] = score, best
                posteriors[c, sl, :hmm.n_components] = posterior
                emissions[c, sl, :hmm.n_components] = emission
                alignments[c, sl] = path
                info = {"fold": fold, "channel": name, "file": str(scores["filenames"][row]),
                        "speaker": str(scores["speaker"][row]), "bank": bank, "word_id": word,
                        "n_states": hmm.n_components}
                starts = np.r_[0, np.flatnonzero(np.diff(path)) + 1]
                for first, last in zip(starts, np.r_[starts[1:], len(path)], strict=True):
                    durations.append({**info, "state": int(path[first]), "start_frame": int(first),
                                      "stop_frame_exclusive": int(last), "duration_frames": int(last - first),
                                      "duration_ms": float((last - first) * hop_ms),
                                      "right_censored": bool(last == len(path))})
                hard = np.bincount(path, minlength=hmm.n_components)
                for state, soft in enumerate(posterior.sum(axis=0)):
                    occupancies.append({**info, "state": state, "soft_frames": float(soft),
                                        "hard_frames": int(hard[state]), "total_frames": len(path)})
    write_npz(target / "frames.npz", channels=np.asarray(CHANNELS), filenames=scores["filenames"],
              speaker=scores["speaker"], offsets=offsets, truth=gold, predicted=pred,
              bank=banks, word_id=words, n_states=states, alignment=alignments,
              posterior=posteriors, emission_logp=emissions, log_likelihood=log_likelihood,
              viterbi_logp=viterbi_score)
    write_csv(target / "state_occupancy.csv", occupancies)
    write_csv(target / "duration_events.csv", durations)
    return occupancies, durations, dict(zip(CHANNELS, stopped_before_last.tolist(), strict=True))


def state_summary(occupancy, events):
    groups = {}
    completed = {}
    for row in events:
        key = tuple(row[k] for k in ("fold", "channel", "bank", "word_id", "state"))
        completed.setdefault(key, [])
        if not row["right_censored"]:
            completed[key].append(row["duration_ms"])
    for row in occupancy:
        key = tuple(row[k] for k in ("fold", "channel", "bank", "word_id", "state"))
        groups.setdefault(key, []).append(row)
    rows = []
    for key, entries in sorted(groups.items()):
        durations = completed.get(key, [])
        total = sum(row["total_frames"] for row in entries)
        soft = sum(row["soft_frames"] for row in entries) / total
        rows.append(dict(zip(("fold", "channel", "bank", "word_id", "state"), key, strict=True)) | {
            "utterances": len(entries), "total_frames": total, "soft_occupancy": soft,
            "hard_occupancy": sum(row["hard_frames"] for row in entries) / total,
            "viterbi_visit_rate": sum(row["hard_frames"] > 0 for row in entries) / len(entries),
            "terminal_state": key[-1] == entries[0]["n_states"] - 1,
            "completed_segments": len(durations),
            "median_completed_ms": float(np.median(durations)) if durations else None,
            "p90_completed_ms": float(np.percentile(durations, 90)) if durations else None,
        })
    return rows


def export_training_frames(path, train, model, models, protocol):
    """Keep supervised training alignments in a separate cache for future methods."""
    norm = Norm(**protocol["baseline"]["normalization"])
    features, _ = _normalize_train(train, norm)
    lengths = np.array([len(sequence) for sequence in features])
    offsets = np.r_[0, np.cumsum(lengths)]
    scaler = model["common"].scaler
    words = train["word_id"]
    n_states = np.asarray([models[int(word)].n_components for word in words])
    size = (offsets[-1], max(n_states))
    posterior, emissions = np.full(size, np.nan, dtype=np.float32), np.full(size, np.nan, dtype=np.float32)
    alignment = np.empty(offsets[-1], dtype=np.int16)
    log_likelihood, viterbi_logp = np.empty(len(words)), np.empty(len(words))
    with threadpool_limits(limits=1):
        for i, (word, sequence) in enumerate(zip(words, features, strict=True)):
            columns = n_states[i]
            frames = slice(offsets[i], offsets[i + 1])
            score, best, states, soft, logp = align(models[int(word)], scaler.transform(sequence))
            alignment[frames] = states
            posterior[frames, :columns] = soft
            emissions[frames, :columns] = logp
            log_likelihood[i], viterbi_logp[i] = score, best
    write_npz(path, filenames=np.asarray(train["file"]), copy_type=train["copy_type"],
              speaker=train["speaker"], word_id=words, n_states=n_states, offsets=offsets,
              alignment=alignment, posterior=posterior, emission_logp=emissions,
              log_likelihood=log_likelihood, viterbi_logp=viterbi_logp)


def analyze(directory, paths, folds, method, protocol):
    if not all(hasattr(method, name) for name in ("banks", "input_features")):
        raise ValueError("HMM diagnostics require banks() and input_features().")
    target = directory / "internals" / ("folds-" + "-".join(map(str, sorted(folds))))
    states, neighbors = [], []
    fold_info = []
    config = FeatureConfig(**protocol["feature"])
    for fold in sorted(folds):
        record = load(paths[fold - 1])
        root = directory / f"fold{fold}"
        model = load(root / "model.joblib")
        fit = read_json(root / "fit.json")
        if digest(root / "model.joblib") != fit["model_sha256"]:
            raise ValueError(f"Wrong HMM checkpoint in fold {fold}.")
        model_banks = method.banks(model)
        part = record["validation"]
        output = target / f"fold{fold}"
        export_parameters(output / "parameters.npz", model_banks)
        with np.load(root / "scores.npz", allow_pickle=False) as scores:
            if not (np.array_equal(scores["filenames"], part["file"])
                    and np.array_equal(scores["truth"], part["word_id"])):
                raise ValueError("Score cache file inventory differs from fold cache.")
            occupancy, durations, early_stop = export_frames(output, part, model, scores, method, fold,
                                                              1000 * config.hop_length / config.sample_rate)
        if method.NAME == "v12":
            export_training_frames(output / "train_frames.npz", record["train"], model,
                                   model_banks["global"], protocol)
        states.extend(state_summary(occupancy, durations))
        nearest, typical_distance = cross_word_neighbors(model_banks["global"], fold, record["labels"])
        neighbors.extend(nearest)
        fold_info.append({"fold": fold, "models": sum(map(len, model_banks.values())),
                          "utterances": len(part["file"]), "duration_events": len(durations),
                          "training_alignments": len(record["train"]["file"]) if method.NAME == "v12" else 0,
                          "right_censored": sum(row["right_censored"] for row in durations),
                          "viterbi_stops_before_last": early_stop,
                          "median_all_cross_word_kl_per_dimension": typical_distance,
                          "model_sha256": fit["model_sha256"], "scores_sha256": digest(root / "scores.npz")})
        print(f"fold{fold} · saved HMM parameters and {len(part['file'])} alignments × {len(CHANNELS)}", flush=True)
    write_csv(target / "state_summary.csv", states)
    write_csv(target / "cross_word_neighbors.csv", neighbors)
    global_rows = [row for row in states if row["channel"] == "global_reference"]
    never = [row for row in global_rows if row["viterbi_visit_rate"] == 0]
    low = [row for row in global_rows if row["soft_occupancy"] < OCCUPANCY_THRESHOLD]
    duration_medians = [row["median_completed_ms"] for row in global_rows if row["completed_segments"]]
    write_json(target / "summary.json", {
        "folds": fold_info, "global_reference_state_slots": len(global_rows),
        "global_reference_viterbi_never_visited": len(never),
        "global_reference_soft_occupancy_below_1pct": len(low),
        "global_reference_low_occupancy_terminal": sum(row["terminal_state"] for row in low),
        "median_of_global_state_completed_duration_medians_ms": float(np.median(duration_medians)),
        "median_nearest_cross_word_symmetric_kl_per_dimension": float(np.median(
            [row["symmetric_kl_per_dimension"] for row in neighbors])),
        "mutual_nearest_cross_word_state_pairs": sum(row["mutual"] for row in neighbors) // 2,
    })
