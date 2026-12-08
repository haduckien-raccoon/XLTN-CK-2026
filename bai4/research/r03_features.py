"""Cache label-blind candidate features for R03 from the V12 and R01 models."""

import argparse
from pathlib import Path
from time import perf_counter, sleep

from joblib import load
from numba import njit, prange, set_num_threads
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import digest, fingerprint, inference_part, read_json, save_model, write_json, write_npz
from r01_inputs import FOLDS, add_inputs, inner_record, outer_record
from r01_prototypes import medoid, sample_pairwise, score_packed
from r01_scores import score_root
from r02_sharing import forward, log_pair
from r03_inputs import load_trained, model_key, next_group, pair_from_r02, setup
import v12
from word_audio import WORD_IDS
from word_v4 import _pack

FEATURES = ("F1", "F2", "F3", "F4", "F5", "F6")


def tasks():
    held = {(tuple(sorted((outer, speaker))), speaker) for outer in FOLDS for speaker in FOLDS if speaker != outer}
    held |= {(tuple(sorted((outer, next_group(outer), speaker))), speaker)
             for outer in FOLDS for speaker in FOLDS if speaker not in (outer, next_group(outer))}
    return [((), fold) for fold in FOLDS] + sorted(held, key=lambda x: (len(x[0]), x[0], x[1]))


def feature_root(args, baseline, hmm_root, dtw_root):
    key = {"hmm_cache": hmm_root.name, "dtw_cache": dtw_root.name, "source": digest(Path(__file__)),
           "baseline": read_json(baseline / "manifest.json")["run_id"]}
    path = args.output.resolve() / "r03" / "features" / fingerprint(key)[:20]
    write_json(path / "manifest.json", key)
    return path


def feature_path(root, excluded, group):
    return root / (f"exclude-{model_key(excluded)}" if excluded else "outer") / f"group{group}.npz"


def fit_medoids(part):
    indices = np.flatnonzero(part["copy_type"] == "orig")
    mfcc = [part["features"][i] for i in indices]
    word = part["word_id"][indices]
    scaler = StandardScaler().fit(np.concatenate(mfcc))
    sequences = []
    for k in WORD_IDS:
        samples = [scaler.transform(mfcc[i]) for i in np.flatnonzero(word == k)]
        d = sample_pairwise(samples)
        sequences.append(samples[medoid(d, np.arange(len(samples)))])
    return {"scaler": scaler, "sequences": sequences}


def obtain_medoids(path, dtw_root, train, excluded, group, model_sha):
    reused = pair_from_r02(excluded) if excluded else group
    if not excluded or reused:
        partition = "outer" if not excluded else "inner"
        source = dtw_root / f"fold{reused}" / partition
        manifest = read_json(source / "manifest.json")
        if (manifest["model_sha256"] != digest(source / "model.joblib")
                or set(manifest["sources"]["train_speakers"]) != set(train["speaker"])):
            raise ValueError("R01 medoids came from a different speaker partition.")
        ref = load(source / "model.joblib")
        return {"scaler": ref["scaler"], "sequences": [c[0].sequence for c in ref["methods"]["A3"]]}
    if path.exists():
        model = load(path)
        if model["source_model"] != model_sha:
            raise ValueError("Medoid model cache disagrees with the partition.")
        return model
    model = fit_medoids(train)
    model["source_model"] = model_sha
    save_model(path, model)
    return model


def load_features(path):
    manifest = read_json(path.with_suffix(".json"))
    if manifest["features_sha256"] != digest(path):
        raise ValueError("R03 candidate feature cache checksum failed.")
    with np.load(path, allow_pickle=False) as npz:
        value = dict(npz)
    if (len(value["file_id"]) != 208 or len(np.unique(value["speaker"])) != 4
            or any(not np.isfinite(value[name]).all() for name in (*FEATURES, "scores"))):
        raise ValueError("Invalid R03 evaluation feature inventory.")
    return value


def basic_features(scores, frames):
    normalized = scores / np.asarray(frames)[:, None]
    order = np.argsort(-normalized, axis=1, kind="stable")
    rank = np.argsort(order, axis=1, kind="stable")
    leaders = np.take_along_axis(normalized, order[:, :2], axis=1)
    centered = normalized - normalized.mean(axis=1, keepdims=True)
    standard = centered / np.maximum(normalized.std(axis=1, keepdims=True), 1e-12)
    reference = np.broadcast_to(leaders[:, :1], normalized.shape)
    margin = np.broadcast_to(leaders[:, :1] - leaders[:, 1:2], normalized.shape)
    return np.stack((normalized, normalized - reference, standard, rank / 51, margin), axis=2)


def acoustics(mfcc):
    statics = mfcc[:, :13]
    regions = np.array_split(statics[:, :8], 3)
    return np.r_[statics.mean(axis=0), mfcc.std(axis=0), *(r.mean(axis=0) for r in regions)]


def hmm_arrays(model):
    banks = v12.banks(model)
    common = banks["global"]
    models = list(common.values())
    offsets = np.r_[0, np.cumsum([hmm.n_components for hmm in models])]
    stay = np.concatenate([m.transmat_.diagonal() for m in models])
    step = np.concatenate([np.r_[m.transmat_.diagonal(1), 0.] for m in models])
    covar = np.concatenate([m.covars_ for m in models])
    mixtures = np.concatenate([m.weights_ for m in models])
    means = np.stack([np.concatenate([m.means_ for m in bank.values()]) for bank in banks.values()])
    with np.errstate(divide="ignore"):
        return means, covar, np.log(mixtures), offsets, np.log(stay), np.log(step)


@njit(parallel=True, cache=True)
def emission_matrix(gaussian, mixture):
    rows, cols = gaussian.shape[0], len(mixture)
    out = np.empty((rows, cols))
    for i in prange(rows):
        for j in range(cols):
            out[i, j] = log_pair(gaussian[i, 2*j] + mixture[j, 0], gaussian[i, 2*j+1] + mixture[j, 1])
    return out


@njit(cache=True)
def align_summary(emission, stay, step):
    t, n = emission.shape
    forward = np.full((t, n), -np.inf)
    best = np.full((t, n), -np.inf)
    predecessor = np.zeros((t, n), dtype=np.bool_)
    forward[0, 0] = best[0, 0] = emission[0, 0]
    for i in range(1, t):
        forward[i, 0] = forward[i-1, 0] + stay[0] + emission[i, 0]
        best[i, 0] = best[i-1, 0] + stay[0] + emission[i, 0]
        for j in range(1, min(i+1, n)):
            a, b = best[i-1, j] + stay[j], best[i-1, j-1] + step[j-1]
            predecessor[i, j] = b > a
            best[i, j] = max(a, b) + emission[i, j]
            forward[i, j] = log_pair(forward[i-1, j] + stay[j],
                                     forward[i-1, j-1] + step[j-1]) + emission[i, j]
    end = best[-1].argmax()
    score = -np.inf
    for j in range(n):
        score = log_pair(score, forward[-1, j])
    selected = np.empty(t)
    path = np.zeros(n)
    state = end
    for i in range(t-1, -1, -1):
        path[state] += 1
        selected[i] = emission[i, state]
        state -= int(predecessor[i, state])
    backward = np.zeros((t, n))
    for i in range(t-2, -1, -1):
        backward[i, -1] = stay[-1] + emission[i+1, -1] + backward[i+1, -1]
        for j in range(n-2, -1, -1):
            backward[i, j] = log_pair(stay[j] + emission[i+1, j] + backward[i+1, j],
                                      step[j] + emission[i+1, j+1] + backward[i+1, j+1])
    entropy, certainty = 0., 0.
    occupancy = np.zeros(3)
    for i in range(t):
        highest = 0.
        for j in range(n):
            logp = forward[i, j] + backward[i, j] - score
            if np.isfinite(logp):
                p = np.exp(logp)
                entropy -= p * logp
                highest = max(highest, p)
                occupancy[min(2, 3*j//n)] += p
        certainty += highest
    duration = path[path > 0]
    temporal = np.array([np.log1p(t), duration.mean(), duration.std(), duration.max(),
                         duration[-1] / t, len(duration) / n])
    alignment = np.array([best[-1, end] / t, (best[-1, end] - score) / t, end / max(1, n-1),
                          entropy / t, certainty / t, occupancy[0] / t, occupancy[1] / t, occupancy[2] / t])
    emission_stats = np.empty(14)
    emission_stats[:5] = np.array([selected.mean(), selected.std(), np.quantile(selected, .1),
                                   np.quantile(selected, .5), np.quantile(selected, .9)])
    for k in range(3):
        sl = selected[min(k*t//3,t-1):max(min(k*t//3,t-1)+1, (k+1)*t//3)]
        emission_stats[5+3*k:8+3*k] = np.array([sl.mean(), sl.std(), np.quantile(sl, .1)])
    return temporal, alignment, emission_stats


@njit(parallel=True, cache=True)
def candidate_summaries(emissions, winner, boundaries, offsets, stay, step):
    n, words = winner.shape
    f2, f3, f4 = np.empty((n, words, 6)), np.empty((n, words, 8)), np.empty((n, words, 14))
    for row in prange(n * words):
        i, j = row // words, row % words
        start, stop = boundaries[i], boundaries[i+1]
        a, b = offsets[j], offsets[j+1]
        one, two, three = align_summary(emissions[winner[i,j], start:stop, a:b], stay[a:b], step[a:b])
        f2[i,j], f3[i,j], f4[i,j] = one, two, three
    return f2, f3, f4


def extract(model, part, medoids):
    means, covar, mixture, offsets, stay, step = hmm_arrays(model)
    raw = [part["features"][i] for i in range(len(part["file"]))]
    normalized = v12.input_features(model, inference_part(part))
    x = model["common"].scaler.transform(np.concatenate(normalized))
    boundaries = np.r_[0, np.cumsum([len(seq) for seq in raw])]
    gain = 1 / covar.reshape(-1, x.shape[1])
    shared = (x**2) @ (-.5 * gain.T)
    constant = -.5 * np.log(2 * np.pi * covar.reshape(gain.shape)).sum(axis=1)
    banks, emissions = [], []
    for bank in means:
        mu = bank.reshape(gain.shape)
        slopes = mu * gain
        terms = x @ slopes.T
        terms += shared
        terms += constant - .5 * (mu * slopes).sum(axis=1)
        banks.append(forward(terms, boundaries, offsets, stay, step, mixture.ravel()))
        emissions.append(emission_matrix(terms, mixture))
    points = np.stack(banks)
    scores, winner = points.max(axis=0), points.argmax(axis=0)
    f2, f3, f4 = candidate_summaries(np.stack(emissions), winner, boundaries, offsets, stay, step)
    query = _pack([medoids["scaler"].transform(y) for y in raw])
    references = _pack(medoids["sequences"])
    f5 = score_packed(query.samples, query.boundaries, references.samples, references.boundaries,
                      0, np.zeros(len(raw)), np.zeros(len(WORD_IDS)))
    return {"F1": basic_features(scores, np.diff(boundaries)), "F2": f2, "F3": f3, "F4": f4, "F5": f5[:,:,None],
            "F6": np.stack([acoustics(y) for y in raw]), "scores": scores, "winner": winner.astype(np.uint8),
            "frames": np.diff(boundaries), "truth": part["word_id"], "speaker": part["speaker"],
            "file_id": np.asarray(part["file"])}


def prepare_one(target, excluded, group, prepared, dtw_root, root):
    _, baseline, paths, feature_id, calibration, old, hmm_root = prepared
    if target.exists() and target.with_suffix(".json").exists():
        load_features(target)
        return
    evaluation, ref, score_sha = outer_record(paths[group-1], group, feature_id, baseline)
    val = evaluation["validation"]
    if excluded:
        record, model, source = load_trained(hmm_root, calibration, old, excluded)
        if group not in excluded or set(val["speaker"]) & set(source["train_speakers"]):
            raise ValueError("Candidate features expose a speaker seen by their HMM.")
        sha = source["model_sha256"]
        medoid_path = root / f"exclude-{model_key(excluded)}" / "medoids.joblib"
        expected = None
        if pair_from_r02(excluded) and group == next_group(pair_from_r02(excluded)):
            _, cached, _ = inner_record(calibration, pair_from_r02(excluded))
            expected = cached["scores"]
    else:
        record = evaluation
        path = baseline / f"fold{group}" / "model.joblib"
        sha = digest(path)
        if sha != read_json(path.parent / "fit.json")["model_sha256"]:
            raise ValueError("Outer V12 model digest changed.")
        model = load(path)
        medoid_path = root / f"outer/group{group}-medoids.joblib"
        expected = ref["scores"]
    medoids = obtain_medoids(medoid_path, dtw_root, record["train"], excluded, group, sha)
    start = perf_counter()
    result = extract(model, val, medoids)
    if expected is not None and not np.allclose(result["scores"], expected, rtol=0, atol=1e-7):
        raise ValueError("Candidate scoring disagrees with the pipeline being inherited.")
    write_npz(target, **result)
    write_json(target.with_suffix(".json"), {"excluded_groups": list(excluded), "validation_group": group,
                                             "model_sha256": sha, "outer_inventory_sha256": score_sha,
                                             "features_sha256": digest(target), "seconds": perf_counter() - start})
    print(f"features · {target.parent.name}/{target.stem} · {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use positive jobs.")
    prepared = setup(args)
    _, base, _, feature_id, calibration, _, hmm = prepared
    dtw_root = score_root(args.output.resolve(), base, feature_id, calibration)
    root = feature_root(args, base, hmm, dtw_root)
    print(f"R03 features · {root}", flush=True)
    pending = tasks()
    last_progress = perf_counter()
    set_num_threads(args.jobs)
    with threadpool_limits(limits=args.jobs):
        while pending:
            ready = [(g, f) for g, f in pending if not g or (hmm / model_key(g) / "manifest.json").exists()]
            for excluded, group in ready:
                target = feature_path(root, excluded, group)
                prepare_one(target, excluded, group, prepared, dtw_root, root)
                pending.remove((excluded, group))
                last_progress = perf_counter()
            if pending and not ready:
                if not args.wait or perf_counter() - last_progress > 600:
                    raise FileNotFoundError(f"Missing HMM checkpoints for {pending}.")
                sleep(2)
