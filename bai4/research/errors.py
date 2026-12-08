"""Evaluate held-out predictions and stratify the baseline errors."""

from collections import Counter
from joblib import load
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from common import digest, read_json, write_csv, write_json
from word_audio import FeatureConfig, WORD_IDS
from word_lexicon import N_PHON


def metrics(truth, ranking):
    return {"n": len(truth), "correct": int((ranking[:, 0] == truth).sum()),
            "accuracy": float((ranking[:, 0] == truth).mean()),
            "macro_f1": float(f1_score(truth, ranking[:, 0], labels=WORD_IDS, average="macro", zero_division=0)),
            **{f"top{k}": float((ranking[:, :k] == truth[:, None]).any(axis=1).mean()) for k in (3, 5)}}


def by_group(truth, ranking, groups, name):
    rows = []
    for group in dict.fromkeys(groups):
        mask = groups == group
        rows.append({name: str(group), "n": int(mask.sum()),
                     "correct": int((truth[mask] == ranking[mask, 0]).sum()),
                     "accuracy": float((truth[mask] == ranking[mask, 0]).mean()),
                     **{f"top{k}": float((ranking[mask, :k] == truth[mask, None]).any(axis=1).mean())
                        for k in (3, 5)}})
    return rows


def plot_confusions(directory, matrix, labels, edges):
    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    ticks = [f"{word:02d}" for word in WORD_IDS]
    ax.set_xticks(np.arange(len(ticks)), ticks, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(ticks)), ticks, fontsize=7)
    ax.set(xlabel="Predicted word ID", ylabel="Reference word ID", title="Held-out confusion matrix")
    fig.colorbar(image, ax=ax, label="WAVs")
    fig.savefig(directory / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
    pairs = edges[:15]
    nodes = sorted({row[k] for row in pairs for k in ("truth", "predicted")})
    angles = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
    points = dict(zip(nodes, np.column_stack([np.cos(angles), np.sin(angles)]), strict=True))
    for row in pairs:
        arrow = FancyArrowPatch(points[row["truth"]], points[row["predicted"]],
                               connectionstyle="arc3,rad=0.15", arrowstyle="-|>", mutation_scale=14,
                               shrinkA=8, shrinkB=9, linewidth=0.5 + row["n"] * .45,
                               color="#236b86", alpha=.75)
        ax.add_patch(arrow)
    for word, (x, y) in points.items():
        ax.scatter(x, y, s=50, color="#16445b")
        ax.text(1.16 * x, 1.16 * y, f"{word:02d} {labels[word]}", ha="center", va="center", fontsize=9)
    ax.set(xlim=(-1.43, 1.43), ylim=(-1.43, 1.43), aspect="equal", title="Most frequent directed confusions")
    ax.axis("off")
    fig.savefig(directory / "confusion_graph.png", dpi=140)
    plt.close(fig)


def analyze(directory, paths, folds, protocol):
    folds = sorted(folds)
    output = directory / "errors" / ("folds-" + "-".join(map(str, folds)))
    blocks, timing, fold_metrics, global_scores = [], [], [], []
    for fold in folds:
        root = directory / f"fold{fold}"
        validation = load(paths[fold - 1])
        with np.load(root / "scores.npz", allow_pickle=False) as stored:
            block = {k: stored[k] for k in ("speaker", "truth", "frames", "scores")}
            block["file"] = stored["filenames"]
            if (not np.array_equal(stored["words"], WORD_IDS)
                    or not np.array_equal(block["file"], validation["validation"]["file"])):
                raise ValueError(f"Score cache differs from fold {fold}.")
            if "bank_names" in stored and "global" in stored["bank_names"]:
                index = np.flatnonzero(stored["bank_names"] == "global")[0]
                global_scores.append(stored["bank_scores"][index])
        block["fold"] = np.full(len(block["file"]), fold)
        blocks.append(block)
        speed = read_json(root / "timing.json")
        wav_timing = root / "wav_inference.json"
        score_hash = digest(root / "scores.npz")
        wav_speed = read_json(wav_timing) if wav_timing.exists() else {}
        if wav_speed.get("scores_sha256") != score_hash:
            wav_speed = {}
        timing.append({"fold": fold, **speed, "scores_sha256": score_hash,
                       "wav_to_score_seconds": wav_speed.get("wav_to_score_seconds"),
                       "wav_to_score_ms_per_wav": wav_speed.get("wav_to_score_ms_per_wav")})
        ranking = np.asarray(WORD_IDS)[np.argsort(-block["scores"], axis=1, kind="stable")]
        fold_metrics.append({"fold": fold, **metrics(block["truth"], ranking)})
    arrays = {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
    if len(set(arrays["file"])) != len(arrays["file"]):
        raise ValueError("An utterance occurs in more than one held-out fold.")
    truth, points = arrays["truth"], arrays["scores"]
    order = np.argsort(-points, axis=1, kind="stable")
    ranking = np.asarray(WORD_IDS)[order]
    best = np.take_along_axis(points, order[:, :2], axis=1)
    best_other = np.where(ranking[:, 0] == truth, best[:, 1], best[:, 0])
    signed = points[np.arange(len(truth)), truth - 1] - best_other
    phones = np.asarray([N_PHON[int(word)] for word in truth])
    feature = FeatureConfig(**protocol["feature"])
    duration = arrays["frames"] * (1000 * feature.hop_length / feature.sample_rate)
    bounds = protocol["speech_duration_boundaries_ms"]
    bin_labels = [f"<{bounds[0]}"] + [f"{a}–<{b}" for a, b in zip(bounds, bounds[1:])] + [f"≥{bounds[-1]}"]
    bins = np.asarray(bin_labels)[np.digitize(duration, bounds)]
    rows = []
    for i, filename in enumerate(arrays["file"]):
        rows.append({"file": str(filename), "speaker": str(arrays["speaker"][i]), "fold": int(arrays["fold"][i]),
                     "truth": int(truth[i]), "predicted": int(ranking[i, 0]),
                     "top5_words": " ".join(map(str, ranking[i, :5])),
                     "truth_rank": int(np.flatnonzero(ranking[i] == truth[i])[0]) + 1,
                     "frames": int(arrays["frames"][i]), "speech_ms_estimate": float(duration[i]),
                     "phonemes": int(phones[i]), "top1_top2_margin": float(best[i, 0] - best[i, 1]),
                     "top1_top2_margin_per_frame": float((best[i, 0] - best[i, 1]) / arrays["frames"][i]),
                     "truth_vs_best_other": float(signed[i]),
                     "truth_vs_best_other_per_frame": float(signed[i] / arrays["frames"][i])})
    write_csv(output / "predictions.csv", rows)
    write_csv(output / "by_speaker.csv", by_group(truth, ranking, arrays["speaker"], "speaker"))
    write_csv(output / "by_duration.csv", by_group(truth, ranking, bins, "speech_ms_estimate"))
    write_csv(output / "by_phoneme_count.csv", by_group(truth, ranking, phones, "phonemes"))
    write_csv(output / "by_word.csv", by_group(truth, ranking, truth, "word_id"))
    write_csv(output / "by_fold.csv", fold_metrics)
    write_csv(output / "timing.csv", timing)
    matrix = confusion_matrix(truth, ranking[:, 0], labels=WORD_IDS)
    write_csv(output / "confusion_matrix.csv", [
        {"truth": word, **dict(zip(map(str, WORD_IDS), matrix[i].tolist(), strict=True))}
        for i, word in enumerate(WORD_IDS)
    ])
    labels = validation["labels"]
    edges = [{"truth": a, "predicted": b, "n": count, "truth_word": labels[a], "predicted_word": labels[b]}
             for (a, b), count in sorted(Counter(
                 (int(a), int(b)) for a, b in zip(truth, ranking[:, 0], strict=True) if a != b
             ).items(), key=lambda item: (-item[1], item[0]))]
    write_csv(output / "confusion_edges.csv", edges, ("truth", "predicted", "n", "truth_word", "predicted_word"))
    plot_confusions(output, matrix, labels, edges)
    correct = ranking[:, 0] == truth
    margin = (best[:, 0] - best[:, 1]) / arrays["frames"]
    efficiency = {"fit_seconds_total": sum(row["fit_seconds"] for row in timing),
                  "scoring_seconds_total": sum(row["score_seconds"] for row in timing),
                  "scoring_ms_per_cached_wav": 1000 * sum(row["score_seconds"] for row in timing) / len(truth),
                  "fold_model_bytes": [row["model_bytes"] for row in timing]}
    if all(row["wav_to_score_seconds"] is not None for row in timing):
        efficiency["wav_to_score_ms_per_wav"] = 1000 * sum(row["wav_to_score_seconds"] for row in timing) / len(truth)
    summary = {**metrics(truth, ranking), "folds": folds, **efficiency,
               "median_top1_top2_margin_per_frame_correct": float(np.median(margin[correct])) if correct.any() else None,
               "median_top1_top2_margin_per_frame_error": float(np.median(margin[~correct])) if (~correct).any() else None}
    if len(global_scores) == len(folds):
        global_rank = np.asarray(WORD_IDS)[np.argsort(-np.concatenate(global_scores), axis=1, kind="stable")]
        global_ok = truth == global_rank[:, 0]
        summary["global_bank_only"] = metrics(truth, global_rank)
        summary["d1_vs_global"] = {"fixed": int((correct & ~global_ok).sum()),
                                   "regressions": int((~correct & global_ok).sum())}
    write_json(output / "summary.json", summary)
    print(f"errors · {summary['correct']}/{summary['n']} · top3 {summary['top3']:.3%} · top5 {summary['top5']:.3%}",
          flush=True)
