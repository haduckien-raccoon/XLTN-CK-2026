"""V11 · Chuẩn hóa đặc trưng theo thư mục người nói trên nền V4-Both."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from joblib import Parallel, delayed, load, parallel_config
import matplotlib.pyplot as plt
import numpy as np

from word_audio import N_MFCC, WORD_IDS, extract_features
from word_evaluation import export_evaluation, write_csv
from word_feature_cache import VALIDATION_SPEAKERS, normalize
from word_hmm import HMMConfig, fit_recognizer
from word_v4 import refit_v4
from word_v5 import _read_v4
from word_v10 import FORMULAS, Trial, _corpus, _metrics, _qualifies, state_counts

EPSILON = 1e-6
FILE_COUNTS = (5, 10, 26, 52)
ROBUSTNESS_SEEDS = (42, 43, 44)
PITCH_HZ = 165
# Các cấu hình đã đo ở V10; mọi đặc trưng và tăng cường vẫn đến từ V4-Both.
V10_CONTROL = Trial("R3", 2, "split")
V10_RULES = ("R3", "R5")


@dataclass(frozen=True, order=True)
class Norm:
    mode: str
    tau: int = 0

    @property
    def name(self):
        return f"{self.mode}-{self.tau}" if self.tau else self.mode


N0 = Norm("N0")
NORMS = (N0, Norm("N1"), Norm("N2"), Norm("N3", 500), Norm("N3", 2000))


@dataclass(frozen=True)
class Moments:
    n: int
    mean: np.ndarray
    var: np.ndarray


def _moments(sequences):
    frames = np.concatenate(sequences)
    return Moments(len(frames), frames.mean(axis=0), frames.var(axis=0))


def _groups(keys):
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    return groups


def _transform(sequence, group, train, norm):
    mean, var = group.mean, group.var
    if norm.tau and group is not train:
        fraction = group.n / (group.n + norm.tau)
        mean = fraction * mean + (1 - fraction) * train.mean
        var = fraction * var + (1 - fraction) * train.var
    centered = sequence - mean
    return centered if norm.mode == "N1" else centered / (np.sqrt(var) + EPSILON)


def _normalize_train(part, norm):
    packed = part["features"]
    sequences = [packed[i] for i in range(len(part["word_id"]))]
    frames = packed.samples
    train = Moments(len(frames), frames.mean(axis=0), frames.var(axis=0))
    if norm == N0:
        return [normalize(seq, "v4") for seq in sequences], train
    result = sequences.copy()
    for indices in _groups(zip(part["speaker"], part["copy_type"], strict=True)).values():
        group = _moments([sequences[i] for i in indices])
        for i in indices:
            result[i] = _transform(sequences[i], group, train, norm)
    return result, train


def _normalize_folders(sequences, folders, train, norm, n_min, *, sample=None, seed=None):
    if len(sequences) != len(folders):
        raise ValueError("Cần một thư mục cho mỗi WAV.")
    if norm == N0:
        return [normalize(seq, "v4") for seq in sequences]

    groups = _groups(folders)
    if sample is None:
        observed = groups
    else:
        rng = np.random.default_rng(seed)
        observed = {folder: rng.permutation(indices)[:sample].tolist()
                    for folder, indices in groups.items()}
    needs_pool = any(len(indices) < n_min for indices in observed.values())
    pooled = train
    if needs_pool:
        pooled_indices = [i for indices in observed.values() for i in indices]
        if len(pooled_indices) >= n_min:
            pooled = _moments([sequences[i] for i in pooled_indices])

    result = sequences.copy()
    for folder, indices in groups.items():
        samples = observed[folder]
        group = _moments([sequences[i] for i in samples]) if len(samples) >= n_min else pooled
        for i in indices:
            result[i] = _transform(sequences[i], group, train, norm)
    return result


def _score(recognizer, features):
    # Giới hạn lượng khung đưa vào bộ tính emission của mỗi từ.
    guesses = []
    for start in range(0, len(features), 208):
        guesses.append(recognizer.predict_both(features[start:start + 208])[int(recognizer.require_final_state)])
    return np.concatenate(guesses)


def _raw_validation(part):
    return ([part["features"][i] for i in range(len(part["word_id"]))],
            [Path(name).parent for name in part["file"]])


def _fit_fold(path, recipe, trial, norm, n_min, keep_model):
    fold = load(path)
    train, validation = fold["train"], fold["validation"]
    train_features, train_stats = _normalize_train(train, norm)
    raw, folders = _raw_validation(validation)
    validation_features = _normalize_folders(raw, folders, train_stats, norm, n_min)
    states = {word: row["n_states"] for word, row in state_counts(train, trial.rule).items()}
    recognizer = fit_recognizer(
        train_features, train["word_id"], HMMConfig(recipe.hmm.n_states, trial.n_mixes), recipe.em,
        states_by_word=states, mix_init=trial.mix_init, transition_by_length=trial.transition_by_length,
    )
    recognizer.require_final_state = recipe.final_state
    return (trial, norm, fold["fold"], validation["file"], _score(recognizer, validation_features),
            tuple(states.values()), (recognizer, train_stats) if keep_model else None)


def _robustness_fold(path, fitted, norm):
    fold = load(path)
    validation = fold["validation"]
    raw, folders = _raw_validation(validation)
    recognizer, train_stats = fitted
    rows = []
    for m in FILE_COUNTS:
        for seed in ROBUSTNESS_SEEDS:
            normalized = _normalize_folders(raw, folders, train_stats, norm, 1, sample=m, seed=seed)
            guesses = _score(recognizer, normalized)
            rows.append({"norm": norm.name, "fold": fold["fold"], "files_per_folder": m, "seed": seed,
                         "correct": int(np.count_nonzero(guesses == validation["word_id"])),
                         "total": len(guesses)})
    return rows


def _export_robustness(directory, rows, n0_accuracy):
    aggregated = []
    for m in FILE_COUNTS:
        for seed in ROBUSTNESS_SEEDS:
            subset = [row for row in rows if row["files_per_folder"] == m and row["seed"] == seed]
            correct = sum(row["correct"] for row in subset)
            total = sum(row["total"] for row in subset)
            aggregated.append({"norm": subset[0]["norm"], "files_per_folder": m, "seed": seed,
                               "correct": correct, "total": total, "accuracy_pct": 100 * correct / total})
    values = np.array([row["accuracy_pct"] for row in aggregated]).reshape(len(FILE_COUNTS), -1)
    means = values.mean(axis=1)
    # Dùng ngưỡng thấp nhất mà chính điểm đó và các nhóm lớn hơn đều đạt N0.
    passing = [m for i, m in enumerate(FILE_COUNTS) if np.all(means[i:] >= n0_accuracy - 1e-12)]
    n_min = passing[0] if passing else FILE_COUNTS[-1]
    write_csv(directory / "robustness_by_fold.csv", rows)
    write_csv(directory / "robustness_vs_files.csv", aggregated)
    fig, axis = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    axis.fill_between(FILE_COUNTS, values.min(axis=1), values.max(axis=1), alpha=0.17)
    axis.plot(FILE_COUNTS, means, "o-", label=f'{rows[0]["norm"]} · trung bình 3 seed')
    axis.axhline(n0_accuracy, color="tab:orange", linestyle="--", label=f"N0 · {n0_accuracy:.2f}%")
    if passing:
        axis.axvline(n_min, color="0.5", linestyle=":", label=f"N_MIN = {n_min}")
    axis.set(xticks=FILE_COUNTS, xlabel="Số WAV lấy thống kê mỗi thư mục",
             ylabel="Accuracy (%)", title="Độ bền của chuẩn hóa theo thư mục")
    axis.legend()
    fig.savefig(directory / "robustness_vs_files.png", dpi=165)
    plt.close(fig)
    return n_min, bool(passing)


def _heatmap(path, rows, norm):
    values = np.array([[next(row["accuracy_pct"] for row in rows if row["rule"] == rule
                             and row["n_mixes"] == mixes) for mixes in (1, 2, 3)] for rule in V10_RULES])
    fig, axis = plt.subplots(figsize=(7, 3.6), layout="constrained")
    image = axis.imshow(values, cmap="Blues", aspect="auto")
    midpoint = (values.min() + values.max()) / 2
    for r, c in np.ndindex(values.shape):
        axis.text(c, r, f"{values[r, c]:.2f}%", ha="center", va="center",
                  color="white" if values[r, c] > midpoint else "#1e293b")
    fig.colorbar(image, ax=axis, label="Accuracy (%)")
    axis.set(xticks=range(3), xticklabels=(1, 2, 3), yticks=range(len(V10_RULES)),
             yticklabels=[f"{rule} · {FORMULAS[rule]}" for rule in V10_RULES],
             xlabel="nMixes", ylabel="Quy tắc nStates", title=f"Validation V11 · {norm.name}")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def _voice_groups(path, data):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = {(row["spk"], int(row["w"])): float(row["f0_med"] or "nan")
                for row in csv.DictReader(source)}
    pitch = defaultdict(list)
    for speaker, word in zip(data.speakers, data.truth, strict=True):
        pitch[speaker].append(rows[speaker, word])
    medians = {speaker: float(np.nanmedian(values)) for speaker, values in pitch.items()}
    if not np.isfinite(list(medians.values())).all():
        raise ValueError("Cần F0 trung vị và 52 WAV cho mỗi người nói trong bảng EDA.")
    return medians


def validate_v11(fold_paths, full_path, recipe, v4_dir, output_dir, eda_csv, *, jobs=8):
    """So sánh chuẩn hóa, thử số WAV ít và đánh giá lại lưới HMM."""
    data, fold_ids, index = _corpus(full_path, fold_paths)
    baseline = _read_v4(data, fold_ids, v4_dir)
    truth = data.truth
    if len(truth) != 1040 or np.count_nonzero(baseline == truth) != 899:
        raise ValueError("Cần dự đoán V4-Both cho cùng 1.040 WAV với 899 WAV đúng.")
    voice_pitch = _voice_groups(eda_csv, data)
    output_dir.mkdir(parents=True, exist_ok=True)
    table, predictions, models = {}, {}, {}

    def run(pool, specs, n_min, *, keep_models=False):
        fresh = [(trial, norm) for trial, norm in specs if (trial, norm) not in table]
        layouts = defaultdict(list)
        for spec in fresh:
            predictions[spec] = np.zeros(len(truth), dtype=int)
        results = pool(
            delayed(_fit_fold)(path, recipe, trial, norm, n_min, keep_models and norm != N0)
            for trial, norm in fresh for path in fold_paths
        )
        for trial, norm, fold, files, guesses, states, fitted in results:
            key = (trial, norm)
            ix = [index[name] for name in files]
            predictions[key][ix] = guesses
            layouts[key].extend(states)
            if fitted is not None:
                models[norm, fold] = fitted
            print(f"{norm.name} · {trial.name} · fold {fold} · {sum(guesses == truth[ix])}/{len(ix)}",
                  flush=True)
        for trial, norm in fresh:
            key = (trial, norm)
            guesses = predictions[key]
            if not np.isin(guesses, WORD_IDS).all():
                raise ValueError(f"Thiếu dự đoán ở cấu hình {trial.name} / {norm.name}.")
            states = layouts[key]
            table[key] = {
                "trial": trial.name, **asdict(trial), "norm": norm.name, "tau": norm.tau,
                "n_states_rule": FORMULAS[trial.rule], "s_min": min(states), "s_max": max(states),
                "s_mean": float(np.mean(states)), **_metrics(truth, baseline, guesses),
                **{f"fold_{fold}_pct": 100 * float((guesses == truth)[fold_ids == fold].mean())
                   for fold in range(1, len(fold_paths) + 1)},
            }

    def rank(spec):
        trial, norm = spec
        row = table[spec]
        return (-row["correct"], norm, row["s_mean"] * trial.n_mixes, trial.name)

    ablation = [(V10_CONTROL, norm) for norm in NORMS]
    control = V10_CONTROL, N0
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=jobs, return_as="generator_unordered") as pool:
            run(pool, ablation, 1, keep_models=True)
            n0_accuracy = table[control]["accuracy_pct"]
            norm_rows = [table[spec] for spec in ablation]
            write_csv(output_dir / "validation_norm_ablation.csv", norm_rows)
            ablation_winner = min(ablation, key=rank)
            best_speaker = min(ablation[1:], key=rank)
            robustness_norm = best_speaker[1]
            batches = pool(delayed(_robustness_fold)(path, models[robustness_norm, fold], robustness_norm)
                           for fold, path in enumerate(fold_paths, 1))
            rows = sorted((row for batch in batches for row in batch),
                          key=lambda row: (row["files_per_folder"], row["seed"], row["fold"]))
            n_min, threshold_found = _export_robustness(output_dir, rows, n0_accuracy)
            models.clear()

            winning_norm = ablation_winner[1]
            grid = [(replace(V10_CONTROL, rule=rule, n_mixes=mixes), winning_norm)
                    for rule in V10_RULES for mixes in (1, 2, 3)]
            run(pool, grid, n_min)

    grid_rows = [table[spec] for spec in grid]
    write_csv(output_dir / "validation_grid.csv", grid_rows)
    _heatmap(output_dir / "validation_heatmap.png", grid_rows, winning_norm)

    candidate = min((spec for spec in table if spec[1] != N0), key=rank)
    n0_best = min((spec for spec in table if spec[1] == N0), key=rank)
    comparison = _metrics(truth, predictions[n0_best], predictions[candidate])
    accepted = _qualifies(table[candidate]) and comparison["net"] > 0
    selected = candidate if accepted else n0_best
    deployed = predictions[selected]
    export_evaluation(
        output_dir, [Path(name) for name in data.files], list(zip(data.speakers, truth, strict=True)),
        deployed, data.labels, "validation", folds=fold_ids,
    )
    write_csv(output_dir / "validation_by_file.csv", [
        {"file": filename, "speaker": data.speakers[i], "fold": int(fold_ids[i]),
         "true_id": int(truth[i]), "v4_both": int(baseline[i]),
         **{norm.name: int(predictions[V10_CONTROL, norm][i]) for norm in NORMS},
         "candidate": int(predictions[candidate][i]), "selected": int(deployed[i])}
        for i, filename in enumerate(data.files)
    ])

    voice_rows = []
    for name, speakers in (
        ("Giọng trầm", [speaker for speaker, f0 in voice_pitch.items() if f0 <= PITCH_HZ]),
        ("Giọng cao", [speaker for speaker, f0 in voice_pitch.items() if f0 > PITCH_HZ]),
    ):
        mask = np.isin(data.speakers, speakers)
        before, after = predictions[control][mask], predictions[best_speaker][mask]
        metrics = _metrics(truth[mask], before, after)
        voice_rows.append({"voice_group": name, "speakers": "".join(sorted(speakers)),
                           "n0_correct": int(np.count_nonzero(before == truth[mask])),
                           "n0_accuracy_pct": 100 * float((before == truth[mask]).mean()),
                           "speaker_norm": best_speaker[1].name, **metrics})
    write_csv(output_dir / "validation_by_voice_group.csv", voice_rows)
    summary = {
        "validation_speakers": list(VALIDATION_SPEAKERS),
        "v4_both": _metrics(truth, baseline, baseline),
        "n0_control": table[control], "best_weighted_cmn": table[n0_best],
        "norm_ablation_winner": winning_norm.name, "grid_rules": list(V10_RULES),
        "robustness_norm": robustness_norm.name, "n_min": n_min, "threshold_found": threshold_found,
        "best_speaker_candidate": table[candidate], "candidate_vs_weighted_cmn": comparison,
        "accepted": accepted, "selected_trial": asdict(selected[0]),
        "selected_norm": asdict(selected[1]), "selected_vs_v4": table[selected],
        "voice_pitch_threshold_hz": PITCH_HZ, "voice_groups": voice_rows,
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return norm_rows, grid_rows, summary


def refit_v11(full_path, recipe, output_dir, summary, *, jobs=8):
    full = load(full_path)
    train = full["train"]
    trial = Trial(**summary["selected_trial"])
    norm = Norm(**summary["selected_norm"])
    features, train_stats = _normalize_train(train, norm)
    normalization = {
        "mode": norm.mode, "n_min": summary["n_min"], "tau": norm.tau,
        "train_mu": train_stats.mean, "train_sd": np.sqrt(train_stats.var),
    }
    options = {
        "jobs": jobs, "states_by_word": {word: row["n_states"] for word, row in state_counts(train, trial.rule).items()},
        "mix_init": trial.mix_init, "transition_by_length": trial.transition_by_length,
        "normalization": normalization,
    }
    refit_recipe = replace(recipe, features=replace(recipe.features, wcmn_strength=0.0),
                           hmm=HMMConfig(recipe.hmm.n_states, trial.n_mixes))
    return refit_v4(
        SimpleNamespace(labels=full["labels"]), refit_recipe, "V4-Both", output_dir,
        prepared=(features, train["word_id"], full["counts"], full["noise_audit"]), fit_options=options,
    )


def recognize_v11_features(paths, recognizer, config):
    """Trích mỗi WAV một lần, chuẩn hóa theo path.parent rồi khôi phục thứ tự tệp."""
    spec = recognizer.normalization
    norm = Norm(spec["mode"], spec["tau"])
    if norm not in NORMS or spec["n_min"] < 1:
        raise ValueError("Cấu hình chuẩn hóa V11 không hợp lệ.")
    mean, sd = np.asarray(spec["train_mu"]), np.asarray(spec["train_sd"])
    if mean.shape != (N_MFCC,) or sd.shape != mean.shape or not np.isfinite([mean, sd]).all() or np.any(sd < 0):
        raise ValueError("Thống kê train trong mô hình V11 không hợp lệ.")
    train_stats = Moments(0, mean, sd ** 2)
    folders = [path.parent for path in paths]
    raw_config = replace(config, wcmn_strength=0.0)
    sequences = [None] * len(paths)
    for indices in _groups(folders).values():
        for i in indices:
            sequences[i] = extract_features(paths[i], raw_config)
    features = _normalize_folders(sequences, folders, train_stats, norm, spec["n_min"])
    return _score(recognizer, features)
