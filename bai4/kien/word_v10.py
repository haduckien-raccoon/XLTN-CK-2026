"""Lưới số trạng thái theo từ trên cùng dữ liệu và fold của V4-Both."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

from joblib import Parallel, delayed, load, parallel_config
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from word_audio import WORD_IDS, extract_features, wav_paths
from word_evaluation import export_evaluation, write_csv
from word_feature_cache import VALIDATION_SPEAKERS, normalize, sequences
from word_hmm import HMMConfig, fit_recognizer, load_model
from word_lexicon import N_PHON
from word_v4 import refit_v4
from word_v5 import _read_v4


@dataclass(frozen=True)
class StateRule:
    base: int
    k: int
    fixed: int | None = None


RULES = {
    "R0": StateRule(0, 0, 7), "R1": StateRule(2, 2), "R2": StateRule(6, 2),
    "R3": StateRule(4, 3), "R4": None, "R5": StateRule(0, 0, 10), "R6": StateRule(0, 0, 12),
}
FORMULAS = {
    "R0": "7", "R1": "2n+2", "R2": "2n+6", "R3": "3n+4",
    "R4": "round(T_med/5)", "R5": "10", "R6": "12",
}


@dataclass(frozen=True)
class Trial:
    rule: str
    n_mixes: int
    mix_init: str = "kmeans"
    transition_by_length: bool = False

    @property
    def name(self):
        return f"{self.rule}-M{self.n_mixes}-{self.mix_init}-{'duration' if self.transition_by_length else 'fixed'}"


BASELINE = Trial("R0", 2)


def state_counts(part, rule_name):
    lengths = np.diff(part["features"].boundaries)
    words = part["word_id"]
    rule = RULES[rule_name]
    rows = {}
    for word in WORD_IDS:
        word_lengths = lengths[words == word]
        shortest, median = int(word_lengths.min()), float(np.median(word_lengths))
        raw = round(median / 5) if rule is None else (rule.fixed or rule.base + rule.k * N_PHON[word])
        upper = shortest // 2
        if upper < 3:
            raise ValueError(f"Từ {word:02d} có ít hơn 6 khung trong một mẫu train.")
        rows[word] = {"n_phon": N_PHON[word], "raw_states": raw, "t_min": shortest,
                      "t_med": median, "n_states": int(np.clip(raw, 3, upper))}
    return rows


@lru_cache(maxsize=1)
def _cached_fold(path):
    fold = load(path)
    return fold, sequences(fold["train"]), sequences(fold["validation"])


def _fit_fold(path, recipe, trial):
    fold, train, validation = _cached_fold(path)
    part = fold["train"]
    states = state_counts(part, trial.rule)
    layout = {word: row["n_states"] for word, row in states.items()}
    recognizer = fit_recognizer(
        train, part["word_id"], HMMConfig(recipe.hmm.n_states, trial.n_mixes), recipe.em,
        states_by_word=layout, mix_init=trial.mix_init, transition_by_length=trial.transition_by_length,
    )
    low = sum(np.count_nonzero(model.weights_ < 1e-3) for model in recognizer.models.values())
    total = sum(model.weights_.size for model in recognizer.models.values())
    guesses = recognizer.predict_both(validation)[int(recipe.final_state)]
    return trial, fold["fold"], fold["validation"]["file"], guesses, tuple(layout.values()), low, total


def _corpus(full_path, fold_paths):
    full = load(full_path)
    train = full["train"]
    originals = np.flatnonzero(train["copy_type"] == "orig")
    corpus = SimpleNamespace(
        files=tuple(train["file"][i] for i in originals), truth=train["word_id"][originals],
        speakers=train["speaker"][originals], labels=full["labels"],
    )
    index = {name: i for i, name in enumerate(corpus.files)}
    fold_ids = np.zeros(len(index), dtype=int)
    for fold, path in enumerate(fold_paths, 1):
        validation = load(path)["validation"]
        if "".join(sorted(set(validation["speaker"]))) != VALIDATION_SPEAKERS[fold - 1]:
            raise ValueError(f"Nhóm validation lệch ở fold {fold}.")
        fold_ids[[index[name] for name in validation["file"]]] = fold
    if np.any(fold_ids == 0):
        raise ValueError("Một số WAV chưa được xếp fold.")
    return corpus, fold_ids, index


def _metrics(truth, baseline, prediction):
    before, after = truth == baseline, truth == prediction
    fixed = int((~before & after).sum())
    regressed = int((before & ~after).sum())
    discordant = fixed + regressed
    return {
        "total": len(truth), "correct": int(after.sum()), "accuracy_pct": 100 * float(after.mean()),
        "fixed": fixed, "regressed": regressed, "net": fixed - regressed,
        "delta_pp": 100 * (fixed - regressed) / len(truth),
        "mcnemar_p": float(binomtest(fixed, discordant, p=0.5).pvalue) if discordant else 1.0,
    }


def _qualifies(row):
    return row["net"] >= 15 or (row["net"] > 0 and row["mcnemar_p"] < 0.05)


def _heatmap(path, rows, actual):
    lookup = {(row["rule"], row["n_mixes"]): row["accuracy_pct"]
              for row in rows if row["mix_init"] == "kmeans" and not row["transition_by_length"]}
    values = np.array([[lookup.get((rule, m), np.nan) for m in (1, 2, 3)] for rule in RULES])
    chosen = next(row for row in rows if row["trial"] == actual.name)
    fig, axis = plt.subplots(figsize=(6.6, 5.1), layout="constrained")
    image = axis.imshow(np.ma.masked_invalid(values), cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=axis, label="Accuracy (%)")
    axis.set(xticks=range(3), xticklabels=(1, 2, 3), yticks=range(len(RULES)),
             yticklabels=[f"{rule} · {FORMULAS[rule]}" for rule in RULES],
             xlabel="Số Gaussian mỗi trạng thái", ylabel="Quy tắc số trạng thái",
             title="Validation V10 · Khởi tạo mặc định\n"
                   f"* Quy tắc và số Gaussian được chọn · cấu hình chốt {chosen['accuracy_pct']:.2f}%")
    maximum = np.nanmax(values)
    midpoint = (np.nanmin(values) + maximum) / 2
    for r, rule in enumerate(RULES):
        for c in range(3):
            acc = values[r, c]
            label = "—" if np.isnan(acc) else f"{acc:.2f}"
            if (rule, c + 1) == (actual.rule, actual.n_mixes):
                label += " *"
            axis.text(c, r, label, ha="center", va="center",
                      color="white" if acc > midpoint else "#1e293b")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def validate_v10(fold_paths, full_path, recipe, v4_dir, output_dir, *, jobs=10):
    data, fold_ids, index = _corpus(full_path, fold_paths)
    baseline = _read_v4(data, fold_ids, v4_dir)
    truth = data.truth
    predictions, table = {}, {}

    def execute(pool, trials, stage):
        fresh = [trial for trial in trials if trial not in predictions]
        diagnostics = {trial: [] for trial in fresh}
        predictions.update({trial: np.zeros(len(truth), dtype=int) for trial in fresh})
        pending = pool(delayed(_fit_fold)(path, recipe, trial) for trial in fresh for path in fold_paths)
        for trial, fold, files, guess, layout, low, total in pending:
            ix = [index[name] for name in files]
            predictions[trial][ix] = guess
            stats = {"fold": fold, "accuracy_pct": 100 * float((guess == truth[ix]).mean()),
                     "layout": layout, "low": int(low), "total": int(total)}
            diagnostics[trial].append(stats)
            print(f"{stage} · {trial.name} · fold {fold} · {sum(guess == truth[ix])}/{len(ix)}", flush=True)
        for trial, folds in diagnostics.items():
            layouts = [n for row in folds for n in row["layout"]]
            table[trial] = {
                "stage": stage, "trial": trial.name, **asdict(trial), "formula": FORMULAS[trial.rule],
                "s_min": min(layouts), "s_max": max(layouts), "s_mean": float(np.mean(layouts)),
                **_metrics(truth, baseline, predictions[trial]),
                "low_weight_components": sum(row["low"] for row in folds),
                "total_components": sum(row["total"] for row in folds),
                **{f"fold_{row['fold']}_pct": row["accuracy_pct"] for row in sorted(folds, key=lambda row: row["fold"])},
                **{f"fold_{row['fold']}_low_components": row["low"] for row in sorted(folds, key=lambda row: row["fold"])},
            }
        return fresh

    def rank(trial):
        row = table[trial]
        # Ưu tiên ít thành phần Gaussian hơn khi bằng điểm, rồi cấu hình mặc định.
        return (-row["correct"], row["s_mean"] * trial.n_mixes, trial.transition_by_length,
                trial.mix_init != "kmeans", trial.name)

    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=jobs, return_as="generator_unordered") as pool:
            stage_a = execute(pool, [Trial(rule, 2) for rule in RULES], "A")
            rules = [item.rule for item in sorted(stage_a, key=rank)[:2]]
            execute(pool, [Trial(rule, mixes) for rule in rules for mixes in (1, 3)], "B-mixes")
            winner = min(table, key=rank)
            execute(pool, [
                Trial(winner.rule, winner.n_mixes, "split"),
                Trial(winner.rule, winner.n_mixes, transition_by_length=True),
                Trial(winner.rule, winner.n_mixes, "split", True),
            ], "B-init")

    mismatch = int((baseline != predictions[BASELINE]).sum())
    alternatives = sorted((trial for trial in table if trial != BASELINE), key=rank)
    eligible = [trial for trial in alternatives if _qualifies(table[trial])]
    candidate = (eligible or alternatives)[0]
    accepted = bool(eligible)
    selected = candidate if accepted else BASELINE
    chosen_predictions = predictions[candidate] if accepted else baseline
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(table.values())
    write_csv(output_dir / "validation_grid.csv", rows)
    _heatmap(output_dir / "validation_heatmap.png", rows, selected)
    export_evaluation(
        output_dir, [Path(name) for name in data.files], list(zip(data.speakers, truth, strict=True)),
        chosen_predictions, data.labels, "validation", folds=fold_ids,
    )
    write_csv(output_dir / "validation_by_file.csv", [
        {"file": filename, "speaker": data.speakers[i], "fold": int(fold_ids[i]),
         "true_label": data.labels[truth[i]], "V4-Both": data.labels[baseline[i]],
         **{trial.name: data.labels[guess[i]] for trial, guess in predictions.items()}}
        for i, filename in enumerate(data.files)
    ])
    summary = {
        "validation_speakers": VALIDATION_SPEAKERS, "stage_b_rules": rules,
        "stage_b_initialization_base": asdict(winner), "baseline_mismatch": mismatch,
        "historical_v4": _metrics(truth, baseline, baseline),
        "cache_r0": table[BASELINE], "best_candidate": table[candidate],
        "best_by_accuracy": table[alternatives[0]],
        "accepted": accepted, "selected": asdict(selected),
        "chosen_correct": int((truth == chosen_predictions).sum()),
        "candidate": asdict(candidate),
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return rows, summary


def refit_v10(full_path, recipe, output_dir, summary, *, jobs=8):
    full = load(full_path)
    train = full["train"]
    selected = Trial(**summary["selected"])
    candidate = Trial(**summary["candidate"])
    states = state_counts(train, selected.rule)
    candidate_states = state_counts(train, candidate.rule)
    layout = {word: row["n_states"] for word, row in states.items()}
    options = {"states_by_word": layout, "mix_init": selected.mix_init,
               "transition_by_length": selected.transition_by_length, "jobs": jobs}
    refit_recipe = replace(recipe, hmm=HMMConfig(recipe.hmm.n_states, selected.n_mixes))
    counts, em_rows = refit_v4(
        SimpleNamespace(labels=full["labels"]), refit_recipe, "V4-Both", output_dir,
        prepared=(sequences(train), train["word_id"], full["counts"], full["noise_audit"]),
        fit_options=options,
    )
    recognizer = load(output_dir / "model.joblib")["models"]
    states_table = [
        {"word_id": f"{word:02d}", "word": full["labels"][word], **states[word],
         "best_candidate_states": candidate_states[word]["n_states"],
         "low_weight_components": int(np.count_nonzero(recognizer[word].weights_ < 1e-3)),
         "total_components": int(recognizer[word].weights_.size)}
        for word in WORD_IDS
    ]
    write_csv(output_dir / "states_by_word.csv", states_table)
    deployment = {
        "trial": asdict(selected), "accepted": summary["accepted"],
        "states_by_word": layout, "n_mfcc": 39,
    }
    (output_dir / "deployment.json").write_text(
        json.dumps(deployment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return states_table, counts, em_rows


def recognize_v10(test_dir, model_path):
    recognizer, labels, features = load_model(model_path)
    paths = wav_paths(test_dir)
    raw = replace(features, wcmn_strength=0.0)
    with threadpool_limits(limits=1):
        sequences_to_score = [normalize(extract_features(path, raw), "v4") for path in paths]
        predicted = recognizer.predict_both(sequences_to_score)[int(recognizer.require_final_state)]
    return paths, predicted, labels
