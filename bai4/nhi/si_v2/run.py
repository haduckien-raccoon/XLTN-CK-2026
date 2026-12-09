"""Chạy kế hoạch SI v2 từ lượng nhiễu seed tới refit và compliance."""

import argparse
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from si_augment import Data
from si_common import BASELINE, HIGH, LOW, MODEL_PATH, OUTER, TRAIN_DIR, VALIDATION_SPEAKERS
from si_common import atomic_write, source_manifest, write_bundle, write_json
from si_cv import protocol as v1_protocol
from si_evaluation import combine, metrics
from si_frontend import vad_v2
from si_run import _csv
from si_v2.cv import deployment, outer_evaluate, tune_fold
from si_v2.runtime import Recipe, compliance_check, load_bundle, make_bundle, recipe_name
from si_v2.seeds import precompute
from si_v2.training import Fold, OUTPUT_DIR, SEED_TRIALS, V1_OUTPUT, nested_splits, split
from word_audio import find_text_labels, wav_paths
from word_evaluation import export_em_history, export_evaluation

SEED_STAGES = tuple(f"F2-seed{seed}" for seed, _ in SEED_TRIALS)
TARGET_FILES = ("I05", "K09", "I11", "Q42", "O10", "I21")


def protocol():
    rows = v1_protocol()
    rows.update({
        "steps": ["F2 seed", "F1a", "F1b", "F3", "Ghép F1 và F3 tốt trên inner", "F2 ensemble", "Outer gate", "Refit"],
        "secondary_background": "E1, bước trong E1–E3 qua cổng v1. Lặp phép chọn E1 trên inner của từng outer.",
        "seed_trials": [{"seed": seed, "split_offset_sigma": offset} for seed, offset in SEED_TRIALS],
        "noise_floor": "2 lần độ lệch chuẩn mẫu của accuracy ba seed. Tính riêng inner và outer.",
        "bags": "5 túi, seed 42+i, 6 lượt lấy người mỗi dải F0. Inner có 6 người mỗi dải nên lấy có hoàn lại. Outer và refit lấy tập con người nói phân biệt.",
        "silence": {"pads_ms": [100, 200, 300], "stay": [0.9, 0.95], "em_iters": 10,
                    "fit": "Khung ngoài VAD của bản gốc và bản nhiễu trong tập fit. Sau từ cuối, dành 1-a_sil cho cạnh sang sil cuối."},
        "vtlp": {"alpha_train": [[0.92, 1.08], [0.90, 0.92, 1.08, 1.10]],
                 "alpha_test": [0.95, 1.0, 1.05], "test_modes": ["identity", "mean", "lse"]},
        "deployment": ("Áp dụng cổng theo thứ tự F2-chốt, Nền cho F2, E1 nền, E0-V10. Khi hòa số đúng, "
                       "ưu tiên quy trình sớm hơn trong thí nghiệm. Refit cấu hình xuất hiện nhiều nhất "
                       "trong các lựa chọn inner có thay đổi. Khi hòa số lượt, xét mức tăng inner so với E0 "
                       "rồi đến độ đơn giản."),
    })
    return rows


def _outcomes(data, results):
    expected = np.arange(len(data.files))
    all_stages = tuple(results[0]["stages"])
    return {stage: combine([r["oof"][stage] for r in results], expected) for stage in all_stages}


def _seed_diagnostics(data, results, outcomes, directory):
    predicted = np.stack([outcomes[stage].order[:, 0] for stage in SEED_STAGES])
    accuracy = 100 * (predicted == data.truth).mean(axis=1)
    sigma = float(accuracy.std(ddof=1))
    outer_seed = {"split": "outer_oof", "outer_validation": "".join(HIGH + LOW),
                  "seed_std_pp": sigma, "threshold_pp": 2 * sigma,
                  "disagreement": int(np.any(predicted != predicted[0], axis=0).sum()),
                  **{f"accuracy_seed{seed}_pct": float(a) for (seed, _), a in zip(SEED_TRIALS, accuracy, strict=True)}}
    _csv(directory / "seed_variance.csv", [outer_seed, *[r["seed"] for r in results]])
    pairwise = [{"seed_a": SEED_TRIALS[a][0], "seed_b": SEED_TRIALS[b][0],
                 "disagreement": int((predicted[a] != predicted[b]).sum()), "total": len(data.files)}
                for a, b in combinations(range(3), 2)]
    _csv(directory / "seed_disagreement.csv", pairwise)
    _csv(directory / "seed_disagreement_files.csv", [
        {"file": data.files[i], "true_id": int(data.truth[i]),
         **{f"seed{seed}": int(predicted[j, i]) for j, (seed, _) in enumerate(SEED_TRIALS)},
         "disagree": bool(np.any(predicted[:, i] != predicted[0, i]))}
        for i in range(len(data.files))
    ])
    return outer_seed


def _summarize(data, results, outcomes, seeds, directory):
    rows = []
    predictions = []
    audits = []
    for stage, oof in outcomes.items():
        check = all(r["checks"][stage]["passed"] for r in results)
        row = metrics(data, oof, outcomes["E0-V10"], OUTER, check)
        vs_e1 = metrics(data, oof, outcomes["E1 nền"], OUTER, check)
        gain = 100 * row["net"] / row["total"]
        if stage in SEED_STAGES:
            use = False
        else:
            use = row["gate"] and gain + 1e-12 >= seeds["threshold_pp"]
        rows.append({"stage": stage, **row, "gate": use, "v1_gate": row["gate"],
                     "gain_pp": gain, "seed_std_pp": seeds["seed_std_pp"], "threshold_pp": seeds["threshold_pp"],
                     "net_vs_e1": vs_e1["net"], "mcnemar_vs_e1": vs_e1["mcnemar_p"]})
        for i, top5 in zip(oof.indices, oof.order, strict=True):
            predictions.append({"stage": stage, "file": data.files[i], "speaker": data.speakers[i],
                                "fold": next(g for g in OUTER if data.speakers[i] in g),
                                "true_id": int(data.truth[i]), "predicted_id": int(top5[0]),
                                "top5_ids": " ".join(f"{x:02d}" for x in top5)})
    for r in results:
        audit = {"outer": r["tag"], "stages": {s: asdict(recipe) for s, recipe in r["stages"].items()},
                 "checks": r["checks"], "fit": r["audit"]}
        audits.append(audit)
    _csv(directory / "metrics.csv", rows)
    _csv(directory / "oof.csv", predictions)
    _csv(directory / "inner_trials.csv", [trial for result in results for trial in result["inner_trials"]])
    write_json(directory / "outer_audit.json", audits)
    _csv(directory / "outer_selection.csv", [
        {"fold": r["tag"], "stage": stage, "recipe": recipe_name(recipe),
         "correct": int(np.count_nonzero(r["oof"][stage].order[:, 0] == data.truth[r["oof"][stage].indices])),
         "total": len(r["oof"][stage].indices)} for r in results for stage, recipe in r["stages"].items()
    ])
    comparisons = [(f"F1b/{base}", f"F1a/{base}") for base in ("E0", "E1")]
    comparisons += [(f"F3-{mode}/{base}", f"F3-α1/{base}")
                    for base in ("E0", "E1") for mode in ("mean", "lse")]
    comparisons += [(stage, "Nền cho F2") for stage in
                    ("F2-M-init", "F2-M-rule", "F2-M-bag", "F2-mean", "F2-zmean", "F2-lse", "F2-chốt")]
    _csv(directory / "outer_paired.csv", [
        {"stage": candidate, "parent": parent,
         **{k: row[k] for k in ("total", "fixed", "broken", "net", "mcnemar_p")}}
        for candidate, parent in comparisons
        for row in [metrics(data, outcomes[candidate], outcomes[parent], OUTER)]
    ])
    return rows


def _vad_diagnostics(data, outcomes, directory):
    waves = data.waves(BASELINE.frontend.audio)
    _, regions = data.originals(BASELINE.frontend)
    ratios = []
    for i, region in enumerate(regions):
        wave = np.asarray(waves[i]) - float(np.asarray(waves[i]).mean())
        lo, hi, _ = vad_v2(wave, BASELINE.frontend.audio)
        ratios.append((region.stop - region.start) / (hi - lo) - 1)
    ratios = np.asarray(ratios)
    categories = np.select([ratios < -0.1, ratios > 0.1], ["cụt", "dài"], default="khớp")
    target = {i: Path(name).stem for i, name in enumerate(data.files) if Path(name).stem in TARGET_FILES}
    if set(target.values()) != set(TARGET_FILES):
        raise ValueError("Cần đủ sáu WAV biên VAD trong kế hoạch.")
    rows, samples = [], []
    strata = {"tất cả": np.ones(len(data.files), bool), "F0 trầm": np.isin(data.speakers, list(LOW))}
    for stage, record in outcomes.items():
        if stage != "E0-V10" and not stage.startswith(("F1", "Nền ghép", "F2-chốt")):
            continue
        predictions = record.order[:, 0]
        for group, group_mask in strata.items():
            for category in ("lệch", "khớp", "cụt", "dài"):
                mask = (categories != "khớp" if category == "lệch" else categories == category) & group_mask
                matches = int(np.count_nonzero((predictions == data.truth) & mask))
                rows.append({"stage": stage, "nhóm": group, "VAD": category, "correct": matches,
                             "total": int(mask.sum()), "accuracy_pct": 100 * matches / mask.sum() if mask.any() else None})
        for i, name in target.items():
            samples.append({"stage": stage, "file": name, "v10_vs_v2_pct": 100 * ratios[i], "VAD": categories[i],
                            "true_id": int(data.truth[i]), "predicted_id": int(predictions[i]),
                            "predicted_label": data.labels[predictions[i]], "correct": bool(predictions[i] == data.truth[i])})
    _csv(directory / "vad_accuracy.csv", rows)
    _csv(directory / "vad_six_files.csv", samples)


def _old_fold(data, directory, group, index, recipe):
    fold = split(data, HIGH + LOW, group, index)
    with threadpool_limits(limits=1):
        return tuple(outer_evaluate(data, directory, fold, candidate)[0] for candidate in (Recipe(), recipe))


def _refit(data, directory, model_path, recipe, status):
    fold = Fold(tuple(range(len(data.files))), (), 0)
    with threadpool_limits(limits=1):
        bundle = make_bundle(data, directory, fold, recipe, status=status)
        check = compliance_check([data.root / file for file in data.files], bundle)
    output = directory / "refit"
    for i, member in enumerate(bundle["members"], 1):
        member_dir = output / f"member_{i}"
        member_dir.mkdir(parents=True, exist_ok=True)
        export_em_history(member_dir, member["recognizer"], data.labels)
        _csv(member_dir / "states_by_word.csv", [
            {"word_id": w, "label": data.labels[w], **state} for w, state in member["layout"].items()
        ])
        if member["sil_em"]:
            _csv(member_dir / "sil_em.csv", [
                {"word_id": w, "iteration": step, "log_likelihood": ll}
                for w, ll_values in member["sil_em"].items() for step, ll in enumerate(ll_values, 1)
            ])
    write_json(output / "compliance.json", check)
    if model_path.is_file():
        previous = joblib.load(model_path)
        backup = V1_OUTPUT / "refit" / "model_plan_v1.joblib"
        if previous.get("plan_version") is None and not backup.exists():
            write_bundle(backup, previous)
    write_bundle(model_path, bundle)
    return check


def report(directory, status, rows, old, recipe, seed, check):
    lines = ["# Bài 4 · SI v14 theo kế hoạch v2", "", status, "",
             f"Ba seed đạt {', '.join(f'{seed[f"accuracy_seed{s}_pct"]:.2f}%' for s, _ in SEED_TRIALS)}. "
             f"Độ lệch chuẩn mẫu {seed['seed_std_pp']:.3f} điểm %, ngưỡng {seed['threshold_pp']:.3f} điểm %. "
             f"Có {seed['disagreement']}/1.040 WAV mà dự đoán bất đồng.", "",
             "## Kết quả outer", "",
             "| Bước | Đúng/1.040 | Acc | F0 cao | F0 trầm | I | K | Q | G | O | Fixed | Broken | Net | McNemar p | Top-3 | Top-5 | ms/WAV | σ seed (điểm %) | Cổng |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        coverage = " | ".join(f"{r[f'{name}_correct']}/{r[f'{name}_total']}" for name in ("high", "low", *"IKQGO"))
        verdict = "Đối chứng" if r["stage"] == "E0-V10" else ("Thăm dò" if r["stage"] in SEED_STAGES else ("Qua" if r["gate"] else "Chưa qua"))
        lines.append(f"| {r['stage']} | {r['correct']} | {r['accuracy_pct']:.2f}% | {coverage} | "
                     f"{r['fixed']} | {r['broken']} | {r['net']:+d} | {r['mcnemar_p']:.5g} | {r['top3_pct']:.2f}% | "
                     f"{r['top5_pct']:.2f}% | {r['ms_wav']:.2f} | {r['seed_std_pp']:.3f} | {verdict} |")
    lines += ["", "## Các bước chưa qua cổng", ""]
    for r in rows[1:]:
        if not r["gate"] and r["stage"] not in SEED_STAGES:
            lines.append(f"- **{r['stage']}** · Net {r['net']:+d}, chênh {r['gain_pp']:+.3f} điểm %, "
                         f"{r['folds_nondecrease']}/5 fold giữ hoặc tăng, thay đổi F0 cao {r['high_net']:+d}.")
    lines += ["", "## Refit trên 20 người nói", "", f"- {recipe_name(recipe)}.",
              f"- Fold cũ · {old['correct']}/1.040 ({old['accuracy_pct']:.2f}%), E0-V10 915/1.040.",
              f"- Compliance · {check['wav_count']} WAV trên {check['speaker_count']} người nói và chênh điểm lớn nhất {check['max_abs_error']:.3g}.",
              "", "## Hồ sơ", "",
              "- [Cấu hình chọn từng fold và số đúng](outer_selection.csv), [chỉ số theo fold](metrics.csv), [so sánh ghép cặp](outer_paired.csv) và [lượt quét inner](inner_trials.csv).",
              "- [Nhóm VAD lệch và khớp](vad_accuracy.csv) và [sáu WAV biên](vad_six_files.csv).",
              "- [Phân hoạch và quy tắc](protocol_si.json) và [kiểm tra nguồn dữ liệu](outer_audit.json).",
              "- [Phương sai theo seed](seed_variance.csv) và [bất đồng theo WAV](seed_disagreement_files.csv).",
              "", "Điểm test chính thức sẽ có khi nhận dữ liệu của thầy.", ""]
    atomic_write(directory / "RESULTS_SI.md", lambda p: p.write_text("\n".join(lines), encoding="utf-8"))


def train(train_dir=TRAIN_DIR, text_labels=None, output_dir=OUTPUT_DIR, model_path=MODEL_PATH, *, jobs=8):
    train_dir, output_dir, model_path = map(Path, (train_dir, output_dir, model_path))
    text_labels = Path(text_labels) if text_labels is not None else find_text_labels(train_dir)
    if jobs < 1:
        raise ValueError("jobs cần lớn hơn 0.")
    data = Data.load(train_dir, text_labels, V1_OUTPUT / "cache", source_manifest())
    write_json(output_dir / "protocol_si.json", protocol())
    print("F2 · Đo phương sai seed trước", flush=True)
    precompute(data, output_dir, jobs)
    print("F1, F3 và ensemble · Nested speaker-CV", flush=True)
    workers = min(jobs, len(OUTER))
    threads = max(1, min(2, jobs // workers))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        paths = Parallel(n_jobs=workers)(
            delayed(tune_fold)(data, output_dir, group, outer, inner, i, threads)
            for i, (group, outer, inner) in enumerate(nested_splits(data), 1)
        )
    results = [joblib.load(path) for path in paths]
    outcomes = _outcomes(data, results)
    seeds = _seed_diagnostics(data, results, outcomes, output_dir)
    rows = _summarize(data, results, outcomes, seeds, output_dir)
    _vad_diagnostics(data, outcomes, output_dir)
    by_stage = {r["stage"]: r for r in rows}
    options = ("E1 nền", "Nền cho F2", "F2-chốt")
    target = next((stage for stage in reversed(options) if by_stage[stage]["gate"]), None)
    if target is not None:
        # Hoà về số WAV đúng với bước ưu tiên thì chọn bước đơn giản hơn.
        selected = next(stage for stage in options if by_stage[stage]["gate"]
                        and by_stage[stage]["correct"] == by_stage[target]["correct"])
    else:
        selected = "E0-V10"
    recipe = deployment(results, selected)
    status = f"Đã chạy F1–F3. Quy trình bàn giao {selected}."
    print(status, flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        old_folds = Parallel(n_jobs=workers)(delayed(_old_fold)(data, output_dir, group, i, recipe)
                                              for i, group in enumerate(VALIDATION_SPEAKERS, 1))
    old_base, old_recipe = (combine([row[i] for row in old_folds], np.arange(len(data.files))) for i in range(2))
    old = metrics(data, old_recipe, old_base, VALIDATION_SPEAKERS, True)
    reference = metrics(data, old_base, old_base, VALIDATION_SPEAKERS, True)
    if reference["correct"] != 915:
        raise RuntimeError(f"Tái lập E0-V10 trên fold cũ chỉ thu được {reference['correct']}/1040.")
    _csv(output_dir / "old_folds.csv", [{"stage": "E0-V10", **reference}, {"stage": "Refit", **old}])
    export_evaluation(output_dir, data.files, list(zip(data.speakers, data.truth, strict=True)),
                      outcomes[selected].order[:, 0], data.labels, "validation",
                      [next(i for i, group in enumerate(OUTER, 1) if speaker in group) for speaker in data.speakers])
    check = _refit(data, output_dir, model_path, recipe, status)
    report(output_dir, status, rows, old, recipe, seeds, check)
    write_json(output_dir / "summary.json", {"status": status, "selected_outer_stage": selected,
                                            "selected_recipe": asdict(recipe), "selected_description": recipe_name(recipe),
                                            "seed_study": seeds, "outer": rows, "old": old, "compliance": check})
    return {"status": status, "results": output_dir / "RESULTS_SI.md", "model": model_path}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    fit.add_argument("--label-docx", type=Path)
    fit.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    fit.add_argument("--model", type=Path, default=MODEL_PATH)
    fit.add_argument("--jobs", type=int, default=8)
    check = sub.add_parser("compliance")
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--wav-dir", type=Path, default=TRAIN_DIR)
    args = parser.parse_args()
    if args.command == "compliance":
        print(compliance_check(wav_paths(args.wav_dir), load_bundle(args.bundle)))
    else:
        print(train(args.train_dir, args.label_docx, args.output_dir, args.model, jobs=args.jobs))


if __name__ == "__main__":
    main()
