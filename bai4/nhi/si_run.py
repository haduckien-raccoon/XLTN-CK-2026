"""Bài 4 SI v14. Lệnh train, baseline và compliance dùng chung với notebook."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from si_augment import Data
from si_common import (BASELINE, MODEL_PATH, OUTER, OUTPUT_DIR, TRAIN_DIR,
                       VALIDATION_SPEAKERS, atomic_write, source_manifest, write_bundle, write_json)
from si_cv import STAGES, _branches, description, protocol, run_fold, select_deployment
from si_evaluation import combine, compliance_check, metrics
from si_stack import fit_spec, load_bundle, make_bundle, predict_one
from word_audio import find_text_labels, wav_paths
from word_evaluation import export_em_history, export_evaluation, write_csv


def _csv(path, rows):
    # Các nhóm inner thuộc outer khác nhau có tên cột fold khác nhau.
    keys = list(dict.fromkeys(k for row in rows for k in row))
    atomic_write(path, lambda target: write_csv(target, [{k: row.get(k, "") for k in keys} for row in rows]))


def _folds(data, groups, manifest, jobs, *, nested=False, seed_offset=0, config=BASELINE):
    fold_jobs = min(jobs, len(groups))
    # Chạy song song theo fold, mỗi worker fit HMM trong cùng tiến trình.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=fold_jobs)(
            delayed(run_fold)(data, group, i + seed_offset, manifest, 1, nested=nested, config=config)
            for i, group in enumerate(groups, 1)
        )


def _collect(data, results, directory):
    groups = tuple(r["group"] for r in results)
    stages = tuple(results[0]["oof"])
    expected = np.arange(len(data.files))
    out = {stage: combine([r["oof"][stage] for r in results], expected) for stage in stages}
    stats, predictions = [], []
    for stage, row in out.items():
        checks = [r["checks"][stage] for r in results]
        report = metrics(data, row, out[stages[0]], groups, all(c["passed"] for c in checks))
        selected = list(dict.fromkeys(description(r["configs"][stage]) for r in results))
        stats.append({"stage": stage, "configs": " / ".join(selected), **report})
        predictions.extend({"stage": stage, "file": data.files[i], "speaker": data.speakers[i],
                            "fold": next(g for g in groups if data.speakers[i] in g),
                            "true_id": int(data.truth[i]), "predicted_id": int(top5[0]),
                            "top5_ids": " ".join(f"{x:02d}" for x in top5)}
                           for i, top5 in zip(row.indices, row.order, strict=True))
    _csv(directory / "metrics.csv", stats)
    _csv(directory / "oof.csv", predictions)
    inner = [row for r in results for row in r["inner"]]
    if inner:
        _csv(directory / "inner_trials.csv", inner)
    write_json(directory / "audit.json", [
        {"group": r["group"], "configs": {stage: asdict(cfg) for stage, cfg in r["configs"].items()},
         "compliance": r["checks"], "fit": r["details"]} for r in results
    ])
    return stats, out


def _report(directory, status, baseline_old, rows, old, deployed, check, nested):
    table = [
        "| Bước | Đúng | Accuracy | F0 cao | F0 trầm | I | K | Q | G | O | Fixed | Broken | Net | McNemar p | Top-3 | Top-5 | ms/WAV | Qua cổng |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        speakers = " | ".join(f"{r[f'{s}_correct']}/{r[f'{s}_total']}" for s in ("high", "low", *"IKQGO"))
        table.append(f"| {r['stage']} | {r['correct']}/{r['total']} | {r['accuracy_pct']:.2f}% | {speakers} | "
                     f"{r['fixed']} | {r['broken']} | {r['net']:+d} | {r['mcnemar_p']:.5g} | "
                     f"{r['top3_pct']:.2f}% | {r['top5_pct']:.2f}% | {r['ms_wav']:.2f} | "
                     f"{'Đối chứng' if r['stage'] == STAGES[0] else 'Có' if r['gate'] else 'Không'} |")
    lines = ["# Kết quả SI v14", "", f"Trạng thái **{status}**.", "",
             f"E0-V10 trên fold cũ đạt **{baseline_old['correct']}/{baseline_old['total']}** "
             f"({baseline_old['accuracy_pct']:.2f}%). Mốc trong kế hoạch là 915/1.040.", "",
             "## Outer cân bằng F0", "", *table, "",
             "## Cấu hình theo bước", ""]
    lines.extend(f"- **{r['stage']}** · {r['configs']}" for r in rows)
    if nested:
        lines += ["", "## Các bước chưa qua cổng", ""]
        lines += [f"- **{r['stage']}** · Net {r['net']:+d}, {r['folds_nondecrease']}/5 fold không giảm, "
                  f"Net F0 cao {r['high_net']:+d}, compliance {'đạt' if r['compliance'] else 'lỗi'}."
                  for r in rows[1:] if not r["gate"]]
        lines += ["", "Các lượt quét inner và lý do chọn theo từng fold nằm trong nested/inner_trials.csv."]
    lines += ["", "## Gói mô hình bàn giao", "", f"- Cấu hình refit · {description(deployed)}.",
              f"- Fold cũ · {old['correct']}/{old['total']} ({old['accuracy_pct']:.2f}%).",
              f"- Compliance · {check['wav_count']} WAV, {check['speaker_count']} người nói, "
              f"sai số tuyệt đối lớn nhất {check['max_abs_error']:.3g}.", "",
              "Số liệu trong báo cáo đo trên WAV của tập train giữ lại theo người nói. "
              "Accuracy tập chính thức được tính trong test_v14.ipynb khi nhận dữ liệu.", ""]
    atomic_write(directory / "RESULTS_SI.md", lambda path: path.write_text("\n".join(lines), encoding="utf-8"))


def _refit(data, config, manifest, directory, model_path, jobs, status):
    indices = np.arange(len(data.files))
    with threadpool_limits(limits=1):
        base, warped = _branches(data, indices, 0, fit_spec(config), [config], jobs)
        bundle = make_bundle(data, indices, config, base, warped, manifest)
        bundle["selection_status"] = status
        check = compliance_check([data.root / f for f in data.files], bundle)
    output = directory / "refit"
    output.mkdir(parents=True, exist_ok=True)
    main_bank = base["banks"][0][0]
    export_em_history(output, main_bank, data.labels)
    _csv(output / "states_by_word.csv", [
        {"word_id": w, "word": data.labels[w], **row} for w, row in base["layout"].items()
    ])
    if base["mmi_history"]:
        _csv(output / "mmi.csv", base["mmi_history"])
    write_json(output / "compliance.json", check)
    write_bundle(model_path, bundle)
    return check


def train(train_dir=TRAIN_DIR, text_labels=None, output_dir=OUTPUT_DIR, model_path=MODEL_PATH, *, jobs=6, baseline_only=False):
    train_dir, output_dir, model_path = map(Path, (train_dir, output_dir, model_path))
    text_labels = Path(text_labels) if text_labels is not None else find_text_labels(train_dir)
    if jobs < 1:
        raise ValueError("jobs phải ít nhất là 1.")
    manifest = source_manifest()
    data = Data.load(train_dir, text_labels, output_dir / "cache", manifest)
    write_json(output_dir / "protocol_si.json", protocol())
    # Khởi tạo cache WAV/MFCC trước khi fork các fold.
    with threadpool_limits(limits=1):
        data.originals(BASELINE.frontend)
    old = _folds(data, VALIDATION_SPEAKERS, manifest, jobs)
    old_stats, _ = _collect(data, old, output_dir / "v10_old")
    if old_stats[0]["correct"] != 915:
        raise RuntimeError(f"E0-V10 tái lập {old_stats[0]['correct']}/1040 trên fold cũ, cần đối chiếu mốc 915.")
    balanced = _folds(data, OUTER, manifest, jobs, seed_offset=100)
    balanced_stats, _ = _collect(data, balanced, output_dir / "v10_balanced")
    status = "E0-V10 đã xác minh, E1–E5 chưa hoàn tất"
    if baseline_only:
        baseline_dir = output_dir / "baseline"
        baseline_model = baseline_dir / "model.joblib"
        check = _refit(data, BASELINE, manifest, baseline_dir, baseline_model, jobs, status)
        _report(baseline_dir, status, old_stats[0], balanced_stats[:1], old_stats[0], BASELINE, check, False)
        return {"status": status, "model": baseline_model, "results": baseline_dir / "RESULTS_SI.md"}
    try:
        load_bundle(model_path)
    except (FileNotFoundError, ValueError):
        check = _refit(data, BASELINE, manifest, output_dir / "baseline", model_path, jobs, status)
        _report(output_dir, status, old_stats[0], balanced_stats[:1], old_stats[0], BASELINE, check, False)

    nested = _folds(data, OUTER, manifest, jobs, nested=True)
    stats, predictions = _collect(data, nested, output_dir / "nested")
    final = stats[-1]
    tied = [row["stage"] for row in stats[1:] if row["gate"] and row["correct"] == final["correct"]]
    accepted = bool(tied)
    stage = tied[0] if accepted else final["stage"]
    candidate = select_deployment(nested, stage)
    deployed = candidate if accepted else BASELINE
    selected_old = (_folds(data, VALIDATION_SPEAKERS, manifest, jobs, config=deployed)
                    if deployed != BASELINE else old)
    final_old_stats, _ = _collect(data, selected_old, output_dir / "final_old")
    selected_outer = stage if accepted else STAGES[0]
    outer_prediction = predictions[selected_outer]
    export_evaluation(output_dir / "nested", data.files, list(zip(data.speakers, data.truth, strict=True)),
                      outer_prediction.order[:, 0], data.labels, "validation",
                      [next(i for i, g in enumerate(OUTER, 1) if speaker in g) for speaker in data.speakers])
    status = (f"E1–E5 đã hoàn tất, chọn quy trình {stage} theo cổng outer"
              if accepted else "E1–E5 đã hoàn tất, giữ E0-V10 theo cổng outer")
    check = _refit(data, deployed, manifest, output_dir, model_path, jobs, status)
    _report(output_dir, status, old_stats[0], stats, final_old_stats[-1], deployed, check, True)
    write_json(output_dir / "summary.json", {"status": status, "gate": accepted, "selected_outer_stage": selected_outer,
                                            "candidate": asdict(candidate),
                                            "deployed": asdict(deployed), "outer": stats,
                                            "old": final_old_stats, "compliance": check})
    return {"status": status, "model": model_path, "results": output_dir / "RESULTS_SI.md"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "baseline"):
        run = subparsers.add_parser(command)
        run.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
        run.add_argument("--label-docx", type=Path)
        run.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
        run.add_argument("--model", type=Path, default=MODEL_PATH)
        run.add_argument("--jobs", type=int, default=6)
    check = subparsers.add_parser("compliance")
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--wav-dir", type=Path, default=TRAIN_DIR)
    args = parser.parse_args()
    if args.command == "compliance":
        print(compliance_check(wav_paths(args.wav_dir), load_bundle(args.bundle)))
    else:
        print(train(args.train_dir, args.label_docx, args.output_dir, args.model, jobs=args.jobs,
                    baseline_only=args.command == "baseline"))


if __name__ == "__main__":
    main()
