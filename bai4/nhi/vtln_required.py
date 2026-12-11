"""Đánh giá và đóng gói E5a với VTLN luôn bật."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from si_augment import Data
from si_common import (Augment, BASELINE, Config, Frontend, OUTER,
                       OUTPUT_DIR as V1_OUTPUT, TRAIN_DIR, VALIDATION_SPEAKERS,
                       atomic_write, balanced_groups, source_manifest, write_json)
from si_cv import _split_scores, description, evaluate_outer, protocol
from si_evaluation import combine, metrics
from si_run import _collect, _csv, _folds, _refit
from word_audio import FeatureConfig, find_text_labels
from word_evaluation import export_evaluation

OUTPUT_DIR = V1_OUTPUT.with_name("si_v14_vtln")
MODEL_PATH = OUTPUT_DIR / "refit" / "model_e5a_vtln.joblib"
WEIGHTS = (0.20, 0.35, 0.50)
STAGE = "E5a VTLN"


def _config(values):
    frontend = values["frontend"]
    return Config(**{**values,
                     "frontend": Frontend(**{**frontend, "audio": FeatureConfig(**frontend["audio"])}),
                     "augment": Augment(**{name: tuple(value) for name, value in values["augment"].items()})})


def _family(base):
    return [replace(base, vtln_weight=weight) for weight in WEIGHTS]


def _weight_scores(data, split_scores, configs, indices, groups):
    scores = {cfg: combine([row[cfg] for row in split_scores], indices) for cfg in configs}
    baseline = scores[configs[0]]
    rows = [{"config": description(cfg), "vtln_weight": cfg.vtln_weight,
             **metrics(data, scores[cfg], baseline, groups)} for cfg in configs]
    selected = max(range(1, len(configs)), key=lambda i: rows[i]["correct"])
    for i, row in enumerate(rows):
        row["chosen"] = i == selected
    return configs[selected], rows


def _outer(data, group, index, base, manifest):
    training = set(data.speakers) - set(group)
    fit, heldout = data.indices(training), data.indices(group)
    inner_groups = balanced_groups(training)
    candidates = [base, *_family(base)]
    with threadpool_limits(limits=1):
        scores = [_split_scores(data, data.indices(training - set(val)), data.indices(val),
                                1000 + index * 10 + n, candidates)
                  for n, val in enumerate(inner_groups, 1)]
        selected, trials = _weight_scores(data, scores, candidates, fit, inner_groups)
        configs = {"E0-V10": BASELINE, "E4": base, STAGE: selected}
        oof, checks, details = evaluate_outer(data, fit, heldout, 100 + index, configs.values(), manifest)
    print(f"Outer {group} · w={selected.vtln_weight:g} · " + " · ".join(
        f"{stage} {np.count_nonzero(oof[cfg].order[:, 0] == data.truth[heldout])}/{len(heldout)}"
        for stage, cfg in configs.items()), flush=True)
    return {"group": group, "configs": configs,
            "inner": [{"outer_validation": group, "stage": STAGE, **row} for row in trials],
            "oof": {stage: oof[cfg] for stage, cfg in configs.items()},
            "checks": {stage: checks[cfg] for stage, cfg in configs.items()},
            "details": {stage: details[cfg] for stage, cfg in configs.items()}}


def _refit_validation(data, group, index, configs):
    fit = data.indices(set(data.speakers) - set(group))
    with threadpool_limits(limits=1):
        results = _split_scores(data, fit, data.indices(group), 100 + index, configs)
    print(f"Chọn trọng số refit · {group}", flush=True)
    return results


def _report(path, status, nested, stats, paired, tuning, old, check):
    lines = [
        "# Bài 4 · E5a với VTLN luôn bật", "", status, "",
        "E4 giữ nguyên cấu hình đã chọn trong inner của lần chạy v1. "
        "Mỗi fold chấm lại E0-V10 và E4, chọn trọng số E5a bằng Top-1 qua bốn inner fold. "
        "Các ứng viên E5a là 0,20, 0,35 và 0,50. Khi hòa, chọn trọng số nhỏ nhất.", "",
        "## Kết quả nested CV theo người nói", "",
        "| Bước | Top-1 | Accuracy | F0 cao | F0 trầm | Top-3 | Top-5 | ms/WAV |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in stats:
        lines.append(f"| {row['stage']} | {row['correct']}/{row['total']} | {row['accuracy_pct']:.2f}% | "
                     f"{row['high_correct']}/{row['high_total']} | {row['low_correct']}/{row['low_total']} | "
                     f"{row['top3_pct']:.2f}% | {row['top5_pct']:.2f}% | {row['ms_wav']:.2f} |")
    result = stats[-1]
    lines += ["", f"So với E0-V10, E5a chênh {result['net']:+d} WAV (McNemar p = {result['mcnemar_p']:.5f}). "
              f"So với E4, E5a sửa đúng {paired['fixed']} và làm sai thêm {paired['broken']} WAV, "
              f"chênh {paired['net']:+d} WAV (McNemar p = {paired['mcnemar_p']:.5f}).", "",
              "| Fold | Trọng số VTLN | E4 | E5a VTLN |",
              "| --- | ---: | ---: | ---: |"]
    for fold in nested:
        group = fold["group"]
        lines.append(f"| {group} | {fold['configs'][STAGE].vtln_weight:g} | "
                     f"{stats[1][f'{group}_correct']}/{stats[1][f'{group}_total']} | "
                     f"{result[f'{group}_correct']}/{result[f'{group}_total']} |")
    lines += ["", "## Cấu hình và kiểm tra gói refit", "",
              "Chọn trọng số dương trên nền cấu hình bàn giao v1 bằng năm fold cân bằng F0. "
              "Bảng này dùng để chọn trọng số cho gói, rồi huấn luyện lại trên đủ 20 người nói.", "",
              "| Trọng số | Top-1 | Được chọn |", "| ---: | ---: | --- |"]
    for row in tuning:
        lines.append(f"| {row['vtln_weight']:g} | {row['correct']}/{row['total']} | "
                     f"{'Có' if row['chosen'] else '—'} |")
    lines += ["", f"Cấu hình cố định đạt {old[-1]['correct']}/{old[-1]['total']} "
              f"({old[-1]['accuracy_pct']:.2f}%) trên năm fold cũ, "
              f"so với {old[0]['correct']}/{old[0]['total']} ({old[0]['accuracy_pct']:.2f}%) của E0-V10. "
              "Hai cách chia fold dùng cùng kho 1.040 WAV.", "",
              f"Gói refit vượt kiểm tra suy luận độc lập trên {check['wav_count']} WAV "
              f"từ {check['speaker_count']} người. Sai lệch điểm tối đa {check['max_abs_error']:.3g}.", "",
              "Chưa có kết quả trên tập test chính thức của giảng viên.", ""]
    atomic_write(path, lambda target: target.write_text("\n".join(lines), encoding="utf-8"))


def train(train_dir=TRAIN_DIR, text_labels=None, output_dir=OUTPUT_DIR, model_path=None, *, jobs=5):
    train_dir, output_dir = Path(train_dir), Path(output_dir)
    model_path = Path(model_path) if model_path is not None else output_dir / "refit" / MODEL_PATH.name
    if jobs < 1:
        raise ValueError("jobs phải ít nhất là 1.")
    text_labels = Path(text_labels) if text_labels is not None else find_text_labels(train_dir)
    manifest = source_manifest()
    data = Data.load(train_dir, text_labels, output_dir / "cache", manifest)

    audit = json.loads((V1_OUTPUT / "nested" / "audit.json").read_text(encoding="utf-8"))
    fold_bases = {row["group"]: _config(row["configs"]["E4"]) for row in audit}
    summary_v1 = json.loads((V1_OUTPUT / "summary.json").read_text(encoding="utf-8"))
    refit_base = _config(summary_v1["deployed"])
    if set(fold_bases) != set(OUTER) or any(cfg.vtln_weight for cfg in [*fold_bases.values(), refit_base]):
        raise ValueError("Cần cấu hình E4 đúng phân hoạch và cấu hình bàn giao v1 với VTLN tắt.")
    candidates = [refit_base, *_family(refit_base)]
    write_json(output_dir / "protocol_si.json", {
        **protocol(), "vtln_weights": WEIGHTS,
        "deployment": "Giữ cấu hình bàn giao v1 làm nền. Chọn w dương theo Top-1 qua năm fold cân bằng F0; "
                      "hòa chọn w nhỏ hơn. Đánh giá nested độc lập chọn w trên bốn inner fold của từng outer.",
        "e4_source": "outputs/si_v14/nested/audit.json",
        "refit_base_source": "outputs/si_v14/summary.json",
    })
    with threadpool_limits(limits=1):
        data.originals(BASELINE.frontend)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        nested = Parallel(n_jobs=min(jobs, len(OUTER)))(
            delayed(_outer)(data, group, i, fold_bases[group], manifest)
            for i, group in enumerate(OUTER, 1))
        tuning = Parallel(n_jobs=min(jobs, len(OUTER)))(
            delayed(_refit_validation)(data, group, i, candidates)
            for i, group in enumerate(OUTER, 1))

    stats, predictions = _collect(data, nested, output_dir / "nested")
    comparison = metrics(data, predictions[STAGE], predictions["E4"], OUTER)
    paired = {key: comparison[key] for key in ("fixed", "broken", "net", "mcnemar_p")}
    _csv(output_dir / "nested" / "paired_e4.csv", [paired])
    order = predictions[STAGE].order
    export_evaluation(output_dir / "nested", data.files, list(zip(data.speakers, data.truth, strict=True)),
                      order[:, 0], data.labels, "validation",
                      [next(i for i, group in enumerate(OUTER, 1) if speaker in group)
                       for speaker in data.speakers])

    deployed, tuning_rows = _weight_scores(data, tuning, candidates, np.arange(len(data.files)), OUTER)
    _csv(output_dir / "refit_selection.csv", tuning_rows)
    print(f"Refit · w={deployed.vtln_weight:g}", flush=True)

    old = _folds(data, VALIDATION_SPEAKERS, manifest, jobs, config=deployed)
    final_old, _ = _collect(data, old, output_dir / "final_old")
    status = f"E5a luôn bật VTLN · gói refit dùng w={deployed.vtln_weight:g}"
    check = _refit(data, deployed, manifest, output_dir, model_path, jobs, status)
    report = output_dir / "RESULTS_SI.md"
    _report(report, status, nested, stats, paired, tuning_rows, final_old, check)
    write_json(output_dir / "summary.json", {"status": status, "deployed": asdict(deployed),
                                           "outer": stats, "paired_e4": paired, "old": final_old,
                                           "refit_selection": tuning_rows, "compliance": check})
    return {"status": status, "model": model_path, "results": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--label-docx", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    print(train(args.train_dir, args.label_docx, args.output_dir, args.model, jobs=args.jobs))
