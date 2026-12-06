"""Thử thay đổi GMM–HMM trên đặc trưng V2-C của Bài 4."""

import csv
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile

from joblib import Parallel, delayed, parallel_config
import numpy as np
from sklearn.model_selection import GroupKFold

from train import prepare
from word_audio import FeatureConfig, N_MFCC
from word_evaluation import export_em_history, export_evaluation, write_csv
from word_hmm import EMConfig, HMMConfig, N_FOLDS, SEED, fit_recognizer, save_model

FEATURES_V3 = FeatureConfig(adaptive_vad=True, wcmn_strength=0.5)
REFERENCE_HMM = HMMConfig(7, 3)
LONG_EM = EMConfig(max_iterations=60)
FLOORED_EM = EMConfig(max_iterations=60, variance_floor=0.05)


@dataclass(frozen=True)
class Trial:
    name: str
    hmm: HMMConfig
    em: EMConfig
    final_state: bool = False


ABLATIONS = (
    Trial("V2-C", REFERENCE_HMM, EMConfig()),
    Trial("V3-EM", REFERENCE_HMM, LONG_EM),
    Trial("V3-EM-End", REFERENCE_HMM, LONG_EM, True),
    Trial("V3-Floor", REFERENCE_HMM, FLOORED_EM),
    Trial("V3-Floor-End", REFERENCE_HMM, FLOORED_EM, True),
)


def _reference_predictions(data, train_dir, v2_dir, fold_ids):
    summary_path = v2_dir / "validation_summary.json"
    csv_path = v2_dir / "validation_predictions.csv"
    if not summary_path.is_file() or not csv_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary.get("selected") != "V2-C" or summary.get("seed") != SEED
            or summary.get("hmm") != asdict(REFERENCE_HMM)
            or summary.get("feature_config") != asdict(FEATURES_V3)):
        return None
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    by_file = {row["file"].replace("\\", "/"): row for row in rows}
    if len(by_file) != len(rows) or len(rows) != len(data[0]):
        return None
    result = []
    for path, speaker, truth, fold in zip(*data[:3], fold_ids, strict=True):
        row = by_file.get(path.relative_to(train_dir).as_posix())
        if (row is None or row["speaker"] != speaker or int(row["true_id"]) != truth
                or row["true_label"] != data[3][truth] or int(row["fold"]) != fold):
            return None
        result.append(int(row["predicted_id"]))
    print("Dùng lại dự đoán V2-C đã đối chiếu mã tệp, nhãn và fold.", flush=True)
    return np.asarray(result)


def _fit_fold(frames, boundaries, truth, indexes, recipe, number):
    train, validation = indexes
    hmm, em = recipe
    training = [frames[boundaries[i]:boundaries[i + 1]] for i in train]
    evaluation = [frames[boundaries[i]:boundaries[i + 1]] for i in validation]
    recognizer = fit_recognizer(training, truth[train], hmm, em)
    return recipe, number, recognizer.predict_both(evaluation)


def _run_trials(frames, boundaries, truth, folds, trials, jobs):
    # Hai cách chấm dùng chung một HMM, nên mỗi (số trạng thái, EM, fold) chỉ fit một lần.
    by_recipe = {}
    for trial in trials:
        by_recipe.setdefault((trial.hmm, trial.em), []).append(trial)
    predictions = {trial: np.zeros(len(truth), dtype=int) for trial in trials}
    completed_folds = {recipe: 0 for recipe in by_recipe}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        tasks = Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(_fit_fold)(frames, boundaries, truth, indexes, recipe, number)
            for recipe in by_recipe for number, indexes in enumerate(folds)
        )
        for recipe, number, scores in tasks:
            validation = folds[number][1]
            for trial in by_recipe[recipe]:
                predictions[trial][validation] = scores[int(trial.final_state)]
            completed_folds[recipe] += 1
            if completed_folds[recipe] == len(folds):
                for trial in by_recipe[recipe]:
                    accuracy = (predictions[trial] == truth).mean() * 100
                    print(f"{trial.name} · {accuracy:.2f}%", flush=True)
    return predictions


def _counts(truth, baseline, predicted, mask):
    old = (truth == baseline)[mask]
    new = (truth == predicted)[mask]
    return {
        "total": int(mask.sum()), "v2_correct": int(old.sum()), "correct": int(new.sum()),
        "v2_accuracy_pct": 100 * float(old.mean()), "accuracy_pct": 100 * float(new.mean()),
        "delta_pp": 100 * float(new.mean() - old.mean()),
        "fixed": int((~old & new).sum()), "regressed": int((old & ~new).sum()),
    }


def _trial_row(trial, truth, baseline, predicted):
    return {
        "variant": trial.name, **asdict(trial.hmm), **asdict(trial.em),
        "state_scoring": "Trạng thái cuối" if trial.final_state else "Mọi trạng thái",
        **_counts(truth, baseline, predicted, np.ones(len(truth), dtype=bool)),
    }


def validate_v3(train_dir, text_labels, v2_dir, output_dir, jobs=8):
    data = prepare(train_dir, text_labels, FEATURES_V3)
    paths, speakers, word_ids, labels, features = data
    truth = np.asarray(word_ids)
    speakers = np.asarray(speakers)
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(features, truth, groups=speakers))
    fold_ids = np.zeros(len(truth), dtype=int)
    for fold, (_, validation) in enumerate(folds, 1):
        fold_ids[validation] = fold
    frames = np.concatenate(features)
    boundaries = np.r_[0, np.cumsum([len(sequence) for sequence in features])]

    print("\nSo sánh thay đổi EM và cách chấm với 7 trạng thái, 3 Gauss.", flush=True)
    baseline = _reference_predictions(data, train_dir, v2_dir, fold_ids)
    candidates = ABLATIONS[1:] if baseline is not None else ABLATIONS
    results = _run_trials(frames, boundaries, truth, folds, candidates, jobs)
    if baseline is None:
        baseline = results[ABLATIONS[0]]
    else:
        results[ABLATIONS[0]] = baseline
    first = max(ABLATIONS, key=lambda trial: int((results[trial] == truth).sum()))

    print(f"\nQuét cấu hình 6–8 trạng thái, 1–3 Gauss với thiết lập {first.name}.", flush=True)
    grid = [
        replace(first, name=f"{first.name} ({states}×{mixes})", hmm=HMMConfig(states, mixes))
        for states, mixes in product((6, 7, 8), (1, 2, 3))
    ]
    same = next(trial for trial in grid if trial.hmm == first.hmm)
    grid_results = _run_trials(
        frames, boundaries, truth, folds, [trial for trial in grid if trial != same], jobs,
    )
    results.update(grid_results)
    results[same] = results[first]
    # Khi bằng điểm, giữ thiết lập xuất hiện sớm hơn, ưu tiên V2-C trước.
    winner = max((*ABLATIONS, *grid), key=lambda trial: int((results[trial] == truth).sum()))
    predicted = results[winner]

    tables = {
        "ablation": [_trial_row(trial, truth, baseline, results[trial]) for trial in ABLATIONS],
        "grid": [_trial_row(trial, truth, baseline, results[trial]) for trial in grid],
        "by_fold": [
            {"fold": fold, "speakers": " ".join(sorted(set(speakers[fold_ids == fold]))),
             **_counts(truth, baseline, predicted, fold_ids == fold)}
            for fold in range(1, N_FOLDS + 1)
        ],
        "by_speaker": [
            {"speaker": speaker, **_counts(truth, baseline, predicted, speakers == speaker)}
            for speaker in sorted(set(speakers))
        ],
        "by_word": [
            {"word_id": f"{word:02d}", "word": label,
             **_counts(truth, baseline, predicted, truth == word)}
            for word, label in labels.items()
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output_dir / f"validation_{name}.csv", rows)

    rel_paths = [path.relative_to(train_dir) for path in paths]
    export_evaluation(
        output_dir, rel_paths, list(zip(speakers, truth, strict=True)), predicted, labels,
        "validation", folds=fold_ids,
    )
    write_csv(output_dir / "validation_all_predictions.csv", [
        {
            "file": path.as_posix(), "speaker": speaker, "fold": int(fold),
            "true_id": f"{word:02d}", "true_label": labels[word],
            **{trial.name: labels[results[trial][i]] for trial in (*ABLATIONS, *grid)},
        }
        for i, (path, speaker, fold, word) in enumerate(zip(rel_paths, speakers, fold_ids, truth, strict=True))
    ])
    row = _trial_row(winner, truth, baseline, predicted)
    summary = {
        "seed": SEED, "n_folds": N_FOLDS, "n_mfcc": N_MFCC, "grid_recipe": first.name,
        "selected": row, "feature_config": asdict(FEATURES_V3),
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Chọn {winner.name} · {row['accuracy_pct']:.2f}% ({row['correct']}/{row['total']}).", flush=True)
    return data, winner, tables, row


def refit_v3(data, winner, output_dir):
    _, _, word_ids, labels, features = data
    recognizer = fit_recognizer(features, word_ids, winner.hmm, winner.em)
    recognizer.require_final_state = winner.final_state
    export_em_history(output_dir, recognizer, labels)
    save_model(output_dir / "model.joblib", recognizer, labels, FEATURES_V3, winner.hmm, em=winner.em)
    rows = []
    for word, model in recognizer.models.items():
        history = list(model.monitor_.history)
        rows.append({
            "word_id": f"{word:02d}", "word": labels[word], "iterations": len(history),
            "first_ll": history[0], "last_ll": history[-1], "ll_gain": history[-1] - history[0],
            "min_variance": float(model.covars_.min()),
        })
    write_csv(output_dir / "em_summary.csv", rows)
    return rows


def update_training_report(notebook_path, output_dir, tables, selected, em_rows):
    """Gắn báo cáo V3 đã chạy vào notebook V2 và giữ nguyên các ô V2."""
    import base64

    import nbformat

    def table(rows, columns):
        lines = [
            "| " + " | ".join(title for _, title in columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        for row in rows:
            values = [f"{row[key]:.2f}" if isinstance(row[key], float) else str(row[key])
                      for key, _ in columns]
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    def section(title, markdown="", image_name=None):
        cell = nbformat.v4.new_markdown_cell(
            f"### {title}\n\n{markdown}", metadata={"bai4_v3_report": True},
        )
        if image_name:
            cell.source += f"\n\n![{title}](attachment:{image_name})"
            data = base64.b64encode((output_dir / image_name).read_bytes()).decode("ascii")
            cell.attachments = {image_name: {"image/png": data}}
        return cell

    metrics = [
        ("total", "WAV"), ("v2_correct", "V2 đúng"), ("correct", "Đúng"),
        ("v2_accuracy_pct", "V2 (%)"), ("accuracy_pct", "Accuracy (%)"),
        ("delta_pp", "Chênh (điểm %)"), ("fixed", "Sửa đúng"), ("regressed", "Sai mới"),
    ]
    trial = [
        ("variant", "Cấu hình"), ("n_states", "Trạng thái"), ("n_mixes", "Gauss"),
        ("max_iterations", "Giới hạn EM"), ("variance_floor", "Sàn phương sai"),
        ("state_scoring", "Cách chấm"), *metrics,
    ]
    cap = selected["max_iterations"]
    at_cap = sum(row["iterations"] == cap for row in em_rows)
    heading = nbformat.v4.new_markdown_cell(
        "# Báo cáo Bài 4 V3\n\n"
        f"**Cấu hình được chọn là {selected['variant']} với accuracy "
        f"{selected['accuracy_pct']:.2f}% ({selected['correct']}/{selected['total']} WAV).**\n\n"
        "Kết quả dưới đây được tạo bởi `train_v3.ipynb`. V3 giữ 39 chiều đặc trưng của V2-C. "
        "Mỗi dự đoán validation đến từ fold giữ riêng người nói của WAV đó. "
        "Bản CSV và mô hình dùng trong `test_v3.ipynb` nằm trong `outputs/v3/`.",
        metadata={"bai4_v3_report": True},
    )
    report = [
        heading,
        section("Tác động của số vòng EM, sàn phương sai và cách chấm", table(tables["ablation"], trial)),
        section("Quét số trạng thái và thành phần Gauss", table(tables["grid"], trial)),
        section("Validation theo fold",
                table(tables["by_fold"], [("fold", "Fold"), ("speakers", "Người nói"), *metrics])),
        section("Validation theo người nói", table(tables["by_speaker"], [("speaker", "Người nói"), *metrics])),
        section("Validation theo từ", table(tables["by_word"], [("word_id", "Mã"), ("word", "Từ"), *metrics])),
        section("Ma trận nhầm lẫn 52 × 52", "Hàng là nhãn thật và cột là dự đoán.",
                "validation_confusion.png"),
        section(
            "Huấn luyện lại 52 HMM trên toàn bộ 20 người nói",
            f"**{at_cap}/52 HMM** chạy đến giới hạn {cap} vòng EM. "
            "Bảng dưới ghi log-likelihood và phương sai nhỏ nhất của mỗi HMM.\n\n"
            + table(em_rows, [
                ("word_id", "Mã"), ("word", "Từ"), ("iterations", "Vòng EM"),
                ("first_ll", "Log-likelihood đầu"), ("last_ll", "Log-likelihood cuối"),
                ("ll_gain", "Mức tăng"), ("min_variance", "Phương sai nhỏ nhất"),
            ]),
            "em_log_likelihood.png",
        ),
    ]

    book = nbformat.read(notebook_path, as_version=4)
    book.cells = [cell for cell in book.cells if not cell.metadata.get("bai4_v3_report")]
    book.cells.extend(report)
    nbformat.validate(book)
    with NamedTemporaryFile(dir=output_dir, suffix=".ipynb", delete=False) as staged:
        staged_path = Path(staged.name)
    try:
        nbformat.write(book, staged_path)
        staged_path.chmod(S_IMODE(notebook_path.stat().st_mode))
        staged_path.replace(notebook_path)
    finally:
        staged_path.unlink(missing_ok=True)
