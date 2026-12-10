"""Refit and run the Bài 4 exam checkpoint in Inductive mode."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

BAI4 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BAI4 / "nhi"))

from si_augment import Data
from si_common import BASELINE, EM, TRIAL, atomic_write, source_manifest, write_json
from si_evaluation import compliance_check, grade_predictions, predict_files
from si_stack import fit_family, load_bundle, make_bundle, predict_one
from word_audio import N_MFCC, SPEAKERS, TRAIN_DIR, WORD_IDS, find_text_labels, wav_paths
from word_evaluation import export_em_history


OUTPUT = BAI4 / "outputs" / "exam" / "v10"
MODEL = OUTPUT / "model.joblib"


def portable_sources(manifest):
    # A checkout can switch between CRLF and LF without changing Python source.
    return {name: sha256((BAI4 / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in manifest["sources"]}


def load_model(path):
    model = load_bundle(path, check_manifest=False)
    if model.get("exam_sources") != portable_sources(source_manifest()):
        raise ValueError("Checkpoint chưa khớp mã nguồn bàn giao. Hãy chạy lại lệnh refit V10.")
    if (model["config"] != BASELINE or model["trial"] != TRIAL or model["em"] != EM
            or tuple(model["train_speakers"]) != SPEAKERS or model["warped"] is not None):
        raise ValueError("Checkpoint chưa đúng cấu hình V10 Inductive đã chốt.")
    banks = model["base"]["banks"]
    if tuple(banks) != (0,) or len(banks[0]) != 1:
        raise ValueError("Checkpoint V10 cần đúng một bank HMM.")
    recognizer = banks[0][0]
    if recognizer.require_final_state or tuple(recognizer.models) != WORD_IDS or recognizer.scaler.n_features_in_ != N_MFCC:
        raise ValueError("Checkpoint V10 cần 52 HMM và scaler MFCC39.")
    for hmm in recognizer.models.values():
        if (hmm.n_mix != TRIAL.n_mixes or hmm.covariance_type != "diag"
                or hmm.covars_.shape != (hmm.n_components, TRIAL.n_mixes, N_MFCC)
                or not np.isfinite(hmm.means_).all() or not np.isfinite(hmm.covars_).all()
                or (hmm.covars_ < EM.variance_floor).any()
                or not np.allclose(hmm.weights_.sum(axis=1), 1)
                or not np.allclose(hmm.transmat_.sum(axis=1), 1)):
            raise ValueError("Tham số GMM–HMM V10 không hợp lệ.")
    return model


def refit(args):
    manifest = source_manifest()
    label = args.label_docx or find_text_labels(args.train_dir)
    data = Data.load(args.train_dir.resolve(), label, args.model.parent / "cache", manifest)
    train = np.arange(len(data.files))
    with threadpool_limits(limits=1):
        base, warped = fit_family(data, train, BASELINE, seed_id=0, jobs=args.jobs)
        model = make_bundle(data, train, BASELINE, base, warped, manifest)
        model["exam_sources"] = portable_sources(manifest)
        paths = [data.root / name for name in data.files]

        def validate_checkpoint(staged):
            joblib.dump(model, staged, compress=0)
            restored = load_model(staged)
            before = joblib.hash(restored), sha256(staged.read_bytes()).hexdigest()
            report = compliance_check(paths, restored)
            score = predict_one(paths[0], restored)
            np.testing.assert_array_equal(score, predict_one(paths[0], {**restored, "labels": {}}))
            if before != (joblib.hash(restored), sha256(staged.read_bytes()).hexdigest()):
                raise ValueError("Checkpoint hoặc scaler thay đổi khi suy luận.")
            audit.update({**report, "label_invariant": True, "checkpoint_invariant": True, "mode": "inductive",
                          "model_sha256": before[1], "training_wavs": len(train), "training_sequences": base["copies"],
                          "train_speakers": restored["train_speakers"], "n_features": N_MFCC,
                          "n_models": len(WORD_IDS), "n_mixes": TRIAL.n_mixes, "seed_id": 0})

        audit = {}
        atomic_write(args.model, validate_checkpoint)
        export_em_history(args.model.parent, base["banks"][0][0], data.labels)
        write_json(args.model.with_suffix(".audit.json"), audit)
    print(f"V10 Inductive · {args.model} · kiểm tra đạt trên {audit['wav_count']} WAV")


def test(args):
    model = load_model(args.model)
    source = args.test.resolve()
    root = source.parent if source.is_file() else source
    paths = [source] if source.is_file() and source.suffix.lower() == ".wav" else wav_paths(source)
    rows = predict_files(paths, model, root, args.output_dir)
    label = args.label_docx or next((root / name for name in ("TextLabels.docx", "label.docx", "Label.docx")
                                    if (root / name).is_file()), None)
    if label is not None:
        try:
            grade_predictions(root, args.output_dir, rows, model["labels"], label)
            return
        except (OSError, ValueError, BadZipFile, ParseError) as error:
            reason = str(error)
    else:
        reason = "Chưa có tệp nhãn của tập test. Dùng --label-docx để chấm."
    write_json(args.output_dir / "test_summary.json", {"status": "unscored", "total": len(rows), "reason": reason})
    print(f"Đã lưu {len(rows)} dự đoán trong {args.output_dir / 'predictions.csv'}. {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("refit", help="Fit V10 trên 20 speaker và kiểm tra checkpoint.")
    train.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    train.add_argument("--jobs", type=int, default=4)
    predict = commands.add_parser("test", help="Chấm từng WAV độc lập với checkpoint đã fit.")
    predict.add_argument("--test", type=Path, required=True, help="Một WAV hoặc thư mục WAV.")
    predict.add_argument("--output-dir", type=Path, default=OUTPUT / "test")
    for command in (train, predict):
        command.add_argument("--model", type=Path, default=MODEL)
        command.add_argument("--label-docx", type=Path)
    args = parser.parse_args()
    if args.command == "refit":
        if args.jobs < 1:
            parser.error("--jobs phải lớn hơn 0.")
        refit(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
