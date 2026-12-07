"""Tăng cường dữ liệu train theo người nói cho Bài 4 V4."""

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
from scipy.signal import resample_poly
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from word_audio import (
    FeatureConfig, N_MFCC, Segmentation, extract_waveform_features, read_text_labels,
    read_waveform, training_records,
)
from word_evaluation import export_em_history, export_evaluation, write_csv
from word_hmm import EMConfig, HMMConfig, N_FOLDS, SEED, fit_recognizer, save_model

SPEEDS = ((10, 9), (10, 11))  # resample: chiều dài mới bằng chiều dài gốc × up/down.
NOISE_SNR_DB = 20.0
NOISE_CLIP_MS = 300
NOISE_GUARD_MS = 40
MODES = {
    "V3": "WAV gốc",
    "V4-Speed": "WAV gốc + 0,9× và 1,1×",
    "V4-Noise": "WAV gốc + nhiễu nền 20 dB",
    "V4-Both": "WAV gốc + hai bản tốc độ + một bản nhiễu",
}


@dataclass(frozen=True)
class Recipe:
    features: FeatureConfig
    hmm: HMMConfig
    em: EMConfig
    final_state: bool


@dataclass(frozen=True)
class PackedSequences:
    samples: np.ndarray
    boundaries: np.ndarray

    def __getitem__(self, index):
        return self.samples[self.boundaries[index]:self.boundaries[index + 1]]


@dataclass(frozen=True)
class Corpus:
    files: tuple[str, ...]
    speakers: np.ndarray
    truth: np.ndarray
    labels: dict
    audio: PackedSequences
    features: PackedSequences
    segments: tuple[Segmentation, ...]


def load_v3_recipe(v3_dir: Path) -> Recipe:
    summary = json.loads((v3_dir / "validation_summary.json").read_text(encoding="utf-8"))
    selected = summary["selected"]
    return Recipe(
        FeatureConfig(**summary["feature_config"]),
        HMMConfig(selected["n_states"], selected["n_mixes"]),
        EMConfig(selected["max_iterations"], selected["variance_floor"]),
        selected["state_scoring"] == "Trạng thái cuối",
    )


def _pack(sequences):
    return PackedSequences(np.concatenate(sequences), np.r_[0, np.cumsum([len(x) for x in sequences])])


def prepare_v4(train_dir, text_labels, recipe):
    records = training_records(train_dir)
    paths, speakers, words = zip(*records, strict=True)
    labels = read_text_labels(text_labels)
    audio, features, segments = [], [], []
    with threadpool_limits(limits=1):
        for path in paths:
            samples = read_waveform(path, recipe.features)
            sequence, segment = extract_waveform_features(samples, recipe.features, path)
            audio.append(samples)
            features.append(sequence)
            segments.append(segment)
    print(f"Đã đọc {len(paths)} WAV gốc của {len(set(speakers))} người nói.", flush=True)
    return Corpus(
        tuple(path.relative_to(train_dir).as_posix() for path in paths),
        np.asarray(speakers), np.asarray(words), labels, _pack(audio), _pack(features), tuple(segments),
    )


def _rms(samples):
    values = samples.astype(np.float64, copy=False)
    return float(np.sqrt(np.mean(values**2)))


def _noise_bank(data, train, config):
    """Mỗi mục giữ nguồn và biên cắt để đối chiếu được người nói cho nhiễu."""
    sr = config.sample_rate
    clip = sr * NOISE_CLIP_MS // 1000
    guard = sr * NOISE_GUARD_MS // 1000
    frame = config.frame_length
    bank = []
    for index in train:
        segment = data.segments[index]
        if segment.used_fallback:
            continue
        audio = data.audio[index]
        active = audio[segment.start:segment.stop]
        speech_rms = _rms(active - active.mean())
        for lo, hi in ((0, segment.start - guard), (segment.stop + guard, len(audio))):
            for start in range(lo, hi - clip + 1, clip):
                stop = start + clip
                chunk = audio[start:stop]
                chunk = chunk - chunk.mean()
                if not 1e-7 <= _rms(chunk) <= speech_rms * 0.1:
                    continue
                # Kiểm tra cả khung ngắn để loại tiếng động lớn bị trung bình che khuất.
                windows = np.lib.stride_tricks.sliding_window_view(chunk, frame)[::config.hop_length]
                if np.sqrt(np.mean(windows**2, axis=1)).max() <= speech_rms * 0.16:
                    bank.append((int(index), start, stop))
    return bank


def _mix_noise(audio, noise_clip, start, stop, snr_db):
    # Phản chiếu ở hai đầu để kéo dài clip mà tránh bước nhảy tại điểm nối.
    noise = np.pad(noise_clip, (0, max(0, len(audio) - len(noise_clip))), mode="reflect")
    noise = noise[:len(audio)]
    noise = noise - noise.mean()
    active = audio[start:stop]
    speech_rms = _rms(active - active.mean())
    noise_rms = _rms(noise[start:stop])
    if speech_rms == 0 or noise_rms == 0:
        return None
    added = noise * (speech_rms / noise_rms * 10 ** (-snr_db / 20))
    injected_snr = 20 * np.log10(speech_rms / _rms(added[start:stop]))
    return audio + added, float(injected_snr)


def _augment_train(data, train, recipe, mode, fold, *, original_features=None, augmented_features=None):
    speed = mode in ("V4-Speed", "V4-Both")
    noise = mode in ("V4-Noise", "V4-Both")
    source_features = data.features if original_features is None else original_features
    features = [source_features[i] for i in train]
    word_ids = data.truth[train].tolist()
    audit = []
    bank = _noise_bank(data, train, recipe.features) if noise else []
    choices = {}
    rng = np.random.default_rng(np.random.SeedSequence([SEED, fold]))

    def extract(index, waveform, source):
        if augmented_features is not None:
            return augmented_features(index, waveform, source)
        sequence, _ = extract_waveform_features(waveform, recipe.features, source)
        return sequence

    if noise:
        donor_speakers = data.speakers[[clip[0] for clip in bank]]
        choices = {speaker: np.flatnonzero(donor_speakers != speaker)
                   for speaker in set(data.speakers[train])}
        if any(not entries.size for entries in choices.values()):
            raise ValueError(f"Fold {fold} thiếu đoạn nền từ người nói khác trong tập train.")

    for index in train:
        path = data.files[index]
        audio = data.audio[index]
        if speed:
            for up, down in SPEEDS:
                modified = resample_poly(audio, up, down)
                sequence = extract(index, modified, f"{path} @ {down / up:.1f}×")
                features.append(sequence)
                word_ids.append(int(data.truth[index]))
        if noise:
            candidate = choices[data.speakers[index]]
            target = data.segments[index]
            # Một đoạn nền gần như im lặng sau khi cắt có thể không phù hợp để trộn.
            for bank_index in rng.choice(candidate, size=min(10, len(candidate)), replace=False):
                donor, left, right = bank[bank_index]
                added = _mix_noise(audio, data.audio[donor][left:right], target.start, target.stop, NOISE_SNR_DB)
                if added is None:
                    continue
                modified, measured_snr = added
                sequence = extract(index, modified, f"{path} + nền")
                features.append(sequence)
                word_ids.append(int(data.truth[index]))
                audit.append({
                    "mode": mode, "fold": fold, "train_file": path,
                    "train_speaker": data.speakers[index], "donor_file": data.files[donor],
                    "donor_speaker": data.speakers[donor], "donor_start_sample": left,
                    "donor_stop_sample": right, "injected_snr_db": measured_snr,
                })
                break
            else:
                raise ValueError(f"Không trộn được nền hợp lệ vào {path} trong fold {fold}.")

    counts = {
        "mode": mode, "fold": fold, "train_original": len(train),
        "speed_copies": 2 * len(train) if speed else 0, "noise_copies": len(audit),
        "train_total": len(features), "noise_pool_clips": len(bank),
    }
    return features, word_ids, counts, audit


def _fold_predictions(data, train, validation, recipe, mode, fold):
    if set(data.speakers[train]) & set(data.speakers[validation]):
        raise ValueError("Người nói train và validation phải tách riêng.")
    features, word_ids, counts, audit = _augment_train(data, train, recipe, mode, fold)
    recognizer = fit_recognizer(features, word_ids, recipe.hmm, recipe.em)
    predicted = recognizer.predict_both([data.features[index] for index in validation])
    counts["validation_original"] = len(validation)
    counts["correct"] = int((predicted[int(recipe.final_state)] == data.truth[validation]).sum())
    return mode, fold, predicted[int(recipe.final_state)], counts, audit


def _run_folds(data, folds, recipe, modes, jobs):
    predictions = {mode: np.zeros(len(data.truth), dtype=int) for mode in modes}
    sizes, audits = [], []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        completed = Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(_fold_predictions)(data, train, validation, recipe, mode, fold)
            for mode in modes for fold, (train, validation) in enumerate(folds, 1)
        )
        for mode, fold, predicted, counts, audit in completed:
            predictions[mode][folds[fold - 1][1]] = predicted
            sizes.append(counts)
            audits.extend(audit)
            print(f"{mode} · fold {fold} · {counts['correct']}/{counts['validation_original']}", flush=True)
    return predictions, sizes, audits


def _cached_v3(data, fold_ids, v3_dir):
    path = v3_dir / "validation_predictions.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    by_file = {row["file"].replace("\\", "/"): row for row in rows}
    if len(by_file) != len(rows) or set(by_file) != set(data.files):
        return None
    result = []
    for path, speaker, truth, fold in zip(data.files, data.speakers, data.truth, fold_ids, strict=True):
        row = by_file[path]
        if (row["speaker"] != speaker or int(row["true_id"]) != truth
                or row["true_label"] != data.labels[truth] or int(row["fold"]) != fold):
            return None
        result.append(int(row["predicted_id"]))
    summary = json.loads((v3_dir / "validation_summary.json").read_text(encoding="utf-8"))
    if sum(label == truth for label, truth in zip(result, data.truth, strict=True)) != summary["selected"]["correct"]:
        return None
    return np.asarray(result)


def _metrics(truth, baseline, predicted, mask):
    before = (truth == baseline)[mask]
    after = (truth == predicted)[mask]
    return {
        "total": int(mask.sum()), "v3_correct": int(before.sum()), "correct": int(after.sum()),
        "v3_accuracy_pct": 100 * float(before.mean()), "accuracy_pct": 100 * float(after.mean()),
        "delta_pp": 100 * float(after.mean() - before.mean()),
        "fixed": int((~before & after).sum()), "regressed": int((before & ~after).sum()),
    }


def validate_v4(data, recipe, v3_dir, output_dir, jobs=8):
    truth = data.truth
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(truth, groups=data.speakers))
    fold_ids = np.zeros(len(truth), dtype=int)
    for fold, (_, validation) in enumerate(folds, 1):
        fold_ids[validation] = fold
    modes = ["V3", "V4-Speed", "V4-Noise"]
    baseline = _cached_v3(data, fold_ids, v3_dir)
    predictions, sizes, audits = _run_folds(data, folds, recipe, modes if baseline is None else modes[1:], jobs)
    if baseline is None:
        baseline = predictions["V3"]
    else:
        predictions["V3"] = baseline

    baseline_correct = int((baseline == truth).sum())
    combined = all(int((predictions[mode] == truth).sum()) > baseline_correct for mode in modes[1:])
    if combined:
        print("Cả hai nhánh tăng accuracy. Chạy thêm V4-Both.", flush=True)
        extra, extra_sizes, extra_audits = _run_folds(data, folds, recipe, ["V4-Both"], jobs)
        predictions.update(extra)
        sizes.extend(extra_sizes)
        audits.extend(extra_audits)
        modes.append("V4-Both")
    else:
        print("Bỏ qua nhánh kết hợp vì ít nhất một nhánh riêng không vượt V3.", flush=True)

    winner = max(modes, key=lambda mode: int((predictions[mode] == truth).sum()))
    selected = predictions[winner]
    total_mask = np.ones(len(truth), dtype=bool)
    tables = {
        "candidates": [
            {"mode": mode, "augmentation": MODES[mode],
             **_metrics(truth, baseline, predictions[mode], total_mask)}
            for mode in modes
        ],
        "by_fold": [
            {"fold": fold, "speakers": " ".join(sorted(set(data.speakers[fold_ids == fold]))),
             **{mode: 100 * float((predictions[mode] == truth)[fold_ids == fold].mean()) for mode in modes}}
            for fold in range(1, N_FOLDS + 1)
        ],
        "by_speaker": [
            {"speaker": speaker, **_metrics(truth, baseline, selected, data.speakers == speaker)}
            for speaker in sorted(set(data.speakers))
        ],
        "by_word": [
            {"word_id": f"{word:02d}", "word": label, **_metrics(truth, baseline, selected, truth == word)}
            for word, label in data.labels.items()
        ],
        "training_counts": sorted(sizes, key=lambda row: (row["mode"], row["fold"])),
    }

    # Ghi nguồn phát sinh của từng bản nhiễu và kiểm tra trực tiếp hai người nói.
    for row in audits:
        validation = folds[row["fold"] - 1][1]
        held_out = set(data.speakers[validation])
        if row["donor_speaker"] in held_out or row["train_speaker"] in held_out:
            raise ValueError(f"Phát hiện nguồn tăng cường thuộc validation ở fold {row['fold']}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output_dir / f"validation_{name}.csv", rows)
    write_csv(output_dir / "validation_noise_provenance.csv", sorted(
        audits, key=lambda row: (row["mode"], row["fold"], row["train_file"]),
    ))
    rel_paths = [Path(filename) for filename in data.files]
    export_evaluation(
        output_dir, rel_paths, list(zip(data.speakers, truth, strict=True)), selected,
        data.labels, "validation", folds=fold_ids,
    )
    write_csv(output_dir / "validation_all_predictions.csv", [
        {
            "file": filename, "speaker": speaker, "fold": int(fold),
            "true_id": f"{word:02d}", "true_label": data.labels[word],
            **{mode: data.labels[predictions[mode][index]] for mode in modes},
        }
        for index, (filename, speaker, fold, word) in enumerate(
            zip(data.files, data.speakers, fold_ids, truth, strict=True)
        )
    ])
    summary = {
        "seed": SEED, "n_folds": N_FOLDS, "n_mfcc": N_MFCC,
        "recipe": asdict(recipe), "selected": winner, "combined_evaluated": combined,
        "speed_factors": [down / up for up, down in SPEEDS], "noise_snr_db": NOISE_SNR_DB,
        "candidates": tables["candidates"],
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return winner, tables


def refit_v4(data, recipe, winner, output_dir, *, prepared=None, fit_options=None):
    if prepared is None:
        prepared = _augment_train(data, np.arange(len(data.truth)), recipe, winner, fold=0)
    features, word_ids, counts, audit = prepared
    recognizer = fit_recognizer(features, word_ids, recipe.hmm, recipe.em, **(fit_options or {}))
    recognizer.require_final_state = recipe.final_state
    save_model(output_dir / "model.joblib", recognizer, data.labels, recipe.features, recipe.hmm, em=recipe.em)
    export_em_history(output_dir, recognizer, data.labels)
    write_csv(output_dir / "refit_counts.csv", [counts])
    if audit:
        write_csv(output_dir / "refit_noise_provenance.csv", audit)
    em_rows = []
    for word, model in recognizer.models.items():
        values = list(model.monitor_.history)
        em_rows.append({
            "word_id": f"{word:02d}", "word": data.labels[word], "iterations": len(values),
            "first_ll": values[0], "last_ll": values[-1], "ll_gain": values[-1] - values[0],
        })
    write_csv(output_dir / "em_summary.csv", em_rows)
    return counts, em_rows
