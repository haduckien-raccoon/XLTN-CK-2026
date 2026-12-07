"""Cache MFCC 39 chiều trước CMN, giữ thứ tự tăng cường của V4-Both."""

from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from inspect import getsource
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from word_audio import _apply_weighted_cmn, extract_waveform_features, read_text_labels, training_records
from word_hmm import N_FOLDS, SEED
from word_v4 import _augment_train, _pack, prepare_v4

VALIDATION_SPEAKERS = ("ABPR", "DFIL", "CNQS", "EJMT", "GHKO")
COPY_TYPES = ("speed0.9", "speed1.1", "noise")


def normalize(feats, mode):
    """Chuyển đặc trưng đã lưu sang không gian chuẩn hóa dùng cho mô hình."""
    if mode == "none":
        return feats
    if mode != "v4":
        raise ValueError(f"Chế độ chuẩn hóa chưa được hỗ trợ: {mode}")
    features = feats.copy()
    # Librosa trả cepstrum tĩnh float32 trước khi pipeline V4 đổi đầu ra sang float64.
    static = features[:, 1:13].T.astype(np.float32)
    _apply_weighted_cmn(static, 0.5)
    features[:, 1:13] = static.T
    return features


def _sig(train_dir, records, text_labels, recipe):
    files = []
    for path, _, _ in records:
        info = path.stat()
        files.append((path.relative_to(train_dir).as_posix(), info.st_size, info.st_mtime_ns))
    directory = Path(__file__).parent
    codes = [sha256((directory / name).read_bytes()).hexdigest()
             for name in ("word_audio.py", "word_v4.py")]
    # Những thao tác sau khi nạp cache, như normalize(), không làm thay đổi MFCC đã lưu.
    cache_source = getsource(_part) + getsource(_build)
    codes.append(sha256(cache_source.encode()).hexdigest())
    inputs = {
        "features": asdict(recipe.features), "files": files, "labels": read_text_labels(text_labels),
        "codes": codes, "versions": {name: version(name)
                                    for name in ("librosa", "numpy", "scipy", "scikit-learn")},
        "seed": SEED, "validation_speakers": VALIDATION_SPEAKERS,
    }
    return sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def _part(features, indices, data, kinds):
    return {
        "features": _pack(features), "speaker": data.speakers[indices], "copy_type": np.asarray(kinds),
        "word_id": data.truth[indices], "file": tuple(data.files[i] for i in indices),
    }


def _build(data, train, validation, recipe, fold, signature):
    copied = []

    def extract(index, waveform, source):
        suffixes = (" @ 0.9×", " @ 1.1×", " + nền")
        kind = dict(zip(suffixes, COPY_TYPES, strict=True))[source[len(data.files[index]):]]
        copied.append((index, kind))
        return extract_waveform_features(waveform, recipe.features, source)[0]

    train_features, words, counts, audit = _augment_train(
        data, train, recipe, "V4-Both", fold, augmented_features=extract,
    )
    indices = np.r_[train, [index for index, _ in copied]]
    copies = ["orig"] * len(train) + [kind for _, kind in copied]
    if not np.array_equal(data.truth[indices], words):
        raise ValueError("Thứ tự nhãn tăng cường khác cache.")
    train_part = _part(train_features, indices, data, copies)
    result = {"signature": signature, "fold": fold, "train": train_part,
              "labels": data.labels, "counts": counts, "noise_audit": audit}
    if validation is not None:
        val_speakers = set(data.speakers[validation])
        if val_speakers & set(train_part["speaker"]) or any(row["donor_speaker"] in val_speakers for row in audit):
            raise ValueError(f"Rò rỉ người nói tại fold {fold}.")
        result["validation"] = _part(
            [data.features[i] for i in validation], validation, data, ["orig"] * len(validation),
        )
    return result


def prepare_cache(train_dir, text_labels, recipe, directory):
    """Tạo cache fold1–5 và full cho lần refit trên 20 người."""
    if N_FOLDS != len(VALIDATION_SPEAKERS):
        raise ValueError("Số fold khác quy ước của Bài 4.")
    raw_recipe = replace(recipe, features=replace(recipe.features, wcmn_strength=0.0))
    records = training_records(train_dir)
    _, speakers, words = zip(*records, strict=True)
    speakers = np.asarray(speakers)
    splits = list(GroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(words, groups=speakers))
    observed = tuple("".join(sorted(set(speakers[validation]))) for _, validation in splits)
    if observed != VALIDATION_SPEAKERS:
        raise ValueError(f"Các fold hiện tại không khớp {VALIDATION_SPEAKERS}: {observed}")

    directory.mkdir(parents=True, exist_ok=True)
    signature = _sig(train_dir, records, text_labels, raw_recipe)
    specs = [(fold, f"fold{fold}", train, validation)
             for fold, (train, validation) in enumerate(splits, 1)]
    specs.append((0, "full", np.arange(len(words)), None))
    data = None
    paths = []
    for fold, name, train, validation in specs:
        path = directory / f"{name}.joblib"
        paths.append(path)
        if path.is_file() and joblib.load(path)["signature"] == signature:
            print(f"{name} · dùng cache", flush=True)
            continue
        if data is None:
            data = prepare_v4(train_dir, text_labels, raw_recipe)
        record = _build(data, train, validation, raw_recipe, fold, signature)
        with NamedTemporaryFile(dir=directory, prefix=f".{name}-", delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            joblib.dump(record, staged, compress=0)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
        print(f"{name} · {record['counts']['train_total']} chuỗi train", flush=True)
    return paths[:-1], paths[-1]


def sequences(part, mode="v4"):
    return [normalize(part["features"][i], mode) for i in range(len(part["word_id"]))]
