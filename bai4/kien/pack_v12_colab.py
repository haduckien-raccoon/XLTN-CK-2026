"""Tạo ZIP V12 để tải lên Google Drive từ máy có dataset và đối chứng."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
BAI4 = HERE.parent
LOCAL_DATASET = BAI4 / "Dataset_NhanDangTuRoiRac"
SHARED_DATASET = BAI4.parent / "data" / "bai4"
CACHE_NAMES = tuple(f"fold{k}.joblib" for k in range(1, 6)) + ("full.joblib",)
MODULES = (
    "word_audio.py", "word_evaluation.py", "word_feature_cache.py", "word_hmm.py",
    "word_lexicon.py", "word_test.py", "word_v4.py", "word_v5.py", "word_v10.py", "word_v11.py",
    "word_v12.py", "train_v12.ipynb", "test_v12.ipynb", "V12_COLAB.md",
)


def pack(output, include_cache):
    dataset = SHARED_DATASET if (SHARED_DATASET / "train").is_dir() else LOCAL_DATASET
    train = dataset / "train"
    wavs = sorted(p for p in train.glob("*/*") if p.is_file() and p.suffix.lower() == ".wav"
                  and not any(part.startswith(".") for part in p.relative_to(train).parts))
    if len(wavs) != 1040:
        raise ValueError(f"Cần 1.040 WAV A–T tại {train}, tìm thấy {len(wavs)}.")
    labels = next((p / "TextLabels.docx" for p in (train, dataset, LOCAL_DATASET)
                   if (p / "TextLabels.docx").is_file()), None)
    if labels is None:
        raise FileNotFoundError("Thiếu TextLabels.docx.")

    files = {f"kien/{name}": HERE / name for name in MODULES}
    for name in ("eda_files.csv", "eda_summary.json"):
        files[f"eda_outputs/{name}"] = BAI4 / "eda_outputs" / name
    for revision, names in (("v4", ("validation_summary.json", "validation_predictions.csv")),
                            ("v11", ("validation_summary.json", "validation_predictions.csv", "validation_grid.csv"))):
        for name in names:
            files[f"kien/outputs/{revision}/{name}"] = HERE / "outputs" / revision / name

    files["Dataset_NhanDangTuRoiRac/TextLabels.docx"] = labels
    timestamps = {}
    for source in wavs:
        name = f"Dataset_NhanDangTuRoiRac/train/{source.relative_to(train).as_posix()}"
        files[name] = source
        timestamps[name] = source.stat().st_mtime_ns

    if include_cache:
        bundled = {f"kien/outputs/cache/{name}": HERE / "outputs" / "cache" / name for name in CACHE_NAMES}
        missing = [name for name, source in bundled.items() if not source.is_file()]
        if missing:
            raise FileNotFoundError(f"Thiếu cache {missing}. Dùng --without-cache để dựng cache ở Colab.")
        files.update(bundled)
    for source in files.values():
        if not source.is_file():
            raise FileNotFoundError(source)

    requirements = (BAI4 / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirements = "\n".join(line for line in requirements if not line.startswith("-r ")) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".bai4-v12-", delete=False) as staging:
        path = Path(staging.name)
    try:
        with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
            bundle.writestr("wav_mtime_ns.json", json.dumps(timestamps))
            bundle.writestr("requirements-colab-v12.txt", requirements)
            for name, source in files.items():
                bundle.write(source, name)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
    print(f"{output} · {output.stat().st_size / 1024**2:.1f} MiB · cache {'có' if include_cache else 'không'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "colab" / "bai4_v12.zip")
    parser.add_argument("--without-cache", action="store_true")
    args = parser.parse_args()
    pack(args.output, not args.without_cache)
