"""Đóng gói V13 cho cùng thư mục Drive của V12."""

import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs"
COLAB = OUTPUT / "colab"
V13_FILES = ("word_v13.py", "train_v13.ipynb", "test_v13.ipynb", "V13_COLAB.md")
V11_REFIT = ("model.joblib", "refit_counts.csv", "em_log_likelihood.png",
             "em_log_likelihood.csv", "em_summary.csv")


def pack(path, base=None):
    files = {f"kien/{name}": HERE / name for name in V13_FILES}
    files.update({f"kien/outputs/v11/{name}": OUTPUT / "v11" / name for name in V11_REFIT})
    for source in files.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    if base is not None and not base.is_file():
        raise FileNotFoundError(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".bai4-v13-", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=3) as zipped:
            if base is not None:
                with ZipFile(base) as source:
                    for item in source.infolist():
                        if item.filename in files:
                            continue
                        with source.open(item) as reader, zipped.open(item.filename, "w") as writer:
                            copyfileobj(reader, writer)
            for name, file in files.items():
                zipped.write(file, name)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    print(f"{path} · {path.stat().st_size / 1024**2:.1f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument("--base", type=Path, default=COLAB / "bai4_v12.zip")
    args = parser.parse_args()
    if args.standalone:
        pack(COLAB / "bai4_v13_standalone.zip", args.base)
    else:
        pack(COLAB / "bai4_v13.zip")
