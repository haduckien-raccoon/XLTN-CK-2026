"""Đối chiếu biên và vẽ minh họa từ WAV cho V1–V5.

Chạy python kiem_tra_phan_doan.py từ thư mục bai1.
"""

import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from fft_baseline import (
    FRAME_LENGTH, HOP_LENGTH, OUTPUT_DIR, SAMPLE_RATE, STE_THRESHOLD_DB,
    dataset_dir, frames, load_signal, recording_vectors, short_time_energy_db, wav_paths,
)
from fft_v3 import recording_vectors_v3
from fft_v4 import vowel_spectra

SPLIT_DIRS = {"train": "NguyenAmHuanLuyen-16k", "test": "NguyenAmKiemThu-16k"}
VERSIONS = {
    "V1": "FFT Hamming",
    "V2": "RMS + FFT",
    "V3": "Gaussian + L2",
    "V4": "FFT có trọng số theo dải",
    "V5": "RMS + FFT nén căn bậc hai",
}
# Cùng tệp cho cả năm phiên bản. Có đủ nhãn ở mỗi tập và có ví dụ EDA khó.
EXAMPLES = (
    ("train", "01MDA/a.wav"), ("train", "04MHB/e.wav"), ("train", "16FTH/i.wav"),
    ("train", "06FTB/o.wav"), ("train", "03MAB/u.wav"), ("train", "08MLD/i.wav"),
    ("test", "32MTP/a.wav"), ("test", "42FQT/e.wav"), ("test", "39MTS/i.wav"),
    ("test", "34MQP/o.wav"), ("test", "41MVS/u.wav"), ("test", "40MHS/u.wav"),
)
MS_PER_SAMPLE = 1000 / SAMPLE_RATE
DESTINATION = OUTPUT_DIR / "phan_doan_v1_v5"


def segment_versions(signal):
    """Dùng đúng hàm phân đoạn đi qua trong các notebook chính thức."""
    return {
        "V1": recording_vectors(signal, STE_THRESHOLD_DB)[0],
        "V2": recording_vectors(signal, STE_THRESHOLD_DB, normalize_rms=True)[0],
        "V3": recording_vectors_v3(signal, STE_THRESHOLD_DB)[0],
        "V4": vowel_spectra(signal)[0],
        # V5 lấy căn phổ sau khi hàm này đã trả về ranh giới.
        "V5": recording_vectors(signal, STE_THRESHOLD_DB, normalize_rms=True)[0],
    }


def validate_saved_models():
    """Phát hiện trường hợp mô hình lưu dùng cấu hình khác với lần vẽ."""
    for version in VERSIONS:
        directory = OUTPUT_DIR if version == "V1" else OUTPUT_DIR / version.lower()
        path = directory / "fft_templates.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if float(saved["threshold_db"]) != STE_THRESHOLD_DB:
                    raise ValueError(f"{path} có ngưỡng khác cấu hình hiện tại.")


def validate_saved_test_regions(all_regions):
    """Đối chiếu mốc mẫu với kết quả test đã xuất, nếu có."""
    checked = 0
    for version in VERSIONS:
        directory = OUTPUT_DIR if version == "V1" else OUTPUT_DIR / version.lower()
        path = directory / "du_doan_fft.csv"
        if not path.exists():
            continue
        columns = (
            ("bat_dau_ms", "ket_thuc_ms", "bat_dau_giua_ms", "ket_thuc_giua_ms")
            if version == "V4" else ("bat_dau_nguyen_am_ms", "ket_thuc_nguyen_am_ms")
        )
        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                region = all_regions["test", row["tep"]][version]
                stored = [round(float(row[column]) / MS_PER_SAMPLE) for column in columns]
                expected = [region.start, region.stop, *region.middle][:len(stored)]
                if stored != expected:
                    raise ValueError(f"{version}, {row['tep']}: biên đã lưu {stored} khác {expected}.")
                checked += 1
    return checked


def draw_wav(signal, region, path, split, version, number, output):
    time_ms = np.arange(signal.size) * MS_PER_SAMPLE
    duration_ms = signal.size * MS_PER_SAMPLE
    start_ms, stop_ms, lo_ms, hi_ms = np.array(
        [region.start, region.stop, *region.middle]
    ) * MS_PER_SAMPLE
    levels = short_time_energy_db(frames(signal))
    frame_times = (np.arange(len(levels)) * HOP_LENGTH + FRAME_LENGTH / 2) * MS_PER_SAMPLE
    active = levels >= STE_THRESHOLD_DB
    plot_floor = -65
    background, speech, stable = "#edf0f4", "#dcf0ff", "#a3d4f4"
    ink, boundary, energy, threshold = "#28374a", "#337aa5", "#375268", "#a84b24"

    fig, (wave_ax, energy_ax) = plt.subplots(2, 1, figsize=(11.2, 5.8), sharex=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.16, top=0.76, hspace=0.19)
    fig.text(0.095, 0.947, f"{version} · {VERSIONS[version]}",
             color=ink, fontsize=17, fontweight="bold")
    fig.text(0.095, 0.895, f"{number:02d}/12  ·  {split.upper()}  ·  {path}  ·  16 kHz",
             color="#4a5c73", fontsize=11)
    for ax in (wave_ax, energy_ax):
        ax.set_facecolor(background)
        ax.axvspan(start_ms, stop_ms, color=speech, lw=0)
        ax.axvspan(lo_ms, hi_ms, color=stable, lw=0)
        for limit in (start_ms, stop_ms):
            ax.axvline(limit, color=boundary, lw=1.05, ls="--", zorder=3)
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, duration_ms)
    wave_ax.plot(time_ms, signal, color=ink, lw=0.62, rasterized=True)
    wave_ax.axhline(0, color=ink, alpha=0.3, lw=0.7)
    wave_ax.set_ylabel("Biên độ PCM chuẩn")
    energy_ax.plot(frame_times, np.maximum(levels, plot_floor), color=energy, lw=1.3)
    energy_ax.scatter(frame_times[active], levels[active], s=10, color=energy, zorder=4)
    energy_ax.axhline(STE_THRESHOLD_DB, color=threshold, lw=1.4, ls=":")
    energy_ax.set_ylim(plot_floor - 2, max(10, float(levels.max()) + 5))
    energy_ax.set(xlabel="Thời gian từ đầu tệp (ms)", ylabel="STE (dB)")
    legend = [
        Patch(facecolor=background, label="Ngoài vùng nguyên âm"),
        Patch(facecolor=speech, label="Vùng nguyên âm"),
        Patch(facecolor=stable, label="⅓ giữa dùng FFT"),
        Line2D([0], [0], linestyle=":", color=threshold, label=f"Ngưỡng {STE_THRESHOLD_DB:g} dB"),
    ]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.086, 0.852),
               ncol=4, frameon=False, fontsize=9.5)
    fig.text(0.095, 0.044,
             f"Nguyên âm  {start_ms:.1f}–{stop_ms:.1f} ms    ·    "
             f"⅓ giữa  {lo_ms:.1f}–{hi_ms:.1f} ms    ·    "
             "STE dưới −65 dB được chặn trên hình",
             color="#4a5c73", fontsize=9)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    validate_saved_models()
    all_regions = {}
    example_signals = {}
    for split, directory in SPLIT_DIRS.items():
        root = dataset_dir(directory)
        for path in wav_paths(root):
            key = split, path.relative_to(root).as_posix()
            signal = load_signal(path)
            all_regions[key] = segment_versions(signal)
            if key in EXAMPLES:
                example_signals[key] = signal
    if missing := set(EXAMPLES) - example_signals.keys():
        raise ValueError(f"Thiếu tệp để vẽ minh họa: {sorted(missing)}")
    saved_count = validate_saved_test_regions(all_regions)
    number_by_file = {key: number for number, key in enumerate(EXAMPLES, start=1)}
    DESTINATION.mkdir(parents=True, exist_ok=True)
    table = DESTINATION / "bien_phan_doan.csv"
    different = 0
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "tap", "tep", "phien_ban", "nguong_STE_dB", "bat_dau_mau", "ket_thuc_mau",
            "bat_dau_giua_mau", "ket_thuc_giua_mau", "bat_dau_ms", "ket_thuc_ms",
            "bat_dau_giua_ms", "ket_thuc_giua_ms", "giong_V1", "so_hinh_minh_hoa",
        ])
        for key, regions in all_regions.items():
            different += any(region != regions["V1"] for region in regions.values())
            for version, region in regions.items():
                samples = (region.start, region.stop, *region.middle)
                writer.writerow([
                    *key, version, STE_THRESHOLD_DB, *samples,
                    *(value * MS_PER_SAMPLE for value in samples),
                    region == regions["V1"], number_by_file.get(key, ""),
                ])

    package = DESTINATION / "hinh_phan_doan_v1_v5.zip"
    with ZipFile(package, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(table, table.name)
        for version in VERSIONS:
            (DESTINATION / version).mkdir(exist_ok=True)
            for number, (split, path) in enumerate(EXAMPLES, start=1):
                key = split, path
                filename = f"{number:02d}_{split}_{Path(path).parent.name}_{Path(path).stem}.png"
                output = DESTINATION / version / filename
                draw_wav(example_signals[key], all_regions[key][version],
                         path, split, version, number, output)
                archive.write(output, f"{version}/{filename}")
    print(f"Đã kiểm tra {len(all_regions)} WAV. Số WAV có ranh giới khác giữa các bản: {different}.")
    print(f"Đã đối chiếu {saved_count} dòng dự đoán trong CSV được lưu.")
    print(f"Đã vẽ {len(EXAMPLES)} hình mỗi bản. Gói kết quả tại {package}.")


if __name__ == "__main__":
    main()
