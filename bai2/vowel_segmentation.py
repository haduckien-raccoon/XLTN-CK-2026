from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import gaussian_filter1d, median_filter

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None
    from scipy.io import wavfile

EPS = 1e-12
VOWELS = ("a", "e", "i", "o", "u")
SPLITS = {"train": "NguyenAmHuanLuyen-16k", "test": "NguyenAmKiemThu-16k"}


# ============================================================
# Cấu hình (giá trị mặc định = BEST_HP đã tune ở notebook 02A)
# ============================================================
@dataclass
class VADConfig:
    frame_ms: float = 25.0
    hop_ms: float = 15.0
    hist_bins: int = 96
    hist_smooth_sigma: float = 1.0
    peak_prominence_frac: float = 0.08
    W: float = 1.0
    median_frames: int = 1
    alpha_low: float = 0.20          # ngưỡng thấp T_low = M1 + alpha_low*(M2 - M1) (ngưỡng kép, mở rộng biên)
    k_noise_mad: float = 3.0         # hoặc T_low = median(nhiễu) + k*sigma_MAD(nhiễu), lấy giá trị nhỏ hơn
    min_low_margin_db: float = 3.0   # T_low luôn cao hơn mode nhiễu M1 ít nhất 3 dB
    boundary_validation: bool = True # bật Cumulative Boundary Validation (3c)
    lam_on: float = 0.875            # v4: onset dùng ngưỡng cao như offset (v3 dùng 0 -> lan vào nền nhiễu dao động)
    lam_off: float = 0.875
    valley_on: bool = True           # onset dừng ở đáy thung lũng năng lượng (không lan sang bump nhiễu phía trước)
    valley_off: bool = True          # offset cũng dừng ở đáy thung lũng (không lan sang bump nhiễu phía sau)
    valley_tol_db: float = 1.0
    main_core_only: bool = True      # chỉ giữ lõi chính (đoạn E > T_E lớn nhất), không giữ lõi giả của bump nhiễu
    search_ms: float = 250.0
    min_speech_ms: float = 50.0      # đoạn vượt ngưỡng ngắn hơn -> coi là gai nhiễu, bỏ
    merge_gap_ms: float = 50.0       # khoảng hở giữa 2 đoạn ngắn hơn -> gộp lại
    use_centroid: bool = False       # True = thêm cổng spectral centroid như 02A (KHÔNG khuyến nghị cho nguyên âm)
    keep: str = "energy_mass"        # "energy_mass" | "longest": chọn đoạn nào khi còn nhiều đoạn

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")


# ============================================================
# 1. Tiền xử lý
# ============================================================
def read_audio(path):
    """Đọc wav -> (x float64 mono, fs). Không resample, không chuẩn hoá biên độ."""
    if sf is not None:
        x, fs = sf.read(str(path), always_2d=True, dtype="float64")
        x = x.mean(axis=1)
    else:
        fs, raw = wavfile.read(str(path))
        if raw.ndim > 1:
            raw = raw.mean(axis=1)
        if np.issubdtype(raw.dtype, np.integer):
            lim = np.iinfo(raw.dtype)
            x = raw.astype(np.float64) / max(abs(lim.min), abs(lim.max))
        else:
            x = raw.astype(np.float64)
    return np.asarray(x, dtype=np.float64), int(fs)


# ============================================================
# 2. Đặc trưng khung
# ============================================================
def make_frames(x, fs, frame_ms, hop_ms):
    frame_len = max(2, int(round(frame_ms * fs / 1000)))
    hop_len = max(1, int(round(hop_ms * fs / 1000)))
    if hop_len > frame_len:
        raise ValueError("hop_ms phải <= frame_ms")
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    starts = np.arange(0, len(x) - frame_len + 1, hop_len, dtype=int)
    if len(starts) == 0:
        starts = np.array([0])
    frames = np.stack([x[s:s + frame_len] for s in starts])
    centers_s = (starts + (frame_len - 1) / 2) / fs
    return frames, centers_s, frame_len


def extract_features(x, fs, frame_ms, hop_ms):
    """log-STE (dB) và spectral centroid chuẩn hoá [0, 1] theo Nyquist."""
    frames, centers_s, frame_len = make_frames(x, fs, frame_ms, hop_ms)
    ste = np.mean(frames ** 2, axis=1)
    logste_db = 10 * np.log10(ste + EPS)
    win = np.hamming(frame_len)
    mag = np.abs(np.fft.rfft(frames * win[None, :], axis=1))
    freqs = np.fft.rfftfreq(frame_len, d=1 / fs)
    centroid_hz = (mag * freqs[None, :]).sum(axis=1) / (mag.sum(axis=1) + EPS)
    return pd.DataFrame({
        "time_s": centers_s,
        "ste_linear": ste,
        "logste_db": logste_db,
        "centroid_hz": centroid_hz,
        "centroid_norm": centroid_hz / (fs / 2 + EPS),
    })


# ============================================================
# 3. Ngưỡng histogram (prominent separated peak pair)
# ============================================================
def find_peak_candidates(hist_smooth, prominence_frac):
    hs = np.asarray(hist_smooth, dtype=float)
    if len(hs) < 3:
        return np.arange(len(hs), dtype=int)
    prominence = max(EPS, prominence_frac * np.max(hs))
    interior, _ = signal.find_peaks(hs, prominence=prominence)
    cand = list(map(int, interior))
    if hs[0] >= hs[1]:
        cand.append(0)
    if hs[-1] >= hs[-2]:
        cand.append(len(hs) - 1)
    return np.array(sorted(set(cand)), dtype=int)


def choose_peak_pair(candidates, centers, hist_smooth):
    """Chọn cặp đỉnh vừa mạnh, vừa tách xa, vừa có thung lũng sâu ở giữa."""
    candidates = np.asarray(candidates, dtype=int)
    if len(candidates) < 2:
        return None
    hs = np.asarray(hist_smooth, float)
    centers = np.asarray(centers, float)
    x_range = centers[-1] - centers[0] + EPS
    hmax = np.max(hs) + EPS
    best = None
    for ia in range(len(candidates)):
        for ib in range(ia + 1, len(candidates)):
            p1, p2 = sorted((int(candidates[ia]), int(candidates[ib])))
            separation = (centers[p2] - centers[p1]) / x_range
            strength = min(hs[p1], hs[p2]) / hmax
            valley = np.min(hs[p1:p2 + 1])
            valley_depth = max(0.0, 1.0 - valley / (min(hs[p1], hs[p2]) + EPS))
            score = separation * strength * (1.0 + valley_depth)
            if best is None or score > best[0]:
                best = (score, p1, p2)
    return None if best is None else (best[1], best[2])


def histogram_threshold(values, bins, sigma, prominence_frac, W):
    """Trả về (T, info) với T = (W*M1 + M2)/(W+1)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 8:
        t = float(np.median(v))
        return t, {"method": "median_small_n", "M1": np.nan, "M2": np.nan}
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo + EPS:
        t = float(np.median(v))
        return t, {"method": "median_degenerate", "M1": t, "M2": t}
    hist, edges = np.histogram(np.clip(v, lo, hi), bins=int(bins))
    centers = (edges[:-1] + edges[1:]) / 2
    hs = gaussian_filter1d(hist.astype(float), sigma=float(sigma))
    cands = find_peak_candidates(hs, prominence_frac)
    pair = choose_peak_pair(cands, centers, hs)
    method = "prominent_pair"
    if pair is None:  # fallback: 2 bin mạnh nhất cách nhau >= 8% số bin
        order = np.argsort(hs)[::-1]
        min_dist = max(1, int(round(0.08 * bins)))
        chosen = []
        for idx in order:
            if all(abs(idx - j) >= min_dist for j in chosen):
                chosen.append(int(idx))
            if len(chosen) == 2:
                break
        if len(chosen) < 2:
            return float(np.median(v)), {"method": "median_fallback", "M1": np.nan, "M2": np.nan}
        pair, method = tuple(sorted(chosen)), "strongest_fallback"
    M1, M2 = sorted((float(centers[pair[0]]), float(centers[pair[1]])))
    T = float((W * M1 + M2) / (W + 1.0))
    return T, {"method": method, "M1": M1, "M2": M2,
               "hist_smooth": hs, "centers": centers, "selected_pair_idx": pair}


def infer_centroid_polarity(feat, energy_info, energy_threshold):
    """'gt' nếu khung năng lượng cao có centroid cao hơn khung năng lượng thấp, ngược lại 'lt'.
    Chỉ dùng chính tín hiệu (không dùng nhãn)."""
    e = feat["logste_db"].to_numpy()
    c = feat["centroid_norm"].to_numpy()
    M1, M2 = energy_info.get("M1", np.nan), energy_info.get("M2", np.nan)
    if np.isfinite(M1) and np.isfinite(M2) and M2 > M1:
        low = e <= (M1 + energy_threshold) / 2
        high = e >= (energy_threshold + M2) / 2
    else:
        low = high = np.zeros(len(e), bool)
    if low.sum() < 3 or high.sum() < 3:
        q25, q75 = np.percentile(e, [25, 75])
        low, high = e <= q25, e >= q75
    c_low, c_high = float(np.median(c[low])), float(np.median(c[high]))
    return ("gt" if c_high >= c_low else "lt"), {"centroid_low_energy_median": c_low,
                                                  "centroid_high_energy_median": c_high}


# ============================================================
# 4. Hậu xử lý
# ============================================================
def true_runs(mask):
    y = np.asarray(mask, dtype=bool)
    d = np.diff(np.r_[False, y, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def frame_edges(times_s, duration_s):
    t = np.asarray(times_s, dtype=float)
    if len(t) <= 1:
        return np.array([0.0, duration_s])
    e = np.empty(len(t) + 1)
    e[1:-1] = (t[:-1] + t[1:]) / 2
    e[0], e[-1] = 0.0, duration_s
    return e


def median_smooth_bool(mask, kernel):
    k = int(kernel)
    if k <= 1:
        return np.asarray(mask, bool)
    k += (k % 2 == 0)
    return median_filter(np.asarray(mask, np.uint8), size=k, mode="nearest").astype(bool)


def drop_short_runs(mask, times_s, duration_s, min_speech_ms):
    """Bỏ các đoạn True ngắn hơn min_speech_ms (gai nhiễu, tiếng click)."""
    y = np.asarray(mask, bool).copy()
    ed = frame_edges(times_s, duration_s)
    for a, b in true_runs(y):
        if (ed[b] - ed[a]) * 1000.0 < float(min_speech_ms):
            y[a:b] = False
    return y


def fill_internal_silence(mask, times_s, duration_s, min_silence_ms):
    """Lấp khoảng lặng NỘI BỘ ngắn hơn min_silence_ms; không đụng lặng đầu/cuối file."""
    y = np.asarray(mask, bool).copy()
    ed = frame_edges(times_s, duration_s)
    for a, b in true_runs(~y):
        if a > 0 and b < len(y) and (ed[b] - ed[a]) * 1000.0 < float(min_silence_ms):
            y[a:b] = True
    return y


# ============================================================
# 5. Phân đoạn 1 file
# ============================================================
def valley_limit(e, start, direction, stop_below, tol_db=1.0, n_max=None):
    """Đi từ khung lõi ra ngoài (direction=-1: sang trái, +1: sang phải) trên log-STE làm mượt;
    dừng khi năng lượng TĂNG trở lại (> tol_db so với khung trước, tức là đã qua đáy thung lũng
    giữa nguyên âm và một bump nhiễu) hoặc khi xuống dưới stop_below. Trả về chỉ số xa nhất hợp lệ."""
    es = median_filter(e, size=3, mode="nearest")
    n = len(e)
    i = start
    steps = 0
    while True:
        j = i + direction
        if j < 0 or j >= n or (n_max is not None and steps >= n_max):
            break
        if es[j] < stop_below or es[j] > es[i] + tol_db:
            break
        i = j
        steps += 1
    return i


def cumulative_validate(e, TE, T_low, a, b, hop_ms, lam_on=0.0, lam_off=0.875, search_ms=250.0,
                        valley_on=False, valley_off=False, valley_tol_db=1.0, main_core_only=False):
    """Chọn lại biên [s, t) của đoạn [a, b) bằng bằng chứng tích luỹ; luôn giữ toàn bộ khung lõi E > T_E.
    Có thể thu ngắn hoặc mở rộng biên (tối đa search_ms ra ngoài đoạn)."""
    n = len(e)
    core_runs = [(a + p, a + q) for p, q in true_runs(e[a:b] > TE)]
    if not core_runs:
        return a, b
    if main_core_only:   # lõi chính = đoạn E > T_E có khối năng lượng lớn nhất (bỏ lõi giả do bump nhiễu bị gộp vào)
        cs, ce = max(core_runs, key=lambda q: np.clip(e[q[0]:q[1]] - TE, 0, None).sum())
    else:
        cs, ce = core_runs[0][0], core_runs[-1][1]
    r = int(np.floor(min(250.0, search_ms) / hop_ms))
    S = max(TE - T_low, 2.0)

    def csum(lam):
        thr = T_low + lam * (TE - T_low)
        return np.r_[0.0, np.cumsum(np.clip((e - thr) / S, -1.75, 1.75))]

    c_on, c_off = csum(lam_on), csum(lam_off)
    lo, hi = max(0, a - r), min(n, b + r)
    if valley_on:   # onset không được vượt qua đáy thung lũng giữa nguyên âm và bump nhiễu phía trước
        lo = max(lo, valley_limit(e, cs, -1, -np.inf, valley_tol_db))
    if valley_off:
        hi = min(hi, valley_limit(e, ce - 1, +1, -np.inf, valley_tol_db) + 1)
    starts = np.arange(lo, cs + 1)
    ends = np.arange(ce, hi + 1)
    s = int(starts[np.argmax(c_on[cs] - c_on[starts] - 1e-6 * np.abs(starts - a))])
    t = int(ends[np.argmax(c_off[ends] - c_off[ce] - 1e-6 * np.abs(ends - b))])
    return (s, t) if s < t else (cs, ce)


def segment_signal(x, fs, cfg: VADConfig | None = None, return_debug=False):
    """Phân đoạn 1 tín hiệu chứa 1 nguyên âm. Trả dict có t_start, t_end (giây)."""
    cfg = cfg or VADConfig()
    duration = len(x) / fs
    feat = extract_features(x, fs, cfg.frame_ms, cfg.hop_ms)
    times = feat["time_s"].to_numpy()
    e = feat["logste_db"].to_numpy()
    c = feat["centroid_norm"].to_numpy()

    TE, einfo = histogram_threshold(e, cfg.hist_bins, cfg.hist_smooth_sigma, cfg.peak_prominence_frac, cfg.W)
    energy_gate = e > TE
    TC, direction, cinfo = np.nan, "off", {}
    if cfg.use_centroid:
        TC, cinfo = histogram_threshold(c, cfg.hist_bins, cfg.hist_smooth_sigma, cfg.peak_prominence_frac, cfg.W)
        direction, _ = infer_centroid_polarity(feat, einfo, TE)
        centroid_gate = c > TC if direction == "gt" else c < TC
        raw = energy_gate & centroid_gate
    else:
        raw = energy_gate.copy()

    status = "ok"
    if not raw.any() and cfg.use_centroid:
        raw, status = energy_gate.copy(), "fallback_ste_only"

    # Ngưỡng kép (biên): T_low = min(M1 + alpha*(M2-M1), median_nhiễu + k*sigma_MAD), >= M1 + margin.
    # Nhánh MAD giữ T_low thấp khi M2 bị "kéo" bởi gai nhiễu mạnh hơn nguyên âm.
    M1, M2 = einfo.get("M1", np.nan), einfo.get("M2", np.nan)
    noise = e[e < TE]
    if len(noise) < 5:
        noise = e[e <= np.percentile(e, 30)]
    n_med = float(np.median(noise))
    n_sig = float(1.4826 * np.median(np.abs(noise - n_med)))
    T_low = n_med + cfg.k_noise_mad * n_sig
    floor_ = n_med
    if np.isfinite(M1) and np.isfinite(M2) and M2 > M1:
        T_low = min(T_low, M1 + cfg.alpha_low * (M2 - M1))
        floor_ = min(M1, n_med)
    T_low = min(max(T_low, floor_ + cfg.min_low_margin_db), TE)
    core = raw                         # lõi: E > T_E (và cổng centroid nếu bật)
    raw = e > T_low                    # mỗi đoạn E > T_low là một ứng viên; chọn theo khối năng lượng

    smoothed = median_smooth_bool(raw, cfg.median_frames)
    cleaned = drop_short_runs(smoothed, times, duration, cfg.min_speech_ms)
    final = fill_internal_silence(cleaned, times, duration, cfg.merge_gap_ms)
    runs = true_runs(final)
    if not runs and smoothed.any():          # chỉ toàn đoạn ngắn: lấy lại từ mặt nạ thô
        runs, status = true_runs(smoothed), "fallback_short_only"
    edges = frame_edges(times, duration)

    if not runs:
        a, b, status = 0, len(final), "fallback_whole_file"
    else:
        if cfg.keep == "longest":
            a, b = max(runs, key=lambda r: r[1] - r[0])
        else:   # energy_mass: tổng phần log-STE vượt ngưỡng -> chọn thân nguyên âm, không chọn gai nhiễu
            a, b = max(runs, key=lambda r: np.clip(e[r[0]:r[1]] - T_low, 0, None).sum())
        if len(runs) > 1 and status == "ok":
            status = "ok_multi_segment"
        if not core[a:b].any():
            status = "no_core_check"   # đoạn chọn không có khung nào > T_E: nên xem lại

    t_start_hyst, t_end_hyst = float(edges[a]), float(edges[b])
    if cfg.boundary_validation and runs:
        a, b = cumulative_validate(e, TE, T_low, a, b, cfg.hop_ms, cfg.lam_on, cfg.lam_off, cfg.search_ms,
                                   cfg.valley_on, cfg.valley_off, cfg.valley_tol_db, cfg.main_core_only)
    t_start, t_end = float(edges[a]), float(edges[b])
    L = t_end - t_start
    out = dict(
        t_start=t_start, t_end=t_end, vowel_dur=L,
        mid_start=t_start + L / 3, mid_end=t_start + 2 * L / 3,
        n_segments=len(runs), status=status,
        t_start_hyst=t_start_hyst, t_end_hyst=t_end_hyst,
        T_energy_db=TE, T_low_db=T_low, T_off_db=T_low + cfg.lam_off * (TE - T_low), energy_M1=einfo.get("M1", np.nan), energy_M2=einfo.get("M2", np.nan),
        T_centroid=TC, centroid_direction=direction,
        lead_silence=t_start, trail_silence=duration - t_end,
    )
    if return_debug:
        out["debug"] = dict(feat=feat, raw=raw, final=final, runs=runs, energy_info=einfo, centroid_info=cinfo)
    return out


def segment_file(path, cfg: VADConfig | None = None, return_debug=False):
    x, fs = read_audio(path)
    res = segment_signal(x, fs, cfg, return_debug)
    res.update(fs=fs, duration=len(x) / fs)
    return res


# ============================================================
# 6. Chạy cả bộ dữ liệu & lưu kết quả
# ============================================================
_VOWEL_RE = re.compile(r"^([aeiou])(?![a-z])", re.IGNORECASE)


def list_wavs(base_dir, splits=SPLITS):
    rows = []
    for split, sub in splits.items():
        root = Path(base_dir) / sub
        if not root.is_dir():
            raise FileNotFoundError(f"Không thấy thư mục {root}")
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() != ".wav":
                continue
            m = _VOWEL_RE.match(p.stem)
            rows.append(dict(split=split, speaker=p.parent.name,
                             vowel=m.group(1).lower() if m else None, path=str(p)))
    return pd.DataFrame(rows)


def segment_dataset(base_dir, out_dir=None, cfg: VADConfig | None = None, splits=SPLITS, verbose=True):
    """Phân đoạn mọi file; nếu có out_dir thì lưu segmentation.csv + vad_config.json."""
    cfg = cfg or VADConfig()
    files = list_wavs(base_dir, splits)
    results = [segment_file(p, cfg) for p in files.path]
    df = pd.concat([files.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    df["flag"] = (~df.status.isin(["ok", "ok_multi_segment"])) | (df.vowel_dur < 0.10) \
        | (df.lead_silence < 0.02) | (df.trail_silence < 0.02)
    cols = ["split", "speaker", "vowel", "path", "fs", "duration", "t_start", "t_end", "vowel_dur",
            "mid_start", "mid_end", "lead_silence", "trail_silence", "n_segments", "status", "flag",
            "t_start_hyst", "t_end_hyst", "T_energy_db", "T_low_db", "T_off_db", "energy_M1", "energy_M2", "T_centroid", "centroid_direction"]
    df = df[cols]
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "segmentation.csv", index=False, float_format="%.5f")
        cfg.to_json(out / "vad_config.json")
    if verbose:
        print(f"Đã phân đoạn {len(df)} file | status: {df.status.value_counts().to_dict()} | cần xem lại: {int(df.flag.sum())}")
        print(df.groupby("split")[["vowel_dur", "lead_silence", "trail_silence"]].median().round(3))
        if out_dir is not None:
            print("Đã lưu:", Path(out_dir) / "segmentation.csv", "và", Path(out_dir) / "vad_config.json")
    return df


def load_segmentation(csv_path):
    """Đọc lại kết quả Bước 1 cho Bước 2."""
    return pd.read_csv(csv_path)


def crop(x, fs, t0, t1):
    """Cắt tín hiệu theo thời gian (giây)."""
    return x[int(round(t0 * fs)):int(round(t1 * fs))]


def plot_segmentation(path, cfg: VADConfig | None = None, ax=None, title=None):
    """Vẽ dạng sóng + log-STE + ngưỡng + vùng nguyên âm + vùng 1/3 giữa."""
    import matplotlib.pyplot as plt
    x, fs = read_audio(path)
    r = segment_signal(x, fs, cfg, return_debug=True)
    f = r["debug"]["feat"]
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3))
    t = np.arange(len(x)) / fs
    ax.plot(t, x / (np.abs(x).max() + EPS), color="0.6", lw=0.5)
    e = f["logste_db"].to_numpy()
    scale = lambda v: (v - e.min()) / (e.max() - e.min() + EPS) * 2 - 1
    ax.plot(f["time_s"], scale(e), color="C3", lw=1, label="log-STE")
    ax.axhline(scale(r["T_energy_db"]), color="C3", ls="--", lw=0.8, label="T_E (lõi)")
    ax.axhline(scale(r["T_low_db"]), color="C0", ls=":", lw=0.8, label="T_low (onset)")
    if (cfg or VADConfig()).boundary_validation:
        ax.axhline(scale(r["T_off_db"]), color="C4", ls="-.", lw=0.8, label="T_off (offset)")
    ax.axvspan(r["t_start"], r["t_end"], color="C2", alpha=0.15, label="nguyên âm")
    ax.axvspan(r["mid_start"], r["mid_end"], color="C1", alpha=0.35, label="1/3 giữa")
    ax.set_xlim(0, len(x) / fs)
    ax.set_yticks([])
    ax.set_title(title or f"{Path(path).parent.name}/{Path(path).name}  [{r['status']}]", fontsize=9)
    return ax


def _main():
    ap = argparse.ArgumentParser(description="Bài 2 - Bước 1: phân đoạn nguyên âm/khoảng lặng")
    ap.add_argument("--base-dir", required=True, help="Thư mục chứa NguyenAmHuanLuyen-16k và NguyenAmKiemThu-16k")
    ap.add_argument("--out-dir", default="outputs/segmentation")
    ap.add_argument("--config", default=None, help="vad_config.json (tuỳ chọn)")
    ap.add_argument("--no-validation", action="store_true", help="Tắt Cumulative Boundary Validation (về bản v2)")
    ap.add_argument("--lam-off", type=float, default=None, help="λ_off (mặc định 0.875)")
    ap.add_argument("--use-centroid", action="store_true", help="Thêm cổng spectral centroid như 02A (mặc định tắt)")
    ap.add_argument("--plot", type=int, default=0, help="Lưu hình kiểm tra cho N file ngẫu nhiên + các file bị cờ")
    a = ap.parse_args()
    cfg = VADConfig.from_json(a.config) if a.config else VADConfig()
    if a.use_centroid:
        cfg.use_centroid = True
    if a.no_validation:
        cfg.boundary_validation = False
    if a.lam_off is not None:
        cfg.lam_off = a.lam_off
    df = segment_dataset(a.base_dir, a.out_dir, cfg)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        show = pd.concat([df.sample(min(a.plot, len(df)), random_state=0), df[df.flag]]).drop_duplicates("path")
        fig, axes = plt.subplots(len(show), 1, figsize=(12, 2.2 * len(show)), squeeze=False)
        for ax, (_, r) in zip(axes[:, 0], show.iterrows()):
            plot_segmentation(r.path, cfg, ax=ax, title=f"{r.split}/{r.speaker}/{r.vowel} [{r.status}]")
        axes[0, 0].legend(loc="upper right", fontsize=7, ncol=6)
        fig.tight_layout()
        fig.savefig(Path(a.out_dir) / "segmentation_check.png", dpi=120)
        print("Đã lưu hình:", Path(a.out_dir) / "segmentation_check.png")


if __name__ == "__main__":
    _main()
