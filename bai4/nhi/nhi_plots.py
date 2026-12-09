"""Bài 4 (phần của Nhi) · Hàm vẽ và bảng so sánh dùng chung cho hai notebook."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from nhi_utils import WORD_IDS, FIG_DIR, mcnemar

BLUE, ORANGE, GREY, GREEN, RED = "#2a6fbb", "#e07b39", "#9a9a9a", "#3b9a5a", "#c0392b"


def savefig(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", dpi=130)


def word_name(labels: dict, w: int) -> str:
    return f"{w:02d} {labels[w]}"


def plot_confusion(y_true, y_pred, labels: dict, title: str = "", ax=None, top_k: int = 5):
    """Ma trận nhầm lẫn 52x52; khoanh các ô nhầm nhiều nhất."""
    cm = confusion_matrix(y_true, y_pred, labels=list(WORD_IDS))
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    ticks = [word_name(labels, w) for w in WORD_IDS]
    ax.set_xticks(range(52), ticks, rotation=90, fontsize=5.5)
    ax.set_yticks(range(52), ticks, fontsize=5.5)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    for idx in np.argsort(off, axis=None)[::-1][:top_k]:
        i, j = np.unravel_index(idx, off.shape)
        if off[i, j] == 0:
            break
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=1.5))
        ax.text(j, i, str(off[i, j]), ha="center", va="center", fontsize=5.5, color=RED)
    acc = 100 * np.trace(cm) / cm.sum()
    ax.set_title(f"{title}  (acc = {acc:.2f}%)", fontsize=10)
    return cm


def top_confusions(y_true, y_pred, labels: dict, k: int = 10) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=list(WORD_IDS))
    np.fill_diagonal(cm, 0)
    rows = []
    for idx in np.argsort(cm, axis=None)[::-1][:k]:
        i, j = np.unravel_index(idx, cm.shape)
        if cm[i, j] == 0:
            break
        rows.append({"nhan_that": word_name(labels, i + 1), "du_doan": word_name(labels, j + 1),
                     "so_lan": int(cm[i, j])})
    return pd.DataFrame(rows)


def per_group_accuracy(y_true, y_pred, groups) -> pd.Series:
    df = pd.DataFrame({"g": groups, "ok": np.asarray(y_true) == np.asarray(y_pred)})
    return 100 * df.groupby("g")["ok"].mean()


def plot_grid(df: pd.DataFrame, x: str, title: str, base_value=None, ax=None, xlabel=None):
    """Đường accuracy theo một siêu tham số, thanh sai số = độ lệch chuẩn giữa các fold."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3.4))
    fold_cols = [c for c in df.columns if c.startswith("fold")]
    xs = [str(v) for v in df[x]]
    ax.errorbar(xs, df["acc_pct"], yerr=df[fold_cols].std(axis=1), marker="o", color=BLUE,
                capsize=3, label="acc ngoài fold (± std fold)")
    for c in fold_cols:
        ax.plot(xs, df[c], ".", color=GREY, alpha=0.6)
    best = int(np.argmax(df["acc_pct"].to_numpy()))
    ax.plot(xs[best], df["acc_pct"].iloc[best], "*", ms=14, color=ORANGE, label="tốt nhất")
    if base_value is not None:
        ax.axhline(base_value, ls="--", color=GREY, lw=1, label="baseline")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    return ax


def compare_systems(exp, base: str, new: str, labels: dict, extra: list | None = None,
                    show_confusion: bool = True, fig_name: str | None = None) -> pd.DataFrame:
    """Cell 'So sánh baseline vs mới': bảng số + biểu đồ fold/từ + 2 ma trận nhầm lẫn."""
    names = [base] + list(extra or []) + [new]
    tab = exp.table(names)
    cb, cn = exp.correct(base), exp.correct(new)
    n01, n10, p = mcnemar(cb, cn)
    tab["sua_dung_vs_baseline"] = [mcnemar(cb, exp.correct(n))[0] for n in names]
    tab["sai_moi_vs_baseline"] = [mcnemar(cb, exp.correct(n))[1] for n in names]
    tab["p_McNemar"] = [mcnemar(cb, exp.correct(n))[2] for n in names]

    y = exp.y
    pb, pn = exp.pred(base), exp.pred(new)
    word_b = per_group_accuracy(y, pb, y)
    word_n = per_group_accuracy(y, pn, y)
    diff = (word_n - word_b).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 2.6]})
    fold_cols = [c for c in tab.columns if c.startswith("fold")]
    tab[fold_cols].T.plot(kind="bar", ax=axes[0], color=[GREY] + [BLUE] * len(extra or []) + [ORANGE],
                          legend=True, rot=0)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Theo fold (người nói chưa thấy)", fontsize=10)
    axes[0].legend(fontsize=7)
    lo = min(tab[fold_cols].min().min(), 100) - 5
    axes[0].set_ylim(max(0, lo), 100)
    nz = diff[diff != 0]
    axes[1].bar([word_name(labels, w) for w in nz.index], nz.values,
                color=[GREEN if v > 0 else RED for v in nz.values])
    axes[1].tick_params(axis="x", rotation=90, labelsize=7)
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_ylabel("Δ accuracy theo từ (điểm %)")
    axes[1].set_title(f"Từ thay đổi: {new} so với {base}  (sửa đúng {n01}, sai mới {n10}, p={p:.3f})",
                      fontsize=10)
    fig.tight_layout()
    if fig_name:
        savefig(fig, fig_name + "_bars")
    plt.show()
    if show_confusion:
        fig, axes = plt.subplots(1, 2, figsize=(18, 8.6))
        plot_confusion(y, pb, labels, f"{base}", ax=axes[0])
        plot_confusion(y, pn, labels, f"{new}", ax=axes[1])
        fig.tight_layout()
        if fig_name:
            savefig(fig, fig_name + "_confusion")
        plt.show()
    return tab


def compare_preds(y, preds: dict, groups, labels: dict, base: str, new: str,
                  show_confusion: bool = True, fig_name: str | None = None) -> pd.DataFrame:
    """Bản 'So sánh baseline vs mới' cho tập test (không có fold): bảng accuracy tổng và theo
    người nói, McNemar so với baseline, Δ accuracy theo từ, 2 ma trận nhầm lẫn."""
    y = np.asarray(y)
    rows = []
    cb = preds[base] == y
    for n, p in preds.items():
        c = p == y
        n01, n10, pv = mcnemar(cb, c)
        r = {"he": n, "dung": int(c.sum()), "tong": len(c), "acc_pct": 100 * c.mean()}
        for g in sorted(set(groups)):
            r[f"nguoi_{g}_pct"] = 100 * c[np.asarray(groups) == g].mean()
        r.update({"sua_dung_vs_baseline": n01, "sai_moi_vs_baseline": n10, "p_McNemar": pv})
        rows.append(r)
    tab = pd.DataFrame(rows).set_index("he").round(3)
    word_b = per_group_accuracy(y, preds[base], y)
    word_n = per_group_accuracy(y, preds[new], y)
    diff = (word_n - word_b)
    diff = diff[diff != 0].sort_values()
    spk_cols = [c for c in tab.columns if c.startswith("nguoi_")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 2.6]})
    colors = [GREY] + [BLUE] * (len(preds) - 2) + [ORANGE]
    tab[spk_cols].T.plot(kind="bar", ax=axes[0], color=colors, rot=0)
    axes[0].set_xticklabels([c.split("_")[1] for c in spk_cols])
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Theo người nói test", fontsize=10)
    axes[0].legend(fontsize=7)
    axes[1].bar([word_name(labels, w) for w in diff.index], diff.values,
                color=[GREEN if v > 0 else RED for v in diff.values])
    axes[1].tick_params(axis="x", rotation=90, labelsize=7)
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_ylabel("Δ accuracy theo từ (điểm %)")
    n01, n10, pv = mcnemar(cb, preds[new] == y)
    axes[1].set_title(f"{new} so với {base}: sửa đúng {n01}, sai mới {n10}, p={pv:.3f}", fontsize=10)
    fig.tight_layout()
    if fig_name:
        savefig(fig, fig_name + "_bars")
    plt.show()
    if show_confusion:
        fig, axes = plt.subplots(1, 2, figsize=(18, 8.6))
        plot_confusion(y, preds[base], labels, base, ax=axes[0])
        plot_confusion(y, preds[new], labels, new, ax=axes[1])
        fig.tight_layout()
        if fig_name:
            savefig(fig, fig_name + "_confusion")
        plt.show()
    return tab
