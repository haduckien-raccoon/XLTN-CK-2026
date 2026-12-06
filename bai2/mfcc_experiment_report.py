"""Bảng validation, tiêu chí chọn cấu hình và hình cho hai hướng thử nghiệm."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from mfcc_experiments import (
    SEED, VTLP_SETS, file_means, fit_variant, perturbation_for,
)
from mfcc_recognition import K_VALUES, VOWELS, plot_confusion


def coefficient_variance(metadata, frames):
    # Phương sai giữa các vector tệp trong từng nguyên âm, rồi trung bình 5 nguyên âm.
    means = pd.DataFrame(file_means(frames))
    labels = metadata.vowel.to_numpy()
    between_speakers = means.groupby(labels).var(ddof=0).mean().to_numpy()
    within_vowel = np.stack([
        np.concatenate([frames[i] for i in np.flatnonzero(labels == vowel)]).var(axis=0)
        for vowel in VOWELS
    ]).mean(axis=0)
    return pd.DataFrame({
        "Hệ số": [f"c{i}" for i in range(means.shape[1])],
        "Phương sai giữa người nói": between_speakers,
        "Phương sai các khung trong cùng nguyên âm": within_vowel,
    })


def accuracy_summary(results):
    result = results.assign(nu=results.speaker.str[2].eq("F"))
    scores = result.groupby(["variant", "k", "seed", "order"]).is_correct.mean()
    female = result[result.nu].groupby(["variant", "k", "seed", "order"]).is_correct.mean()
    by_seed = pd.DataFrame({"accuracy_pct": 100 * scores, "female_accuracy_pct": 100 * female})
    by_seed = by_seed.groupby(["variant", "k", "seed"]).mean()
    summary = by_seed.groupby(["variant", "k"]).agg(
        mean_pct=("accuracy_pct", "mean"),
        std_pct=("accuracy_pct", "std"),
        female_pct=("female_accuracy_pct", "mean"),
    ).reset_index()
    return summary, by_seed.reset_index()


def paired_details(results, summary):
    # Seed 42 được định trước. B4 random dùng lần xáo số 1 cho kiểm định theo cặp.
    reference = results[(results.seed == SEED) & (results.order <= 1)]
    baseline = reference[(reference.variant == "B0") & (reference.k == 4)].set_index("file")
    rows = []
    for (variant, k), case in reference.groupby(["variant", "k"], sort=False):
        case = case.set_index("file").reindex(baseline.index)
        assert case.true_label.equals(baseline.true_label)
        fixed = int((~baseline.is_correct & case.is_correct).sum())
        regressed = int((baseline.is_correct & ~case.is_correct).sum())
        pvalue = binomtest(min(fixed, regressed), fixed + regressed, 0.5).pvalue if fixed + regressed else 1.0
        folds = case.is_correct.groupby(case.fold).sum() - baseline.is_correct.groupby(baseline.fold).sum()
        errors = case[~case.is_correct]
        rows.append({
            "variant": variant, "k": k, "fixed": fixed, "regressed": regressed,
            "mcnemar_p": pvalue, "min_fold_delta": int(folds.min()),
            "fold_deltas": "/".join(str(int(count)) for count in folds),
            "a_to_o": int(((errors.true_label == "a") & (errors.predicted_label == "o")).sum()),
            "e_to_a": int(((errors.true_label == "e") & (errors.predicted_label == "a")).sum()),
            "e_errors": int((errors.true_label == "e").sum()),
        })
    return summary.merge(pd.DataFrame(rows), on=["variant", "k"], validate="one_to_one")


def decide_variants(details, by_seed, variants):
    baseline = by_seed[(by_seed.variant == "B0") & (by_seed.seed == SEED)].set_index("k")
    base_scores = baseline.accuracy_pct
    base_female = float(baseline.loc[4, "female_accuracy_pct"])
    base_spread = base_scores.max() - base_scores.min()
    base = details[(details.variant == "B0") & (details.k == 4)].iloc[0]
    means = details.pivot(index="variant", columns="k", values="mean_pct")
    best_vtlp = means.loc[means.index.str.startswith("A1_")].max(axis=1).max()
    decisions = []
    for name, group in details.groupby("variant", sort=False):
        best = group.sort_values(["mean_pct", "k"], ascending=[False, True]).iloc[0]
        group = group.set_index("k")
        matched = group.mean_pct - base_scores
        gain_best = best.mean_pct - base_scores.loc[4]
        gain_mean = matched.mean()
        spread = group.mean_pct.max() - group.mean_pct.min()
        reasons = []
        if max(gain_best, gain_mean) < 3.0:
            reasons.append("mức tăng dưới 3 điểm %")
        if max(gain_best, gain_mean) < 1.0:
            reasons.append("mức tăng dưới 1 điểm %")
        credible_gain = (gain_best >= 3 and gain_best >= best.std_pct) or (
            gain_mean >= 3 and gain_mean >= group.std_pct.mean()
        )
        if max(gain_best, gain_mean) >= 3 and not credible_gain:
            reasons.append("độ lệch chuẩn lớn hơn mức tăng đủ ngưỡng")
        if best.fixed <= best.regressed:
            reasons.append("số tệp sửa đúng không vượt số tệp làm sai (McNemar theo cặp)")
        if name.startswith("B"):
            if (matched > 1e-10).sum() < 2:
                reasons.append("mức tăng xuất hiện ở dưới hai giá trị K")
            if best.min_fold_delta < -1:
                reasons.append("có lượt giảm quá một tệp")
            if best.a_to_o + best.e_to_a >= base.a_to_o + base.e_to_a:
                reasons.append("tổng lỗi /a/→/o/ và /e/→/a/ không giảm")
            if name in {"B2", "B3", "B6_c1_cmn_vtln"}:
                k = int(best.k)
                full_gain = means.loc["B2", k] - base_scores.loc[k]
                limited_gain = means.loc[["B4_fixed", "B4_random"], k].min() - base_scores.loc[k]
                if full_gain <= 0 or limited_gain < 0.5 * full_gain:
                    reasons.append("B4 không giữ được 50% mức tăng của CMN ở cùng K")
            if name in {"B4_fixed", "B4_random", "B5_shared"}:
                reasons.append("cấu hình đối chứng về ngữ cảnh người nói")
        else:
            if best.female_pct < base_female:
                reasons.append("độ chính xác trên nữ giảm")
            if spread >= base_spread and group.loc[5, "mean_pct"] < group.loc[4, "mean_pct"]:
                reasons.append("khoảng chênh theo K không thu hẹp và K=5 thấp hơn K=4")
            if best.a_to_o > base.a_to_o:
                reasons.append("lỗi /a/→/o/ tăng")
            if name == "A2_speed" and best.mean_pct <= best_vtlp + 1:
                reasons.append("SP không vượt VTLP quá một điểm %")
        variant = variants[name]
        alphas = VTLP_SETS.get(variant.perturbation, ())
        if variant.perturbation == "speed":
            alphas = (0.9, 1.1)
        decisions.append({
            "variant": name, "k": int(best.k), "best_pct": best.mean_pct, "best_std": best.std_pct,
            "gain_best_pp": gain_best, "mean_pct": group.mean_pct.mean(), "gain_mean_pp": gain_mean,
            "spread_pp": spread, "female_pct": best.female_pct,
            "eligible": name != "B0" and not reasons,
            "reason": ("Mốc so sánh" if name == "B0" else "; ".join(reasons) or "Đạt các tiêu chí"),
            "perturbation_width": max((abs(alpha - 1) for alpha in alphas), default=0),
            "perturbation_count": len(alphas), "w_aug": variant.aug_weight,
        })
    decision = pd.DataFrame(decisions).set_index("variant", drop=False)
    selections = {}
    for study in ("B", "A"):
        eligible = decision[decision.variant.str.startswith(study) & decision.eligible]
        ranked = eligible.reset_index(drop=True).sort_values(
            ["best_pct", "mean_pct", "perturbation_width", "perturbation_count", "w_aug", "variant"],
            ascending=[False, False, True, True, True, True], ignore_index=True,
        )
        selections[study] = {"variant": "B0", "k": 4} if ranked.empty else {
            "variant": ranked.iloc[0].variant, "k": int(ranked.iloc[0].k),
        }
    return decision, selections


def save_confusion(rows, k, title, directory):
    selected = rows[rows.k == k]
    matrix = confusion_matrix(selected.true_label, selected.predicted_label, labels=VOWELS)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matrix, index=VOWELS, columns=VOWELS).to_csv(
        directory / "confusion_matrix.csv", index_label="true_label",
    )
    fig = plot_confusion(matrix, title)
    fig.savefig(directory / "confusion_matrix.png", dpi=150)
    return matrix, fig


def alpha_figure(results, k):
    rows = results[(results.variant == "B5") & (results.seed == SEED) & (results.k == k)]
    groups = [rows[rows.speaker.str[2] == sex].alpha for sex in ("M", "F")]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bins = np.arange(0.79, 1.231, 0.02)
    ax.hist(groups, bins=bins, density=True, label=["Nam", "Nữ"], color=["#4975a0", "#dc7553"], alpha=0.67)
    ax.axvline(1, color="0.35", linestyle="--", linewidth=1)
    ax.set(title=f"VTLN từng tệp trên validation · B5, K = {k}", xlabel="Hệ số α",
           ylabel="Mật độ theo nhóm giới")
    ax.legend()
    return rows, fig


def centers_figure(centers, title, first_coefficient=0):
    k = centers.shape[1]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.1), sharey=True, layout="constrained")
    for ax, vowel, vowel_centers in zip(axes, VOWELS, centers):
        for index, vector in enumerate(vowel_centers, start=1):
            ax.plot(range(first_coefficient, first_coefficient + vector.size), vector,
                    label=f"Tâm {index}" if k > 1 else None)
        ax.set(title=f"/{vowel}/", xlabel="Hệ số MFCC")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Giá trị hệ số")
    if k > 1:
        axes[-1].legend(fontsize=7, loc="best")
    fig.suptitle(title)
    return fig


def augmentation_pca(bank, variant, fit_idx, val_idx, results):
    chosen = ("a", "o", "e")
    centers = fit_variant(bank, fit_idx, variant, SEED, (4,))[4]
    original, augmented = ({vowel: [] for vowel in chosen} for _ in range(2))
    for index in fit_idx:
        vowel = bank.metadata.iloc[index].vowel
        if vowel in original:
            original[vowel].append(bank.get(index))
            augmented[vowel].extend(bank.get(index, **t) for t in perturbation_for(variant))
    all_frames = np.concatenate([part for store in (original, augmented) for parts in store.values() for part in parts])
    pca = PCA(n_components=2).fit(all_frames)
    held_out = bank.metadata.iloc[val_idx]
    misclassified = results[(results.variant == "B0") & (results.seed == SEED) & (results.k == 4)
                            & (results.fold == 1) & ~results.is_correct].set_index("file")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True, layout="constrained")
    for ax, vowel in zip(axes, chosen):
        original_xy = pca.transform(np.concatenate(original[vowel]))
        augmented_xy = pca.transform(np.concatenate(augmented[vowel]))
        center_xy = pca.transform(centers[VOWELS.index(vowel)])
        ax.scatter(*augmented_xy.T, s=6, alpha=0.26, c="#72b7b2", label="Nhiễu loạn")
        ax.scatter(*original_xy.T, s=8, alpha=0.4, c="#466a9f", label="Gốc")
        ax.scatter(*center_xy.T, s=44, marker="X", c="#1b2740", label="Tâm K=4")
        bad = held_out[(held_out.vowel == vowel) & held_out.file.isin(misclassified.index)]
        if not bad.empty:
            xy = pca.transform(file_means([bank.get(i) for i in bad.index]))
            ax.scatter(*xy.T, s=65, marker="D", c="#d65835", label="Baseline đoán sai")
        ax.set(title=f"/{vowel}/", xlabel="PC1")
    axes[0].set_ylabel("PC2")
    handles = dict((label, handle) for ax in axes for handle, label in zip(*ax.get_legend_handles_labels()))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4)
    fig.suptitle(f"Lượt validation 1 · {variant.name} · PCA khớp trên khung tạo mẫu")
    return fig


def format_summary(details):
    formatted = details.assign(accuracy=details.apply(lambda r: f"{r.mean_pct:.2f} ± {r.std_pct:.2f}", axis=1))
    return formatted.pivot(index="variant", columns="k", values="accuracy")


def assessment_text(decision, selections):
    paragraphs = []
    for study, selection in selections.items():
        name, k = selection["variant"], selection["k"]
        candidates = decision[(decision.variant != "B0") & decision.variant.str.startswith(study)]
        best = candidates.sort_values(["best_pct", "mean_pct"], ascending=False).iloc[0]
        part = (f"**Hướng {study}.** Chọn **{name}, K = {k}** bằng validation. "
                f"Biến thể có trung bình theo seed cao nhất là **{best.variant}**, "
                f"{best.best_pct:.2f} ± {best.best_std:.2f}% ở K = {best.k}.")
        if not best.eligible:
            part += f" Tiêu chí loại gồm {best.reason.replace('; ', ', ')}."
        paragraphs.append(part)
    return "\n\n".join(paragraphs)


def export_validation(results, variants, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    summary, by_seed = accuracy_summary(results)
    details = paired_details(results, summary)
    decisions, selections = decide_variants(details, by_seed, variants)
    details.to_csv(directory / "validation_accuracy.csv", index=False)
    by_seed.to_csv(directory / "validation_seed_scores.csv", index=False)
    results.to_csv(directory / "validation_predictions.csv.gz", index=False, compression="gzip")
    decisions.to_csv(directory / "selection_criteria.csv", index=False)
    (directory / "selection.json").write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
    return details, decisions, selections


def report_test(results, selection, directory):
    k = selection["k"]
    matrix, fig = save_confusion(results, k, f"Test · {selection['variant']}, K = {k}", directory)
    results.to_csv(directory / "predictions.csv", index=False)
    scores = results.groupby("k", as_index=False).agg(
        correct_count=("is_correct", "sum"), total_files=("is_correct", "size"),
    )
    scores["accuracy_pct"] = scores.correct_count / scores.total_files * 100
    scores.to_csv(directory / "accuracy.csv", index=False)
    return scores, matrix, fig
