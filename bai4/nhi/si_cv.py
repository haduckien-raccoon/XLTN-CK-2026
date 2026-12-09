"""Nested speaker-CV. Mọi phép chọn cấu hình chỉ dùng kết quả inner."""

from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from si_common import BASELINE, HIGH, LOW, SEED, balanced_groups, digest, write_bundle
from si_evaluation import OOF, combine, compliance_check, metrics, rank
from si_stack import fit_family, fit_spec, make_bundle, predict_one, predict_variants

STAGES = ("E0-V10", "E1", "E2", "E3", "E4", "E5a", "E5b")


def description(config):
    front = config.frontend
    cmn = "mean≠0" if front.mean_target else f"{front.cmn:g}"
    aug = config.augment
    txt = f"{front.vad}, fmin={front.fmin_hz}, Δ={front.audio.delta_width}, CMN={cmn}"
    if aug != BASELINE.augment:
        txt += f", speed={aug.speeds}, SNR={aug.noise_db}, LP150={aug.low_noise_db}"
    if config.sat != "off":
        txt += f", SAT={config.sat}"
    if config.sat == "map":
        txt += f"(τ={config.tau:g}, K={config.top_k}, iter={config.map_iterations})"
    if config.bank_tau:
        txt += f", banks τ={config.bank_tau}"
    if config.vtln_weight:
        txt += f", VTLN w={config.vtln_weight:g}"
    if config.mmi:
        txt += ", MMI"
    return txt


def complexity(config):
    return (bool(config.mmi), bool(config.vtln_weight), bool(config.bank_tau),
            {"off": 0, "lite": 1, "map": 2}[config.sat],
            config.map_iterations, config.top_k, len(config.augment.speeds),
            len(config.augment.noise_db) + len(config.augment.low_noise_db),
            config.frontend.mean_target, config.frontend.vad != "adaptive",
            config.frontend.fmin_hz != 0, config.frontend.cmn != 0,
            config.frontend.audio.delta_width, description(config))


def _cache(data, name, *params):
    key = digest([data.signature, *params])
    return data.cache / name / f"{key}.joblib"


def _families(configs):
    groups = {}
    for config in dict.fromkeys(configs):
        groups.setdefault(fit_spec(config), []).append(config)
    return groups


def _branches(data, fit, seed_id, spec, configs, jobs):
    taus = tuple(sorted({c.bank_tau for c in configs if c.bank_tau}))
    vtln = any(c.vtln_weight for c in configs)
    path = _cache(data, "fits", fit.tolist(), seed_id, asdict(spec), taus, vtln)
    if path.is_file():
        return joblib.load(path)
    unwarped = _cache(data, "fits", fit.tolist(), seed_id, asdict(spec), taus, False)
    base = joblib.load(unwarped)[0] if vtln and unwarped.is_file() else None
    shared_path = _cache(data, "fits", fit.tolist(), seed_id, asdict(spec), (), False)
    common = joblib.load(shared_path)[0] if taus and base is None and shared_path.is_file() else None
    result = fit_family(data, fit, spec, seed_id, jobs=jobs, taus=taus, vtln=vtln, base=base, common=common)
    write_bundle(path, result)
    if vtln and base is None:
        write_bundle(unwarped, (result[0], None))
    for tau in taus:
        individual = _cache(data, "fits", fit.tolist(), seed_id, asdict(spec), (tau,), False)
        if not individual.is_file():
            branch = {**result[0], "banks": {key: result[0]["banks"][key] for key in (0, tau)}}
            write_bundle(individual, (branch, None))
    return result


def _split_scores(data, fit, heldout, seed_id, configs, *, jobs=1):
    results = {}
    for spec, group in _families(configs).items():
        path = _cache(data, "scores", fit.tolist(), heldout.tolist(), seed_id, [asdict(c) for c in group])
        if path.is_file():
            results.update(joblib.load(path))
            continue
        base, warped = _branches(data, fit, seed_id, spec, group, jobs)
        originals = data.originals(spec.frontend)[0]
        waves = data.waves(spec.frontend.audio) if warped is not None else None
        ranks = {c: [] for c in group}
        for i in heldout:
            scores = predict_variants(waves[i] if waves is not None else None, originals[i],
                                      base, warped, group, data.files[i])
            for c in group:
                ranks[c].append(rank(scores[c]))
        sample = heldout[np.linspace(0, len(heldout) - 1, 8, dtype=int)]
        record = {}
        for c in group:
            start = perf_counter()
            for i in sample:
                rank(predict_variants(waves[i] if waves is not None else None, originals[i],
                                      base, warped, [c], data.files[i])[c])
            record[c] = OOF(heldout, np.stack(ranks[c]), 1000 * (perf_counter() - start), len(sample))
        write_bundle(path, record)
        results.update(record)
    return results


class Inner:
    def __init__(self, data, speakers, groups, seed_offset, tag, jobs):
        self.data = data
        self.indices = data.indices(speakers)
        self.groups = groups
        self.tag = tag
        self.jobs = jobs
        self.splits = [(data.indices(set(speakers) - set(group)), data.indices(group), seed_offset + n)
                       for n, group in enumerate(groups, 1)]
        self.scores = {}
        self.rows = []

    def choose(self, name, parent, candidates):
        candidates = list(dict.fromkeys([parent, *candidates]))
        missing = [c for c in candidates if c not in self.scores]
        if missing:
            runs = [_split_scores(self.data, fit, heldout, seed, missing, jobs=self.jobs)
                    for fit, heldout, seed in self.splits]
            self.scores.update({c: combine([run[c] for run in runs], self.indices) for c in missing})
        baseline = self.scores[parent]
        rows = {}
        for config in candidates:
            rows[config] = metrics(self.data, self.scores[config], baseline, self.groups)
        selected = min(candidates, key=lambda c: (-rows[c]["correct"], complexity(c)))
        self.rows.extend({"outer_validation": self.tag, "stage": name, "config": description(c),
                          "parent": description(parent), "chosen": c == selected, **rows[c]}
                         for c in candidates)
        print(f"{self.tag} · {name} · {rows[selected]['correct']}/{len(self.indices)} · "
              f"net {rows[selected]['net']:+d} · {description(selected)}", flush=True)
        return selected

    def tune(self):
        baseline = BASELINE
        front = baseline.frontend
        vad = self.choose("E1a VAD", baseline, [replace(baseline, frontend=replace(front, vad="v2_band"))])
        mel = self.choose("E1b fmin", baseline,
                          [replace(baseline, frontend=replace(front, fmin_hz=f)) for f in (100, 150)])
        delta = self.choose("E1c delta", baseline, [replace(baseline, frontend=replace(
            front, audio=replace(front.audio, delta_width=w))) for w in (5, 7)])
        cmn = self.choose("E1d weighted CMN", baseline,
                          [replace(baseline, frontend=replace(front, cmn=w)) for w in (0, 0.25, 0.75)])
        truth = self.data.truth[self.indices]
        gain = np.count_nonzero(self.scores[cmn].order[:, 0] == truth) - np.count_nonzero(
            self.scores[baseline].order[:, 0] == truth)
        if gain <= 0:
            cmn = self.choose("E1d CMN mean ≠ 0", cmn, [replace(baseline, frontend=replace(front, mean_target=True))])
        combined = replace(front, vad=vad.frontend.vad, fmin_hz=mel.frontend.fmin_hz,
                           audio=delta.frontend.audio, cmn=cmn.frontend.cmn, mean_target=cmn.frontend.mean_target)
        e1 = self.choose("E1 tổ hợp", baseline, [replace(baseline, frontend=combined)])

        sat_grid = [replace(e1, sat="lite")]
        sat_grid += [replace(e1, sat="map", tau=tau, top_k=k, map_iterations=n)
                     for tau, k, n in product((0.5, 1.0, 2.0, 4.0), (3, 5), (1, 2, 3))]
        e2 = self.choose("E2 SAT + MAP bias", e1, sat_grid)
        e3 = self.choose("E3 bank giọng", e2, [replace(e2, bank_tau=tau) for tau in (20, 50, 100)])

        aug = e3.augment
        speed = self.choose("E4 tốc độ", e3, [replace(e3, augment=replace(aug, speeds=s))
                           for s in ((0.85, 0.9, 1.1, 1.2), (0.9, 1.1, 1.25))])
        aug = replace(speed.augment, noise_db=(10, 15, 20), low_noise_db=(20,))
        e4 = self.choose("E4 nhiễu", speed, [replace(speed, augment=aug)])

        e5a = self.choose("E5a VTLN", e4, [replace(e4, vtln_weight=w) for w in (0.20, 0.35, 0.50)])
        e5b = self.choose("E5b MMI", e5a, [replace(e5a, mmi=True)])
        return dict(zip(STAGES, (baseline, e1, e2, e3, e4, e5a, e5b), strict=True))


def evaluate_outer(data, fit, heldout, seed_id, configs, manifest, jobs=1):
    out, checks, details = {}, {}, {}
    for spec, group in _families(configs).items():
        base, warped = _branches(data, fit, seed_id, spec, group, jobs)
        bundles = {c: make_bundle(data, fit, c, base, warped, manifest) for c in group}
        paths = [data.root / data.files[i] for i in heldout]
        for c, bundle in bundles.items():
            path = _cache(data, "outer", fit.tolist(), heldout.tolist(), seed_id, asdict(c))
            if path.is_file():
                out[c], checks[c], details[c] = joblib.load(path)
                continue
            checks[c] = compliance_check(paths, bundle)
            start = perf_counter()
            order = np.stack([rank(predict_one(wav, bundle)) for wav in paths])
            elapsed = (perf_counter() - start) * 1000
            out[c] = OOF(heldout, order, elapsed, len(paths))
            details[c] = {"train_speakers": bundle["train_speakers"], "noise_donors": base["noise_donors"],
                          "clusters": base.get("clusters"), "warped_clusters": warped.get("clusters") if c.vtln_weight else None}
            write_bundle(path, (out[c], checks[c], details[c]))
    return out, checks, details


def run_fold(data, group, index, manifest, model_jobs, *, nested=False, config=BASELINE):
    all_speakers = set(HIGH + LOW)
    training = all_speakers - set(group)
    seed = 100 + index if nested else index
    with threadpool_limits(limits=1):
        fit, heldout = data.indices(training), data.indices(group)
        if nested:
            inner = Inner(data, training, balanced_groups(training), 1000 + index * 10, group, model_jobs)
            configs = inner.tune()
            inner_rows = inner.rows
        else:
            configs = {"E0-V10": BASELINE, "Cấu hình cuối": config}
            inner_rows = []
        oof, compliance, details = evaluate_outer(data, fit, heldout, seed, configs.values(), manifest, model_jobs)
        print(f"Outer {group} · " + " · ".join(
            f"{stage} {np.count_nonzero(oof[c].order[:, 0] == data.truth[heldout])}/{len(heldout)}"
            for stage, c in configs.items()), flush=True)
        return {"group": group, "configs": configs, "inner": inner_rows,
                "oof": {name: oof[c] for name, c in configs.items()},
                "checks": {name: compliance[c] for name, c in configs.items()},
                "details": {name: details[c] for name, c in configs.items()}}


def select_deployment(folds, stage):
    """Đồng thuận các lựa chọn inner. Không đọc dự đoán hoặc nhãn outer."""
    votes = Counter(fold["configs"][stage] for fold in folds)
    return min(votes, key=lambda c: (-votes[c], complexity(c)))


def protocol():
    from si_common import OUTER, VALIDATION_SPEAKERS

    all_speakers = set(HIGH + LOW)
    rows = []
    for i, group in enumerate(OUTER, 1):
        train = all_speakers - set(group)
        inner = balanced_groups(train)
        rows.append({"outer_fit": "".join(sorted(train)), "outer_validation": group, "augmentation_seed_id": 100 + i,
                     "inner": [{"fit": "".join(sorted(train - set(val))), "validation": val,
                                "augmentation_seed_id": 1000 + i * 10 + j}
                               for j, val in enumerate(inner, 1)]})
    return {"seed": SEED, "high_f0": HIGH, "low_f0": LOW, "nested": rows, "old_folds": VALIDATION_SPEAKERS,
            "deployment": "Cấu hình được nhiều inner chọn nhất; hòa chọn đơn giản hơn. "
                          "Các bước đã qua cổng và hòa số WAV đúng với E5b ưu tiên bước xuất hiện sớm hơn."}
