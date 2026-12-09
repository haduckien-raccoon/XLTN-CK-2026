"""Chọn F1–F3 bằng inner speaker-CV, lưu điểm thô trước khi chấm outer."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from si_common import BASELINE, SEED, balanced_groups, write_bundle
from si_cv import Inner, complexity as v1_complexity
from si_evaluation import OOF, metrics, rank
from si_v2.acoustic import Utterance, fuse, score_variants
from si_v2.runtime import Recipe, compliance_check, fit_member, make_bundle, predict_one, recipe_name
from si_v2.seeds import seed_scores
from si_v2.training import Expert, SEED_TRIALS, cache_path, expert_name, module_hash, seed_experts

F1_GRID = tuple(product((100, 200, 300), (0.9, 0.95)))
VTLP_GRID = ((0.92, 1.08), (0.90, 0.92, 1.08, 1.10))
FUSIONS = ("mean", "zmean", "lse")


def complexity(recipe):
    members = recipe.members
    return (len(members), sum(e.inference != "identity" for e in members),
            sum(bool(e.train_alphas) for e in members), sum(len(e.train_alphas) for e in members),
            sum(e.refine for e in members), sum(e.pad_ms for e in members),
            sum(e.bag is not None for e in members), sum(e.rule != "R3" for e in members),
            sum(e.init != "split" for e in members), sum(e.seed is not None for e in members),
            tuple(v1_complexity(e.config) for e in members), FUSIONS.index(recipe.fusion), recipe_name(recipe))


def early_base(data, outer, index, tag):
    """Lặp đúng E1 trên các fold inner v1. E1 là bước qua cổng trước E4 của v1."""
    training = set(data.speakers[outer.train_indices])
    inner = Inner(data, training, balanced_groups(training), 1000 + 10 * index, tag, 1)
    front = BASELINE.frontend
    vad = inner.choose("E1a VAD", BASELINE, [replace(BASELINE, frontend=replace(front, vad="v2_band"))])
    mel = inner.choose("E1b fmin", BASELINE,
                       [replace(BASELINE, frontend=replace(front, fmin_hz=f)) for f in (100, 150)])
    delta = inner.choose("E1c delta", BASELINE, [replace(BASELINE, frontend=replace(
        front, audio=replace(front.audio, delta_width=w))) for w in (5, 7)])
    cmn = inner.choose("E1d weighted CMN", BASELINE,
                       [replace(BASELINE, frontend=replace(front, cmn=w)) for w in (0, 0.25, 0.75)])
    truth = data.truth[inner.indices]
    gain = np.count_nonzero(inner.scores[cmn].order[:, 0] == truth) - np.count_nonzero(
        inner.scores[BASELINE].order[:, 0] == truth)
    if gain <= 0:
        cmn = inner.choose("E1d CMN mean ≠ 0", cmn, [replace(BASELINE, frontend=replace(front, mean_target=True))])
    combined = replace(front, vad=vad.frontend.vad, fmin_hz=mel.frontend.fmin_hz, audio=delta.frontend.audio,
                       cmn=cmn.frontend.cmn, mean_target=cmn.frontend.mean_target)
    return inner.choose("E1 tổ hợp", BASELINE, [replace(BASELINE, frontend=combined)])


def _score_path(data, directory, fold, expert):
    return cache_path(directory, data, "scores", module_hash("training.py"), module_hash("acoustic.py"),
                      module_hash("silence.py"), fold.fit, fold.heldout, fold.seed_id, asdict(expert))


def split_points(data, directory, fold, experts):
    results = {}
    families = {}
    for expert in experts:
        if expert in seed_experts():
            results[expert] = seed_scores(data, directory, fold, expert)
            continue
        path = _score_path(data, directory, fold, expert)
        if path.is_file():
            results[expert] = joblib.load(path)
        else:
            families.setdefault(expert.fit_spec(), []).append(expert)
    if not families:
        return results

    members = {e: fit_member(data, directory, fold, e) for e in families}
    splits = {e: [] for group in families.values() for e in group}
    durations = Counter()
    audio = next(iter(families)).config.frontend.audio
    waveforms = data.waves(audio)
    fronts = {e.config.frontend for e in families}
    originals = {front: data.originals(front)[0] for front in fronts}
    for i in fold.heldout:
        samples = {front: Utterance(waveforms[i], data.files[i], original[i])
                   for front, original in originals.items()}
        for spec, group in families.items():
            started = perf_counter()
            values = score_variants(members[spec], samples[spec.config.frontend], [e.inference for e in group])
            elapsed = 1000 * (perf_counter() - started)
            for expert in group:
                splits[expert].append(values[expert.inference])
                durations[expert] += elapsed
    for expert, values in splits.items():
        record = np.stack(values), durations[expert] / len(fold.heldout)
        if not np.isfinite(record[0]).all():
            raise ValueError(f"Điểm inner không hữu hạn · {expert_name(expert)}.")
        write_bundle(_score_path(data, directory, fold, expert), record)
        results[expert] = record
    return results


class Tuning:
    def __init__(self, data, directory, outer, inner, tag, threads):
        self.data = data
        self.directory = directory
        self.outer = outer
        self.inner = inner
        self.tag = tag
        self.threads = threads
        self.rows = []
        self.points = {}
        self.latency = {}
        self.indices = np.concatenate([f.val_indices for f in inner])
        if set(self.indices) != set(outer.fit) or len(np.unique(self.indices)) != len(outer.fit):
            raise ValueError("Mỗi WAV train outer phải được chấm đúng một lần trong inner.")
        self.truth = data.truth[self.indices]
        self.groups = tuple("".join(sorted(set(data.speakers[f.val_indices]))) for f in inner)

    def prepare(self, experts):
        missing = [e for e in dict.fromkeys(experts) if e not in self.points]
        if not missing:
            return

        def score(fold):
            return split_points(self.data, self.directory, fold, missing)

        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            blocks = list(pool.map(score, self.inner))
        for e in missing:
            self.points[e] = np.concatenate([b[e][0] for b in blocks])
            self.latency[e] = float(np.mean([b[e][1] for b in blocks]))

    def seed_statistics(self):
        seeds = seed_experts()
        self.prepare(seeds)
        votes = np.stack([self.points[e].argmax(axis=1) + 1 for e in seeds])
        accuracy = 100.0 * (votes == self.truth).mean(axis=1)
        self.seed_std = float(accuracy.std(ddof=1))
        self.noise_floor = 2 * self.seed_std
        self.seed_row = {"outer_validation": self.tag, "split": "inner", "seed_std_pp": self.seed_std,
                         "threshold_pp": self.noise_floor, "disagreement": int(np.any(votes != votes[0], axis=0).sum()),
                         **{f"accuracy_seed{e.seed}_pct": float(a) for e, a in zip(seeds, accuracy, strict=True)}}
        print(f"{self.tag} · F2 seed inner · σ={self.seed_std:.3f} điểm %, "
              f"bất đồng {self.seed_row['disagreement']}/{len(self.indices)}", flush=True)

    def points_for(self, recipe):
        self.prepare(recipe.members)
        if len(recipe.members) == 1:
            return self.points[recipe.members[0]]
        return fuse([self.points[e] for e in recipe.members], recipe.fusion)

    def correct(self, recipe):
        return int(np.count_nonzero(self.points_for(recipe).argmax(axis=1) + 1 == self.truth))

    def passes_noise(self, recipe, parent):
        gain = 100 * (self.correct(recipe) - self.correct(parent)) / len(self.indices)
        return gain > 0 and gain + 1e-12 >= self.noise_floor

    def oof(self, recipe):
        scores = self.points_for(recipe)
        predicted = np.asarray(range(1, 53))[np.argsort(-scores, axis=1, kind="stable")[:, :5]]
        elapsed = sum(self.latency[e] for e in recipe.members)
        return OOF(self.indices, predicted, elapsed * len(self.indices), len(self.indices))

    def pick(self, options):
        return min(options, key=lambda option: (-self.correct(option), complexity(option)))

    def log(self, stage, parent, options, winner, *, base=None):
        reference = self.oof(parent)
        for choice in options:
            row = metrics(self.data, self.oof(choice), reference, self.groups)
            row.update({"outer_validation": self.tag, "stage": stage, "background": base,
                        "config": recipe_name(choice), "parent": recipe_name(parent),
                        "chosen": choice == winner, "passes_seed_floor": self.passes_noise(choice, parent),
                        "seed_std_pp": self.seed_std, "threshold_pp": self.noise_floor})
            self.rows.append(row)
        if winner is not None:
            print(f"{self.tag} · {base or ''} {stage} · {self.correct(winner)}/{len(self.indices)} · "
                  f"net {self.correct(winner)-self.correct(parent):+d} · {recipe_name(winner)}", flush=True)

    def silence(self, e, tag):
        parent = Recipe((e,))
        grid = [Recipe((replace(e, pad_ms=pad, stay=stay),)) for pad, stay in F1_GRID]
        self.prepare([r.members[0] for r in grid])
        first = self.pick(grid)
        self.log("F1a", parent, grid, first, base=tag)
        second = Recipe((replace(first.members[0], refine=True),))
        self.log("F1b", parent, [second], second, base=tag)
        return first, second

    def vtlp(self, e, tag):
        parent = Recipe((e,))
        grid = {mode: [Recipe((replace(e, train_alphas=alphas, inference=mode),))
                       for alphas in VTLP_GRID] for mode in ("identity", "mean", "lse")}
        self.prepare([r.members[0] for recipes in grid.values() for r in recipes])
        selected = {}
        for mode, recipes in grid.items():
            best = self.pick(recipes)
            stage = "F3-α1" if mode == "identity" else f"F3-{mode}"
            selected[stage] = best
            self.log(stage, parent, recipes, best, base=tag)
        return selected

    def combine_branches(self, e, silence, vtlp, tag):
        base = Recipe((e,))
        f1 = self.pick([base, *[r for r in silence if self.passes_noise(r, base)]])
        f3 = self.pick([base, *[r for r in vtlp.values() if self.passes_noise(r, base)]])
        selected = self.pick([base, f1, f3])
        candidate = selected
        if f1 != base and f3 != base:
            warp = f3.members[0]
            candidate = Recipe((replace(f1.members[0], train_alphas=warp.train_alphas, inference=warp.inference),))
            if self.passes_noise(candidate, selected):
                selected = candidate
            self.log("F1+F3", self.pick([f1, f3]), [candidate, self.pick([f1, f3])], selected, base=tag)
        return selected

    def ensemble(self, parent):
        e = parent.members[0]
        init = [replace(e, init=kind, seed=seed, offset=offset)
                for kind, (seed, offset) in product(("split", "kmeans"), SEED_TRIALS)]
        rules = [replace(e, rule=rule) for rule in ("R3", "R5", "R2")]
        bags = [replace(e, bag=bag) for bag in range(5)]
        experts = list(dict.fromkeys([e, *init, *rules, *bags]))
        self.prepare(experts)
        single = [Recipe((member,)) for member in experts]
        stages = {}
        for tag, family in (("F2-M-init", init), ("F2-M-rule", rules), ("F2-M-bag", bags)):
            options = [Recipe((member,)) for member in family]
            stages[tag] = self.pick(options)
            self.log(tag, parent, options, stages[tag])
        for mode in FUSIONS:
            selected = self.pick(single)
            step = 1
            self.log(f"F2-{mode}-{step}", parent, single, selected)
            while len(selected.members) < 6:
                options = [Recipe((*selected.members, candidate), mode)
                           for candidate in experts if candidate not in selected.members]
                best = self.pick(options)
                advances = self.correct(best) > self.correct(selected)
                step += 1
                self.log(f"F2-{mode}-{step}", selected, options, best if advances else None)
                if not advances:
                    break
                selected = best
            stages[f"F2-{mode}"] = selected
        final = self.pick([parent, *[r for r in stages.values() if self.passes_noise(r, parent)]])
        self.log("F2-chốt", parent, [parent, *dict.fromkeys(stages.values())], final)
        return {**stages, "F2-chốt": final}


def outer_evaluate(data, directory, fold, recipe):
    path = cache_path(directory, data, "outer", module_hash("training.py"), module_hash("acoustic.py"),
                      module_hash("silence.py"), module_hash("runtime.py"),
                      fold.fit, fold.heldout, fold.seed_id, asdict(recipe))
    if path.is_file():
        return joblib.load(path)
    bundle = make_bundle(data, directory, fold, recipe)
    paths = [data.root / data.files[i] for i in fold.heldout]
    check = compliance_check(paths, bundle)
    start = perf_counter()
    scores = np.stack([predict_one(path, bundle) for path in paths])
    elapsed = 1000 * (perf_counter() - start)
    order = np.stack([rank(row) for row in scores])
    oof = OOF(fold.val_indices, order, elapsed, len(paths))
    audit = [{k: member[k] for k in ("train_speakers", "noise_donors", "bag_draws", "copies")}
             for member in bundle["members"]]
    result = oof, check, audit
    write_bundle(path, result)
    return result


def tune_fold(data, directory, tag, outer, inner, index, threads):
    path = cache_path(directory, data, "completed", *(module_hash(name) for name in
                      ("cv.py", "training.py", "acoustic.py", "silence.py", "runtime.py", "seeds.py")),
                      outer.fit, outer.heldout, outer.seed_id)
    if path.is_file():
        return path
    with threadpool_limits(limits=1):
        tuner = Tuning(data, directory, outer, inner, tag, threads)
        tuner.seed_statistics()
        e1 = early_base(data, outer, index, tag)
        bases = {"E0": Expert(), "E1": Expert(config=e1)}
        parent = Recipe()
        stages = {"E0-V10": parent, "E1 nền": Recipe((bases["E1"],))}
        alternatives = {}
        distinct = {e: key for key, e in reversed(list(bases.items()))}
        first_steps = {e: tuner.silence(e, key) for e, key in distinct.items()}
        warp_steps = {e: tuner.vtlp(e, key) for e, key in distinct.items()}
        for key, e in bases.items():
            first, second = first_steps[e]
            warp = warp_steps[e]
            stages.update({f"F1a/{key}": first, f"F1b/{key}": second,
                           **{f"{name}/{key}": r for name, r in warp.items()}})
            alternatives[key] = tuner.combine_branches(e, (first, second), warp, key)
            stages[f"Nền ghép/{key}"] = alternatives[key]
        best = tuner.pick(list(alternatives.values()))
        stages["Nền cho F2"] = best
        print(f"{tag} · Nền cho F2 · {recipe_name(best)}", flush=True)
        stages.update(tuner.ensemble(best))
        checks = {}
        diagnostics = {}
        oof = {}
        evaluated = {}
        # Các recipe đồng nhất dùng lại đúng cùng lần chấm WAV, không refit.
        for stage, recipe in stages.items():
            if recipe not in evaluated:
                evaluated[recipe] = outer_evaluate(data, directory, outer, recipe)
            oof[stage], checks[stage], diagnostics[stage] = evaluated[recipe]
        for expert in seed_experts():
            r = Recipe((expert,))
            stage = f"F2-seed{expert.seed}"
            stages[stage] = r
            oof[stage], checks[stage], diagnostics[stage] = outer_evaluate(data, directory, outer, r)
        print(f"{tag} · Đã chấm outer · " + " · ".join(
            f"{stage}={np.count_nonzero(oof[stage].order[:, 0] == data.truth[outer.val_indices])}"
            for stage in ("E0-V10", "Nền cho F2", "F2-chốt")), flush=True)
        write_bundle(path, {"tag": tag, "stages": stages, "checks": checks, "audit": diagnostics,
                            "oof": oof, "inner_trials": tuner.rows, "seed": tuner.seed_row})
    return path


def deployment(results, stage):
    votes = {}
    for trial in results:
        recipe = trial["stages"][stage]
        if recipe == Recipe():
            continue
        rows = trial["inner_trials"]
        baseline = next(r["correct"] - r["net"] for r in rows
                        if r["stage"] == "F1a" and r["background"] == "E0")
        if stage == "E1 nền":
            correct = next(r["correct"] - r["net"] for r in rows
                           if r["stage"] == "F1a" and r["background"] == "E1")
        else:
            chosen = next(r for r in rows if r["stage"] == "F2-chốt" and r["chosen"])
            correct = chosen["correct"] if stage == "F2-chốt" else chosen["correct"] - chosen["net"]
        votes.setdefault(recipe, []).append(correct - baseline)
    if not votes:
        return Recipe()
    return min(votes, key=lambda recipe: (-len(votes[recipe]), -float(np.mean(votes[recipe])),
                                          complexity(recipe)))
