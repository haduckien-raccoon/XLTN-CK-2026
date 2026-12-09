"""MMI and D1 score fine-tuning with staged regularization and speaker sampling."""

from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from r04_data import batches
from r04_engine import BankedHMM

SEED = 42
CLIP = 1.
PATIENCE = 5
REG_WEIGHT = {"REG0": 0., "REG1": .5, "REG2": .5, "REG3": .5, "REG4": .05}
MARGIN_MINIMUM = 12.
MARGIN_QUANTILE = .20
HARD_WEIGHT = .25


@dataclass(frozen=True)
class Trial:
    family: str = "M1"
    regularizer: str = "REG0"
    learning_rate: float = .001
    batch_size: int = 16
    negative: str = "H0"
    sampling: str = "B1"
    objective: str = "MMI"


@torch.no_grad()
def bank_scores(model, samples, batch_size=24):
    parts = []
    for first in range(0, len(samples.sizes), batch_size):
        x, lens, _ = samples.batch(slice(first, first+batch_size))
        parts.append(model(x, lens).cpu().numpy())
    return np.concatenate(parts)


@torch.no_grad()
def train_margin(arrays, samples):
    model = BankedHMM(arrays, "M0", device=samples.x.device, dtype=samples.x.dtype)
    values = []
    for first in range(0, len(samples.sizes), 32):
        x, lengths, y = samples.batch(slice(first, first+32))
        scores = model(x, lengths, False)[:,0]
        target = scores.gather(1, y[:,None]).squeeze(1)
        scores.scatter_(1, y[:,None], -torch.inf)
        values.append((target-scores.amax(dim=1)).cpu().numpy())
    gaps = np.concatenate(values)
    cutoff = max(MARGIN_MINIMUM, float(np.quantile(gaps, MARGIN_QUANTILE)))
    return {"margin": cutoff, "initial_fraction_inside_margin": float((gaps <= cutoff).mean()),
            "initial_fraction_inside_12": float((gaps <= MARGIN_MINIMUM).mean()),
            "initial_median_gap": float(np.median(gaps))}


def hard_loss(scores, target, truth, graph, method, margin):
    rivals = scores.masked_fill(F.one_hot(truth, num_classes=scores.shape[-1]).bool(), -torch.inf)
    if method in ("H1", "H2", "H3"):
        k = {"H1": 1, "H2": 3, "H3": 5}[method]
        return F.relu(margin + rivals.topk(k, dim=1).values - target[:,None]).mean()
    adjacent = graph[truth] > 0
    allowed = adjacent.any(1)
    score = rivals.masked_fill(~adjacent, -torch.inf).amax(dim=1)
    excess = F.relu(margin + score - target)
    if method == "H4":
        return excess.sum() / allowed.sum().clamp_min(1)
    hardest = F.relu(margin + rivals.amax(dim=1) - target)
    return ((excess + hardest) / (1 + allowed.float())).mean()


def objective(model, batch, config, graph, margin=MARGIN_MINIMUM):
    x, lengths, labels = batch
    per_bank = model(x, lengths, config.objective == "D1-CE")
    raw = per_bank[:, -1]
    if config.objective == "MMI":
        scores = raw
    else:
        # A separate discriminative score objective, not likelihood MMI.
        scores = per_bank.amax(dim=1) / lengths[:,None]
    main = F.cross_entropy(scores, labels)
    target = scores.gather(1, labels[:,None]).squeeze(1)
    penalty = model.regularizer(config.regularizer)
    if config.regularizer == "REG4":
        likelihood = raw.gather(1, labels[:,None]).squeeze(1)
        penalty = -(likelihood / lengths).mean()
    negative = (hard_loss(scores, target, labels, graph, config.negative, margin)
                if config.negative != "H0" else main.new_zeros(()))
    loss = main + REG_WEIGHT[config.regularizer]*penalty + HARD_WEIGHT*negative
    return loss, torch.stack((loss.detach(), main.detach(), penalty.detach(), negative.detach()))


def decisions(points):
    return points.max(axis=1).argmax(axis=1) + 1


def metrics(score_bank, prior):
    scores = score_bank.max(axis=1)
    truth = prior["truth"]
    original = prior["scores"].argmax(axis=1) + 1
    ranking = np.argsort(-scores, axis=1, kind="stable") + 1
    correct, was = ranking[:,0] == truth, original == truth
    fixed, broken = int((correct & ~was).sum()), int((~correct & was).sum())
    return {"n": len(truth), "correct": int(correct.sum()), "accuracy": float(correct.mean()),
            "fixed": fixed, "broken": broken, "net_gain": fixed - broken,
            "top3": float((ranking[:,:3] == truth[:,None]).any(axis=1).mean()),
            "top5": float((ranking[:,:5] == truth[:,None]).any(axis=1).mean()),
            "i_correct": int(correct[prior["speaker"]=="I"].sum()),
            "k_correct": int(correct[prior["speaker"]=="K"].sum())}


def priority(row):
    return (row["net_gain"], -row["broken"], row["top3"], row["top5"], -row["epoch"])


def fit(arrays, train, config, graph, difficulty, margin, epochs, updates, fold, validation=None, prior=None):
    model = BankedHMM(arrays, config.family, device=train.x.device, dtype=train.x.dtype)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=config.learning_rate)
    history, best, best_state = [], None, None
    exposure = np.zeros(len(train.sizes), dtype=int)
    stale = 0
    for epoch in range(1, epochs+1):
        elapsed = perf_counter()
        schedule = batches(train.speaker, config.batch_size, config.sampling, difficulty,
                           np.random.SeedSequence([SEED,fold,epoch]))
        if updates is not None:
            schedule = schedule[:updates]
        totals = torch.zeros(5, device=train.x.device)
        for rows in schedule:
            optimizer.zero_grad(set_to_none=True)
            loss, diagnostics = objective(model, train.batch(rows), config, graph, margin)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
            optimizer.step()
            model.project()
            totals[:4] += diagnostics
            totals[4] += norm.detach()
            np.add.at(exposure, rows, 1)
        model.verify()
        if not torch.isfinite(totals).all().item():
            raise ValueError("A non-finite objective reached the end of an R04 epoch.")
        means = (totals/len(schedule)).tolist()
        line = {"epoch": epoch, "updates": len(schedule), "seconds": perf_counter()-elapsed,
                **dict(zip(("loss", "discriminative_loss", "penalty", "margin_loss", "pre_clip_grad_norm"),
                           means, strict=True))}
        if validation is not None:
            points = bank_scores(model, validation)
            line.update(metrics(points, prior))
            if best is None or priority(line) > priority(best):
                best = line
                best_state = {k: t.detach().clone() for k,t in model.state_dict().items()
                              if k in ("mean_delta","log_var","mix_logits","stay_logits")}
                stale = 0
            else:
                stale += 1
        history.append(line)
        if stale >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    exposures = {str(s): int(exposure[train.speaker==s].sum()) for s in sorted(set(train.speaker))}
    return model, history, best, exposures


def screen(arrays, train, validation, prior, graph, difficulty, margin, fold, updates, epochs):
    rows, configurations, histories = [], {}, {}

    def test(stage, config):
        if config not in configurations:
            _, trace, best, _ = fit(arrays, train, config, graph, difficulty, margin, epochs, updates, fold, validation, prior)
            configurations[config] = {**asdict(config), **best, "stage": stage}
            histories[f"{stage}-{len(rows)+1:02d}"] = trace
            rows.append(configurations[config])
        return config, configurations[config]

    def choose(variants):
        return max(variants, key=lambda result: priority(result[1]))[0]

    chosen = {}
    current = choose([test("parameters", Trial(family=family)) for family in ("M1","M2","M3","M4","M5")])
    chosen["MMI-raw"] = current
    print(f"inner {fold} · parameters chose {current.family}", flush=True)
    candidate_reg = [test("regularizer", replace(current, regularizer=name)) for name in REG_WEIGHT]
    current = choose(candidate_reg)
    several_rates = [test("optimizer", replace(current, learning_rate=rate)) for rate in (.0001,.001,.01)]
    current = choose(several_rates)
    current = choose([test("batch-size", replace(current, batch_size=size)) for size in (8,16)])
    chosen["MMI-reg"] = current
    print(f"inner {fold} · optimizer chose {current.regularizer}, lr {current.learning_rate:g}, batch {current.batch_size}",
          flush=True)
    hard = choose([test("hard-negatives", replace(current, negative=f"H{k}")) for k in range(1,6)])
    chosen["MMI-hard"] = hard
    sampling = [test("sampling", replace(hard, sampling=f"B{k}")) for k in range(1,4)]
    balanced = choose(sampling)
    chosen["MMI-B2"] = sampling[1][0]
    chosen["MMI-B3"] = sampling[2][0]
    chosen["MMI-balanced"] = balanced
    winner = choose([(config, configurations[config]) for config in dict.fromkeys(chosen.values())])
    chosen["MMI-selected"] = winner
    # An objective-only contrast with the screened regularized generative-bank configuration.
    d1 = replace(current, objective="D1-CE", negative="H0", sampling="B1")
    test("score-objective", d1)
    chosen["D1-CE"] = d1
    return chosen, configurations, rows, histories
