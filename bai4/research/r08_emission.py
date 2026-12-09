"""Neural corrections to frozen GMM emissions and their frame/sequence losses."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from r05 import metrics


ARCHITECTURES = ("N1", "N2", "N3")
OBJECTIVES = ("L1", "L2", "L3")
STATE_WEIGHT = .25
RESIDUAL_WEIGHT = .05
FRAME_TEMPERATURE = 2.
SEQUENCE_TEMPERATURE = .5
BATCH = 16


@dataclass(frozen=True)
class Trial:
    architecture: str
    loss: str
    hidden: int = 32
    alpha: float = .10
    learning_rate: float = .001


class Residual(nn.Module):
    def __init__(self, trial, valid):
        super().__init__()
        self.trial = trial
        self.register_buffer("valid", valid.clone(), persistent=False)
        words, states = valid.shape
        hidden = trial.hidden
        if trial.architecture == "N1":
            self.encoder = nn.Identity()
            hidden = 39
        elif trial.architecture == "N2":
            self.encoder = nn.Sequential(nn.Linear(39, hidden), nn.GELU())
        elif trial.architecture == "N3":
            self.encoder = nn.Sequential(nn.Conv1d(39, hidden, 3, padding=1), nn.GELU())
        else:
            raise ValueError(f"Unsupported residual architecture {trial.architecture}.")
        self.head = nn.Linear(hidden, words * states)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, lengths):
        frames = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        if self.trial.architecture == "N3":
            hidden = self.encoder((x * frames[..., None]).transpose(1, 2)).transpose(1, 2)
        else:
            hidden = self.encoder(x)
        residual = self.head(hidden).reshape(*x.shape[:2], *self.valid.shape)
        return residual * (frames[..., None, None] & self.valid), frames


@dataclass
class Cached:
    samples: object
    gmm: torch.Tensor
    posterior: torch.Tensor | None = None

    def batch(self, rows):
        x, lengths, words = self.samples.batch(rows)
        width = x.shape[1]
        target = None if self.posterior is None else self.posterior[rows, :width]
        return x, lengths, words, self.gmm[rows, :width], target


@torch.no_grad()
def cache(engine, samples, posterior=None):
    x = samples.x
    gmm = torch.empty((*x.shape[:2], len(engine.anchor_mean), *engine.valid.shape), dtype=x.dtype, device=x.device)
    for start in range(0, len(samples.sizes), 24):
        rows = slice(start, start + 24)
        block, _, _ = samples.batch(rows)
        gmm[rows, :block.shape[1]] = engine.log_emissions(block)
        # Mixed-length training batches may later access padding past this chunk's longest WAV.
        gmm[rows, block.shape[1]:] = 0.
    return Cached(samples, gmm, posterior)


def enhanced_emissions(base, residual, strength):
    return base + strength * residual[:, :, None]


def state_loss(emissions, words, posterior, frames, valid):
    # The global bank's 52-word state softmax has a soft target on the true word only.
    logits = emissions[:, :, -1] / FRAME_TEMPERATURE
    log_total = logits.masked_fill(~valid, -torch.inf).flatten(2).logsumexp(2)
    selected = logits.gather(2, words[:, None, None, None].expand(-1, logits.shape[1], 1, logits.shape[-1]))[:, :, 0]
    expected = (selected * posterior).sum(dim=-1)
    return ((log_total - expected) * frames).sum() / frames.sum()


def objective(engine, model, batch):
    x, lengths, words, gmm, posterior = batch
    residual, frames = model(x, lengths)
    emissions = enhanced_emissions(gmm, residual, model.trial.alpha)
    state = x.new_zeros(())
    seq = x.new_zeros(())
    regularizer = x.new_zeros(())
    if model.trial.loss in ("L1", "L3"):
        state = state_loss(emissions, words, posterior, frames, model.valid)
    if model.trial.loss in ("L2", "L3"):
        scores = engine.forward_emissions(emissions, lengths).amax(1)
        seq = F.cross_entropy(scores / (lengths[:, None] * SEQUENCE_TEMPERATURE), words)
    if model.trial.loss == "L3":
        regularizer = residual.square().sum() / (frames.sum() * model.valid.sum())
        loss = seq + STATE_WEIGHT * state + RESIDUAL_WEIGHT * regularizer
    else:
        loss = seq + state
    return loss, torch.stack((loss.detach(), seq.detach(), state.detach(), regularizer.detach()))


@torch.no_grad()
def score(engine, model, data):
    outputs = []
    for first in range(0, len(data.samples.sizes), 24):
        x, lengths, _, base, _ = data.batch(slice(first, first + 24))
        if model is not None:
            residual, _ = model(x, lengths)
            base = enhanced_emissions(base, residual, model.trial.alpha)
        outputs.append(engine.forward_emissions(base, lengths).cpu().numpy())
    return np.concatenate(outputs)


@torch.no_grad()
def drift(model, data):
    square = 0.
    width = int(model.valid.sum().item())
    for first in range(0, len(data.samples.sizes), 24):
        x, lengths, _, _, _ = data.batch(slice(first, first + 24))
        residual, _ = model(x, lengths)
        square += residual.square().sum().item()
    return float(model.trial.alpha * np.sqrt(square / (data.samples.sizes.sum() * width)))


def preference(row):
    return row["correct"], -row["broken"], row["top3"], row["top5"], -row["epoch"]


def fit(engine, trial, train, epochs, seed, *, steps=None, validation=None, labels=None):
    torch.manual_seed(seed)
    model = Residual(trial, engine.valid).to(engine.anchor_mean.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=trial.learning_rate)
    best, best_weights, history, stale = None, None, [], 0
    begin = perf_counter()
    for epoch in range(1, epochs + 1):
        rng = np.random.default_rng([seed, epoch])
        order = rng.permutation(len(train.samples.sizes))
        batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
        report = torch.zeros(5, device=engine.anchor_mean.device)
        for idx in batches[:steps]:
            optimizer.zero_grad(set_to_none=True)
            loss, values = objective(engine, model, train.batch(idx))
            loss.backward()
            g = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            report[:4] += values
            report[4] += g.detach()
        updates = len(batches[:steps])
        if not torch.isfinite(report).all():
            raise ValueError("Neural-emission training returned nonfinite diagnostics.")
        avg = (report / updates).tolist()
        stat = {"epoch": epoch, "updates": updates,
                **dict(zip(("loss", "sequence_ce", "state_ce", "residual_mse", "pre_clip_grad"), avg, strict=True))}
        if validation is not None:
            y, reference, who = labels
            points = score(engine, model, validation).max(1)
            stat.update(metrics(points, y, reference, who))
            if best is None or preference(stat) > preference(best):
                best, best_weights, stale = stat, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
            else:
                stale += 1
        history.append(stat)
        if stale >= 3:
            break
    if best_weights is not None:
        model.load_state_dict(best_weights)
    if any(p.requires_grad or p.grad is not None for p in engine.parameters()):
        raise ValueError("R08 must keep all GMM and transition parameters frozen.")
    return model.eval(), history, best, perf_counter() - begin
