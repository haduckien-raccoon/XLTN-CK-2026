"""PyTorch diagonal GMM–HMM with V12 topology and differentiable log Forward."""

from itertools import product
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from r04_cuda import forward_cuda
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    forward_cuda = None

BANKS = ("cluster0", "cluster1", "global")
FLOOR = .05
LOG_FLOOR = math.log(FLOOR)
PARAMETERS = {
    "M0": (), "M1": ("mean_delta",), "M2": ("log_var",), "M3": ("mean_delta", "mix_logits"),
    "M4": ("mean_delta", "log_var", "mix_logits"),
    "M5": ("mean_delta", "log_var", "mix_logits", "stay_logits"),
}


@torch.jit.script
def forward_log(emission: torch.Tensor, lengths: torch.Tensor, stay: torch.Tensor,
                step: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """emission [batch, time, bank, word, state]; transitions [word, state]."""
    # Finite sentinel avoids undefined gradients at logaddexp(-Inf, -Inf).
    start = torch.full_like(emission[:, 0, :, :, 1:], -1e12)
    alpha = torch.cat((emission[:, 0, :, :, :1], start), dim=-1)
    impossible = torch.full_like(alpha[..., :1], -1e12)
    for t in range(1, emission.size(1)):
        advancing = torch.cat((impossible, alpha[..., :-1] + step[..., :-1]), dim=-1)
        updated = emission[:, t] + torch.logaddexp(alpha + stay, advancing)
        updated = torch.where(valid, updated, -1e12)
        alpha = torch.where(lengths[:, None, None, None] > t, updated, alpha)
    return torch.logsumexp(alpha, dim=-1)


def tensors(parameter_file, word_ids):
    """Build padded arrays directly from the P06 export."""
    with np.load(parameter_file, allow_pickle=False) as cached:
        n_states = [len(cached[f"global__word{word:02d}__means"]) for word in word_ids]
        width, n = max(n_states), len(word_ids)
        dimensions = cached[f"global__word{word_ids[0]:02d}__means"].shape[-1]
        shape = (n, width, 2, dimensions)
        mean = np.zeros((len(BANKS), *shape))
        variance = np.ones(shape)
        weights = np.full((n, width, 2), .5)
        advance = np.zeros((n, width))
        stay = np.ones((n, width))
        for j, word in enumerate(word_ids):
            prefix = f"global__word{word:02d}__"
            k = n_states[j]
            start, transitions = cached[prefix+"startprob"], cached[prefix+"transmat"]
            if (not np.array_equal(start, np.r_[1., np.zeros(k-1)])
                    or not np.array_equal(transitions, np.triu(transitions)-np.triu(transitions, 2))
                    or not np.allclose(transitions.sum(axis=1), 1.) or transitions[-1, -1] != 1
                    or np.any(transitions.diagonal()[:-1] <= 0) or np.any(transitions.diagonal(1) <= 0)):
                raise ValueError("The checkpoint is not a valid V12 left-to-right HMM.")
            variance[j, :k], weights[j, :k] = cached[prefix+"covars"], cached[prefix+"weights"]
            stay[j, :k], advance[j, :k-1] = transitions.diagonal(), transitions.diagonal(1)
            for b, bank in enumerate(BANKS):
                other = f"{bank}__word{word:02d}__"
                if any(not np.array_equal(cached[other+name], cached[prefix+name])
                       for name in ("covars", "weights", "transmat", "startprob")):
                    raise ValueError("V12 MAP banks must retain common covariance, mixture and transitions.")
                mean[b, j, :k] = cached[other+"means"]
    if np.any(variance < FLOOR) or np.any(weights <= 0) or not np.allclose(weights.sum(axis=-1), 1):
        raise ValueError("The P06 export contains invalid variance or mixture weights.")
    active = advance > 0
    logits = np.zeros_like(stay)
    logits[active] = np.log(stay[active] / advance[active])
    return mean, variance, weights, logits, np.asarray(n_states)


class BankedHMM(nn.Module):
    def __init__(self, arrays, family, *, device, dtype):
        super().__init__()
        mean, cov, mixture, stay, counts = arrays
        cast = lambda value: torch.as_tensor(value, dtype=dtype, device=device)
        valid = torch.arange(mean.shape[2], device=device) < torch.as_tensor(counts, device=device)[:, None]
        self.register_buffer("valid", valid)
        self.register_buffer("can_step", valid & F.pad(valid[:, 1:], (0,1), value=False))
        self.register_buffer("anchor_mean", cast(mean))
        self.register_buffer("anchor_var", cast(cov))
        self.register_buffer("anchor_mixture", cast(mixture))
        self.register_buffer("anchor_stay", cast(stay))
        trainable = PARAMETERS[family]
        self.mean_delta = nn.Parameter(torch.zeros_like(self.anchor_mean[-1]), requires_grad="mean_delta" in trainable)
        self.log_var = nn.Parameter(self.anchor_var.log(), requires_grad="log_var" in trainable)
        self.mix_logits = nn.Parameter(self.anchor_mixture.log(), requires_grad="mix_logits" in trainable)
        self.stay_logits = nn.Parameter(self.anchor_stay.clone(), requires_grad="stay_logits" in trainable)

    def probabilities(self):
        stay = torch.where(self.can_step, F.logsigmoid(self.stay_logits), 0.)
        step = torch.where(self.can_step, F.logsigmoid(-self.stay_logits), -1e12)
        return stay, step, F.log_softmax(self.mix_logits, dim=-1)

    def log_emissions(self, x, all_banks=True):
        base = self.anchor_mean if all_banks else self.anchor_mean[-1:]
        mean = base + self.mean_delta
        cov = self.log_var.exp().clamp_min(FLOOR)
        inverse = cov.reciprocal()
        n_banks, words, states, mixtures, dimension = mean.shape
        variance = F.linear(x.square(), -.5 * inverse.reshape(-1, dimension))
        slopes = mean * inverse
        constant = -.5 * ((2*math.pi*cov).log().sum(dim=-1) + (mean*slopes).sum(dim=-1))
        weighted = F.linear(x, slopes.reshape(-1, dimension)).reshape(
            *x.shape[:2], n_banks, words, states, mixtures,
        )
        weighted = weighted + variance.reshape(*x.shape[:2], 1, words, states, mixtures)
        log_weights = F.log_softmax(self.mix_logits, dim=-1)
        return torch.logsumexp(weighted + constant + log_weights, dim=-1)

    def forward_emissions(self, emissions, lengths):
        stay, advance, _ = self.probabilities()
        if forward_cuda is not None and emissions.is_cuda and emissions.dtype == torch.float32 and emissions.shape[-1] <= 32:
            return forward_cuda(emissions, lengths, stay, advance, self.valid)
        return forward_log(emissions, lengths, stay, advance, self.valid)

    def forward(self, x, lengths, all_banks=True):
        return self.forward_emissions(self.log_emissions(x, all_banks), lengths)

    @torch.no_grad()
    def project(self):
        self.log_var.clamp_(min=LOG_FLOOR)

    def regularizer(self, name):
        means = self.mean_delta[self.valid]
        if name == "REG1":
            return (means.square().mean() + (self.log_var[self.valid]-self.anchor_var[self.valid].log()).square().mean()
                    + (self.mix_logits[self.valid]-self.anchor_mixture[self.valid].log()).square().mean()
                    + (self.stay_logits-self.anchor_stay)[self.can_step].square().mean())
        if name == "REG2":
            return (means.square()/self.anchor_var[self.valid]).mean()
        if name == "REG3":
            anchor = self.anchor_var[self.valid]
            log_ratio = self.log_var[self.valid] - anchor.log()
            per_dim = log_ratio.exp() - 1 - log_ratio + means.square()/anchor
            return .5 * (per_dim * self.anchor_mixture[self.valid].unsqueeze(-1)).sum(dim=1).mean()
        return self.mean_delta.new_zeros(())

    @torch.no_grad()
    def verify(self):
        stay, advance, mixture = self.probabilities()
        if not all(torch.isfinite(p).all().item() for p in self.parameters()):
            raise ValueError("Non-finite HMM parameter.")
        if (not torch.allclose(stay.exp() + advance.exp(), torch.ones_like(stay), atol=1e-6)
                or not torch.allclose(mixture.exp().sum(-1), torch.ones_like(stay), atol=1e-6)
                or not torch.all(self.log_var.exp().clamp_min(FLOOR) >= FLOOR)):
            raise ValueError("Probability constraints failed.")


def small_forward_check():
    """Finite differences and path enumeration on padded, heterogeneous HMMs."""
    rng = torch.Generator().manual_seed(42)
    emission = torch.randn((2, 4, 1, 2, 3), generator=rng, dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([4, 3])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    can_step = valid & F.pad(valid[:, 1:], (0,1), value=False)
    logits = torch.randn((2, 3), generator=rng, dtype=torch.float64, requires_grad=True)

    def transition(value):
        return torch.where(can_step, F.logsigmoid(value), 0.), torch.where(can_step, F.logsigmoid(-value), -1e12)

    def objective(value, transition_logits):
        stay, step = transition(transition_logits)
        return forward_log(value, lengths, stay, step, valid)

    gradients_ok = torch.autograd.gradcheck(objective, (emission, logits), eps=1e-6, atol=2e-5)
    scores = objective(emission, logits)
    stay, advance = transition(logits)
    brute = torch.empty_like(scores)
    for row, length in enumerate(lengths.tolist()):
        for word in range(2):
            terms = []
            for moves in product((0, 1), repeat=length-1):
                if sum(moves) >= int(valid[word].sum()):
                    continue
                state = 0
                value = emission[row, 0, 0, word, 0]
                for t, step in enumerate(moves, 1):
                    value = value + (advance if step else stay)[word,state]
                    state += step
                    value = value + emission[row,t,0,word,state]
                terms.append(value)
            brute[row,0,word] = torch.logsumexp(torch.stack(terms), dim=0)
    error = float((scores - brute).detach().abs().max())
    if not gradients_ok or error > 1e-10:
        raise ValueError("Small forward check failed.")
    return {"gradcheck": bool(gradients_ok), "path_enumeration_max_abs_error": error}
