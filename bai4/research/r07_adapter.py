"""Residual MFCC adapters and cross-speaker supervised contrastive training."""

from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DIM = 39
POOLED = 4 * DIM
ARCHITECTURES = ("A1", "A2", "A3")
ADAPTER_PARAMETERS = {"A0": 0, "A1": 1560, "A2": 5095, "A3": 15079}
ALPHA = .25
LEARNING_RATE = .002
TEMPERATURE = .12
CONTRAST_WEIGHT = .5
RESIDUAL_WEIGHT = .1
SPEAKER_NEGATIVE = 2.
CONFUSION_NEGATIVE = 1.5


def frames_mask(x, lengths):
    return torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]


class Adapter(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.architecture = architecture
        self.residual = {
            "A0": nn.Identity,
            "A1": lambda: nn.Linear(DIM, DIM),
            "A2": lambda: nn.Sequential(nn.Linear(DIM, 64), nn.GELU(), nn.Linear(64, DIM)),
            "A3": lambda: nn.Sequential(nn.Conv1d(DIM, 64, 3, padding=1), nn.GELU(),
                                         nn.Conv1d(64, DIM, 3, padding=1)),
        }[architecture]()
        if architecture != "A0":
            last = self.residual[-1] if isinstance(self.residual, nn.Sequential) else self.residual
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        if sum(p.numel() for p in self.parameters()) != ADAPTER_PARAMETERS[architecture]:
            raise ValueError("Unexpected MFCC adapter size.")

    def forward(self, x, lengths):
        if self.architecture == "A0":
            return x
        valid = frames_mask(x, lengths)[..., None]
        if self.architecture == "A3":
            # Mask hidden frames before the second convolution as well. Otherwise the
            # last real frame sees different context when grouped with longer WAVs.
            channels = valid.transpose(1, 2)
            hidden = self.residual[1](self.residual[0]((x * valid).transpose(1, 2)))
            delta = self.residual[2](hidden * channels).transpose(1, 2)
        else:
            delta = self.residual(x)
        return (x + ALPHA * delta) * valid


def pool(x, lengths):
    valid = frames_mask(x, lengths)
    time = torch.arange(x.shape[1], device=x.device)
    region = torch.div(3 * time[None], lengths[:, None], rounding_mode="floor")
    regions = ((region[..., None] == torch.arange(3, device=x.device)) & valid[..., None]).to(x.dtype)
    means = (regions.transpose(1, 2) @ x) / regions.sum(1).clamp_min(1)[..., None]
    n = lengths[:, None]
    mean = (x * valid[..., None]).sum(1) / n
    variance = ((x - mean[:, None]).square() * valid[..., None]).sum(1) / n
    return torch.cat((means.flatten(1), (variance + 1e-6).sqrt()), dim=1)


class Learner(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.adapter = Adapter(architecture)
        self.classifier = nn.Linear(POOLED, 52)
        self.utterance = nn.Sequential(nn.Linear(POOLED, 64), nn.GELU(), nn.Linear(64, 32))
        self.state = nn.Linear(DIM, 32)


def batches(words, speakers, seed):
    """Every original occurs once per epoch in a full word-by-speaker block."""
    people, labels = np.unique(speakers), np.unique(words)
    lookup = np.full((len(people), 52), -1, dtype=int)
    lookup[np.searchsorted(people, speakers), words] = np.arange(len(words))
    if len(words) != len(people) * 52 or lookup.min() < 0 or len(labels) != 52:
        raise ValueError("R07 requires exactly one original per speaker and word.")
    if len(people) < 4 or len(people) % 4:
        raise ValueError("Expected training speakers divisible into blocks of four.")
    rng = np.random.default_rng(seed)
    for chunk in rng.permutation(len(people)).reshape(-1, 4):
        for keys in np.array_split(rng.permutation(labels), 7):
            yield lookup[np.ix_(chunk, keys)].ravel()


def contrastive(embedding, word, speaker, phase, graph):
    """Only different speakers can be positive; other states of a word are ignored."""
    same_word = word[:, None] == word[None]
    same_speaker = speaker[:, None] == speaker[None]
    positives = same_word & ~same_speaker
    if phase is not None:
        positives = positives & (phase[:, None] == phase[None])
    negatives = ~same_word
    same_speaker_hard = negatives & same_speaker
    confusion_hard = negatives & graph[word[:, None], word[None]].gt(0)
    normalized = F.normalize(embedding, dim=1)
    scores = normalized @ normalized.T / TEMPERATURE
    weighted = scores + same_speaker_hard * np.log(SPEAKER_NEGATIVE) + confusion_hard * np.log(CONFUSION_NEGATIVE)
    normalizer = weighted.masked_fill(~(positives | negatives), -torch.inf).logsumexp(dim=1)
    n_positive = positives.sum(1)
    eligible = n_positive > 0
    loss = normalizer[eligible] - ((scores * positives).sum(1) / n_positive.clamp_min(1))[eligible]
    counts = torch.stack((positives.sum(), (negatives & ~same_speaker).sum(),
                          same_speaker_hard.sum(), confusion_hard.sum(), eligible.sum()))
    return loss.sum() / eligible.sum().clamp_min(1), counts


def state_loss(net, z, weights, word, speaker, graph):
    mass = weights.sum(1)
    valid = mass >= 1.
    grouped = (weights.transpose(1, 2) @ z) / mass.clamp_min(1)[..., None]
    phase = torch.arange(weights.shape[2], device=z.device).expand_as(mass)
    return contrastive(net.state(grouped[valid]), word[:, None].expand_as(mass)[valid],
                       speaker[:, None].expand_as(mass)[valid], phase[valid], graph)


def train(samples, hard, soft, graph, architecture, mode, epochs, seed):
    torch.manual_seed(seed)
    net = Learner(architecture).to(samples.x.device)
    optim = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    speaker = torch.as_tensor(np.unique(samples.speaker, return_inverse=True)[1], device=samples.x.device)
    word = samples.truth.cpu().numpy()
    # The random word head and speaker blocks are seeded independently of architecture.
    torch.manual_seed(seed + 1)
    net.classifier.reset_parameters()
    history = []
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        losses = torch.zeros(3, device=samples.x.device)
        pairs = torch.zeros((2, 5), dtype=torch.long, device=samples.x.device)
        steps = 0
        for rows in batches(word, samples.speaker, [seed, epoch]):
            x, length, y = samples.batch(rows)
            z = net.adapter(x, length)
            pooled = pool(z, length)
            ce = F.cross_entropy(net.classifier(pooled), y)
            contrast = torch.zeros((), device=x.device)
            if mode in ("C1", "C4"):
                loss, counts = contrastive(net.utterance(pooled), y, speaker[rows], None, graph)
                contrast = contrast + loss
                pairs[0] += counts
            if mode in ("C2", "C3", "C4"):
                weight = hard if mode == "C2" else soft
                loss, counts = state_loss(net, z, weight[rows, :x.shape[1]], y, speaker[rows], graph)
                contrast = contrast + loss
                pairs[1] += counts
            if mode == "C4":
                contrast = contrast / 2
            drift = (z - x).square().sum() / (length.sum() * DIM)
            loss = ce + CONTRAST_WEIGHT * contrast + RESIDUAL_WEIGHT * drift
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            losses += torch.stack((ce.detach(), contrast.detach(), drift.detach()))
            steps += 1
        ce, contrast, drift = (losses / steps).tolist()
        history.append({"epoch": epoch, "ce": ce, "contrast": contrast, "drift": drift, "steps": steps,
                        "utterance_pairs": pairs[0].tolist(), "state_pairs": pairs[1].tolist()})
    return net.eval().requires_grad_(False), history, perf_counter() - start


@torch.inference_mode()
def transform(adapter, samples, classify=None):
    sequences, embeddings, prediction = [], [], []
    drift, count = 0., 0
    for first in range(0, len(samples.sizes), 32):
        rows = slice(first, first + 32)
        x, length, _ = samples.batch(rows)
        z = adapter(x, length)
        out = z.cpu().numpy()
        sequences.extend(row[:size].astype(np.float64) for row, size in zip(out, samples.sizes[rows], strict=True))
        stats = pool(z, length)
        embeddings.append(stats.cpu().numpy())
        if classify is not None:
            prediction.extend(classify(stats).argmax(1).tolist())
        drift += (z - x).double().square().sum().item()
        count += int(samples.sizes[rows].sum()) * DIM
    if not np.isfinite(drift):
        raise ValueError("Adapter produced a non-finite feature.")
    return sequences, np.concatenate(embeddings), np.asarray(prediction), float(np.sqrt(drift / count))
