"""Fused CUDA implementation of the PyTorch log Forward autograd operator."""

import torch
import triton
import triton.language as tl


@triton.jit
def _logadd(a, b):
    high = tl.maximum(a, b)
    low = tl.minimum(a, b)
    return high + tl.log(1.0 + tl.exp(low - high))


@triton.jit
def _adjacent(value, OFFSET: tl.constexpr, BLOCK: tl.constexpr):
    positions = tl.arange(0, BLOCK)
    take = positions[:, None] + OFFSET == positions[None, :]
    return tl.sum(tl.where(take, value[None, :], 0.), axis=1)


@triton.jit
def _forward(emission, lengths, stay, step, valid, alphas, output,
             TIME, BANK_WORDS: tl.constexpr, WORDS: tl.constexpr,
             STATES: tl.constexpr, BLOCK: tl.constexpr, SAVE: tl.constexpr):
    row = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    word = row % WORDS
    sample = row // BANK_WORDS
    actual = tl.load(lengths + sample)
    enabled = tl.load(valid + word * STATES + s, s < STATES, other=0)
    l_stay = tl.load(stay + word * STATES + s, enabled, other=-1e12)
    prev = tl.maximum(s - 1, 0)
    l_prev_step = tl.load(step + word * STATES + prev, enabled & (s > 0), other=-1e12)
    base = (sample * TIME * BANK_WORDS + row % BANK_WORDS) * STATES + s
    stride = BANK_WORDS * STATES
    first = tl.load(emission + base, enabled, other=0.)
    alpha = tl.where(s == 0, first, -1e12)
    if SAVE:
        tl.store(alphas + base, alpha, s < STATES)
    for t in range(1, actual):
        logp = tl.load(emission + base + t * stride, enabled, other=0.)
        from_prev = _adjacent(alpha, -1, BLOCK) + l_prev_step
        alpha = tl.where(enabled, logp + _logadd(alpha + l_stay, from_prev), -1e12)
        if SAVE:
            tl.store(alphas + base + t * stride, alpha, s < STATES)
    largest = tl.max(alpha, axis=0)
    total = largest + tl.log(tl.sum(tl.exp(alpha - largest), axis=0))
    tl.store(output + row, total)


@triton.jit
def _backward(lengths, stay, step, valid, alphas, upstream,
              grad_emission, grad_stay, grad_step,
              TIME, BANK_WORDS: tl.constexpr, WORDS: tl.constexpr,
              STATES: tl.constexpr, BLOCK: tl.constexpr, TRANSITIONS: tl.constexpr):
    row = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    word = row % WORDS
    sample = row // BANK_WORDS
    actual = tl.load(lengths + sample)
    enabled = tl.load(valid + word * STATES + s, s < STATES, other=0)
    l_stay = tl.load(stay + word * STATES + s, enabled, other=-1e12)
    l_step = tl.load(step + word * STATES + s, enabled, other=-1e12)
    prev = tl.maximum(s - 1, 0)
    l_prev_step = tl.load(step + word * STATES + prev, enabled & (s > 0), other=-1e12)
    base = (sample * TIME * BANK_WORDS + row % BANK_WORDS) * STATES + s
    stride = BANK_WORDS * STATES
    weight = tl.load(upstream + row)
    last = tl.load(alphas + base + (actual - 1) * stride, enabled, other=-1e12)
    normalized = tl.exp(last - tl.max(last, axis=0))
    gradient = weight * normalized / tl.sum(normalized, axis=0)
    tl.store(grad_emission + base + (actual - 1) * stride, gradient, enabled)
    count_stay = tl.full((BLOCK,), 0., tl.float32)
    count_step = tl.full((BLOCK,), 0., tl.float32)
    for hop in range(1, actual):
        t = actual - 1 - hop
        alpha = tl.load(alphas + base + t * stride, enabled, other=-1e12)
        delta = alpha + l_stay - (_adjacent(alpha, -1, BLOCK) + l_prev_step)
        ratio = tl.exp(-tl.abs(delta))
        same = gradient * tl.where(delta >= 0, 1., ratio) / (1. + ratio)
        advancing = gradient * tl.where(delta >= 0, ratio, 1.) / (1. + ratio)
        incoming = tl.where(l_step > -1e11, _adjacent(advancing, 1, BLOCK), 0.)
        if TRANSITIONS:
            count_stay += same
            count_step += incoming
        gradient = same + incoming
        tl.store(grad_emission + base + t * stride, gradient, enabled)
    if TRANSITIONS:
        tl.store(grad_stay + row * STATES + s, count_stay, s < STATES)
        tl.store(grad_step + row * STATES + s, count_step, s < STATES)


class _FusedForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, emission, lengths, stay, step, valid, save_gradient):
        emission = emission.contiguous()
        batch, time, banks, words, states = emission.shape
        output = emission.new_empty((batch, banks, words))
        alphas = torch.empty_like(emission) if save_gradient else output
        _forward[(batch * banks * words,)](
            emission, lengths, stay, step, valid, alphas, output, time, banks * words,
            words, states, triton.next_power_of_2(states), save_gradient, num_warps=1,
        )
        if save_gradient:
            ctx.save_for_backward(emission, lengths, stay, step, valid, alphas, output)
        return output

    @staticmethod
    def backward(ctx, upstream):
        emission, lengths, stay, step, valid, alphas, output = ctx.saved_tensors
        batch, time, banks, words, states = emission.shape
        transitions = ctx.needs_input_grad[2] or ctx.needs_input_grad[3]
        gradient = torch.zeros_like(emission)
        temp_shape = (batch, banks, words, states)
        grad_stay = emission.new_empty(temp_shape) if transitions else output
        grad_step = emission.new_empty(temp_shape) if transitions else output
        _backward[(batch * banks * words,)](
            lengths, stay, step, valid, alphas, upstream.contiguous(),
            gradient, grad_stay, grad_step, time, banks * words, words, states,
            triton.next_power_of_2(states), transitions, num_warps=1,
        )
        return (gradient, None, grad_stay.sum(dim=(0,1)) if transitions else None,
                grad_step.sum(dim=(0,1)) if transitions else None, None, None)


def forward_cuda(emission, lengths, stay, step, valid):
    save_gradient = torch.is_grad_enabled() and (emission.requires_grad or stay.requires_grad or step.requires_grad)
    return _FusedForward.apply(emission, lengths, stay, step, valid, save_gradient)


def verify_cuda(reference):
    """Compare both backpropagation paths at small and typical batch sizes."""
    rng = torch.Generator(device="cuda").manual_seed(42)
    rows = []
    for shape in ((3,9,2,4,7), (16,97,1,52,16)):
        batch, time, banks, words, states = shape
        value = torch.randn(shape, device="cuda", generator=rng)*4 - 37
        sizes = torch.randint(2, states+1, (words,), device="cuda", generator=rng)
        lengths = torch.randint(3, time+1, (batch,), device="cuda", generator=rng)
        valid = torch.arange(states, device="cuda") < sizes[:,None]
        edge = torch.arange(states, device="cuda") < sizes[:,None]-1
        initial = torch.randn((words,states), device="cuda", generator=rng)
        upstream = torch.randn((batch,banks,words), device="cuda", generator=rng)
        paths = []
        for kernel in (reference, forward_cuda):
            emission = value.clone().requires_grad_()
            logits = initial.clone().requires_grad_()
            stay = torch.where(edge, torch.nn.functional.logsigmoid(logits), 0.)
            step = torch.where(edge, torch.nn.functional.logsigmoid(-logits), -1e12)
            forward = kernel(emission, lengths, stay, step, valid)
            paths.append((forward, *torch.autograd.grad(forward, (emission,logits), upstream)))
        errors = [float((a-b).detach().abs().max()) for a,b in zip(*paths, strict=True)]
        if not all(err < bound for err,bound in zip(errors, (.006, .003, .03), strict=True)):
            raise ValueError(f"Fused Forward scores or gradients diverged for {shape}: {errors}")
        rows.append({"shape": list(shape), "maximum_score_error": errors[0],
                     "maximum_emission_gradient_error": errors[1], "maximum_transition_gradient_error": errors[2]})
    return rows
