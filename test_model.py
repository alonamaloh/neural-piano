"""Checks for model.py. Run: python3 test_model.py"""

import math
import time

import torch

from midi_features import N_FEATURES
from model import DualSoftmaxHead, PianoNet, linear_scan, mol_nll, mol_sample, to_int16_index


def sequential_scan(log_a, b, h0):
    a, h, out = torch.exp(log_a), h0, []
    for t in range(b.shape[1]):
        h = a[:, t] * h + b[:, t]
        out.append(h)
    return torch.stack(out, dim=1)


def rand_scan_inputs(B, T, N, dtype=torch.float64):
    log_mag = -torch.rand(B, T, N, dtype=dtype) * 0.2
    log_mag[..., 0] = -50.0                            # a gate that fully resets
    log_mag[..., 1] = -1e-6                            # a gate that almost never forgets
    log_a = torch.complex(log_mag, torch.rand(B, T, N, dtype=dtype) * 3.0)
    b = torch.complex(torch.randn(B, T, N, dtype=dtype), torch.randn(B, T, N, dtype=dtype))
    h0 = torch.complex(torch.randn(B, N, dtype=dtype), torch.randn(B, N, dtype=dtype))
    return log_a, b, h0


def test_scan():
    torch.manual_seed(0)
    for T in (1, 63, 64, 65, 1000, 64 * 64 + 7):     # last one recurses twice
        log_a, b, h0 = (t.requires_grad_() for t in rand_scan_inputs(2, T, 5))
        h1 = linear_scan(log_a, b, h0)
        h2 = sequential_scan(log_a, b, h0)
        err = ((h1 - h2).abs().max() / h2.abs().max()).item()
        w = torch.randn_like(h1.real)
        g1 = torch.autograd.grad((h1.real * w).sum() + h1.imag.sum(), (log_a, b, h0))
        g2 = torch.autograd.grad((h2.real * w).sum() + h2.imag.sum(), (log_a, b, h0))
        gerr = max(((x - y).abs().max() / y.abs().max()).item() for x, y in zip(g1, g2))
        print(f"scan T={T:5d}: relative value err {err:.1e}, relative grad err {gerr:.1e}")
        assert err < 1e-12 and gerr < 1e-12


def test_step_matches_forward():
    torch.manual_seed(0)
    net = PianoNet(C=32, N=96, H=48, n_blocks=3).double()
    # Pitch must actually be learnable through log_pitch.
    for blk in net.blocks:
        blk.log_pitch.data += 0.01 * torch.randn_like(blk.log_pitch)
    # Make the zero-initialised branches active so the test means something.
    for p in net.parameters():
        p.data += 0.05 * torch.randn_like(p)
    B, T = 2, 150
    audio = 0.3 * torch.randn(B, T, dtype=torch.float64)
    midi = torch.rand(B, T, N_FEATURES, dtype=torch.float64)
    states = [s.to(torch.complex128) for s in net.initial_state(B, "cpu")]
    p_full, s_full = net(audio, midi, states)  # hidden vectors
    s = states
    steps = []
    for t in range(T):
        p, s = net.step(audio[:, t], midi[:, t], s)
        steps.append(p)
    err = (torch.stack(steps, 1) - p_full).abs().max().item()
    serr = max((a - b).abs().max().item() for a, b in zip(s, s_full))
    print(f"step vs forward: output err {err:.1e}, state err {serr:.1e}")
    assert err < 1e-9 and serr < 1e-9


def test_mixture():
    torch.manual_seed(0)
    params = torch.randn(4096, 30)
    x = mol_sample(params)
    nll = mol_nll(params, x)
    assert torch.isfinite(nll).all()
    # A sharp single logistic at 0.25 should give a tiny loss there.
    p = torch.full((1, 30), -20.0)
    p[0, 0] = 20.0                         # logit
    p[0, 10] = 0.2554128119                # atanh(0.25)
    p[0, 20] = -12.0                       # tiny scale
    # Smallest scale e^-12 vs bin width 2^-15: the bin spans about +-2.48 scales.
    r = torch.tensor(0.5 / 32768 * math.exp(12.0), dtype=torch.float64)
    expected = -torch.log(torch.sigmoid(r) - torch.sigmoid(-r))
    got = mol_nll(p, torch.tensor([0.25])).item()
    print(f"mixture: sharp nll {got:.4f} nats (expected {expected.item():.4f})")
    assert abs(got - expected.item()) < 1e-3


def test_dual_softmax():
    torch.manual_seed(0)
    head = DualSoftmaxHead(16).double()
    h = torch.randn(3, 16, dtype=torch.float64)
    # Probabilities of all 65536 values must sum to 1.
    lc = torch.log_softmax(head.coarse_logits(h), -1)                  # [3, 256]
    c = torch.arange(256).expand(3, 256)
    lf = torch.log_softmax(head.fine_logits(h[:, None].expand(3, 256, 16), c), -1)  # [3, 256, 256]
    logp = (lc[..., None] + lf).flatten(1)                             # [3, 65536]
    total = logp.exp().sum(-1)
    # nll must match that table, including the extremes.
    x = torch.tensor([-1.0, 12345 / 32768, 32767 / 32768], dtype=torch.float64)
    ref = -logp[torch.arange(3), to_int16_index(x)]
    err = (head.nll(h, x) - ref).abs().max().item()
    s = head.sample(h)
    print(f"dual softmax: total prob {total.min().item():.12f}..{total.max().item():.12f}, nll err {err:.1e}")
    # The head computes logits in float32 on purpose, so allow float32 rounding.
    assert (total - 1).abs().max() < 1e-6 and err < 1e-6 and s.min() >= -1 and s.max() < 1


def benchmark():
    if not torch.cuda.is_available():
        return
    dev = "cuda"
    for B, T, ckpt in ((4, 16000, False), (16, 16000, True)):
        net = PianoNet(checkpoint=ckpt).to(dev)
        audio = torch.round(torch.randn(B, T, device=dev) * 0.1 * 32768).clamp(-32768, 32767) / 32768
        midi = torch.rand(B, T, N_FEATURES, device=dev)
        torch.cuda.reset_peak_memory_stats()
        for i in range(3):
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, _ = net(audio[:, :-1], midi[:, 1:])
                loss = net.head.nll(hidden, audio[:, 1:]).mean()
            loss.backward()
            torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"train step B={B} T={T} checkpoint={ckpt}: {dt:.2f}s "
              f"({B * T / dt / 1e3:.0f}k samples/s), "
              f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        del net, hidden, loss
        torch.cuda.empty_cache()
    print(f"params: {sum(p.numel() for p in PianoNet().parameters()):,}")


if __name__ == "__main__":
    test_scan()
    test_step_matches_forward()
    test_mixture()
    test_dual_softmax()
    benchmark()
    print("all tests passed")
