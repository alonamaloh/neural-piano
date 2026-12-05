"""Fused GPU scan for h[t] = a[t] * h[t-1] + b[t] (complex64, elementwise).

Three kernel launches per scan, all reading a and b straight from memory:
  1. every chunk of L steps runs from zero and stores only its end state and
     the product of its a's;
  2. one short pass carries the state across chunks;
  3. every chunk re-runs from its true incoming state and writes h.
The backward pass is the same scan run backwards in time with conj(a).

`linear_scan(log_a, b, h0)` has the same interface as model.linear_scan.
"""

import torch
import triton
import triton.language as tl

CHUNK = 64
BLOCK_N = 32


@triton.jit
def _chunk_kernel(A, Bv, H0, OUT, END_A, END_H, T, N, n_chunks,
                  L: tl.constexpr, WRITE_OUT: tl.constexpr, BLOCK: tl.constexpr):
    """A, Bv, OUT: float32 views [batch, T, N, 2]. H0: [batch, n_chunks, N, 2]
    (incoming state of each chunk; read only when WRITE_OUT). END_A, END_H:
    [batch, n_chunks, N, 2] (written only when not WRITE_OUT)."""
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    pn = tl.program_id(2)
    ch = pn * BLOCK + tl.arange(0, BLOCK)
    cmask = ch < N
    coff = ((pb * n_chunks + pc) * N + ch) * 2
    if WRITE_OUT:
        hr = tl.load(H0 + coff, mask=cmask, other=0.0)
        hi = tl.load(H0 + coff + 1, mask=cmask, other=0.0)
    else:
        hr = tl.zeros([BLOCK], dtype=tl.float32)
        hi = tl.zeros([BLOCK], dtype=tl.float32)
    pr = tl.full([BLOCK], 1.0, dtype=tl.float32)
    pi = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(L):
        t = pc * L + i
        m = cmask & (t < T)
        off = ((pb * T + t) * N + ch) * 2
        ar = tl.load(A + off, mask=m, other=1.0)
        ai = tl.load(A + off + 1, mask=m, other=0.0)
        br = tl.load(Bv + off, mask=m, other=0.0)
        bi = tl.load(Bv + off + 1, mask=m, other=0.0)
        hr, hi = ar * hr - ai * hi + br, ar * hi + ai * hr + bi
        if WRITE_OUT:
            tl.store(OUT + off, hr, mask=m)
            tl.store(OUT + off + 1, hi, mask=m)
        else:
            pr, pi = ar * pr - ai * pi, ar * pi + ai * pr
    if not WRITE_OUT:
        tl.store(END_A + coff, pr, mask=cmask)
        tl.store(END_A + coff + 1, pi, mask=cmask)
        tl.store(END_H + coff, hr, mask=cmask)
        tl.store(END_H + coff + 1, hi, mask=cmask)


def _run(a, b, h_in, n_chunks, L, write_out, out=None, end_a=None, end_h=None):
    batch, T, N = b.shape
    grid = (batch, n_chunks, triton.cdiv(N, BLOCK_N))
    rv = torch.view_as_real
    dummy = rv(b)  # placeholder for unused pointers
    _chunk_kernel[grid](
        rv(a), rv(b), rv(h_in) if h_in is not None else dummy,
        rv(out) if out is not None else dummy,
        rv(end_a) if end_a is not None else dummy,
        rv(end_h) if end_h is not None else dummy,
        T, N, n_chunks, L=L, WRITE_OUT=write_out, BLOCK=BLOCK_N, num_warps=1)


def scan_forward(a, b, h0):
    """a, b: complex64 [batch, T, N] contiguous; h0: complex64 [batch, N]."""
    batch, T, N = b.shape
    n = triton.cdiv(T, CHUNK)
    end_a = torch.empty(batch, n, N, dtype=b.dtype, device=b.device)
    end_h = torch.empty_like(end_a)
    _run(a, b, None, n, CHUNK, False, end_a=end_a, end_h=end_h)
    # Carry across chunks: one sequential pass of n steps, as a single "chunk".
    carried = torch.empty_like(end_a)
    _run(end_a, end_h, h0[:, None].contiguous(), 1, n, True, out=carried)
    h_in = torch.cat([h0[:, None], carried[:, :-1]], dim=1).contiguous()
    h = torch.empty_like(b)
    _run(a, b, h_in, n, CHUNK, True, out=h)
    return h


class _LinearScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, log_a, b, h0):
        a = torch.exp(log_a).contiguous()
        b = b.contiguous()
        h = scan_forward(a, b, h0.contiguous())
        ctx.save_for_backward(a, b, h)
        return h

    @staticmethod
    def backward(ctx, g):
        a, b, h = ctx.saved_tensors
        # lam[t] = g[t] + conj(a[t+1]) * lam[t+1], run as a forward scan in reversed time.
        a_next = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], dim=1).conj()
        lam = scan_forward(a_next.flip(1).contiguous(), g.flip(1).contiguous(),
                           torch.zeros_like(h[:, 0])).flip(1)
        grad_b = lam
        grad_log_a = (h - b).conj() * lam            # conj(a[t] h[t-1]) * lam[t]
        grad_h0 = a[:, 0].conj() * lam[:, 0]
        return grad_log_a, grad_b, grad_h0


def linear_scan(log_a, b, h0):
    return _LinearScan.apply(log_a, b, h0)
