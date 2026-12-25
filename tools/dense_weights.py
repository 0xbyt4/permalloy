"""Writes the dense weights of a Qwen4-35B-A3B pack again at 4.3 bits, rounded to the inputs that they meet, for PERMALLOY_WEIGHTS. Needs numpy.
docs/DENSE_WEIGHTS.md tells the steps and what the result costs.

  inputs  asks a running permalloy-bench (PERMALLOY_INPUTDUMP) for the inputs over texts of 1025 ids
  round   writes the file off the dump

An error of a weight is carried on to the weights of its row that are not rounded yet, so that the output over the real inputs moves least (GPTQ).
Two orders matter more than the bits: the heaviest inputs are rounded first, and the channels inside the hyper-connection and the shared expert,
whose order is free, are sorted by weight, so that a scale of 32 weights does not span channels a hundred times apart."""
import argparse
import json
import math
import os
import struct
import sys
import time
import urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from draft_head import Pack, q6_k

LAYERS, LOW = 40, 256
ROWS, WARM = 256, 1                            # rows of a text in the dump (every 4th of 1024); records of the engine's own warm-up come first
DUMP, FILE = 0x31504e49, 0x3154574f
F32, Q4_K, Q5_K, Q6_K, Q8_0, BF16, I4S = 0, 12, 13, 14, 8, 30, 42
SIZES = {F32: (1, 4), Q5_K: (256, 176), Q6_K: (256, 210), Q8_0: (32, 34), BF16: (1, 2)}
SMALL = ('attn_k.', 'attn_v.', 'indexer', 'ffn_gate_inp.', 'ple_key', 'ple_value')      # to q8_0: 16 bits in the pack
STARTS = np.linspace(.6, 1.05, 8)


def halves(b):
    return b.copy().view(np.float16).astype(np.float32)


def bf16(b):
    return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def q8_0(b):
    return b[:, 2:].view(np.int8).astype(np.float32) * halves(b[:, :2])


def q5_k(b):
    d, s, h, q = halves(b[:, :4]), b[:, 4:16], b[:, 16:48], b[:, 48:].reshape(-1, 4, 32)
    scale = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], 1)
    least = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
    high = np.stack([(h >> i) & 1 for i in range(8)], 1)
    q = np.stack([q & 15, q >> 4], 2).reshape(-1, 8, 32) | (high << 4)
    return q * (d[:, :1] * scale)[:, :, None] - (d[:, 1:] * least)[:, :, None]


def values(pack, name):
    dims, ty, at, _ = pack.tensors[name]
    block, size = SIZES[ty]
    b = np.memmap(pack.path, np.uint8, 'r', at, math.prod(dims) // block * size)
    b = np.asarray(b if ty in (F32, BF16) else b.reshape(-1, size))
    a = {F32: lambda b: b.view(np.float32), BF16: bf16, Q8_0: q8_0, Q5_K: q5_k, Q6_K: q6_k}[ty](b)
    return np.ascontiguousarray(a, np.float32).reshape(dims[::-1])


def fit(x, weight):
    """The scale of each row of x for integers from -8 to 7."""
    m = -x[np.arange(len(x)), np.abs(x).argmax(1)]
    m = np.where(np.abs(m) < 1e-12, 1e-12, m)
    least, scale = np.full(len(x), np.inf, np.float32), m / 8
    for f in STARTS:
        t = m * f / 8
        for _ in range(2):
            q = np.clip(np.rint(x / t[:, None]), -8, 7)
            d = (q * q * weight).sum(1)
            t = np.where(d > 0, (q * x * weight).sum(1) / (d + 1e-30), t)
            t = np.where(np.abs(t) < 1e-12, 1e-12, t)
        e = ((x - np.clip(np.rint(x / t[:, None]), -8, 7) * t[:, None]) ** 2 * weight).sum(1)
        better = e < least
        least, scale = np.where(better, e, least), np.where(better, t, scale)
    return scale


def rounded(W, X, damp):
    """W (rows, K) as i4s for the inputs X (places, K): the bytes, and the values that they stand for."""
    N, K = W.shape
    H = X.T @ X / len(X)
    groups = np.diag(H).reshape(-1, 32)
    p = np.concatenate([g * 32 + np.argsort(-groups[g], kind='stable') for g in np.argsort(-groups.max(1), kind='stable')])
    H = H[np.ix_(p, p)]
    H[np.diag_indices(K)] += damp * np.trace(H) / K
    V = np.linalg.cholesky(H[::-1, ::-1])[::-1, ::-1]           # H = V V^T with V upper: an error at a place moves on along its row of V
    dg = np.diag(V).copy()
    A, S, I = W[:, p], np.zeros((N, K // 32), np.int8), np.zeros((N, K), np.int8)
    todo = A.copy()
    top = np.abs(W).reshape(N, -1, 8 * 32).max(2) / 7.5
    d = np.maximum((np.maximum(top * 1.05, 1e-9) / 127).astype(np.float16).astype(np.float32), 6e-8)
    for a in range(0, K, 32):
        g, end = p[a] // 32, a + 32
        u = np.rint(fit(todo[:, a:end], dg[a:end] ** 2) / d[:, g // 8]).clip(-127, 127)
        S[:, g] = u = np.where(u == 0, 1, u)
        s, w, E = u * d[:, g // 8], todo[:, a:end].copy(), np.zeros((N, 32), np.float32)
        for j in range(32):
            q = np.clip(np.rint(w[:, j] / s), -8, 7)
            I[:, p[a + j]], E[:, j] = q, q * s - A[:, a + j]
            w[:, j + 1:] -= np.outer(E[:, j], V[a + j, a + j + 1:end] / dg[a + j + 1:end])
        todo[:, end:] -= E @ (V[a:end, end:] / dg[end:])
    out = np.zeros((N, K // 256, 138), np.uint8)
    out[:, :, :2] = d.astype(np.float16)[:, :, None].view(np.uint8)
    out[:, :, 2:10] = S.reshape(N, -1, 8).view(np.uint8)
    n = (I.view(np.uint8) & 15).reshape(N, -1, 128, 2)
    out[:, :, 10:] = n[..., 0] | (n[..., 1] << 4)
    return out, (I.reshape(N, -1, 32) * (S * np.repeat(d, 8, 1))[:, :, None]).reshape(N, K)


def to_q8_0(W):
    W = W.reshape(-1, 32)
    d = np.abs(W).max(1) / 127
    out = np.zeros((len(W), 34), np.uint8)
    out[:, :2] = d.astype(np.float16)[:, None].view(np.uint8)
    out[:, 2:] = np.rint(W / np.where(d > 0, d, 1)[:, None]).clip(-127, 127).astype(np.int8).view(np.uint8)
    return out


class Inputs:
    """The dump: (layer, name of the weight that read them) -> places by width. 'low' is what the hyper-connection's `up` reads."""
    def __init__(self, path):
        self.b, self.at = np.memmap(path, np.uint8, 'r'), {}
        at, layer, part = 0, -1, ''
        while at < len(self.b):
            magic, rows, width, n = map(int, self.b[at:at + 16].view(np.uint32))
            if magic != DUMP:
                raise SystemExit(f'{path}: no record at {at}')
            name = bytes(self.b[at + 16:at + 16 + n]).decode().removesuffix('.weight')
            at += 16 + n
            if name.startswith('hc_attn_down'):
                layer, part = (layer + 1) % (LAYERS + 1), 'attn'        # the last one is the output's own read
            elif name.startswith('hc_ffn_down'):
                part = 'ffn'
            self.at.setdefault((layer, f'low_{part}' if name == 'hc_tile' else name), []).append((at, rows, width))
            at += rows * width * 2

    def read(self, layer, name):
        return np.concatenate([np.frombuffer(self.b[a:a + n * w * 2], np.float16).reshape(n, w) for a, n, w in self.at[layer, name][WARM:]]).astype(np.float32)


def by_weight(X):
    return np.argsort(-np.square(X).mean(0), kind='stable')


def dense(pack, inputs, layer, shared_expert):
    """(name, W, the inputs, the damping) of every dense weight of a layer that is worth it."""
    b = f'blk.{layer}.'
    for part in ('attn', 'ffn'):
        low = inputs.read(layer, f'low_{part}')[:, :LOW]
        p = by_weight(low)
        down = values(pack, f'{b}hc_{part}_down_inject.weight')
        yield f'{b}hc_{part}_up.weight', values(pack, f'{b}hc_{part}_up.weight')[:, p], low[:, p], .003
        yield f'{b}hc_{part}_down_inject.weight', np.concatenate([down[p], down[LOW:]]), inputs.read(layer, f'hc_{part}_down_inject'), .2
    if shared_expert:
        X, inner = inputs.read(layer, 'ffn_gate_inp'), inputs.read(layer, 'ffn_down_shexp')
        p = by_weight(inner)
        for leaf in ('gate', 'up'):
            yield f'{b}ffn_{leaf}_shexp.weight', values(pack, f'{b}ffn_{leaf}_shexp.weight')[p], X, .02
        yield f'{b}ffn_down_shexp.weight', values(pack, f'{b}ffn_down_shexp.weight')[:, p], inner[:, p], .02
    for leaf in ('ssm_out', 'attn_q', 'attn_output', 'attn_qkv_gate'):
        name = f'{b}{leaf}.weight'
        # The pack's own 4 bits stay: as many bytes, and nothing is lost.
        if name in pack.tensors and pack.tensors[name][1] in (Q5_K, Q6_K):
            yield name, values(pack, name), inputs.read(layer, leaf), .02


def do_round(a):
    pack, inputs, out, t0 = Pack(a.pack), Inputs(a.dump), [], time.time()
    for layer in range(LAYERS):
        for name, W, X, damp in dense(pack, inputs, layer, a.shared_expert):
            data, Q = rounded(W, X, damp)
            Y = X[::7]
            print(f'{name} error {np.linalg.norm((Q - W) @ Y.T) / np.linalg.norm(W @ Y.T):.4f}  {time.time() - t0:.0f} s', flush=True)
            out.append((name, I4S, data.tobytes()))
    for name, (dims, ty, *_) in pack.tensors.items():
        if len(dims) == 2 and ty in (F32, BF16) and name.endswith('.weight') and name.startswith('blk.') and int(name.split('.')[1]) < LAYERS and any(s in name for s in SMALL):
            out.append((name, Q8_0, to_q8_0(values(pack, name)).tobytes()))
    with open(a.out, 'wb') as f:
        f.write(struct.pack('<II', FILE, len(out)))
        for name, ty, data in out:
            f.write(struct.pack('<IIQ', len(name), ty, len(data)) + name.encode() + data)
    print(f'{a.out}: {len(out)} weights, {os.path.getsize(a.out) / 1e6:.0f} MB')


def do_inputs(a):
    for ids in json.load(open(a.texts)):
        if len(ids) != 1025:
            raise SystemExit('a text must have 1025 ids: one chunk of 1024, and one more')
        body = json.dumps({'prompt': ids, 'n_predict': 1, 'temperature': 0.0, 'cache_prompt': False}).encode()
        urllib.request.urlopen(urllib.request.Request(a.url + '/completion', body, {'Content-Type': 'application/json'}), timeout=300).read()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    q = s.add_parser('inputs')
    q.add_argument('texts', help='JSON: a list of lists of 1025 ids')
    q.add_argument('--url', default='http://127.0.0.1:8080')
    q = s.add_parser('round')
    q.add_argument('pack')
    q.add_argument('dump')
    q.add_argument('out')
    q.add_argument('--shared-expert', action='store_true', help='the shared expert too: little time for its cost')
    a = p.parse_args()
    {'inputs': do_inputs, 'round': do_round}[a.cmd](a)


if __name__ == '__main__':
    main()
