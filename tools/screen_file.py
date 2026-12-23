"""Makes `screen.proj`, the file for the output head's first stage in fewer dims (src/model.zig `LowScreen`), from a pack
and the output head's inputs. Needs numpy and MLX.

    screen_file.py PACK.gguf X.npy OUT [--dims 768] [--weight 0.02]

PACK is the file (or the shard) with `output.weight`. X.npy holds the head's inputs, f32 [rows, dim], from the kind of
text the engine writes: 25,000 rows of 2,048 values are enough. The last tenth is kept out of the fit and measured.

With C the covariance of the inputs and w an id's weight, the projection keeps the dims that carry the most of
sum_i w_i (W_i x)^2. w is the id's mean probability in the inputs at temperature 2.5, mixed with `--weight` of a flat one,
so that ids which never come up do not steer it."""
import argparse
import struct
import sys
import zlib

import numpy as np

import draft_head

BLOCK = 64      # weights that share a scale (kernels/mx_coarse.h)


def quantize(a, rounds=12):
    """Rows at 2 bits: levels 0 to 3 (value scale * (level - 1.5)) and the scales as f16, by least squares."""
    levels, scales = np.empty(a.shape, np.uint8), np.empty((len(a), a.shape[1] // BLOCK), np.float16)
    for s in range(0, a.shape[1], BLOCK):
        b = a[:, s:s + BLOCK]
        d = np.sqrt((b * b).mean(1, keepdims=True)) + 1e-20
        for _ in range(rounds):
            q = np.clip(np.rint(b / d + 1.5), 0, 3) - 1.5
            d = (b * q).sum(1, keepdims=True) / (q * q).sum(1, keepdims=True)
        scales[:, s // BLOCK] = d[:, 0]
        d = np.maximum(scales[:, s // BLOCK, None].astype(np.float32), 1e-20)
        levels[:, s:s + BLOCK] = np.clip(np.rint(b / d + 1.5), 0, 3)
    return levels, scales


def values(levels, scales):
    return (levels.astype(np.float32) - 1.5) * np.repeat(scales.astype(np.float32), BLOCK, 1)


def packed(levels, scales):
    """kernels/mx_coarse.h: 32 rows a group; a step is their scales, then row after row 64 two's complement values."""
    n, k = levels.shape
    v = (levels ^ 2).reshape(n // 32, 32, k // BLOCK, 16, 4)
    ints = v[..., 0] | v[..., 1] << 2 | v[..., 2] << 4 | v[..., 3] << 6
    heads = scales.reshape(n // 32, 32, -1).transpose(0, 2, 1).copy().view(np.uint8)
    return np.concatenate([heads, ints.transpose(0, 2, 1, 3).reshape(n // 32, k // BLOCK, 512)], 2).tobytes()


def bf16(a):
    u = a.astype(np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def widened(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def fit(w, x, dims, flat):
    n, dim = w.shape
    mean = x.mean(0)
    c = np.cov(x.T, bias=True)
    root = np.linalg.cholesky(c + 1e-4 * np.trace(c) / dim * np.eye(dim)).astype(np.float32)
    often, some = np.zeros(n), x[::max(1, len(x) // 2000)]
    for i in range(0, len(some), 256):
        p = some[i:i + 256] @ w.T
        p = np.exp((p - p.max(1, keepdims=True)) / 2.5)
        often += (p / p.sum(1, keepdims=True)).sum(0)
    weight = (often / len(some) * n * (1 - flat) + flat).astype(np.float32)
    gram = (w * weight[:, None]).T @ w / n
    u = np.linalg.eigh(root.T @ gram @ root)[1][:, ::-1][:, :dims]
    down = bf16((np.linalg.inv(root).T @ u).T.copy())
    levels, scales = quantize(w @ (root @ u))
    bias = (w @ mean - values(levels, scales) @ (widened(down) @ mean)).astype(np.float32)
    return down, bias, levels, scales


def lost(w, x, down, bias, rows, keep=2048):
    """The mean share of the probability at top-p 0.95, top-k 20 that the first stage's best `keep` ids miss."""
    out = []
    for i in range(0, len(x), 256):
        exact, near = x[i:i + 256] @ w.T, x[i:i + 256] @ widened(down).T @ rows.T + bias
        for e, a in zip(exact, near):
            top = np.argpartition(-e, 20)[:20]
            top = top[np.argsort(-e[top])]
            p = np.exp(e - e[top[0]])
            total, p = p.sum(), p[top]
            p = p * (np.cumsum(p) - p < 0.95 * total)
            out.append((p * (a[top] < np.partition(a, -keep)[-keep])).sum() / p.sum())
    return float(np.mean(out)), float(np.mean(np.array(out) > 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pack'), ap.add_argument('inputs'), ap.add_argument('out')
    ap.add_argument('--dims', type=int, default=768)
    ap.add_argument('--weight', type=float, default=0.02)
    o = ap.parse_args()
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    pack = draft_head.Pack(o.pack)
    w = np.array(pack.array('output.weight'))
    x = np.load(o.inputs).astype(np.float32)
    if o.dims % BLOCK or not 0 < o.dims <= w.shape[1] or len(w) % 32 or x.shape[1:] != w.shape[1:]:
        sys.exit(f'--dims a multiple of {BLOCK}, up to the head\'s {w.shape[1]}; its rows in groups of 32; inputs of its width')
    held = max(1, len(x) // 10)
    down, bias, levels, scales = fit(w, x[:-held], o.dims, o.weight)
    mass, rows = lost(w, x[-held:][:3000], down, bias, values(levels, scales))
    print(f'{o.dims} dims: the best 2,048 ids miss {mass:.1e} of the probability on the rows kept out ({rows:.2%} of them miss any)')
    with open(o.out, 'wb') as f:
        f.write(struct.pack('<4s3I', b'OMXS', o.dims, zlib.crc32(pack.raw('output.weight', 1 << 20)), 0) + down.tobytes() + bias.tobytes() + packed(levels, scales))


if __name__ == '__main__':
    main()
