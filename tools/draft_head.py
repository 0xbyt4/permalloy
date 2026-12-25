"""Trains the draft head (the MTP block) of a Qwen4-35B-A3B pack to the pack's own trunk, and writes the file that permalloy
loads from beside the pack. docs/DRAFT_HEAD.md tells the steps. `train` and `targets` need numpy and MLX; `texts` and
`streams` need Python alone."""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
import urllib.request

HC, DIM, LOW, EPS = 4, 2048, 256, 1e-6          # streams, their width, the hyper-connection's inner width
HEADS, GROUPS, HEAD_DIM, ROT = 16, 2, 256, 64   # attention: queries, keys, their width, the part that rotates
PICKS, THETA = 8, 10000000.0
TOP_P, TOP_K = 0.95, 20                         # the sampling the drafts are trained for
SHORTLIST = 32768                               # the ids the engine's head drafts over first
STREAM_MAGIC, HEAD_MAGIC = 0x31504453, 0x32545048
STREAM_TAIL = 4 + 64 * 8                        # an PERMALLOY_STREAMDUMP record's end: a float, 64 candidates
WARM_ROWS = 8192                                # the engine's own warm-up chunk, not a text
TYPES = {0: ('f32', 1, 4), 1: ('f16', 1, 2), 3: ('q4_1', 32, 20), 12: ('q4_k', 256, 144), 14: ('q6_k', 256, 210), 30: ('bf16', 1, 2)}
Q4_1, F16, I32 = 3, 1, 26
IDS_NAME, SPECIAL = 'draft_ids', 248044         # the shortlist's ids in the file; the first special token


# --- the pack ---------------------------------------------------------------------------------------------------------

class Pack:
    """The tensors of one GGUF file: name -> (dims, type id, offset, bytes). A shard's tensors are its own."""

    def __init__(self, path):
        self.path, self.tensors, self.meta = path, {}, {}
        with open(path, 'rb') as f:
            num = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
            text = lambda: f.read(num('Q')).decode()
            if f.read(4) != b'GGUF' or num('I') not in (2, 3):
                raise ValueError('not a GGUF file of version 2 or 3: ' + path)
            tensors, pairs = num('Q'), num('Q')
            plain = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

            def value(ty):
                if ty in plain:
                    return num(plain[ty])
                if ty == 8:
                    return text()
                if ty != 9:
                    raise ValueError(f'metadata of type {ty}')
                item, count = num('I'), num('Q')
                return [value(item) for _ in range(count)]
            for _ in range(pairs):
                key = text()
                self.meta[key] = value(num('I'))
            found = []
            for _ in range(tensors):
                name = text()
                dims = [num('Q') for _ in range(num('I'))]
                found.append((name, dims, num('I'), num('Q')))
            step = self.meta.get('general.alignment', 32)
            start = (f.tell() + step - 1) // step * step
        for name, dims, ty, off in found:
            size = None
            if ty in TYPES:
                _, elems, size = TYPES[ty]
                size = math.prod(dims) // elems * size
            self.tensors[name] = (dims, ty, start + off, size)

    def raw(self, name, most=None):
        _, ty, off, size = self.tensors[name]
        if size is None:
            raise ValueError(f'{name}: type {ty} is not one this tool reads')
        with open(self.path, 'rb') as f:
            f.seek(off)
            return f.read(size if most is None else min(size, most))

    def head_prefix(self):
        """The head's block: the one that has the input projection."""
        for name in self.tensors:
            if name.endswith('.nextn.eh_proj.weight'):
                return name[:-len('nextn.eh_proj.weight')]
        raise ValueError('the pack has no draft head')

    def fingerprint(self):
        """src/model.zig `TrainedHead.fingerprint`"""
        prefix, h = self.head_prefix(), hashlib.sha256()
        for name, (dims, ty, _, _) in self.tensors.items():
            if name.startswith(prefix):
                h.update(name[len(prefix):].encode() + struct.pack(f'<II{len(dims)}Q', ty, len(dims), *dims))
                h.update(self.raw(name, 65536 if name.endswith('_exps.weight') else None))
        return h.digest()

    def array(self, name, half=False):
        """The tensor as an MLX array of f32 (`half`: f16), the row length last."""
        import mlx.core as mx
        import numpy as np
        dims, ty, _, _ = self.tensors[name]
        b = np.frombuffer(self.raw(name), np.uint8)
        kind = TYPES[ty][0]
        if kind == 'bf16':
            a = mx.array(b.view(np.uint16)).view(mx.bfloat16)
        elif kind in ('f32', 'f16'):
            a = mx.array(b.view(np.float32 if kind == 'f32' else np.float16))
        elif kind in ('q4_k', 'q6_k'):
            size, read = TYPES[ty][2], q4_k if kind == 'q4_k' else q6_k
            b, step, out = b.reshape(-1, size), 65536, np.empty(math.prod(dims), np.float16 if half else np.float32)
            for i in range(0, len(b), step):
                out[i * 256:(i + step) * 256] = read(b[i:i + step])
            a = mx.array(out)
        else:
            raise ValueError(f'{name}: {kind}')
        a = a.reshape(dims[::-1]).astype(mx.float16 if half else mx.float32)
        mx.eval(a)
        return a


def q4_k(b):
    import numpy as np
    d, m = b[:, :4].copy().view(np.float16).astype(np.float32).T
    s, q = b[:, 4:16], b[:, 16:].reshape(-1, 4, 32)
    scale = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], 1)
    low = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
    q = np.stack([q & 15, q >> 4], 2).reshape(-1, 8, 32).astype(np.float32)
    return (q * (d[:, None] * scale)[:, :, None] - (m[:, None] * low)[:, :, None]).reshape(-1)


def q6_k(b):
    import numpy as np
    lo, hi = b[:, :128].reshape(-1, 2, 64), b[:, 128:192].reshape(-1, 2, 32)
    scale, d = b[:, 192:208].view(np.int8).astype(np.float32), b[:, 208:210].copy().view(np.float16).astype(np.float32)
    a, c = lo[..., :32], lo[..., 32:]
    q = np.stack([(a & 15) | ((hi & 3) << 4), (c & 15) | (((hi >> 2) & 3) << 4), (a >> 4) | (((hi >> 4) & 3) << 4), (c >> 4) | ((hi >> 6) << 4)], 2)
    return ((q.astype(np.float32) - 32).reshape(-1, 16, 16) * (d * scale)[:, :, None]).reshape(-1)


# --- texts and streams, off a running engine --------------------------------------------------------------------------

def post(url, path, body):
    q = urllib.request.Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(q, timeout=600) as r:
        return json.load(r)


def texts(a):
    """One reply of the model itself to each prompt."""
    done = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    with open(a.out, 'a') as out:
        for i, prompt in enumerate(json.load(open(a.prompts))):
            if i < done:
                continue
            chat = f'<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>'
            ids = post(a.url, '/tokenize', {'content': chat})['tokens']
            made = post(a.url, '/completion', {'prompt': ids, 'n_predict': a.tokens, 'temperature': 1.0, 'top_p': TOP_P, 'top_k': TOP_K,
                                               'samplers': ['top_p', 'top_k', 'temperature'], 'seed': a.seed + i})['tokens']
            out.write(json.dumps({'ids': ids + made, 'spans': [[len(ids), len(ids) + len(made)]]}) + '\n')
            out.flush()
            print(i, len(made), 'tokens', flush=True)


def send_streams(a):
    """Each text as a prompt, so that an engine started with PERMALLOY_STREAMDUMP writes the trunk's streams for it."""
    for i, line in enumerate(open(a.texts)):
        post(a.url, '/completion', {'prompt': json.loads(line)['ids'], 'n_predict': 1})
        print(i, flush=True)


def read_streams(path):
    """{ids: (streams [n, 8192] f16, the engine's best 20 ids of the last row, their logits)} of a dump"""
    import numpy as np
    found, off, size = {}, 0, os.path.getsize(path)
    while off + 12 <= size:
        magic, n = (int(x) for x in np.fromfile(path, np.uint32, 2, offset=off))
        if magic != STREAM_MAGIC:
            raise ValueError('not a stream dump: ' + path)
        ids = np.fromfile(path, np.uint32, n, offset=off + 12)
        at = off + 12 + 4 * n
        end = at + n * HC * DIM * 2 + STREAM_TAIL
        if end > size:
            break       # the engine was stopped while it wrote
        if n < WARM_ROWS:
            best = np.fromfile(path, np.uint32, 40, offset=end - STREAM_TAIL + 4).reshape(20, 2)
            found[ids.tobytes()] = (np.memmap(path, np.float16, 'r', at, (n, HC * DIM)), best[:, 0].copy(), best[:, 1].copy().view(np.float32))
        off = end
    return found


# --- the head ---------------------------------------------------------------------------------------------------------

def model_code():
    """The head's block and the trunk's readout in MLX, as src/model.zig runs them."""
    import mlx.core as mx
    import numpy as np
    freq = mx.array((1.0 / THETA ** (np.arange(0, ROT, 2) / ROT)).astype(np.float32))

    def rms(x):
        return x * mx.rsqrt(mx.mean(x * x, -1, keepdims=True) + EPS)

    def read(H, norm, down, up):
        """The streams H [T, 4, dim] read into one state, and the shares its block writes back with."""
        hn = rms(H) * norm.reshape(HC, DIM)
        lo = hn.reshape(-1, HC * DIM) @ down.T / HC
        a = lo[:, :LOW]
        gate = mx.sigmoid((a * mx.sigmoid(a)) @ up.T).reshape(-1, HC, DIM)
        return mx.mean(gate * hn, 1), 2 * mx.sigmoid(lo[:, LOW:])

    def rope(v, pos):
        angle = pos[:, None].astype(mx.float32) * freq[None]
        c, s, half = mx.cos(angle)[:, None], mx.sin(angle)[:, None], ROT // 2
        a, b = v[..., :half], v[..., half:ROT]
        return mx.concatenate([a * c - b * s, b * c + a * s, v[..., ROT:]], -1)

    def front(P, E, H, pos):
        """From the token's embedding and the streams to the block's own streams, its attention's input, key and value."""
        T = E.shape[0]
        e = mx.broadcast_to((rms(E) * P['nextn.enorm'])[:, None], (T, HC, DIM))
        h = (rms(H.reshape(T, -1)) * P['nextn.hnorm']).reshape(T, HC, DIM)
        S = mx.concatenate([e, h], -1) @ P['nextn.eh_proj'].T
        x, share = read(S, P['hc_attn_norm'], P['hc_attn_down_inject'], P['hc_attn_up'])
        k = rope(rms((x @ P['attn_k'].T).reshape(T, GROUPS, HEAD_DIM)) * P['attn_k_norm'], pos)
        return S, x, share, k, (x @ P['attn_v'].T).reshape(T, GROUPS, HEAD_DIM)

    def back(P, W, S, x, share, pos, K, V, mask):
        """The rest of the block: the state the output head reads, and the streams for the next draft."""
        T = x.shape[0]
        qg = (x @ P['attn_q'].T).reshape(T, HEADS, 2, HEAD_DIM)
        q = rope(rms(qg[:, :, 0]) * P['attn_q_norm'], pos).transpose(1, 0, 2).reshape(GROUPS, HEADS // GROUPS, T, HEAD_DIM)
        o = mx.fast.scaled_dot_product_attention(q, K.transpose(1, 0, 2)[:, None], V.transpose(1, 0, 2)[:, None], scale=HEAD_DIM ** -0.5, mask=mask[None, None])
        o = o.reshape(HEADS, T, HEAD_DIM).transpose(1, 0, 2) * mx.sigmoid(qg[:, :, 1])
        S = S + (o.reshape(T, -1) @ P['attn_output'].T)[:, None] * share[:, :, None]
        x, share = read(S, P['hc_ffn_norm'], P['hc_ffn_down_inject'], P['hc_ffn_up'])
        route = x @ P['ffn_gate_inp'].T
        pick = mx.stop_gradient(mx.argpartition(-route, PICKS - 1, -1)[:, :PICKS])
        weight = mx.softmax(mx.take_along_axis(route, pick, 1), -1)
        bank = lambda z, name: mx.gather_mm(z.astype(mx.float16), W[name].swapaxes(1, 2), rhs_indices=pick).astype(mx.float32)
        z = x[:, None, None, :]
        gate, up = bank(z, 'ffn_gate_exps'), bank(z, 'ffn_up_exps')
        y = (bank(gate * mx.sigmoid(gate) * up, 'ffn_down_exps')[:, :, 0] * weight[:, :, None]).sum(1)
        gate = x @ P['ffn_gate_shexp'].T
        shared = (gate * mx.sigmoid(gate) * (x @ P['ffn_up_shexp'].T)) @ P['ffn_down_shexp'].T
        y = y + shared * mx.sigmoid(x @ P['ffn_gate_inp_shexp'])[:, None]
        S = S + y[:, None] * share[:, :, None]
        return read(S, P['nextn.hc_head_norm'], P['nextn.hc_head_down'], P['nextn.hc_head_up'])[0], S

    def chain(P, W, embed, ids, H, rows, depth):
        """The drafts of depth 1 to `depth` from `rows`, the text's own tokens as the earlier drafts: the states the output
        head reads, a list of [rows, dim]. Row t holds the trunk's streams of token t and takes token t + 1; its draft of
        depth d is for token t + d + 1, which the trunk itself tells at row t + d."""
        T, n = H.shape[0], rows.shape[0]
        S, x, share, K, V = front(P, embed[ids[1:T + 1]].astype(mx.float32), H, mx.arange(T) + 1)
        seen = mx.arange(T)[None] <= rows[:, None]
        own = mx.arange(n)[None] == mx.arange(n)[:, None]
        state, S = back(P, W, S[rows], x[rows], share[rows], rows + 1, K, V, seen)
        out = [state]
        for d in range(2, depth + 1):
            S, x, share, k, v = front(P, embed[ids[rows + d]].astype(mx.float32), S, rows + d)
            K, V, seen = mx.concatenate([K, k]), mx.concatenate([V, v]), mx.concatenate([seen, own], 1)
            state, S = back(P, W, S, x, share, rows + d, K, V, seen)
            out.append(state)
        return out
    return read, chain


def cut(logits, mass):
    """The sampler's own cut (top_p of the whole mass, then top_k) of sorted logits [n, c]: probabilities, 0 past it."""
    import numpy as np
    w = np.exp(logits.astype(np.float64) - mass[:, None])
    keep = np.clip(((np.cumsum(w, 1) - w) < TOP_P).sum(1), 1, TOP_K)
    w = w * (np.arange(w.shape[1])[None] < keep[:, None])
    return (w / w.sum(1, keepdims=True)).astype(np.float32)


def best(x, W, count):
    """The `count` best ids of each row of x over the output head W [dim, ids], their logits, and each row's mass."""
    import mlx.core as mx
    import numpy as np
    logits = (x.astype(mx.float16) @ W).astype(mx.float32)
    idx = mx.argpartition(-logits, count - 1, -1)[:, :count]
    v = mx.take_along_axis(logits, idx, 1)
    order = mx.argsort(-v, -1)
    return np.array(mx.take_along_axis(idx, order, 1)), np.array(mx.take_along_axis(v, order, 1)), np.array(mx.logsumexp(logits, -1))


def output_head(pack):
    import mlx.core as mx
    return pack.array('output.weight' if 'output.weight' in pack.tensors else 'token_embd.weight', half=True).T


def targets(a):
    """What the trunk itself would draw from at each row of each text: OUT.npz."""
    import mlx.core as mx
    import numpy as np
    read, _ = model_code()
    pack = Pack(a.model)
    W, O = output_head(pack), {k: pack.array(f'output_hc_{k}.weight') for k in ('norm', 'down', 'up')}
    streams, ids_, probs, worst = read_streams(a.streams), [], [], 0.0
    for i, line in enumerate(open(a.texts)):
        ids = np.array(json.loads(line)['ids'][:-1], np.uint32)     # the last token has no row in the dump
        if ids.tobytes() not in streams:
            sys.exit(f'text {i} has no streams in the dump')
        H, own, logits = streams[ids.tobytes()]
        for at in range(0, len(ids), 512):
            x = read(mx.array(np.asarray(H[at:at + 512])).astype(mx.float32).reshape(-1, HC, DIM), O['norm'], O['down'], O['up'])[0]
            idx, v, mass = best(x, W, 32)
            ids_.append(idx[:, :TOP_K])
            probs.append(cut(v, mass)[:, :TOP_K])
        # The engine read the last row out itself.
        worst = max(worst, float(np.abs(np.array((x[-1:] @ W[:, mx.array(own.astype(np.int32))].astype(mx.float32))[0]) - logits).max()))
        if worst > 0.05:
            sys.exit(f"text {i}: the dump's streams do not give the engine's logits (off by {worst:.2f}): nothing written")
    np.savez(a.out, ids=np.concatenate(ids_).astype(np.int32), probs=np.concatenate(probs))
    print(sum(map(len, ids_)), 'rows; the engine\'s own logits to', round(worst, 4))


# --- training ---------------------------------------------------------------------------------------------------------

def fit_q4_1(v):
    """src/repack.zig's fit of q4_1 blocks: four starting ranges, three least-squares steps each, the best kept.
    (steps [blocks, 32], scale, lowest)"""
    import mlx.core as mx
    x = v.astype(mx.float32).reshape(-1, 32)
    lo, hi, sx = x.min(-1, keepdims=True), x.max(-1, keepdims=True), x.sum(-1, keepdims=True)
    error, scale, low = mx.full(lo.shape, mx.inf), mx.zeros(lo.shape), lo
    steps = lambda d, m: mx.clip(mx.round((x - m) / mx.where(d > 0, d, 1)), 0, 15)
    for part in (1.0, 0.94, 0.88, 0.8):
        half = (hi - lo) / 2 * part
        d, m = 2 * half / 15, (hi + lo) / 2 - half
        for _ in range(3):
            q = steps(d, m)
            sq = q.sum(-1, keepdims=True)
            den = 32 * (q * q).sum(-1, keepdims=True) - sq * sq
            fit = (32 * (x * q).sum(-1, keepdims=True) - sx * sq) / mx.where(den > 0, den, 1)
            good = (den > 0) & (fit > 0)
            d = mx.where(good, fit, d)
            m = mx.where(good, (sx - d * sq) / 32, m)
        d, m = d.astype(mx.float16).astype(mx.float32), m.astype(mx.float16).astype(mx.float32)
        e = mx.where(d > 0, ((x - steps(d, m) * d - m) ** 2).sum(-1, keepdims=True), mx.inf)
        scale, low, error = mx.where(e < error, d, scale), mx.where(e < error, m, low), mx.minimum(e, error)
        mx.eval(scale, low, error)
    return steps(scale, low), scale, low


def round_q4_1(v):
    q, d, m = fit_q4_1(v)
    return (q * d + m).reshape(v.shape)


def load_sets(names, streams):
    import numpy as np
    out, dumps = [], {}
    for path in streams:
        dumps.update(read_streams(path))
    for name in names:
        z, at = np.load(name + '.npz'), 0
        for line in open(name + '.jsonl'):
            r = json.loads(line)
            ids = np.array(r['ids'][:-1], np.uint32)
            n = len(ids)
            out.append({'ids': ids.astype(np.int32), 'h': dumps[ids.tobytes()][0], 'pi': z['ids'][at:at + n], 'pp': z['probs'][at:at + n],
                        'spans': [(max(b - 1, 0), e - 1) for b, e in r['spans']]})
            at += n
    return out


def evaluate(pack_, P, sets, depth=5):
    """The overlap of the head's and the trunk's distributions after the sampler's cut, by depth: how often a draft stands
    if every earlier one is the text's own token."""
    import mlx.core as mx
    import numpy as np
    W, embed, out, _, chain = pack_
    found = [[] for _ in range(depth)]
    for s in sets:
        rows = np.concatenate([np.arange(b, min(e, len(s['ids']) - depth - 1)) for b, e in s['spans']])
        if len(rows) == 0:
            continue
        T = int(rows.max()) + 1
        H = mx.array(np.asarray(s['h'][:T])).astype(mx.float32).reshape(T, HC, DIM)
        for d, x in enumerate(chain(P, W, embed, mx.array(s['ids']), H, mx.array(rows), depth), 1):
            idx, v, _ = best(x, out, TOP_K)
            q = cut(v, np.log(np.exp(v - v[:, :1]).sum(1)) + v[:, 0])
            pi, pp = s['pi'][rows + d], s['pp'][rows + d]
            found[d - 1].append(np.minimum(pp, ((pi[:, :, None] == idx[:, None]) * q[:, None]).sum(2)).sum(1))
    return [round(float(np.concatenate(f).mean()), 4) for f in found]


def train(a):
    import mlx.core as mx
    import numpy as np
    began = time.time()
    mx.set_cache_limit(4 << 30)
    read, chain = model_code()
    pack = Pack(a.model)
    prefix = pack.head_prefix()
    leaves = [n[len(prefix):-len('.weight')] for n in pack.tensors if n.startswith(prefix) and '.indexer.' not in n]
    W = {k: pack.array(f'{prefix}{k}.weight', half=True) for k in leaves if k.endswith('_exps')}      # the experts stay
    P = {k: pack.array(f'{prefix}{k}.weight') for k in leaves if k not in W}
    if a.start:
        P.update({k: v.astype(mx.float32) for k, v in mx.load(a.start).items()})
    out, embed = output_head(pack), pack.array('token_embd.weight', half=True)
    all_ = (W, embed, out, read, chain)
    held = load_sets(a.held, a.streams) if a.held else []
    rounded = lambda P: {k: round_q4_1(v) if v.ndim == 2 else v for k, v in P.items()}
    state = a.out + '.state'
    if held and not os.path.exists(state):
        print('held out, before:', evaluate(all_, P, held), flush=True)
    sets = load_sets(a.data, a.streams)
    # Trained over the ids the head drafts from and those that the targets hold; the rest of the vocabulary is left out.
    ids = np.unique(np.concatenate([np.arange(SHORTLIST)] + [s['pi'][s['pp'] > 0.005] for s in sets]))
    place = np.full(out.shape[1], -1, np.int32)
    place[ids] = np.arange(len(ids))
    some = out[:, mx.array(ids)]
    mx.eval(some)
    depths, kl = (1.0, 0.7, 0.5), 0.1
    ROUND = {}

    def loss(P, ids, H, rows, pi, pp):
        """1 less the overlap, half after the sampler's cut and half before it, and a tenth of the cross entropy."""
        P = {k: v + mx.stop_gradient(ROUND[k] - v) if k in ROUND else v for k, v in P.items()}      # straight through
        x = mx.concatenate(chain(P, W, embed, ids, H, rows, len(depths)))
        logits = (x.astype(mx.float16) @ some).astype(mx.float32)
        lp = mx.take_along_axis(logits, pi, 1)
        full = lp - mx.logsumexp(logits, -1, keepdims=True)
        top = mx.topk(logits, TOP_K, -1)
        v = mx.stop_gradient(-mx.sort(-top, -1))
        w = mx.softmax(v, -1)
        low = mx.where((mx.cumsum(w, -1) - w) < TOP_P, v, mx.inf).min(-1, keepdims=True)
        mass = mx.logsumexp(mx.where(top >= low, top, -mx.inf), -1, keepdims=True)
        inside = mx.minimum(pp, mx.where(lp >= low, mx.exp(lp - mass), 0.0)).sum(-1)
        each = 1 - 0.5 * (inside + mx.minimum(pp, mx.exp(full)).sum(-1)) - kl * (pp * full).sum(-1)
        weight = mx.repeat(mx.array(depths), rows.shape[0])
        return (each * weight).sum() / weight.sum(), inside.mean()

    grad, rng = mx.value_and_grad(loss), np.random.default_rng(0)
    M, V, step = {k: mx.zeros_like(v) for k, v in P.items()}, {k: mx.zeros_like(v) for k, v in P.items()}, 0
    if os.path.exists(state):
        z, meta = mx.load(state, format='safetensors', return_metadata=True)
        step = int(meta['step'])
        P, M, V = ({k[2:]: v for k, v in z.items() if k[0] == part} for part in 'PMV')
        rng = np.random.default_rng(step)
    seen, last = [], a.steps - a.rounding
    while step < a.steps and (a.seconds == 0 or time.time() - began < a.seconds):
        s = sets[np.random.default_rng(step // len(sets)).permutation(len(sets))[step % len(sets)]]
        pool = np.concatenate([np.arange(b, min(e, len(s['ids']) - len(depths) - 1)) for b, e in s['spans']])
        step += 1
        if len(pool) < 40:
            continue
        rows = np.sort(rng.choice(pool, min(a.rows, len(pool)), replace=False))
        T = int(rows.max()) + 1
        at = np.concatenate([rows + d for d in range(1, len(depths) + 1)])
        pi = place[s['pi'][at]]
        pp = np.where(pi >= 0, s['pp'][at], 0).astype(np.float32)
        if step > last:
            ROUND.update({k: round_q4_1(v) for k, v in P.items() if v.ndim == 2})
            mx.eval(ROUND)
        H = mx.array(np.asarray(s['h'][:T])).astype(mx.float32).reshape(T, HC, DIM)
        (l, ov), G = grad(P, mx.array(s['ids']), H, mx.array(rows), mx.array(np.maximum(pi, 0)), mx.array(pp))
        rate = a.rate * min(1, step / 20) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        norm = mx.sqrt(sum((g * g).sum() for g in G.values()))
        G = {k: g * mx.minimum(1.0, 1.0 / (norm + 1e-9)) for k, g in G.items()}
        for k, g in G.items():
            M[k] = 0.9 * M[k] + 0.1 * g
            V[k] = 0.99 * V[k] + 0.01 * g * g
            # Adam, a step in shares of the tensor's own size
            size = mx.sqrt((P[k] * P[k]).mean())
            P[k] = P[k] - rate * size * (M[k] / (1 - 0.9 ** step)) / (mx.sqrt(V[k] / (1 - 0.99 ** step)) + 1e-12)
        mx.eval(P, M, V, l, ov)
        seen.append(ov.item())
        if mx.get_peak_memory() > a.memory * 1e9:
            sys.exit(f'stopped: more than {a.memory:.0f} GB of memory (--memory)')
        if step % 25 == 0:
            print(f'step {step} overlap {np.mean(seen[-25:]):.4f}', flush=True)
    ROUND.clear()
    mx.save_safetensors(a.out, P)
    if step < a.steps:
        both = {**{'P.' + k: v for k, v in P.items()}, **{'M.' + k: v for k, v in M.items()}, **{'V.' + k: v for k, v in V.items()}}
        mx.save_safetensors(state + '.safetensors', both, {'step': str(step)})
        os.replace(state + '.safetensors', state)
        print(f'step {step} of {a.steps}: run the same command again to go on')
        return
    if held:
        print('held out, after:', evaluate(all_, P, held), flush=True)
        print('held out, as q4_1:', evaluate(all_, rounded(P), held), flush=True)


# --- the file ---------------------------------------------------------------------------------------------------------

def common_ids(groups, count):
    """The `count` ids that hold the most of the model's chance, rising. `groups`: for each kind of text its places' ids and
    chances; every kind weighs the same, however long. Ids of no chance in any follow by their number."""
    total = {}
    for places in groups:
        own = {}
        for ids, chances in places:
            for i, p in zip(ids, chances):
                if i < SPECIAL and p > 0:
                    own[int(i)] = own.get(int(i), 0.0) + float(p)
        whole = sum(own.values())
        for i, p in own.items():
            total[i] = total.get(i, 0.0) + p / whole
    return sorted(sorted(range(SPECIAL), key=lambda i: (-total.get(i, 0.0), i))[:count])


def write_head(path, fingerprint, tensors):
    """`tensors`: (name past the head's block, type id, elements, bytes). src/model.zig `TrainedHead.parse` reads it."""
    with open(path, 'wb') as f:
        f.write(struct.pack('<I', HEAD_MAGIC) + fingerprint + struct.pack('<I', len(tensors)))
        for name, ty, count, data in tensors:
            f.write(struct.pack('<I', len(name)) + name.encode() + struct.pack('<II', ty, count) + data)


def pack_head(a):
    import mlx.core as mx
    import numpy as np
    if a.listed % 32 or not 0 < a.listed <= SPECIAL:
        sys.exit('--listed: a multiple of 32')
    pack, tensors = Pack(a.model), []
    prefix = pack.head_prefix()
    for k, v in sorted(mx.load(a.head).items()):
        name = k + '.weight'
        if pack.tensors[prefix + name][0] != list(v.shape[::-1]):
            sys.exit(f"{name}: not the shape of the pack's")
        if v.ndim == 1:
            tensors.append((name, F16, v.size, np.array(v.astype(mx.float16)).tobytes()))
            continue
        q, d, m = (np.array(x) for x in fit_q4_1(v.astype(mx.float16)))
        q, block = q.astype(np.uint8), np.empty((len(q), 20), np.uint8)
        block[:, :2], block[:, 2:4] = d.astype(np.float16).view(np.uint8), m.astype(np.float16).view(np.uint8)
        block[:, 4:] = q[:, :16] | (q[:, 16:] << 4)
        tensors.append((name, Q4_1, v.size, block.tobytes()))
    if a.ids:
        # The model's chances at every place of the texts, as `targets` left them.
        groups = [[(z['ids'].ravel().tolist(), z['probs'].ravel().tolist()) for z in (np.load(n + '.npz') for n in g.split(','))] for g in a.ids]
        ids = common_ids(groups, a.listed)
        tensors.append((IDS_NAME, I32, len(ids), struct.pack(f'<{len(ids)}I', *ids)))
    stem = a.model[:-5] if a.model.endswith('.gguf') else a.model
    out = a.out or stem.split('-00001-of-')[0] + '.head'
    write_head(out, pack.fingerprint(), tensors)
    print(out, os.path.getsize(out), 'bytes')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)

    def command(name, run, *args):
        c = sub.add_parser(name, help=run.__doc__)
        c.set_defaults(run=run)
        for flags, options in args:
            c.add_argument(flags, **options)
    url = ('--url', {'default': 'http://127.0.0.1:8080'})
    model = ('model', {'help': "the pack's first file"})
    command('texts', texts, ('prompts', {'help': 'a JSON list of prompts'}), ('out', {'help': 'NAME.jsonl'}), url,
            ('--tokens', {'type': int, 'default': 1200}), ('--seed', {'type': int, 'default': 1000}))
    command('streams', send_streams, ('texts', {}), url)
    command('targets', targets, model, ('texts', {'help': 'NAME.jsonl'}), ('streams', {'help': "the engine's dump"}), ('out', {'help': 'NAME.npz'}))
    command('train', train, model, ('out', {'help': 'the trained weights, .safetensors'}),
            ('--data', {'nargs': '+', 'required': True, 'help': 'NAME of NAME.jsonl and NAME.npz'}), ('--held', {'nargs': '+', 'help': 'the same, not trained on'}),
            ('--streams', {'nargs': '+', 'required': True}), ('--start', {'help': 'weights to start from, .safetensors'}),
            ('--steps', {'type': int, 'default': 950}), ('--rounding', {'type': int, 'default': 0, 'help': 'the last steps, trained through q4_1'}),
            ('--memory', {'type': float, 'default': 32, 'help': 'stop above so many GB'}),
            ('--rate', {'type': float, 'default': 5e-4}), ('--rows', {'type': int, 'default': 384}), ('--seconds', {'type': float, 'default': 0, 'help': 'stop after so long and go on in the next run'}))
    command('pack', pack_head, model, ('head', {'help': 'the trained weights, .safetensors'}), ('--out', {'help': "default: the pack's name with .head, beside it"}),
            ('--ids', {'nargs': '+', 'metavar': 'NAME[,NAME...]', 'help': 'NAME of NAME.npz, a kind of text each: the head drafts over the ids most common in them'}),
            ('--listed', {'type': int, 'default': SHORTLIST, 'help': 'how many ids, a multiple of 32'}))
    a = p.parse_args()
    a.run(a)


if __name__ == '__main__':
    main()
