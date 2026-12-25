"""permalloy against mlx-serve serving the same GGUF, under teacher forcing.

    python3 -I tests/model.py <permalloy binary> <model.gguf> <mlx-serve port> <text file>

mlx-serve continues a prompt greedily and reports its top 5 log-probabilities per token; permalloy then reads the prompt
plus that continuation and must rank and weigh the same tokens. Exact equality is not the bar: the two differ in
arithmetic (and mlx-serve keeps bf16 streams unless run with MLX_SERVE_DIAG=qwen4-stream-f32), which moves tail
log-probabilities by a few tenths of a nat and can flip a near-tied MoE route: rounding permalloy's own weights to
halfs moves its top 5 by 0.23 on average and its pick at one position in twelve, and on the long prompt the Q8_0
pack reads 0.38 to 0.43 against mlx-serve. The bars below sit above that noise and far below what any wrong kernel
produces (a missing n-gram embedding: 1.5; a wrong GatedDeltaNet pairing: 2.5).
"""

import json
import subprocess
import sys
import tempfile
import urllib.request

binary, model, port, text_path = sys.argv[1:5]
# <|im_start|>user\n ... <|im_end|>\n<|im_start|>assistant\n<think>
HEAD, TAIL = [248045, 846, 198], [248046, 198, 248045, 74455, 198, 248068]
GEN = 16
failures = 0


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


words = {}


def word(token):
    if token not in words:
        words[token] = post("/detokenize", {"tokens": [token]})["content"]
    return words[token]


def run_engine(ids, rows, command="logits"):
    """Top 5 (token, log-probability) after every position, `rows` tokens a forward (over 8: after the last 32).
    `drafts`: by position, the MTP head's top 5 for the token after the next, after every forward."""
    with tempfile.NamedTemporaryFile("w", suffix=".ids") as f:
        f.write(" ".join(map(str, ids)))
        f.flush()
        out = subprocess.run([binary, command, model, f.name, str(rows)], capture_output=True, text=True, check=True).stdout
    lines = [(int(line.split()[0]), [(int(c.split(":")[0]), float(c.split(":")[1])) for c in line.split()[2:]]) for line in out.splitlines()]
    return dict(lines) if command == "drafts" else [cands for _, cands in lines]


def check(name, ok, detail):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)


def against_oracle(name, text_tokens, row_counts):
    prompt = HEAD + text_tokens + TAIL
    r = post("/v1/completions", {"prompt": prompt, "max_tokens": GEN, "temperature": 0, "logprobs": 5})["choices"][0]
    more = post("/tokenize", {"content": r["text"]})["tokens"]
    oracle = r["logprobs"]["top_logprobs"]
    if len(more) != len(oracle):
        check(name, False, f"the continuation tokenizes back to {len(more)} tokens, not {len(oracle)}")
        return prompt
    runs = [run_engine(prompt + more, rows)[-len(more) - 1 :] for rows in row_counts]
    for rows, mine in zip(row_counts, runs):
        deltas, top1, hits = [], [], 0
        for theirs, cands in zip(oracle, mine):
            mine_lp = {word(t): lp for t, lp in cands}
            for rank, (tok, lp) in enumerate(theirs.items()):
                if tok in mine_lp:
                    deltas.append(abs(mine_lp[tok] - lp))
                    if rank == 0:
                        top1.append(deltas[-1])
            hits += next(iter(theirs)) in mine_lp
        mean, mean1 = sum(deltas) / len(deltas), sum(top1) / max(len(top1), 1)
        check(
            f"{name}, {len(prompt)} tokens, {rows} rows a forward",
            hits == len(oracle) and mean < 0.6 and mean1 < 0.2,
            f"mlx-serve's pick in permalloy's top 5 at {hits}/{len(oracle)}; |d logprob| mean {mean:.3f} over {len(deltas)} shared, {mean1:.4f} on the pick",
        )
    # The same tokens through forwards of different widths are the same model: to the bit in rows, to the rounding
    # of the halfs its matrix units multiply in chunks.
    for rows, mine in zip(row_counts[1:], runs[1:]):
        gaps = [abs(a[1] - dict(theirs).get(a[0], a[1] - 9)) for first, theirs in zip(runs[0], mine) for a in first[:1]]
        mean = sum(gaps) / len(gaps)
        check(
            f"{name}, {row_counts[0]} vs {rows} rows a forward",
            mean < 0.1 if rows > 8 else max(gaps) < 0.001,
            f"|d logprob| of the pick: mean {mean:.4f}, max {max(gaps):.4f}",
        )
    return prompt + more


def head(ids):
    """The MTP head has no oracle: mlx-serve does not run a GGUF's. It must guess well (the trunk's own pick is the
    next token of this text at one position in three; a head whose input halves are swapped never guesses right),
    and the history its attention reads must be the same whichever forwards wrote it: to the bit in rows, to the
    rounding of its halfs in a chunk. Where the model is unsure that rounding moves a pick by tenths of a nat, trunk
    and head alike, and no nearer to or further from mlx-serve; the last 16 positions are a greedy reply, where it
    is sure."""
    one, few, chunk = (run_engine(ids, rows, "drafts") for rows in (1, 8, 4096))
    hits = sum(cands[0][0] == ids[at + 2] for at, cands in one.items() if at + 2 < len(ids))
    check("the MTP head's pick is the token that came", hits > 0.15 * len(one), f"at {hits}/{len(one)} positions")
    for name, other, shared in [("8", few, list(few)), ("4096", chunk, sorted(chunk)[-16:])]:
        gaps = sorted(abs(one[at][0][1] - dict(other[at]).get(one[at][0][0], one[at][0][1] - 9)) for at in shared)
        median = gaps[len(gaps) // 2]
        check(
            f"the MTP head, 1 vs {name} rows a forward",
            median < 0.05 if name == "4096" else gaps[-1] < 0.001,
            f"|d logprob| of the pick: median {median:.4f}, max {gaps[-1]:.4f} at {len(gaps)} positions",
        )


text = post("/tokenize", {"content": open(text_path).read()})["tokens"]
against_oracle("short prompt", text[:40], [1, 8])
# Past the indexer's budget of 2,048 tokens: QSA picks the blocks each query attends. 4,096 rows a forward is the
# chunk family (on the matrix units; elsewhere it is 8 again).
head(against_oracle("long prompt", text[:2380], [8, 1, 4096]))
sys.exit(failures != 0)
