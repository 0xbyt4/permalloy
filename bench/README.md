# bench

`bench.py` measures how fast a running chat server reads a prompt and generates a reply. It works with
any server that offers the OpenAI chat completions API with streaming, so you can compare permalloy with
other engines on the same prompts. It needs only Python 3 and its standard library (tested with Python 3.15).

## Run it

1. Start the server and wait until it has loaded the model.
2. Run the tool against it:

   ```sh
   python3 -I bench/bench.py --url http://127.0.0.1:8080 --out result.json
   ```

3. Read the progress lines on standard error. Read the full result in `result.json`.

The tool sends 2 requests per run of most workloads, 3 per run of `agent`, 3 runs per workload, 1 warm-up
request, and 1 ahead of `copy` and of `mixed` so that the tools' block is in the cache for all their runs: 42 requests
with the defaults. It runs one request at a time.

Useful options (run `--help` for all of them):

| Option | Default | Effect |
|---|---|---|
| `--url` | `http://127.0.0.1:8080` | Server base URL. A URL that ends in `/v1` also works. |
| `--model` | first entry of `/v1/models` | Model name to send. |
| `--runs` | 3 | Measured runs per workload. |
| `--workloads` | `prose,code,copy,long,mixed,agent`; `turns` and `turns_side`, `turns_edit`, `turns_sysline` run only when you name them | Comma-separated subset. |
| `--seed` | 1 | Sampling seed sent with every request. |
| `--temperature` | 0 | Sampling temperature. `server` sends no temperature, so the server's own default applies (the result then has `"temperature": null`). |
| `--top-p` | none | `top_p` to send. Without it, the server's own default applies. |
| `--top-k` | none | `top_k` to send. Without it, the server's own default applies. |
| `--samplers` | none | Comma-separated sampler chain to send as llama-server's `samplers` field, for example `top_p,top_k,temperature`. A server that supports it then applies the samplers in that order. Without it, the server's own chain applies. |
| `--thinking` | `server` | `on` or `off` sends `chat_template_kwargs.enable_thinking`; `server` sends nothing. |
| `--long-records` | 400 | Ledger entries in the long workload. More entries make a longer prompt. |
| `--context-records` | 0 | Ledger entries put before the prose, code, copy and mixed tasks. The reply is then generated at a longer context. 0 adds nothing. It also sets the length of the `agent` workload's ledger, which has 300 entries when it is 0. |
| `--tag` | current time | Base of the per-request prompt tags (see below). |
| `--api-key-env` | none | Name of an environment variable that holds a bearer token. |
| `--out` | standard output | File for the JSON result. |
| `--endpoint` | `chat` | `completion` sends token ids to `/completion` (see below). |
| `--drop-reasoning` | off | In the `turns` and `agent` workloads, send each reply back without its `reasoning_content`, as some clients do. |
| `--compare A.json B.json` | none | Print two results side by side and exit. Sends no request. |

## Workloads

All prompts are written for this tool and are in `bench.py`.

| Name | Request | Reply limit | What it shows |
|---|---|---|---|
| `prose` | A short story to write | 512 tokens | Plain text generation. |
| `code` | A Python class with unit tests | 768 tokens | Code generation. |
| `copy` | A 50-line file and a one-word rename, with a `write_file` tool | 1536 tokens | A tool call that repeats most of the prompt. Engines that draft from the prompt are fastest here. |
| `long` | A generated ledger and one question about it | 128 tokens | Prompt read speed on a long context. The reply is short, so the tool usually reports no generation speed for it (see Method). |
| `mixed` | A 19-line file with one bug: find it, explain it, write the fixed file with a `write_file` tool | 3072 tokens | One agent-like turn: thinking, a short explanation and a tool call that repeats most of the file. The tool asks the model to think (`enable_thinking: true`) unless `--thinking` says otherwise. |
| `agent` | A ledger of 300 entries, a 29-line script with one bug and five tools (`list_dir`, `read_file`, `search`, `edit_file`, `run_command`): find the cause, fix it, run the script | 3072 tokens a turn, 3 turns | The work of a coding agent at a long context: the model thinks, then calls a tool with short arguments or answers in a few sentences. Nothing asks it to repeat a file. The tool asks the model to think unless `--thinking` says otherwise. See below. |
| `turns` | Turn 1: the `mixed` request. Turn 2: the same messages, turn 1's reply sent back, and the tool's answer | 3072 tokens, then 1 | How much of turn 1 the server's prefix cache serves in turn 2 (see below). No speed is computed. |
| `turns_side`, `turns_edit`, `turns_sysline` | As `turns`, with a change between the turns (see "Turn scenarios"); turn 1 also takes `--context-records` | 3072 tokens, then 1 | How much of turn 1 the cache still serves after that change. |

The ledger of the `long` workload comes from a seeded random generator, so the same `--seed` and
`--long-records` give the same text.

## Method

The tool measures from the client side, so it does not depend on server-specific timing fields.
Each run of a workload sends two streamed requests with the same messages:

1. The probe request asks for 1 token. Its wall time is the prompt time. The prompt read speed is the
   uncached prompt tokens divided by this time.
2. The full request asks for the workload's reply limit. The generation time is its wall time minus the
   probe's wall time. The generation speed is the reply tokens (minus the probe's token) divided by this time.
3. If the generation time is shorter than the probe's wall time, the tool does not report the generation
   speed. The generation time is the difference of two requests, and the prompt time varies from run to run.
   When the reply is short, that variation is a large part of the difference. The run then has
   `generate_tok_s: null` and a `generate_note` that says why. This happens at long contexts too, where the
   prompt takes longer than the reply. If the server sends its own clock (see below), use
   `server_generate_tok_s` then: the note says so, and the progress line shows that rate in place of the
   client's.

The server's own clock gives a second pair of rates, when the stream carries a llama-server `timings`
object (permalloy sends one in the last chunk). `server_generate_tok_s` is `predicted_n / predicted_ms` of the
full request: the server starts that clock at its first generated token, so it leaves out the prompt, HTTP
and the client. `server_prompt_tok_s` is `prompt_n / prompt_ms` of the probe. Both are `null` when the
server sends no timings. The client rates stay the main result: they include everything a user waits for.

Token counts come from the `usage` object that the server sends at the end of the stream
(`stream_options.include_usage`). If the server sends no usage, the token rates are `null` and the tool
prints a warning.

Every request starts with a system message that holds a tag, for example `Request 3f9c0a7e1b2d4c56.`.
The tag is different for each request. Thus a prefix cache in the server cannot serve the prompt from an
earlier request, and each prompt is read in full. The tags come from `--tag`, so the same `--tag` and
`--seed` send byte-identical requests. If more than a tenth of a prompt still comes from a cache, the
tool prints a warning.

Limits of the method:

- The probe's single token adds one decode step to the prompt time. For short prompts this makes the
  prompt read speed look lower than it is. Use the `long` workload for prompt read speed.
- Generation speed includes the time to stream the reply. On a local server this is small.
- Thinking tokens count as reply tokens. The server decides whether the model thinks unless you set
  `--thinking` or the workload asks for it (`mixed`).
- The thought of the `mixed` workload has no fixed length, so its reply length varies more than the others'.
- The temperature changes how some engines draft. At temperature 0, sampling is greedy, and a draft
  mechanism that weighs the draft head's probabilities may not act at all. In permalloy, the `fast` profile's
  chain cut is such a mechanism. Thus a result at temperature 0 does not show the speed at the temperature
  that clients send. Measure at both when you compare profiles or engines.
- A reply can end before its limit. Compare runs only when `completion_tokens` are close.

## Result

The JSON result has the settings at the top and one entry per workload. Each workload has a list of runs
and a summary with the median, minimum and maximum of the two rates, the time to first output and the
reply length. The summary rounds every value to two decimals.

```json
{
  "tool": "permalloy-bench",
  "version": 1,
  "url": "http://127.0.0.1:8080",
  "model": "<model name>",
  "seed": 1,
  "workloads": {
    "long": {
      "runs": [
        {
          "run": 0,
          "prompt_tokens": "<int>",
          "cached_tokens": "<int>",
          "prompt_s": "<float>",
          "prompt_tok_s": "<float>",
          "completion_tokens": "<int>",
          "total_s": "<float>",
          "first_output_s": "<float or null>",
          "generate_s": "<float>",
          "generate_tok_s": "<float or null>",
          "generate_note": "<string or null>",
          "finish_reason": "stop",
          "tool_calls": 0,
          "output_chars": "<int>",
          "server_generate_tok_s": "<float or null>",
          "server_prompt_tok_s": "<float or null>",
          "drafts": {"draft_n": "<int>", "draft_n_accepted": "<int>"},
          "draft_accept_rate": "<float>"
        }
      ],
      "summary": {
        "prompt_tok_s": {"median": "<float>", "min": "<float>", "max": "<float>"},
        "generate_tok_s": {"median": "<float or null>", "min": "<float or null>", "max": "<float or null>"},
        "server_prompt_tok_s": {"median": "<float or null>", "min": "<float or null>", "max": "<float or null>"},
        "server_generate_tok_s": {"median": "<float or null>", "min": "<float or null>", "max": "<float or null>"},
        "first_output_s": {"median": "<float>", "min": "<float>", "max": "<float>"},
        "completion_tokens": {"median": "<float>", "min": "<int>", "max": "<int>"}
      }
    }
  }
}
```

`drafts` and `draft_accept_rate` appear only when the server reports draft counters for the reply:
`draft_n`, `draft_n_accepted`, `draft_repeat_n` or `draft_repeat_n_accepted`, in `usage` or in a
llama-server-style `timings` object of the stream. `draft_accept_rate` is `draft_n_accepted / draft_n`, and the
summary then has its median and range too. permalloy reports these counters in `usage` and `timings` when a
reply verified a draft.

`first_output_s` is the time to the first streamed text. permalloy sends a tool call whole when it is
complete, so for the `copy` workload this time is close to the total time.

## The turns workload

An agent sends the whole conversation again in every turn. A server with a prefix cache reads again only
the tokens after the first one that differs from what it holds. After turn 1 it holds turn 1's prompt and
reply. In turn 2 the client sends that reply back as a message, and the server renders it again with its
chat template. If the rendering differs from the tokens that the model generated (for example in the
whitespace around a thought, or because the client drops the thought), the cache breaks at that point.
Then the server reads the rest of turn 1's reply again, in every turn.

Each run sends turn 1 in full, then turn 2 with a reply limit of 1 token. The run reports:

| Field | Meaning |
|---|---|
| `reusable_tokens` | Turn 1's prompt tokens plus its reply tokens: what an ideal cache serves in turn 2. |
| `turn2_cached_tokens` | The cached tokens that the server reports for turn 2 (`usage.prompt_tokens_details.cached_tokens`). |
| `reuse_share` | `turn2_cached_tokens / reusable_tokens`, at most 1. |
| `turn2_reread_tokens` | `reusable_tokens - turn2_cached_tokens`: turn 1's tokens that turn 2 reads again. |
| `turn2_prompt_s` | Turn 2's wall time: it reads the new tokens and makes 1 token. |

The reply is sent back as the stream gave it: `content`, `reasoning_content` and `tool_calls`. With
`--drop-reasoning` the thought is left out. A server does not run the last token of a reply (permalloy does
not), so that token is not in its cache: a perfect result shows a share just under 1.

### Turn scenarios

The `turns_*` workloads change one thing between turn 1 and turn 2, as clients do:

| Workload | Between the turns | What it shows |
|---|---|---|
| `turns_side` | A side request: the same system message and tools, and a short request for a title (16 tokens). | Whether a side request under the same system prompt (a subagent, a title, a review) costs the conversation its cache. |
| `turns_edit` | Turn 2 puts a sentence in the middle of the first user message, at the line break nearest its middle. | How much more than the edit itself the server reads again. With `--context-records`, the middle lies in the ledger, far from the end of the prompt. |
| `turns_sysline` | Turn 2 puts a line (a time) before the system message. | A client that changes the start of its system prompt in every turn: the cache serves almost nothing. |

Each run also reports `turn2_read_tokens`: turn 2's prompt tokens that the server read rather than took from
its cache (`turn2_prompt_tokens - turn2_cached_tokens`). For permalloy, `PERMALLOY_MARK_INTERVAL` (bench build) sets
how far apart the saved states are that an edit falls back to (docs/TUNING.md).

## The agent workload

The `agent` workload measures what an agent client asks of a server: a long prompt with tool definitions,
a thought before each answer, and short tool calls. It is the workload to use for speed decisions about
agent use. The other workloads each show one part of it.

Each run sends 3 turns, and the server generates each of them in full:

1. Turn 1 sends the ledger, the task and the tools. Its prompt has a new tag, so the server reads it in full.
2. Each later turn sends the conversation so far, the last reply as the stream gave it (thought, content and
   tool calls) and the answer of each tool call. A reply without a tool call gets a short follow-up question
   from the user instead.

The tools act on a small project that the tool keeps in memory: the ledger, as `data/ledger.txt`, and the
script `tools/report.py`. Their answers are computed, not fixed: `run_command` prints what the script prints
for the ledger, and after a correct `edit_file` it prints the fixed totals. Thus the same calls get the same
answers, but different replies lead to different turns. Compare runs only when their token counts are close.

Each turn reports:

| Field | Meaning |
|---|---|
| `prompt_tokens`, `cached_tokens` | From the turn's `usage`. |
| `reread_tokens` | `prompt_tokens - cached_tokens`: the tokens the server read for the turn. In a later turn, an ideal cache reads only the tools' answers and the template's tokens around them. |
| `thought_tokens` | The thought's streamed text, tokenized again by the server's `POST /tokenize`. `null` when the server has no such endpoint. |
| `text_tokens` | `completion_tokens - thought_tokens`: the end of the thought, the content and the tool calls. |
| `thinking_tok_s` | Thought tokens after the first, over the time from the thought's first streamed piece to its last. |
| `text_tok_s` | Text tokens over the time from the thought's last piece to the reply's last piece. |
| `generate_tok_s` | Reply tokens after the first, over the time from the first piece to the last. |
| `server_prompt_tok_s`, `server_generate_tok_s` | The server's own clock, as in the other workloads. |
| `tools` | The names of the tools that the reply called. |

A run reports the same rates over its 3 turns (the tokens of all timed spans over their time),
`first_prompt_tok_s` (turn 1's `server_prompt_tok_s`), `reread_tokens_per_turn` (the mean of turns 2 and 3)
and the token totals. The summary has the median and range of each.

Limits:

- The split between thought and text is an estimate. Tokenizing the thought's text again can give a few
  tokens more or less than the model generated.
- permalloy sends a tool call whole when it is complete. Thus `text_tok_s` counts the time from the end of the
  thought to the end of the call, not the time of each token.
- The draft counters cover the whole reply, thought and text together.

## The completion endpoint

With `--endpoint completion` the tool does not use `/v1/chat/completions`. It does what an app that keeps token
ids does:

1. Render each request's messages in the Qwen4 chat protocol, as the engine's renderer (`src/chat.zig`) does.
   Scaffolding is tokenized with control tokens recognized, message data without.
2. Tokenize each segment with the server's `/tokenize`.
3. Send the ids to `/completion`, streamed, with the same seed and sampling fields.

The two endpoints can sample differently, so their rates can differ. The token counts come from the ids: the
prompt is the ids sent, the reply is the ids received less the stop token. `cached_tokens` is the server's
`cache_n`. `server_generate_tok_s` is `predicted_n / predicted_ms`, as on the chat endpoint. The tool reads
the reply's text with the server's `/detokenize` and parses its thought, content and tool calls in the Qwen4
format. `output_chars` counts that text.

In the `turns` and `agent` workloads, each later turn sends the last turn's prompt and reply ids back as they
came. Only the end of the reply's turn, the tools' answers (or the user's follow-up) and the generation prompt
are rendered anew. In the `agent` workload, the thought's tokens are counted from the ids (the ids before
`</think>`), not estimated by tokenizing the text again, and the thinking and text rates use the time each id
came. `--drop-reasoning` needs the chat endpoint.

The renderer supports text content only. Its tests check the order of the control tokens against the
reference encoder's ids in `tests/fixtures/oracle.json`. To check the full ids with a model, run both endpoints
with the same `--tag` and compare the `prompt_tokens` of each workload: they must be equal.

## Compare two results

```sh
python3 -I bench/bench.py --compare before.json after.json
```

For each workload in both files, the command prints the median and the range (minimum to maximum) of
`prompt_tok_s`, `generate_tok_s` and, when present, `thinking_tok_s`, `text_tok_s`, `server_generate_tok_s`,
`draft_accept_rate`, `reuse_share`, `turn2_prompt_s` and `reread_tokens_per_turn`, then B / A of the medians. The last
column says `overlap` when the two ranges overlap: the difference is then within the run-to-run spread, and
more runs are needed before you call it a gain or a loss. `apart` means the ranges do not overlap. The command
prints a note when the two results used a different `--seed`, `--temperature`, `--top-p`, `--top-k`,
`--samplers` or `--thinking`. It prints a warning when they used a different `--context-records` or
`--long-records`: the prompt length changes the rates themselves, so the two results are not comparable. A
result without `context_records` (made before that option) counts as 0.

When you publish a result, also state the machine, its memory, the operating system, the model file and
the server's options. A number without these conditions cannot be compared.

## Run several engine configurations

`sweep.py` starts permalloy itself, once per configuration and launch, and runs `bench.py` against each start:

```sh
python3 -I bench/sweep.py plan.json --out-dir results/first
```

The plan is a JSON file. The top of `sweep.py` shows its fields. In short:

- `binary` and `model`: the engine build (usually `out/permalloy-bench`) and the model's first file.
- `configs`: a list of named configurations, each with a `profile`, the `env` settings (`PERMALLOY_*`) and,
  if needed, extra `bench_args` and `server_args`.
- `bench_args`: the `bench.py` options for every configuration, for example the sampling that your clients send.
- `launches` (default 2): how many times each configuration starts. The runner starts them in turn
  (A B A B), so a slow period of the machine falls on every configuration.

Rules that the runner applies:

1. Every launch runs under `sandbox/server.sb` with `--no-warm --slots 1`.
2. The server gets only the plan's `PERMALLOY_*` settings. The runner drops the ones in its own
   environment.
3. Before anything starts, the runner looks for every setting name in the binary. If one is missing, it
   stops: a build without the setting ignores it and measures the default.
4. The runner stops if the port is in use, so it never measures a server that was already running.

The runner prints one table: the client and the server generation rates of every workload as
median[min-max] over all runs of all launches. Below the table, one line for each configuration gives the
totals of the server log's evidence lines: prompt token counts (every request, the probes and the warm-up
included), drafts by phase, `PERMALLOY_DRAFTLOG` ranks of the missed drafts, `PERMALLOY_STALLS` lines, barriers
for each decode forward, and `PERMALLOY_WIDE_TWIN` rows. The server logs, the `bench.py` results and
`sweep.json` stay in the output folder. `--dry-run` prints the launches without running them.

## Test the tool

The tests run the tool against `fake_server.py`, a small server with known speeds. They need no model.

```sh
python3 -I bench/test_bench.py
python3 -I bench/test_sweep.py
```

To try the tool by hand, start the fake server in one terminal and run the tool in another:

```sh
python3 -I bench/fake_server.py --port 8099
python3 -I bench/bench.py --url http://127.0.0.1:8099 --runs 1
```

## Where a forward's time goes by its rows

`bench/profile_rows.py` reads a server log of the bench build run with `PERMALLOY_PROFILE=1`. It prints, for each
kernel or weight, the milliseconds of a decode forward at each number of rows, and how much one more row adds.
Give it a second log from the same build run with `PERMALLOY_TIMING=1` to scale the profile's milliseconds to the
real GPU time of each forward. The profile alone runs each dispatch on its own and is 1.3 to 3 times slower.

```sh
python3 -I bench/profile_rows.py profile.log timing.log --rows 2-5
```

`--request N` keeps one request's tables. Its tests run without a server: `python3 -I bench/test_profile_rows.py`.
