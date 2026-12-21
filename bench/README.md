# bench

`bench.py` measures how fast a running chat server reads a prompt and generates a reply. It works with
any server that offers the OpenAI chat completions API with streaming, so you can compare openmx with
other engines on the same prompts. It needs only Python 3 and its standard library (tested with Python 3.15).

## Run it

1. Start the server and wait until it has loaded the model.
2. Run the tool against it:

   ```sh
   python3 -I bench/bench.py --url http://127.0.0.1:8080 --out result.json
   ```

3. Read the progress lines on standard error. Read the full result in `result.json`.

The tool sends 2 requests per run, 3 runs per workload and 1 warm-up request: 25 requests with the
defaults. It runs one request at a time.

Useful options (run `--help` for all of them):

| Option | Default | Effect |
|---|---|---|
| `--url` | `http://127.0.0.1:8080` | Server base URL. A URL that ends in `/v1` also works. |
| `--model` | first entry of `/v1/models` | Model name to send. |
| `--runs` | 3 | Measured runs per workload. |
| `--workloads` | `prose,code,copy,long` | Comma-separated subset. |
| `--seed` | 1 | Sampling seed sent with every request. |
| `--temperature` | 0 | Sampling temperature. |
| `--thinking` | `server` | `on` or `off` sends `chat_template_kwargs.enable_thinking`; `server` sends nothing. |
| `--long-records` | 400 | Ledger entries in the long workload. More entries make a longer prompt. |
| `--tag` | current time | Base of the per-request prompt tags (see below). |
| `--api-key-env` | none | Name of an environment variable that holds a bearer token. |
| `--out` | standard output | File for the JSON result. |

## Workloads

All prompts are written for this tool and are in `bench.py`.

| Name | Request | Reply limit | What it shows |
|---|---|---|---|
| `prose` | A short story to write | 512 tokens | Plain text generation. |
| `code` | A Python class with unit tests | 768 tokens | Code generation. |
| `copy` | A 50-line file and a one-word rename, with a `write_file` tool | 1536 tokens | A tool call that repeats most of the prompt. Engines that draft from the prompt are fastest here. |
| `long` | A generated ledger and one question about it | 128 tokens | Prompt read speed on a long context. The reply is short, so the tool usually reports no generation speed for it (see Method). |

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
   `generate_tok_s: null` and a `generate_note` that says why.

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
  `--thinking`.
- A reply can end before its limit. Compare runs only when `completion_tokens` are close.

## Result

The JSON result has the settings at the top and one entry per workload. Each workload has a list of runs
and a summary with the median, minimum and maximum of the two rates, the time to first output and the
reply length. The summary rounds every value to two decimals.

```json
{
  "tool": "openmx-bench",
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
          "output_chars": "<int>"
        }
      ],
      "summary": {
        "prompt_tok_s": {"median": "<float>", "min": "<float>", "max": "<float>"},
        "generate_tok_s": {"median": "<float or null>", "min": "<float or null>", "max": "<float or null>"},
        "first_output_s": {"median": "<float>", "min": "<float>", "max": "<float>"},
        "completion_tokens": {"median": "<float>", "min": "<int>", "max": "<int>"}
      }
    }
  }
}
```

`first_output_s` is the time to the first streamed text. openmx sends a tool call whole when it is
complete, so for the `copy` workload this time is close to the total time.

When you publish a result, also state the machine, its memory, the operating system, the model file and
the server's options. A number without these conditions cannot be compared.

## Test the tool

The tests run the tool against `fake_server.py`, a small server with known speeds. They need no model.

```sh
python3 -I bench/test_bench.py
```

To try the tool by hand, start the fake server in one terminal and run the tool in another:

```sh
python3 -I bench/fake_server.py --port 8099
python3 -I bench/bench.py --url http://127.0.0.1:8099 --runs 1
```
