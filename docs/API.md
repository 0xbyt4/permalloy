# HTTP API reference

This page describes the HTTP API of the server. It is written from the source code
(`src/api.zig`, `src/http.zig`, `src/chat.zig`, `src/main.zig`). The unit tests hold the refusals and the shapes of the
replies to it, and `tests/api.py` runs the chat endpoint against a running server ([TESTING.md](TESTING.md)).
Items marked **Not confirmed** are what the code suggests, but nobody checked them against a running server.

New here? Read [Using OpenAI client libraries](#using-openai-client-libraries), [Not supported](#not-supported) and the
[minimal request](#minimal-request). The rest is reference.

## Overview

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness check. |
| `GET` | `/v1/models` | The one loaded model. |
| `POST` | `/v1/chat/completions` | OpenAI-style chat completions, with and without streaming. |
| `POST` | `/completion` (also `/completions`) | llama-server-style completion over token ids. |
| `POST` | `/tokenize` | Text to token ids. |
| `POST` | `/detokenize` | Token ids to text. |
| `POST` | `/slots/N/erase` | Empties a conversation slot. See [Conversation slots](#conversation-slots). |
| `POST` | `/slots/N/save` | Writes a conversation to disk. See [Conversations on disk](#conversations-on-disk). |

Any other path returns `404` with a message that lists the endpoints. A wrong method on any of these paths returns `405`.
`/v1/completions` and `/v1/embeddings` do not exist.

The examples use port 8080, the default. Change it with `--port N`.

## Using OpenAI client libraries

Set the base URL to `http://127.0.0.1:8080/v1` and any API key. The server does not read the
`Authorization` header. `reasoning_content` is not an OpenAI field; read it from the raw response if your
client drops it. The `openai` package for Python, version 2.54.0, was run against the server on 2026-12-25: the model list, a chat
with and without thinking, streaming, a tool call and its answer, a picture and a refused request all work.

## Not supported

- More than one choice (`n` > 1).
- JSON mode, JSON schema output, grammars.
- Forced tool calls (`tool_choice` `"required"` or a named function).
- Image URLs other than base64 `data:` URLs.
- Audio and video input.
- `/v1/completions` (the OpenAI text completion endpoint), `/v1/embeddings`, `/v1/responses`.
- Listening on any address other than `127.0.0.1`.

## Connection rules

- The server listens on `127.0.0.1` only. There is no option to listen on another address.
- There is no authentication and there are no CORS headers. Any local process can call the API.
- The server refuses requests that a web page in a local browser could send. This blocks DNS rebinding and
  cross-site requests:
  - The `Host` header must be `127.0.0.1`, `localhost` or `[::1]`, followed by the server's port
    (for example `Host: 127.0.0.1:8080`). Any other host gives `403`. A request without `Host` gives `400`.
    A reverse proxy in front of the server must send one of these values. Such a proxy takes away the protection of
    these rules: it must ask for a password itself and refuse foreign `Host` and `Origin` headers.
  - An `Origin` header, when present, must be a loopback origin: `http://` or `https://` followed by
    `127.0.0.1`, `localhost` or `[::1]`, on any port. Any other origin, `null` included, gives `403`.
  - A `POST` must have `Content-Type: application/json` (parameters such as `; charset=utf-8` are allowed).
    A missing or other type gives `415`. Note: `curl -d` alone sends a form type; add
    `-H 'Content-Type: application/json'`.
  - A `Host`, `Origin` or `Content-Type` header sent twice is refused (`400`, `403` or `415`).
- Each connection carries one request. Every response has `Connection: close`.
- A request body needs a `Content-Length` header. A `Transfer-Encoding` header (chunked upload) gives `411`.
- The request head may be 64 KiB at most. Past that limit the server returns `431`.
- The request body may be 512 MiB at most. A larger `Content-Length` gives `413`.
- The arrays and objects of a request body may nest 512 levels deep at most. A deeper body gives `400`
  with the message `request body nests deeper than 512 levels`. The same limit holds for tool call `arguments`
  given as a string of JSON (see the table of message errors below).
- A request body may hold 2,097,152 values at most, and so may tool call `arguments` given as a string. A body with more
  gives `400` with the message `request body holds more than 2097152 values`.
- The body must be a JSON object. A body that is not JSON gives `400` with the line and column where it stops being
  JSON. A key that comes twice in an object counts as its last. Half a surrogate pair (`"\ud83d"` alone, which JavaScript
  and Python write for a text cut inside an emoji) is read as U+FFFD.
- The bodies of all requests in progress may be 1 GiB together (by their `Content-Length`). A request past
  that limit gets `503` with the message `server busy: too many requests at once`.
- The server serves 64 connections at once. Connection 65 gets the same `503` and the server closes it.
- A refused request may still be on its way when the reply goes out. The server then reads and drops the rest, so
  that the client gets the reply and not a broken connection. It closes when the client closes, pauses for 2
  seconds, or has sent for 60 seconds.
- One receive waits 10 seconds at most, and the whole request (head and body) must arrive in 60 seconds.
  When a receive waits too long, the server closes the connection without a reply. When the 60 seconds
  pass, the server returns `408`.
- The server sends `100 Continue` when the client sends `Expect: 100-continue`.
- The server ignores the query string (`?...`) of the path.
- The server runs one generation at a time. Other generation requests, `/slots/N/erase` and `/slots/N/save` wait in
  line and are served in the order they came. There is no wait timeout. The waiting requests count toward the 64
  connections. A request whose client closes the connection leaves the line within a second, and does nothing.
- When the client closes the connection, the server stops the work at the next prompt chunk or the next token.
  A connection reset counts the same. A client that only shuts its sending side after the request (a half-close)
  also counts as gone, because the server cannot tell it from a full close. The next request in line then
  starts. The cut reply stays in its slot as a reply that ended at that token, the same as one cut by
  `max_tokens`, so a later request that shares its tokens can reuse them.
- A client that stops reading for 30 seconds makes the send fail. The server then ends the reply.
- A server with `--conversations` that is told to end does the same to every client: it stops at the next prompt chunk
  or the next token and closes the connections. A streamed reply then ends without `[DONE]`.
  What is sent by then still reaches a client that reads. One that takes nothing for a second, or that needs more than
  5 seconds for the rest, loses the rest, so that it does not hold up the end.

### Before the model has loaded

The server accepts connections while the model loads. Until the load is complete, every request that passes the
connection rules gets this reply (one that does not is refused as after the load):

```
HTTP/1.1 503 Service Unavailable

{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}
```

Poll `/health` until it returns `200`.

## Errors

After the load, errors have the OpenAI shape:

```json
{"error":{"message":"`messages` is required","type":"invalid_request_error","code":null}}
```

- `type` is `invalid_request_error` for a 4xx status and `server_error` for a 5xx status.
- `code` is `null`, except for a prompt that is too long for the context:
  `context_length_exceeded` on `/v1/chat/completions` and `exceed_context_size_error` on `/completion`.
- A `500` carries the internal error name as `message` (for example `OutOfMemory`).
- A `503` with the message `server busy: too many requests at once` means that the server was at its
  connection limit or body budget (see [Connection rules](#connection-rules)). It is not the `Loading model`
  reply. Send the request again later. The connection limit applies also while the model loads.
- A `408` with the message `the request did not arrive in time` means that the request head and body took
  more than 60 seconds to arrive.
- A request refused by the [connection rules](#connection-rules) gets one of these messages:
  `403` "the Host header must be 127.0.0.1, localhost or [::1] with this server's port",
  `403` "requests from web pages are only taken from a loopback origin",
  `415` "a POST body must be sent as Content-Type: application/json".
- If the error happens after a stream has started, the server sends the same JSON object as one SSE event
  (`data: {...}`). The HTTP status is then already `200`. No `[DONE]` follows.
- `LogitsNotFinite` means that the model's scores for a token were not numbers: a damaged model file, or a bias or
  penalty too large to add.
- `GpuCommandFailed` and `GpuTimeout` mean that the GPU failed, or did not answer for 120 seconds. The server
  sends a token only after the GPU reports that the forward it came from completed. So all text before the
  error is correct. The next request starts from an empty slot and reads its whole prompt again.
- After 5 requests in a row that end in one of these two errors, the server sends the last error, writes
  `the GPU failed in 5 requests in a row: the server ends (exit status 75)` to stderr and exits with status 75.
  A request that goes well sets the count back to 0. A supervisor can start the server again on this status.

A field that the server uses must have the type this page gives it, on every endpoint. Another type gives `400` with the
field's name, for example `` `max_tokens` must be a whole number, not a string ``. `null` counts as absent. A whole number may
be written as `100` or `100.0`.

A message that cannot be read gives `400` with its place in `messages`, counted from 0:

| Message | Cause |
|---|---|
| `` `messages[2].role` must be ... `` | The message has no `role`, or another one than those named. |
| `` `messages[2].content` must be ... `` | A content part has no `type`, or a `type` other than `text`, `image_url` or `image`, or no picture where the type says one; or `content` is not a string, a list or null. |
| `` `messages[2].tool_calls`: a call's `arguments` must be ... `` | An assistant tool call has `arguments` that are not a JSON object, a JSON string of one, or a list of objects, or that nest deeper than 512 levels. |

## GET /health

```sh
curl -s http://127.0.0.1:8080/health
```

```json
{"status":"ok","images":true}
```

`images` is `true` when the server loaded the vision tower (the mmproj file). Only then can requests contain pictures.

## GET /v1/models

```sh
curl -s http://127.0.0.1:8080/v1/models
```

```json
{"object":"list","data":[{"id":"<model name>","object":"model","created":1766000000,"owned_by":"permalloy"}]}
```

- `id` is the `general.name` key of the GGUF file. If the file has no such key, `id` is the file name
  without the shard suffix and without `.gguf`.
- `owned_by` is a fixed string in `src/api.zig`.
- `created` is the time of the request in Unix seconds, as llama-server gives it. OpenAI's model object has
  this field, and some clients expect it.

## POST /v1/chat/completions

### Minimal request

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name three prime numbers."}]}'
```

A `POST` without `Content-Type: application/json` gives `415` (see [Connection rules](#connection-rules)).

### Request fields that the server uses

| Field | Effect |
|---|---|
| `messages` | Required. A list of at least one message. See [Messages](#messages). |
| `stream` | `true`: server-sent events. Default `false`. |
| `stream_options.include_usage` | `true`: one extra chunk with `usage` before `[DONE]`. |
| `max_completion_tokens`, `max_tokens` | Limit on generated tokens. `max_completion_tokens` wins when both are set. The limit counts reasoning tokens, content tokens and tool call tokens. No limit by default or below `0` (`-1`), except the context. `0` runs the prompt and writes nothing. |
| `temperature` | Default: the model file's `general.sampling.temp`, else `1.0`. `0` or less: always the likeliest token. |
| `top_k` | Default: the model file's `general.sampling.top_k`, else `0`. `0`: no top-k cut. |
| `top_p` | Default: the model file's `general.sampling.top_p`, else `1.0`. |
| `seed` | Seed of the random generator, a whole number up to 2^64 - 1. The server uses the absolute value. Default, and for `-1` as in llama-server: taken from the clock. |
| `stop` | A string or a list of strings. See [Stop sequences](#stop-sequences). |
| `tools` | A list of function tools, each with a name (`400` for one without, such as another server's built-in tools). See [Tool calls](#tool-calls). |
| `tool_choice` | Only `"none"` has an effect: the server then leaves the tools out of the prompt. |
| `parallel_tool_calls` | `false`: the reply ends after the first complete tool call. Default `true`. |
| `reasoning_effort` | See [Reasoning](#reasoning). |
| `enable_thinking`, `chat_template_kwargs.enable_thinking` | `false` turns reasoning off. |
| `logprobs`, `top_logprobs` | See [Log probabilities](#log-probabilities). |
| `n` | Must be `1` (or absent). Any other value gives `400`. |
| `response_format` | Only `{"type":"text"}` is accepted. Any other `type` gives `400` (no JSON mode, no JSON schema). |
| `id_slot` | See [Conversation slots](#conversation-slots). Not an OpenAI field; llama-server uses this name. |
| `samplers` | Not an OpenAI field. When it is set, the request gets the sampler rules of [`/completion`](#post-completion). See below. |

Without `samplers`, the sampler applies its steps in this order: top-k, then temperature, then top-p.
`top_p` then takes its share of the mass of the candidates that are left, not of the whole vocabulary.
The sampler sees only the 64 likeliest tokens of each step. So `top_k` values above 64 act as 64.

With `samplers`, the request uses the rules of `/completion`. The order of the steps is the order of the
names. `top_p` takes its share of the whole vocabulary's mass, as in llama.cpp. `min_p`, `repeat_last_n`,
`repeat_penalty`, `frequency_penalty` and `presence_penalty` then have an effect, as on `/completion`. The
penalties apply only when `penalties` is the first name. An unknown name gives `400`. Use this to sample as a
llama-server client does, for example `"samplers": ["top_p", "top_k", "temperature"]`.

### Request fields that the server ignores

The server ignores every field that the table above does not list. Examples: `model`, `logit_bias`, `user`,
`metadata`, `store`, `service_tier`. Without `samplers` it also ignores `min_p` and the penalty fields.
A `null` value counts as absent for every top-level field.

### Messages

Each message is an object with `role` and `content`.

| Role | Rendering |
|---|---|
| `system` | A system turn. |
| `developer` | The same as `system`. |
| `user` | A user turn. |
| `assistant` | A past assistant turn. It may have `reasoning_content` (or `reasoning`) and `tool_calls`. |
| `tool` | A tool result. Use `tool_call_id` to tie it to a call. |

`content` can be:

- a string;
- `null` or absent (an empty turn);
- a list of parts. A part is a string, `{"type":"text","text":"..."}`, or an image part
  (see [Images](#images)).

The server always starts the prompt with its own system turn: `Reasoning effort is set to <level>.`
The tool list goes into that turn. Your own system messages follow as separate system turns.

Consecutive `tool` messages are put in the order of the calls in the assistant message before them,
matched by `tool_call_id` (or `id`). If one of them has a missing or unknown id, the run keeps its input order.

The text of a message is data. A control token in it (for example `<|im_end|>`) stays plain text and
does not end the turn.

### Reasoning

Qwen4 writes a thought before its answer. The server returns the thought in `reasoning_content`,
apart from `content`.

| Request | Level |
|---|---|
| no `reasoning_effort` | `high` |
| `"off"`, `"none"` | off |
| `"minimal"`, `"low"` | `low` |
| `"xhigh"`, `"max"` | `xhigh` |
| any other string (`"medium"`, `"high"`, ...) | `high` |
| `enable_thinking: false` (top level or in `chat_template_kwargs`) | off, whatever `reasoning_effort` says |

At level off, the prompt closes the think block, so the reply has no `reasoning_content`.
The thought counts against `max_tokens`. A small `max_tokens` can end the reply before any `content`.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"reasoning_effort":"off","max_tokens":200,
       "messages":[{"role":"user","content":"Say hello in one word."}]}'
```

### Response (no stream)

```json
{
  "id": "chatcmpl-6943058000001",
  "created": 1766000000,
  "model": "<model name>",
  "object": "chat.completion",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "2, 3 and 5.",
      "reasoning_content": "..."
    },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 31,
    "completion_tokens": 120,
    "total_tokens": 151,
    "prompt_tokens_details": {"cached_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 104}
  },
  "timings": {"cache_n": 0, "prompt_n": 31, "prompt_ms": 20.000, "prompt_per_second": 1550.000,
              "predicted_n": 121, "predicted_ms": 1100.000, "predicted_per_second": 110.000}
}
```

(The numbers in this example are made up to show the shape.)

- `id` is `chatcmpl-` and a hexadecimal number made of the time and a request counter. It does not repeat, also
  not after a restart of the server.
- `reasoning_content` is there only when the thought is not empty.
- `content` is `null` when the reply has tool calls and no text.
- `completion_tokens` does not count the token that ended the reply. `reasoning_tokens` is the part of it that the
  thought took, its closing `</think>` included.
- `cached_tokens` is the number of prompt tokens that the server did not run again (see
  [Conversation slots](#conversation-slots)).
- `draft_n`, `draft_n_accepted`, `draft_repeat_n` and `draft_repeat_n_accepted` are not OpenAI fields. They
  are in `usage` only when the reply checked at least one draft. They mean the same as in the `timings` of
  [`/completion`](#post-completion). `draft_n_accepted / draft_n` is the share of drafts that the model kept.
- `timings` is not an OpenAI field. It is the `timings` object of [`/completion`](#post-completion), with the
  same fields and the same clock: `predicted_ms` starts after the prompt has run, so it does not count the
  prompt, the HTTP exchange or the client. `predicted_n` counts the token that ended the reply, so it can be
  one more than `completion_tokens`.

`finish_reason`:

| Value | When |
|---|---|
| `stop` | The model ended the reply, or a stop sequence matched. |
| `tool_calls` | The model ended the reply and the reply has at least one tool call. |
| `length` | The token limit or the end of the context stopped the reply. |

### Streaming

With `"stream": true`, the response is `text/event-stream`. Each event is one line `data: <json>`
and a blank line. The stream ends with `data: [DONE]`, then the server closes the connection.

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"stream":true,"stream_options":{"include_usage":true},
       "messages":[{"role":"user","content":"Count to five."}]}'
```

The events come in this order:

1. A first chunk with `"delta":{"role":"assistant","content":""}`.
2. Chunks with `"delta":{"reasoning_content":"..."}` while the model thinks.
3. Chunks with `"delta":{"content":"..."}` for the answer.
4. One chunk per tool call, with `"delta":{"tool_calls":[{...}]}`. Each tool call comes whole in one chunk,
   with `index`, `id`, `type`, `function.name` and the complete `function.arguments`. The server does not
   stream the arguments in parts.
5. A last chunk with `"delta":{}` and `finish_reason` set. It also has `timings` (see above), after `choices`.
6. With `include_usage`: a chunk with `"choices":[]` and `usage`.
7. `data: [DONE]`.

Every chunk has `id`, `created`, `model` and `"object":"chat.completion.chunk"`. Before the last chunk,
`finish_reason` is `null`.

Text comes out only when it is final:

- The server holds back the leading and trailing whitespace of each part (thought, answer).
- It holds back an incomplete UTF-8 character until the next token completes it.
- It holds back a tail of the answer that may be the start of a stop sequence.

So a chunk can hold more than one token of text, and some tokens produce no chunk.

### Stop sequences

- `stop` applies to the answer text only. It does not apply to the thought or to tool calls.
- The matched stop sequence and all text after it are not in the reply.
- A match ends the reply with `finish_reason` `stop`.
- There is no limit on the number of stop sequences. An empty string is ignored. A list item that is not a
  string gives `400`.

### Tool calls

Send tools in the OpenAI form:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
  "reasoning_effort":"low",
  "tools":[{"type":"function","function":{
    "name":"get_time",
    "description":"Current time in a time zone",
    "parameters":{"type":"object","properties":{"zone":{"type":"string"}},"required":["zone"]}}}],
  "messages":[{"role":"user","content":"What time is it in UTC?"}]
}'
```

A tool can also be a bare function schema (`{"name":...,"parameters":...}`) or `{"function":{...}}`
without `type`. The server wraps both forms as `{"type":"function","function":...}`.

A reply with a call:

```json
"message": {
  "role": "assistant",
  "content": null,
  "reasoning_content": "...",
  "tool_calls": [{
    "id": "call_69430580000020",
    "type": "function",
    "function": {"name": "get_time", "arguments": "{\"zone\":\"UTC\"}"}
  }]
},
"finish_reason": "tool_calls"
```

- `id` is `call_`, the hexadecimal number of the reply's `id`, then the call's position in the reply.
- `arguments` is the text of a JSON object.
- The model writes each parameter value as text. The server turns it into JSON with the tool's schema:
  - A parameter of type `string` stays a string. If the type is a list that has `"string"`, or a choice
    (`anyOf`, `oneOf`) with a string in it, it stays a string.
  - A parameter of type `boolean` becomes `true` or `false` when the text is `true` or `false` in any case.
  - Any other value becomes the JSON it parses as. If it does not parse, it becomes a string.
  - Of a parameter that the model writes twice, the last value counts.
- A call without its closing tag counts if its function is complete and the model ended the reply.
- A call that the token limit or the end of the context cuts is dropped; `finish_reason` is then `length`.
- A call that the server cannot read (no function name, or not in the model's call format) comes back as text in
  `content`, from `<tool_call>` on. The reply is then not empty, and `finish_reason` is `stop` if it has no other call.
- The server does not check the arguments against the schema. It does not force a call:
  `tool_choice` values `"required"` and `{"type":"function",...}` act as `"auto"`.

Send the result back as a `tool` message after the assistant message with the call:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
  "tools":[{"type":"function","function":{"name":"get_time",
    "parameters":{"type":"object","properties":{"zone":{"type":"string"}}}}}],
  "messages":[
    {"role":"user","content":"What time is it in UTC?"},
    {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
      "function":{"name":"get_time","arguments":"{\"zone\":\"UTC\"}"}}]},
    {"role":"tool","tool_call_id":"call_1","content":"12:00"}
  ]
}'
```

In a past assistant message, `arguments` can be a JSON string (the OpenAI form), an object, or a list of
objects. A key that comes twice in an object counts as its last. Send back the `reasoning_content` of past turns if you
have it. The prompt then matches the tokens that the slot holds, and the server does not run them again. Where the model
wrote a call's JSON value in another form than `[1, 2]`, or `True` for a boolean, the prompt parts from the slot there and
the rest of that reply is read again.

### Log probabilities

With `"logprobs": true`, the reply has `logprobs.content`: one entry per generated token.

```json
{"token":"Hello","logprob":-0.012345,"bytes":[72,101,108,108,111],
 "top_logprobs":[{"token":"Hello","logprob":-0.012345,"bytes":[...]}, ...]}
```

- `top_logprobs` has `top_logprobs` entries (0 to 20; values outside are clamped), likeliest first.
- `logprob` comes from the raw logits at temperature 1, before top-k and top-p.
- `token` is the token's vocabulary string, not decoded text. A byte-level token can look different from
  the text it stands for.
- There is an entry for every generated token: thought tokens, answer tokens, tool call tokens and control
  tokens (for example `</think>`). So the entries do not line up with `content` alone.
- In a stream, each chunk carries the entries of the tokens since the chunk before it.
- With the `fast` profile (the default) on GPUs with matrix units (M5) and Metal 4.1 (macOS 27), a request for log
  probabilities runs the whole head of the model file, which takes about 0.8 ms more a forward. In forwards of 3
  rows or more that head runs on the `dense_tile` kernel, which rounds the activations to halfs. That holds
  on an M5 before macOS 27 too. On M1 to M4 they come from the head in the model file as it is, and with `--profile exact` from its values at full precision.

### The same reply again

One build on one Mac, with `--profile exact`:

- **At temperature 0** a request gives the same reply with drafts and without (`--no-mtp`), and the same reply again as long as the
  server reads the same part of its prompt. `tests/api.py` checks both, over up to 250 tokens.
- **The first reply and a repeat of it can differ**, at temperature 0 too. The first time the server reads the whole prompt in a chunk;
  the next time its slot holds nearly all of it, and only the end is read, in other forwards (`cached_tokens` in `usage`). The sums then
  differ in the last bits, and a near tie can fall the other way.
- **Other requests** change a reply in the same way only: the server runs one generation at a time, but another conversation can take
  the slot, and the prompt is then read from its start.
- **Above temperature 0** a seed mostly gives the same reply again, but not always. Which drafts are made follows the times and the
  rates the server has measured, and the drafts take part in the draw. The distribution stays that of the model.

With `--profile fast`, at temperature 0 too, a reply can also depend on its drafts, since the sums of a row depend on how many
rows a forward has.

### Images

Images need the vision tower (`--mmproj <file>`, or an `mmproj*.gguf` file next to the model).
Check `GET /health`: `images` must be `true`.

An image part is one of:

```json
{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0..."}}
{"type":"image_url","image_url":"data:image/png;base64,iVBORw0..."}
{"type":"image","image":"data:image/png;base64,iVBORw0..."}
```

- The URL must be a `data:` URL with `;base64,`. The server does not fetch `http` or `https` URLs.
- The picture must be PNG, JPEG, WebP, GIF, HEIC (or HEIF) or BMP. The server reads the format from the
  bytes. The MIME type in the URL is not checked. Of a GIF, only the first frame is used.
- A picture is turned upright as its EXIF orientation says. Its transparent parts are white.
- The base64 text must have no line breaks or spaces.
- One picture may be 16384 pixels on a side and 67,108,864 pixels in total at most.
- The long side of a picture may be at most 200 times its short side.
- One request may hold 32 pictures at most.
- `detail` is ignored.

```sh
IMG=$(base64 -i photo.jpg | tr -d '\n')
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":[
        {"type":"text","text":"What is in this picture?"},
        {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'"$IMG"'"}}]}]}'
```

For a large picture the body can be longer than the shell's argument limit. Then write the JSON to a file
and send it with `-d @request.json`.

The server keeps the encoded rows of the last 32 pictures. A picture that comes again (the same bytes)
is not encoded again. The kept rows take up to about 19 MB a picture (2,304 rows of 2,048 floats), so up to
about 600 MB for 32 large pictures. A picture counts as many prompt tokens as it has rows. The fewest rows a picture can
have depends on the vision tower. The server counts the rows from the sizes that the files declare, and refuses a
prompt that does not fit the context before it encodes any picture.

Image errors (all `400`):

| Message | Cause |
|---|---|
| `images need the model's vision tower: start permalloy with --mmproj` | No vision tower is loaded. |
| ``an image must be a base64 `data:` URL of a picture ImageIO reads`` | Not a base64 `data:` URL, bad base64, or bytes ImageIO cannot decode. |
| `a picture may be at most 16384 pixels on a side and 67108864 pixels in all` | The picture is too large. |
| `a picture must be PNG, JPEG, WebP, GIF, HEIC or BMP` | ImageIO knows the format, but the server does not take it (for example TIFF, TGA or camera RAW). |
| `a picture's file is damaged or cut short` | A part of the file is missing or wrong. In a GIF or a WebP, damage that does not change the file's length can stay unseen. |
| `a picture's long side may be at most 200 times its short side` | The picture is too thin. |
| `a request may hold at most 32 pictures` | More than 32 pictures. |
| `two pictures of this request share an image id: send them in separate requests` | Two different pictures in one request have the same 31-bit id (about one chance in 2^31 per pair). |

### Conversation slots

The server keeps the token state of up to 4 conversations, one per slot (`--slots N`, 1 to 4, default 4).
A slot takes memory for what it needs, in steps of 8,192 tokens (0.25 GB each for Qwen4 35B-A3B), not for the whole
context. Before a request runs, its slot gets room for the prompt and for the reply's most tokens (`max_tokens`,
`n_predict`; without them, the whole context). So a reply never stops to grow. A slot that has 32,768 tokens or more
over the need of its next request gives them back.

If the memory for that room is missing, the request fails with `500` "not enough memory for this conversation's
length; the server keeps what it holds". The slot keeps the part of the prompt that it already held.

`POST /slots/N/erase` (body `{}`) empties slot N and gives its memory back, down to one step. It answers
`{"erased":true}`, or `400` if there is no such slot. With `--conversations` it deletes the slot's file first, also
one that this server did not take up.

For each request the server picks a slot:

1. If the request has `id_slot` (0 to the slot count minus 1), it uses that slot.
2. Else it uses the slot that saves the most reading, if at least half of what that slot holds is a prefix of the
   prompt. The next turn of a conversation always goes back to its slot, however much it adds.
3. Else it uses the slot that costs the least to lose: the tokens it holds, divided by the number of requests since its
   last use. So a short side request does not push out a long conversation.

In cases 1 and 3, if another slot has a saved state for a longer prefix of the prompt, the server copies that prefix
to the chosen slot. The other slot stays as it is.

The server runs only the part of the prompt after the prefix that it could take over. It has a saved state at some
places of a conversation only, so this can be less than the shared prefix: about every 8,192 tokens, near the end of the
first prompt, near the end of the last prompt, and in the last reply. `usage.prompt_tokens_details.cached_tokens` shows
the part that did not run. An `id_slot` outside the range is ignored.

### Conversations on disk

With `--conversations DIR` the slots outlive the server. Without it, the server writes no file, and `/slots/N/save` is a
`400`.

- **End.** On SIGINT, SIGTERM or SIGHUP the server stops the reply that runs, writes every slot to `DIR/conversation-N`,
  the one used last first, and exits with status 0. A Ctrl-C (SIGINT) more than a second after the first signal ends it at
  once; other signals no longer count. A slot that did not change since its file was written is not written again, unless
  the file is gone. A slot whose last request ended in an error is not written, as what it holds may be wrong: its file
  from before, if there is one, stays, and the log says so. The other slots are written also when the GPU no longer works.
  After SIGKILL, a crash or a power cut, the files are those of the last save.
- **Start.** Before the server answers its first request, it takes up each file. A conversation then goes on as if the
  server had not stopped: the same saved states, so a prompt that branches off early resumes from the same place, and
  the same pictures.
- **`POST /slots/N/save`** (body `{}`) writes slot N now, after the requests before it. It answers
  `{"saved":true,"tokens":<n>,"bytes_written":<n>,"ms":<ms>}`; `bytes_written` is 0 for an empty slot, whose
  file, if there is one, stays as it is, and for one whose file is up to date. Errors: `400` without `--conversations`
  or if there is no such slot, `500` if the file cannot be written, for example "not enough free disk space to save this
  conversation; the server still holds it". The slot and the file before it stay as they were.

A file is taken up only by the server that it fits: the same binary, macOS build, GPU, model, n-gram, head and vision
tower files (by size, time and samples of their content), profile, `--accept`, `--bend`, `--weights`, `--no-mtp`,
`--no-copy`, `--draft-rows`, context size, and the number of prompt tokens read at a time. That number, and without `--ctx`
the context too, is fitted to the memory. So another `--slots` or `--no-vision` can make the files unfit, also with the
same `--ctx`. A file that does not fit, or that is damaged or cut short, is not taken up, and its slot starts empty.

The server deletes or replaces a file in these cases only:

- the slot has a conversation to save. It takes the place of the slot's file, also of one that was not taken up;
  the log names that case, at the start and at the save;
- `POST /slots/N/erase`.

So a server that ends without a conversation in a slot leaves that slot's file, whatever wrote it, and so does one with
fewer `--slots`. The folder never has more than 4 files.

The server makes the folder if it is missing, for your account only, also when it goes away while the server runs. It
refuses to start if the folder belongs to another account, if others may write to it, if its access control list allows
anybody anything (`ls -lde` shows the list, `chmod -N` removes it), or if another server uses it. A save is written
beside the old file and takes its place when it is whole and on the disk. It needs the size of the conversation on the disk
and 5 GB more, and no second copy in memory.

These change the prompt near its beginning, so the server reads nearly all of it again:

- another reasoning level than the turn before: the prompt starts with it;
- another `tools` list or order, or `tool_choice: "none"`, which leaves the tools out;
- a first system message that changes each turn, for example one with the time in it. Put such text in the last message.

A reply sent back without its `reasoning_content` is read again from its start, once.

Use `id_slot` to decide yourself which conversation a request may replace.

### Context length

The context is `--ctx N` tokens. Without `--ctx`, the server uses as many tokens as memory
holds, 131072 at most. The startup line prints the value.

A prompt of the context length or longer gives `400` with code `context_length_exceeded`. A prompt without pictures gets
it at once, also while another reply runs:

```json
{"error":{"message":"the prompt is 140000 tokens, the context 131072 (--ctx)","type":"invalid_request_error","code":"context_length_exceeded"}}
```

When the reply reaches the end of the context, it ends with `finish_reason` `length`.

## POST /completion

This endpoint follows llama-server's `/completion` for clients that send token ids. `/completions` is
the same endpoint. It does not decode text: `content` is always `""`. Use `/tokenize` to get ids and
`/detokenize` to read them back as text.

```sh
curl -s http://127.0.0.1:8080/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[9707,11,1879],"n_predict":16,"temperature":0}'
```

(The ids in this example are placeholders. Get real ids from `/tokenize`.)

### Request fields that the server uses

| Field | Effect |
|---|---|
| `prompt` | Required. A non-empty list of token ids, each below the vocabulary size. A string prompt gives `400`. |
| `n_predict` | Token limit. Negative or absent: no limit. |
| `stream` | `true`: server-sent events. |
| `temperature`, `top_k`, `top_p`, `seed` | As on `/v1/chat/completions`. |
| `min_p` | Default `0` (off). |
| `samplers` | Order of the sampler steps: names from `top_k`, `top_p`, `min_p`, `temperature`, and `penalties` as the first name only. Default: `top_k`, `top_p`, `min_p`, `temperature`, with penalties first. |
| `repeat_last_n` | Tokens the penalties look back over. Default 64. `-1`: the whole context. |
| `repeat_penalty`, `frequency_penalty`, `presence_penalty` | llama.cpp's penalties. Defaults `1`, `0`, `0` (no effect). `repeat_penalty` must be above `0`. They apply only when `samplers` is absent or starts with `penalties`. |
| `logit_bias` | A list of `[token id, bias]` pairs. Bias `false` bans the token. A bias past the range of a 32-bit float gives `400` if positive and bans the token if negative. The object form is not accepted. |
| `dry_multiplier`, `dry_base`, `dry_allowed_length` | llama.cpp's DRY rule. Defaults `0` (off), `1.75`, `2`. |
| `dry_open`, `dry_close` | Not llama.cpp fields. Token ids that start and end a thought. When both are set, the DRY rule reads only the thought's text. |
| `multimodal_data` | A list of base64 `data:` URLs, one per `<\|image_pad\|>` id in `prompt`, in prompt order. |
| `id_slot` | As on `/v1/chat/completions`. |

Penalties and the DRY rule look at the tokens that the slot holds, prompt included. They skip picture rows.

### Fields that the server refuses

These give `400` instead of being ignored: `json_schema`, a non-empty `grammar`, a non-empty `stop`,
`n_probs` above 0, a `samplers` name not in the list above.
The server ignores all other fields.

### Response

Without a stream:

```json
{"tokens":[1234,5678,151645],"content":"","stop":true,"stop_type":"eos","tokens_evaluated":3,
 "timings":{"cache_n":0,"prompt_n":3,"prompt_ms":12.000,"prompt_per_second":250.000,
            "predicted_n":3,"predicted_ms":30.000,"predicted_per_second":100.000,
            "draft_n":2,"draft_n_accepted":1,"draft_repeat_n":0,"draft_repeat_n_accepted":0}}
```

(The numbers in this example are made up to show the shape.)

- `tokens`: the generated ids. When the model ends the reply, its stop token is the last id.
- `stop_type`: `eos` when the model ended the reply, `limit` when `n_predict` or the context stopped it.
- `tokens_evaluated`: the prompt length, picture rows included.
- `timings.cache_n`: prompt tokens the slot already held. `prompt_n`: prompt tokens that ran.
- `timings.predicted_n`: generated tokens, the stop token included.
- `draft_*`: present only when drafts were checked. `draft_n` is the number of draft positions checked,
  `draft_n_accepted` the ones whose sampled token was the draft. The `draft_repeat_*` pair counts the same
  for drafts copied from earlier text.

With `"stream": true`, each token is one event:

```
data: {"tokens":[1234],"content":"","stop":false}
```

A stop token comes in its own event, like the others. The last event has the fields of the
no-stream response with `"tokens":[]`. The stream has no `[DONE]` line.

### Prompt too long

```json
{"error":{"message":"request (140000 tokens) exceeds the available context size (131072 tokens), try increasing it","type":"invalid_request_error","code":"exceed_context_size_error"}}
```

## POST /tokenize

```sh
curl -s http://127.0.0.1:8080/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"content":"Hello, world"}'
```

```json
{"tokens":[...]}
```

- `content` must be a string.
- `parse_special` (default `true`): control token strings in `content` (for example `<|im_start|>`) become
  their ids. With `false` they stay plain text.
- `add_special` has no effect: Qwen4 adds no BOS token.
- This endpoint does not wait in line for the engine. It answers while a generation runs.

## POST /detokenize

```sh
curl -s http://127.0.0.1:8080/detokenize \
  -H 'Content-Type: application/json' \
  -d '{"tokens":[9419,11,1879]}'
```

```json
{"content":"..."}
```

(The ids in this example are placeholders.)

- `tokens` must be a list of token ids. An id outside the vocabulary gives `400`.
- Control tokens are written out as their text, for example `<|im_end|>`.
- Bytes that do not form valid UTF-8 become U+FFFD. Decode a whole reply at once: a character can span two ids.
- This endpoint does not wait in line for the engine.

## Exit status

| Status | When |
|---|---|
| 1 | The server cannot start: a missing or unsuitable file, a port in use, not enough memory. The last lines on stderr say why. |
| 2 | The command line is wrong. One line on stderr says what is wrong with it. |
| 0 | With `--conversations`: it was told to end (SIGINT, SIGTERM or SIGHUP), and has saved what it could. The log names a conversation that it could not save. |
| 130 | The same, and a Ctrl-C more than a second later, before it was done: it ended at once. |
| 75 | The GPU failed in 5 requests in a row ([Errors](#errors)). No conversation is saved then: the files of `--conversations` are those of the last save. A server that was told to end before the fifth saves and exits with 0. |

## What the server logs

The server writes its log to stdout and stderr. It writes no log file. ([Conversations](#conversations-on-disk) go to
disk only with `--conversations`.) The log never contains the text of a prompt or of a reply, the content of an image, a
request header, or the address of a client.

### Product build (`out/permalloy`)

At startup, the server writes these lines:

- `loading <pack>`: the name of the model file, without its folder.
- When a vision tower beside the model does not fit the model: the path of that file and the error name.
- `no images: ...`: when it found no vision tower.
- `little memory is left beside the model and its conversations, ...`: when the memory holds only small prompt chunks,
  so prompts are read more slowly.
- `<name> is set, but only the bench build reads it`: for a `PERMALLOY_*` variable that this build ignores.
- When more than one file could be the one to load: the folder and the names of the files in it.
- When the Metal kernels do not compile: the kernel folder, the kernel name and the compiler's message.
- When the model file lacks a tensor or has a type the engine cannot read: the tensor name.
- The profile and its settings, and the sizes of the repacked weights and of the scratch memory, in numbers.
- `permalloy: <model name> on http://127.0.0.1:<port>/v1 (...)`: the model name, the port, the context size and the
  load time.

Thus a startup line can contain a file path that you gave on the command line, or a folder that the engine
searched. These lines come from the command line and the disk, never from a request.

For each request that got a reply, the server writes one line:

```
request <n>: <prompt tokens> prompt tokens (<cached> cached) at <rate> tok/s, <generated> generated at <rate> tok/s, <a> of <b> drafts came (<c> of <d> that repeat the text), <seconds> s in all, ended by: <end>
```

`<end>` is `stop`, `length` or `tool_calls` (the finish reason), or `the client hung up`. Here and in the lines below, that
is `the server ended` when the server was told to end. The seconds count from when the
server took up the request. These lines say more when they apply:

- `request <n>: waited <seconds> s for the requests before it`: one second or more.
- `a request's client hung up while it waited, after <seconds> s`: the request never ran.
- `request <n>: the client hung up before its pictures were encoded`.
- `request <n>: the client hung up while its prompt was read, <a> of <b> tokens in`.
- `a request was refused (<status>): <message>` and `a request failed (<status>): <message>`: the message is the one the
  client got. It never repeats what the request said. The refusals of a server that is busy or still loading are not
  in the log.

With `--conversations` there is a line for each conversation taken up or not, saved or not, and erased, with its slot, its
tokens, its size, the time it took, or the reason: `conversation <n>: ...`.

For a request with an image, it also writes the image size, its token count and the time to read it.

`PERMALLOY_TIMING` and `PERMALLOY_PROFILE` add more lines for each request ([TUNING.md](TUNING.md)).
These lines contain numbers and the names of kernels and forwards only.

### Bench build (`out/permalloy-bench`)

Some settings of the bench build write lines with token ids: `PERMALLOY_CANDLOG` (`cand` lines),
`PERMALLOY_PQLOG` (`pq` and `pqd` lines), and `PERMALLOY_TWIN` (`twin` and `widetwin` lines). A token id maps to a
piece of text through the model's vocabulary. So a log with these lines holds the reply, and in part the
draft tokens, in a form that anyone with the model file can read back. Treat such a log as you treat the
conversation itself. These settings are off unless you set them, and the product build does not read them.
