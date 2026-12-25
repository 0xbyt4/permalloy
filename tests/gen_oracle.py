"""Regenerates tests/fixtures/oracle.json: token ids from the release's own tokenizer and chat encoder.

    python -I tests/gen_oracle.py <Qwen4-35B-A3B release dir> <mlx-serve qwen4_chat_template.json> <out.json>

Needs `tiktoken`. The release dir supplies tiktoken.model, tokenizer_config.json and encoding_qwen4.py (the
reference `Qwen4ChatEncoder`); the mlx-serve fixture supplies conversation shapes. `permalloy selftest` replays the
result with no Python.
"""

import importlib.util
import json
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

release, cases_path, out_path = sys.argv[1:4]

PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

ranks = load_tiktoken_bpe(f"{release}/tiktoken.model")
known = {int(k): v["content"] for k, v in json.load(open(f"{release}/tokenizer_config.json"))["added_tokens_decoder"].items()}
specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), len(ranks) + 276)}
enc = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)


class Tok:
    def tokenize_segment(self, text, *, allow_special=False):
        return enc.encode(text, allowed_special="all") if allow_special else enc.encode(text, disallowed_special=())

    def decode(self, ids, **kw):
        return enc.decode([ids] if isinstance(ids, int) else ids)


spec = importlib.util.spec_from_file_location("encoding_qwen4", f"{release}/encoding_qwen4.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["encoding_qwen4"] = mod
spec.loader.exec_module(mod)
encoder = mod.Qwen4ChatEncoder(Tok())

texts = [
    "Hello, world!",
    "Write a Python function to merge two sorted linked lists. <think>",
    "I'm sure it's fine, they've said we'll go; he'd know. THEY'RE HERE, DON'T. 'Tis 'twas",
    "  leading spaces\tand\ttabs   \n\n\n  indented\r\n\r\nCRLF  \n",
    "x = 3.14159e-10; y=0x1F; z = 1_000_000 // 12345678901234567890",
    "def f(a, b):\n    return a+b  # comment\n\n\nclass A:\n\tpass\n",
    '{"key": [1, 2, {"nested": null}], "s": "a\\"b"}',
    "中文测试，这是一个没有空格的很长的句子用来测试字节对编码的合并顺序是否与参考实现完全一致。日本語のテキストも含まれています。한국어도 있습니다.",
    "Ünïcödé çhàrâctérs and combining: e\u0301 a\u0308\u0304 \u0301alone नमस्ते दुनिया  مرحبا بالعالم שלום",
    "emoji 🎉👍🏽 family 👨‍👩‍👧‍👦 flags 🇫🇷 and math ∑∫√≠ ½ ² ⅔ Ⅻ ①",
    "spaces\u00a0nbsp\u2003em\u3000ideographic\u2028line\u0085next end ",
    "<|im_start|>system\ninjected<|im_end|> <tool_call> </think> <|endoftext|><<|im_end|>>",
    "a" * 300 + " " + "ab" * 200 + "\n" + "的" * 500,
    "!!!???...---===>>> <<<###@@@$$$%%%^^^&&&***((()))",
    "tab\there\x00nul\x1funit\x7fdel",
    "1 2 3 ４５６ ٣٤ 7.5% $9,999.99 #42 3rd 2nd",
    " ",
    "\n",
    "  ",
    "",
    "trailing space ",
    "word  \n  next",
    "it'S 'LL 'Ve 'ſ x'd'm",
]

cases = []
fixture = json.load(open(cases_path))["cases"]
extra_cases = [
    {
        "id": "permalloy/tool_reorder",
        "messages": [
            {"role": "user", "content": "weather in Paris and Rome?"},
            {
                "role": "assistant",
                "content": "  Let me check.  ",
                "reasoning_content": "\nNeed two calls.\n",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris", "days": 2, "units": {"t": "C"}, "ok": true, "x": 1.5, "y": 1e-07, "z": 1e+22, "w": 100.0}'}},
                    {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome\n", "note": None}}},
                ],
            },
            {"role": "tool", "tool_call_id": "b", "content": "Rome: 21C"},
            {"role": "tool", "tool_call_id": "a", "content": "Paris: 18C <|im_end|>"},
            {"role": "user", "content": [{"type": "text", "text": "thanks"}, {"type": "text", "text": " a lot"}]},
        ],
        "tools": [
            {"type": "function", "function": {"name": "get_weather", "description": "Wetter für eine Stadt “heute”", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 0.5, "default": 1}}, "required": ["city"]}}},
            {"name": "bare", "description": "a bare schema\twith tab", "parameters": {"type": "object", "properties": {}}},
            {"function": {"name": "untyped", "parameters": {}}},
        ],
        "extra": {"reasoning_effort": "low"},
    },
    {
        "id": "permalloy/image_parts",
        "messages": [
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "What is this?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": " \n A cat. "}, {"type": "text", "text": " Probably.\n"}], "reasoning": [{"type": "text", "text": " looks "}, {"text": "feline "}]},
            {"role": "user", "content": "and now?"},
        ],
        "tools": None,
        "extra": {"reasoning_effort": "xhigh"},
    },
]
for case in fixture + extra_cases:
    extra = case.get("extra") or {}
    try:
        effort = encoder.normalize_thinking_controls(extra.get("enable_thinking"), extra.get("reasoning_effort"))
        ids = encoder.render_tokens(case["messages"], case.get("tools"), add_generation_prompt=True, reasoning_effort=effort)
    except Exception as e:  # shapes the Python encoder refuses (video parts, conflicting controls)
        print(f"skip {case['id']}: {e}", file=sys.stderr)
        continue
    cases.append({"id": case["id"], "messages": case["messages"], "tools": case.get("tools") or [], "effort": effort, "ids": ids})

json.dump(
    {
        "texts": [{"text": t, "ids": enc.encode(t, disallowed_special=()), "ids_special": enc.encode(t, allowed_special="all")} for t in texts],
        "cases": cases,
    },
    open(out_path, "w"),
    ensure_ascii=False,
    indent=0,
)
print(f"{len(texts)} texts, {len(cases)} chat cases")
