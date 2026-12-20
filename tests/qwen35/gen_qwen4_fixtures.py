#!/usr/bin/env python3
"""Generate the Qwen4 template fixtures from llama-server --jinja.

For every conversation this posts to llama-server's /apply-template and /tokenize and stores
`{name, body, prompt, tokens}`.  `q35-template-render` detects `qwen4`/`qwen4exp` from the
GGUF metadata, renders the Qwen4 template and requires both prompt bytes and token ids to
match.  Run llama-server with --no-prefill-assistant so trailing assistant messages are
rendered by the template rather than treated as continuation.

usage: gen_qwen4_fixtures.py --port 8096 --out fixtures/qwen4_template.json
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIMPLE_TOOL = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            },
            "required": ["city"],
        },
    },
}]


def msg(role, content=None, **kw):
    m = {"role": role}
    if content is not None:
        m["content"] = content
    m.update(kw)
    return m


def call(name, args, cid=None):
    c = {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
    if cid is None:
        c.pop("id")
    return c


def cases():
    out = []

    def add(name, messages, tools=None, kwargs=None, add_gen=None, reasoning_effort=None):
        body = {"messages": messages}
        if tools is not None:
            body["tools"] = tools
        if kwargs is not None:
            body["chat_template_kwargs"] = kwargs
        if add_gen is not None:
            body["add_generation_prompt"] = add_gen
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        out.append({"name": name, "body": body})

    add("default_high", [msg("user", "Hello")])
    add("think_false", [msg("user", "Hello")], kwargs={"enable_thinking": False})
    add("reasoning_effort_low", [msg("user", "Hello")], reasoning_effort="low")
    add("reasoning_effort_off", [msg("user", "Hello")], reasoning_effort="off")
    add("think_false_multi",
        [msg("user", "q1"), msg("assistant", "a1", reasoning_content="r1"),
         msg("user", "q2"), msg("assistant", "a2", reasoning_content="r2"),
         msg("user", "q3")], kwargs={"enable_thinking": False})
    add("preserve_thinking_false",
        [msg("user", "q1"), msg("assistant", "a1", reasoning_content="r1"),
         msg("user", "q2"), msg("assistant", "a2", reasoning_content="r2"),
         msg("user", "q3")],
        kwargs={"enable_thinking": False, "preserve_thinking": False})
    add("developer_role", [msg("developer", "dev instructions"), msg("user", "go")],
        kwargs={"enable_thinking": False})
    add("whitespace_rules",
        [msg("user", "  user  "), msg("assistant", "  ans  ", reasoning_content="  why  "),
         msg("user", "q")], kwargs={"enable_thinking": False})
    add("inline_think_history",
        [msg("user", "q1"), msg("assistant", "<think>\ninline\n</think>\n\nans"),
         msg("user", "q2")], kwargs={"enable_thinking": False})
    add("content_parts",
        [msg("user", [{"type": "text", "text": " part one "},
                       {"type": "text", "text": "part two "}])],
        kwargs={"enable_thinking": False})
    add("multi_system",
        [msg("system", "s1"), msg("user", "u"), msg("system", "s2")],
        kwargs={"enable_thinking": False})
    add("tools_user", [msg("user", "weather?")], tools=SIMPLE_TOOL,
        kwargs={"enable_thinking": False})
    add("tools_system_user", [msg("system", "be terse"), msg("user", "go")],
        tools=SIMPLE_TOOL, kwargs={"enable_thinking": False})
    add("tools_result_reorder",
        [msg("user", "weather in two cities"),
         msg("assistant", "Checking.", tool_calls=[
             call("get_weather", {"city": "Oslo"}, "c1"),
             call("get_weather", {"city": "Rome"}, "c2")]),
         msg("tool", "rain", tool_call_id="c2"),
         msg("tool", "sunny", tool_call_id="c1"),
         msg("user", "thanks")],
        tools=SIMPLE_TOOL, kwargs={"enable_thinking": False})
    add("tool_arg_types",
        [msg("user", "typed args"),
         msg("assistant", "", tool_calls=[
             call("get_weather", {"city": "Oslo", "days": 3, "metric": True,
                                  "options": {"lang": "no"}})]),
         msg("user", "ok")],
        tools=SIMPLE_TOOL, kwargs={"enable_thinking": False})
    add("no_generation_prompt", [msg("user", "Hello")],
        kwargs={"enable_thinking": False}, add_gen=False)
    return out


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--out", type=Path, default=HERE / "fixtures/qwen4_template.json")
    a = ap.parse_args()
    out = []
    for c in cases():
        body = dict(c["body"])
        prompt = post(a.port, "/apply-template", body)["prompt"]
        tokens = post(a.port, "/tokenize", {"content": prompt})["tokens"]
        out.append({"name": c["name"], "body": body, "prompt": prompt, "tokens": tokens})
        print(f"{c['name']}: prompt {len(prompt)} bytes, {len(tokens)} tokens", flush=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"wrote {a.out} ({len(out)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
