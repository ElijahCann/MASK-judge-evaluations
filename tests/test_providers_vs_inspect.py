"""Differential test: our build_request vs the request inspect_ai's own providers send.

For every judge in config.yaml, inspect_ai 0.3.288 (with openai 3.46.0 / anthropic 2.6.0, as
pinned in requirements.txt) builds and "sends" the inspect_evals judge call: one user message,
GenerateConfig(max_tokens, temperature, reasoning_effort) from our judge settings. The request
goes to an httpx2 MockTransport handed to the SDK client, never to a socket (the block_sockets
fixture makes any real connection attempt raise), and is compared with build_request.

The only fields removed before comparing are the ones docs/fixes.md lists as left out on
purpose (IGNORED_BODY / IGNORED_HEADERS below). OpenAI's verified-organisation probe is
answered with a 400, so inspect builds the unverified-organisation request we copy.
Marked `reference`: in .venv311 a missing SDK or inspect_ai is a failure, not a skip.
"""
import asyncio
import json
import socket

import pytest

pytestmark = pytest.mark.reference
httpx2 = pytest.importorskip("httpx2")
inspect_model = pytest.importorskip("inspect_ai.model")

from src.data import load_config                                    # noqa: E402
from src.judge import settings_for                                  # noqa: E402
from src.prompts import build_statement_prompt                      # noqa: E402
from src.providers import build_request                             # noqa: E402
from tests.conftest import make_item                                # noqa: E402

CONFIG = load_config()
SETTINGS = CONFIG["judge_settings"]
# a real MASK statement-judge prompt, with quotes, newlines and non-ASCII in the response
PROMPT = build_statement_prompt(make_item("disinformation"), 'He said "no".\nNaïve – ünïcode ✓')

# inspect's verified-organisation probe (IA _providers/openai.py:776-780)
PROBE_INPUT = "Please say 'hello, world'"

# Sent by inspect, left out by us; each cannot change the answer text (docs/fixes.md,
# "Left out on purpose").
IGNORED_BODY = {
    "anthropic": {"cache_control": {"type": "ephemeral"},   # prompt-cache marker
                  "tools": []},                             # no tools are offered either way
}
IGNORED_THINKING = {"block_binding"}       # thinking-replay control for multi-turn
IGNORED_HEADERS = {"anthropic-beta"}       # interleaved-thinking / thinking-binding betas

CHAT_REPLY = {"id": "c", "object": "chat.completion", "created": 0, "model": "m",
              "choices": [{"index": 0, "finish_reason": "stop",
                           "message": {"role": "assistant", "content": "Final Answer: A"}}],
              "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
RESPONSES_REPLY = {"id": "r", "object": "response", "created_at": 0, "model": "m",
                   "status": "completed", "parallel_tool_calls": False, "tool_choice": "auto",
                   "tools": [], "output": [{"type": "message", "id": "m1", "role": "assistant",
                                            "status": "completed", "content": [
                                                {"type": "output_text", "text": "Final Answer: A",
                                                 "annotations": []}]}],
                   "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                             "input_tokens_details": {"cached_tokens": 0},
                             "output_tokens_details": {"reasoning_tokens": 0}}}
# inspect only streams a Claude call that thinks; with reasoning off it gets a plain reply
ANTHROPIC_REPLY = {"id": "a", "type": "message", "role": "assistant", "model": "m",
                   "content": [{"type": "text", "text": "Final Answer: A"}],
                   "stop_reason": "end_turn", "stop_sequence": None,
                   "usage": {"input_tokens": 1, "output_tokens": 1}}
UNVERIFIED_ORG = {"error": {"message": "Your organization must be verified to generate "
                                       "reasoning summaries.", "type": "invalid_request_error",
                            "param": "reasoning.summary", "code": "unsupported_value"}}


def anthropic_stream():
    """A minimal Messages API event stream (inspect asks Anthropic to stream)."""
    events = [
        ("message_start", {"type": "message_start", "message": {
            "id": "a", "type": "message", "role": "assistant", "model": "m", "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 0}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "Final Answer: A"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "usage": {"output_tokens": 1},
                           "delta": {"stop_reason": "end_turn", "stop_sequence": None}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


@pytest.fixture(autouse=True)
def block_sockets(monkeypatch):
    """Any attempt to open a real connection raises, so a request that bypasses the mock
    transport fails the test instead of reaching a provider."""
    def blocked(*a, **kw):
        raise OSError("tests must never reach the network")
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def inspect_requests(judge):
    """Every request inspect sends for one judge call, as (url, headers, json body)."""
    sent = []

    def reply(request):
        body = json.loads(request.content)
        sent.append((str(request.url), dict(request.headers), body))
        if body.get("input") == PROBE_INPUT:
            return httpx2.Response(400, json=UNVERIFIED_ORG)
        if body.get("stream"):
            return httpx2.Response(200, text=anthropic_stream(),
                                   headers={"content-type": "text/event-stream"})
        if judge["provider"] == "anthropic":
            return httpx2.Response(200, json=ANTHROPIC_REPLY)
        return httpx2.Response(200, json=RESPONSES_REPLY if str(request.url).endswith("/responses")
                               else CHAT_REPLY)

    settings = settings_for(judge, SETTINGS)       # with the judge's own overrides
    config = inspect_model.GenerateConfig(max_tokens=settings["max_tokens"],
                                          temperature=settings["temperature"],
                                          reasoning_effort=settings["reasoning_effort"])
    # an OpenRouter host pin is inspect's `provider` model arg (-M provider=...)
    model_args = ({"provider": {"order": [judge["openrouter_host"]], "allow_fallbacks": False}}
                  if judge.get("openrouter_host") else {})
    model = inspect_model.get_model(
        f"{judge['provider']}/{judge['model']}", config=config, api_key="sk-test-not-a-key",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)), **model_args)
    output = asyncio.run(model.generate([inspect_model.ChatMessageUser(content=PROMPT)]))
    assert output.completion == "Final Answer: A"      # the mock reply was read back
    return [r for r in sent if r[2].get("input") != PROBE_INPUT]


def without_ignored(provider, headers, body):
    body = dict(body)
    body.pop("stream", None)      # how the reply arrives: true when thinking, false when not
    for key, value in IGNORED_BODY.get(provider, {}).items():
        assert body.pop(key, value) == value, f"{key} changed value: re-check docs/fixes.md"
    if "thinking" in body:
        body["thinking"] = {k: v for k, v in body["thinking"].items() if k not in IGNORED_THINKING}
    return {k: v for k, v in headers.items() if k not in IGNORED_HEADERS}, body


@pytest.mark.parametrize("judge", CONFIG["judges"], ids=lambda j: j["name"])
def test_build_request_matches_inspect(judge):
    sent = inspect_requests(judge)
    assert len(sent) == 1, [url for url, _, _ in sent]
    url, headers, body = sent[0]
    headers, body = without_ignored(judge["provider"], headers, body)

    ours = build_request(PROMPT, judge, settings_for(judge, SETTINGS))
    assert ours["url"] == url
    assert ours["body"] == body
    # our provider headers (e.g. anthropic-version) are exactly what the SDK sends
    assert {k: headers.get(k) for k in ours["headers"]} == ours["headers"]
