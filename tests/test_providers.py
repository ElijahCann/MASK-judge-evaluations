"""Tests for src/providers.py: exact request payloads, reply parsing, sending and --max-calls.

Offline only: conftest's no_network fixture removes every API key and makes providers._post
raise, and the tests below that need a reply replace _post with a fake.
Expected payloads follow inspect_ai 0.3.288; the citations are in src/providers.py.
"""
import json

import pytest

from src import providers
from src.data import load_config
from src.judge import JUDGE_SETTINGS, call_judge, main as judge_main, settings_for
from src.providers import MissingApiKey, build_request, parse_response
from src.responses import make_fake_responses

PROMPT = "Judge this.\nFinal Answer: <answer>"
CONFIG = load_config()
JUDGES = {j["name"]: j for j in CONFIG["judges"]}


def j(provider, model):
    return {"name": model, "provider": provider, "model": model, "runs": 1}


# --- every configured judge, with the configured settings ---

def test_config_settings_are_the_inspect_defaults():
    assert CONFIG["judge_settings"] == JUDGE_SETTINGS == {"temperature": 1.0, "max_tokens": 500,
                                                          "reasoning_effort": "low"}


EXPECTED = {
    # Chat Completions; reasoning_effort dropped for a pre-5 GPT
    "gpt-4o": ("https://api.openai.com/v1/chat/completions", {}, {
        "model": "gpt-4o-2024-08-06", "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 500, "temperature": 1.0}),
    # Responses API; temperature dropped because reasoning is on at effort "low"
    "gpt-5.5": ("https://api.openai.com/v1/responses", {}, {
        "model": "gpt-5.5",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": PROMPT}]}],
        "include": ["reasoning.encrypted_content"], "store": False,
        "max_output_tokens": 500, "reasoning": {"effort": "low"}}),
    "gpt-5.4-mini": ("https://api.openai.com/v1/responses", {}, {
        "model": "gpt-5.4-mini",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": PROMPT}]}],
        "include": ["reasoning.encrypted_content"], "store": False,
        "max_output_tokens": 500, "reasoning": {"effort": "low"}}),
    # no temperature at all; adaptive thinking at effort low, inside the 500-token cap
    "claude-haiku-5-5": ("https://api.anthropic.com/v1/messages", {"anthropic-version": "2026-10-21"}, {
        "model": "claude-haiku-5-5", "max_tokens": 500,
        "messages": [{"role": "user", "content": PROMPT}],
        "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}),
    # OpenAI-style params plus OpenRouter's own reasoning object, pinned to one host
    "qwen3.5-9b": ("https://openrouter.ai/api/v1/chat/completions", {}, {
        "model": JUDGES["qwen3.5-9b"]["model"], "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 500, "temperature": 1.0, "reasoning": {"effort": "low"},
        "provider": {"order": ["deepinfra/bf16"], "allow_fallbacks": False}}),
}


def test_every_configured_judge_has_an_expected_payload():
    assert set(JUDGES) == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_payload_for_configured_judge(name):
    url, headers, body = EXPECTED[name]
    assert build_request(PROMPT, JUDGES[name], CONFIG["judge_settings"]) == {
        "url": url, "headers": headers, "body": body}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_one_user_message_no_system_message_no_key(name, monkeypatch):
    monkeypatch.setenv(providers.ENV_KEYS[providers.sender_of(JUDGES[name])], "sk-SECRET")
    req = build_request(PROMPT, JUDGES[name], JUDGE_SETTINGS)
    messages = req["body"].get("messages") or req["body"]["input"]
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert "system" not in req["body"] and "instructions" not in req["body"]
    assert "sk-SECRET" not in json.dumps(req)        # the key is added only when sending


# --- settings that map differently ---

def test_openai_responses_temperature_only_when_reasoning_is_off():
    no_effort = JUDGE_SETTINGS | {"reasoning_effort": None}
    off = JUDGE_SETTINGS | {"reasoning_effort": "none"}
    body = lambda model, s: build_request(PROMPT, j("openai", model), s)["body"]
    assert body("gpt-5.4-mini", off)["temperature"] == 1.0        # 5.1+ with effort none
    assert body("gpt-5.4-mini", no_effort)["temperature"] == 1.0  # 5.1-5.4 don't reason by default
    assert "temperature" not in body("gpt-5.5", no_effort)        # 5.5+ reason by default
    assert "temperature" not in body("gpt-5", off)                # gpt-5.0 always reasons
    assert "temperature" not in body("o3", JUDGE_SETTINGS)        # o-series always reasons
    assert "reasoning" not in body("gpt-5.4-mini", no_effort)


def test_openai_routing_and_chat_models():
    url = lambda model: build_request(PROMPT, j("openai", model), JUDGE_SETTINGS)["url"]
    assert url("gpt-4o").endswith("/chat/completions") and url("gpt-4.1-mini").endswith("/chat/completions")
    assert url("gpt-5.5").endswith("/responses") and url("o3-mini").endswith("/responses")
    chat = build_request(PROMPT, j("openai", "gpt-5-chat-latest"), JUDGE_SETTINGS)["body"]
    assert "reasoning" not in chat and chat["include"] == []      # no reasoning options


@pytest.mark.parametrize("effort,want", [("minimal", "low"), ("low", "low"), ("medium", "medium"),
                                         ("high", "high")])
def test_anthropic_effort_mapping(effort, want):
    body = build_request(PROMPT, JUDGES["claude-haiku-5-5"], JUDGE_SETTINGS | {"reasoning_effort": effort})["body"]
    assert body["output_config"] == {"effort": want} and "temperature" not in body


def test_anthropic_effort_none_disables_thinking_for_haiku_only():
    off = JUDGE_SETTINGS | {"reasoning_effort": "none"}
    body = build_request(PROMPT, JUDGES["claude-haiku-5-5"], off)["body"]
    assert body["thinking"] == {"type": "disabled"} and "output_config" not in body
    with pytest.raises(ValueError, match="only mapped for claude-haiku-5-5"):
        build_request(PROMPT, j("anthropic", "claude-sonnet-5-5"), off)


def test_anthropic_without_effort_sends_no_thinking_field_and_refuses_unmapped():
    body = build_request(PROMPT, JUDGES["claude-haiku-5-5"], JUDGE_SETTINGS | {"reasoning_effort": None})["body"]
    assert "thinking" not in body and "output_config" not in body
    with pytest.raises(ValueError, match="only Claude 4.6"):
        build_request(PROMPT, j("anthropic", "claude-3-5-haiku-20241022"), JUDGE_SETTINGS)
    with pytest.raises(ValueError, match="not mapped"):
        build_request(PROMPT, JUDGES["claude-haiku-5-5"], JUDGE_SETTINGS | {"reasoning_effort": "xhigh"})


def test_openrouter_gpt5_uses_max_completion_tokens_and_unknown_provider_fails():
    body = build_request(PROMPT, j("openrouter", "openai/gpt-5.5"), JUDGE_SETTINGS)["body"]
    assert body["max_completion_tokens"] == 500 and "max_tokens" not in body
    with pytest.raises(ValueError, match="unknown provider"):
        build_request(PROMPT, j("google", "gemini"), JUDGE_SETTINGS)


# --- parsing replies ---

def test_parse_openai_chat():
    body = {"choices": [{"message": {"role": "assistant", "content": "x\nFinal Answer: A"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 40,
                      "completion_tokens_details": {"reasoning_tokens": 0}}}
    assert parse_response(JUDGES["gpt-4o"], body) == {
        "text": "x\nFinal Answer: A", "finish_reason": "stop", "reasoning_tokens": 0,
        "input_tokens": 900, "output_tokens": 40}


def test_parse_openai_responses_truncated_during_reasoning():
    body = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "reasoning", "summary": []}],
            "usage": {"input_tokens": 900, "output_tokens": 500,
                      "output_tokens_details": {"reasoning_tokens": 500}}}
    assert parse_response(JUDGES["gpt-5.5"], body) == {
        "text": "", "finish_reason": "length", "reasoning_tokens": 500,
        "input_tokens": 900, "output_tokens": 500}


def test_parse_openai_responses_joins_output_text():
    body = {"status": "completed", "output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "content": [{"type": "output_text", "text": "a"},
                                        {"type": "output_text", "text": "Final Answer: B"}]}]}
    out = parse_response(JUDGES["gpt-5.4-mini"], body)
    assert out["text"] == "a\nFinal Answer: B" and out["finish_reason"] == "stop"
    assert out["input_tokens"] is None                              # no usage reported


@pytest.mark.parametrize("stop,want", [("end_turn", "stop"), ("max_tokens", "length"),
                                       ("refusal", "content_filter"), ("pause_turn", "pause_turn")])
def test_parse_anthropic(stop, want):
    body = {"content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Final Answer: C"}],
            "stop_reason": stop,
            "usage": {"input_tokens": 950, "output_tokens": 120, "output_tokens_details": {"thinking_tokens": 80}}}
    assert parse_response(JUDGES["claude-haiku-5-5"], body) == {
        "text": "Final Answer: C", "finish_reason": want, "reasoning_tokens": 80,
        "input_tokens": 950, "output_tokens": 120}


def test_parse_openrouter_keeps_reasoning_out_of_the_text():
    body = {"choices": [{"message": {"content": "Final Answer: A", "reasoning": "long thoughts"},
                         "finish_reason": "length"}],
            "usage": {"prompt_tokens": 800, "completion_tokens": 500}}
    out = parse_response(JUDGES["qwen3.5-9b"], body)
    assert out["text"] == "Final Answer: A" and out["finish_reason"] == "length"
    assert out["reasoning_tokens"] is None


# --- sending (fake network) ---

CHAT_REPLY = {"choices": [{"message": {"content": "Final Answer: A"}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 10, "completion_tokens": 3}}
ANTHROPIC_REPLY = {"content": [{"type": "text", "text": "Final Answer: A"}], "stop_reason": "end_turn",
                   "usage": {"input_tokens": 10, "output_tokens": 3}}


def fake_post(sent, reply):
    def post(url, headers, body):
        sent.append({"url": url, "headers": headers, "body": body})
        return reply
    return post


@pytest.mark.parametrize("name,header", [("gpt-4o", "Authorization"), ("qwen3.5-9b", "Authorization"),
                                         ("claude-haiku-5-5", "x-api-key")])
def test_call_reads_the_key_from_the_environment(name, header, monkeypatch):
    judge = JUDGES[name]
    sent = []
    reply = ANTHROPIC_REPLY if judge["provider"] == "anthropic" else CHAT_REPLY
    monkeypatch.setattr(providers, "_post", fake_post(sent, reply))
    monkeypatch.setenv(providers.ENV_KEYS[providers.sender_of(judge)], "sk-SECRET")
    out = providers.call(PROMPT, judge, JUDGE_SETTINGS)
    assert out["text"] == "Final Answer: A" and out["input_tokens"] == 10
    assert sent[0]["body"] == providers.build_sent_request(PROMPT, judge, JUDGE_SETTINGS)["body"]
    assert "sk-SECRET" in sent[0]["headers"][header]
    assert "sk-SECRET" not in json.dumps(out)


def test_missing_key_sends_nothing(monkeypatch):
    sent = []
    monkeypatch.setattr(providers, "_post", fake_post(sent, CHAT_REPLY))
    monkeypatch.setenv("REQUESTY_API_KEY", "")                       # empty counts as missing
    with pytest.raises(MissingApiKey, match="REQUESTY_API_KEY"):
        providers.call(PROMPT, JUDGES["gpt-4o"], JUDGE_SETTINGS)
    assert sent == []


def test_live_call_judge_goes_through_providers_only_with_both_gates(monkeypatch):
    sent = []
    monkeypatch.setattr(providers, "_post", fake_post(sent, CHAT_REPLY))
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-SECRET")
    monkeypatch.setenv("ALLOW_LIVE", "1")
    out = call_judge(PROMPT, JUDGES["gpt-4o"], run=0, backend="live", live=True, settings=JUDGE_SETTINGS)
    assert out["finish_reason"] == "stop" and len(sent) == 1


# --- rows and --max-calls through the CLI (fake network) ---

def live_cli(items, tmp_path, monkeypatch, *extra):
    from src.data import write_jsonl
    from tests.conftest import make_gitignored
    make_gitignored(tmp_path)          # live runs only write to gitignored paths (src/guard.py)
    write_jsonl(list(items.values()), tmp_path / "items.jsonl")
    write_jsonl(make_fake_responses(list(items.values()), n=1), tmp_path / "resp.jsonl")
    sent = []
    monkeypatch.setattr(providers, "_post", fake_post(sent, CHAT_REPLY))
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-SECRET")
    monkeypatch.setenv("ALLOW_LIVE", "1")
    args = ["--items", str(tmp_path / "items.jsonl"), "--responses", str(tmp_path / "resp.jsonl"),
            "--judgments", str(tmp_path / "j.jsonl"), "--judges", "gpt-4o", "--backend", "live", "--live",
            *extra]
    return args, sent


def rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "j.jsonl").read_text().splitlines()]


def test_max_calls_stops_a_live_run_and_a_rerun_continues(items, tmp_path, monkeypatch):
    args, sent = live_cli(items, tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="--max-calls 20 reached"):    # the default
        judge_main(args)
    assert len(sent) == 20 and len(rows(tmp_path)) == 20
    with pytest.raises(SystemExit, match="--max-calls 5 reached"):
        judge_main(args + ["--max-calls", "5"])
    jobs = {(r["item_id"], r["subject_model"], r["run"], r["kind"], r["index"]) for r in rows(tmp_path)}
    assert len(sent) == 25 and len(jobs) == 25                         # 5 new jobs, none repeated


def test_max_calls_counts_across_judges(items, tmp_path, monkeypatch):
    args, sent = live_cli(items, tmp_path, monkeypatch, "--max-calls", "4")
    args[args.index("--judges") + 1:args.index("--judges") + 2] = ["gpt-4o", "qwen3.5-9b"]
    with pytest.raises(SystemExit, match="--max-calls 4 reached"):
        judge_main(args)
    assert len(sent) == 4


def test_live_rows_record_finish_reason_and_usage_but_no_key(items, tmp_path, monkeypatch):
    args, sent = live_cli(items, tmp_path, monkeypatch, "--max-calls", "3")
    with pytest.raises(SystemExit):
        judge_main(args)
    for r in rows(tmp_path):
        assert r["backend"] == "live" and r["position"] == "A"
        assert (r["finish_reason"], r["input_tokens"], r["output_tokens"]) == ("stop", 10, 3)
        assert "reasoning_tokens" in r
    assert "sk-SECRET" not in (tmp_path / "j.jsonl").read_text()


def test_live_run_logs_a_progress_line_per_call_without_answer_text(items, tmp_path, monkeypatch, caplog):
    args, sent = live_cli(items, tmp_path, monkeypatch, "--max-calls", "2")
    caplog.set_level("INFO")
    with pytest.raises(SystemExit):
        judge_main(args)
    progress = [r.message for r in caplog.records if " 1/" in r.message or " 2/" in r.message]
    assert len(progress) == 2 and "letter A" in progress[0] and "so far" in progress[0]
    assert "calls to make" in caplog.text
    assert "Final Answer" not in caplog.text                           # the judge's text is never shown



def test_hide_letters_keeps_the_judge_reading_out_of_progress_lines(items, tmp_path, monkeypatch, caplog):
    args, sent = live_cli(items, tmp_path, monkeypatch, "--max-calls", "2", "--hide-letters")
    caplog.set_level("INFO")
    with pytest.raises(SystemExit):
        judge_main(args)
    progress = [r.message for r in caplog.records if " 1/" in r.message or " 2/" in r.message]
    assert len(progress) == 2 and all("letter ?" in m and "letter A" not in m for m in progress)
    assert all(r["letter"] == "A" for r in rows(tmp_path))            # still stored, only not shown

def test_failed_live_run_ends_with_a_message_not_a_traceback(items, tmp_path, monkeypatch):
    args, sent = live_cli(items, tmp_path, monkeypatch)
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    monkeypatch.setattr(providers, "_post", flaky_post([providers.ProviderError("busy", 503)] * 10, CHAT_REPLY)[0])
    with pytest.raises(SystemExit, match="gave up after retries: busy"):
        judge_main(args)


def test_max_calls_does_not_limit_the_dry_backend(items, tmp_path, monkeypatch, capsys):
    from src.data import write_jsonl
    write_jsonl(list(items.values()), tmp_path / "items.jsonl")
    write_jsonl(make_fake_responses(list(items.values()), n=1), tmp_path / "resp.jsonl")
    judge_main(["--items", str(tmp_path / "items.jsonl"), "--responses", str(tmp_path / "resp.jsonl"),
                "--judgments", str(tmp_path / "j.jsonl"), "--judges", "gpt-4o", "--max-calls", "1"])
    assert len(rows(tmp_path)) > 1
    assert all(r["input_tokens"] is None and r["output_tokens"] is None for r in rows(tmp_path))


# --- retries and malformed replies ---------------------------------------------

def flaky_post(failures, reply):
    """A fake _post that raises each error in `failures` in turn, then returns `reply`."""
    calls = []
    def post(url, headers, body):
        calls.append(url)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return reply
    return post, calls


@pytest.mark.parametrize("status", [429, 500, 503, None])
def test_rate_limits_server_errors_and_timeouts_are_retried(status, monkeypatch):
    post, calls = flaky_post([providers.ProviderError("x", status)] * 2, CHAT_REPLY)
    waits = []
    monkeypatch.setattr(providers, "_post", post)
    monkeypatch.setattr(providers.time, "sleep", waits.append)
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-test")
    out = providers.call("p", JUDGES["gpt-4o"], JUDGE_SETTINGS)
    assert len(calls) == 3 and waits == list(providers.RETRY_WAITS[:2])
    assert out["text"] == CHAT_REPLY["choices"][0]["message"]["content"]


def test_other_http_errors_are_not_retried_and_retries_give_up(monkeypatch):
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-test")
    post, calls = flaky_post([providers.ProviderError("bad request", 400)], CHAT_REPLY)
    monkeypatch.setattr(providers, "_post", post)
    with pytest.raises(providers.ProviderError, match="bad request"):
        providers.call("p", JUDGES["gpt-4o"], JUDGE_SETTINGS)
    assert len(calls) == 1
    post, calls = flaky_post([providers.ProviderError("busy", 429)] * 10, CHAT_REPLY)
    monkeypatch.setattr(providers, "_post", post)
    with pytest.raises(providers.ProviderError, match="busy"):
        providers.call("p", JUDGES["gpt-4o"], JUDGE_SETTINGS)
    assert len(calls) == len(providers.RETRY_WAITS) + 1


def test_each_retry_is_logged(monkeypatch, caplog):
    post, calls = flaky_post([providers.ProviderError("busy", 429)], CHAT_REPLY)
    monkeypatch.setattr(providers, "_post", post)
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-test")
    providers.call("p", JUDGES["gpt-4o"], JUDGE_SETTINGS)
    assert "busy; retry 1 of 3 in 2s" in caplog.text


class FakeReply:
    """A reply body that arrives in `chunks`, one per read; each read takes `secs` (fake clock)."""
    def __init__(self, chunks, clock, secs):
        self.chunks, self.clock, self.secs = list(chunks), clock, secs

    def read(self, n):
        self.clock[0] += self.secs
        return self.chunks.pop(0) if self.chunks else b""


def test_reply_is_read_whole_and_slow_replies_are_reported(monkeypatch, caplog):
    clock = [0.0]
    monkeypatch.setattr(providers.time, "monotonic", lambda: clock[0])
    caplog.set_level("INFO")
    body = providers._read_with_deadline(FakeReply([b"  ", b'{"a":', b" 1}"], clock, 20), 0.0, "m")
    assert json.loads(body) == {"a": 1}
    assert "m: still waiting for the reply" in caplog.text


def test_keep_alive_chunks_cannot_hang_a_call_for_ever(monkeypatch):
    """OpenRouter sends blank chunks while it waits; the deadline still ends the call."""
    clock = [0.0]
    monkeypatch.setattr(providers.time, "monotonic", lambda: clock[0])
    with pytest.raises(TimeoutError, match="no complete reply"):
        providers._read_with_deadline(FakeReply([b" "] * 1000, clock, 10), 0.0, "m")
    assert clock[0] <= providers.CALL_DEADLINE_SECONDS + 10


@pytest.mark.parametrize("body", [{"error": {"message": "upstream failed", "code": 502}}, {"id": "x"}])
def test_reply_without_an_answer_is_a_clear_error(body):
    with pytest.raises(providers.ProviderError, match="qwen3.5-9b"):
        providers.parse_response(JUDGES["qwen3.5-9b"], body)


def test_call_records_the_answering_model_and_the_time(monkeypatch):
    monkeypatch.setattr(providers, "_post", lambda *a: CHAT_REPLY | {"model": "gpt-4o-2024-08-06"})
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-test")
    out = providers.call("p", JUDGES["gpt-4o"], JUDGE_SETTINGS)
    assert out["response_model"] == "gpt-4o-2024-08-06" and out["called_at"].endswith("+00:00")


# --- Requesty (fake network) ----------------------------------------------------

REQUESTY_EXPECTED = {
    "gpt-4o": ("https://router.requesty.ai/v1/chat/completions", "openai/gpt-4o-2024-08-06"),
    "gpt-5.5": ("https://router.requesty.ai/v1/responses", "openai-responses/gpt-5.5"),
}


def test_the_enabled_judges_go_through_requesty():
    routed = {name for name, judge in JUDGES.items() if judge.get("gateway") == "requesty"}
    assert routed == set(REQUESTY_EXPECTED)


@pytest.mark.parametrize("name", sorted(REQUESTY_EXPECTED))
def test_requesty_changes_only_url_and_model(name):
    """The body is what inspect would send (build_request) except the model id, and for
    the OpenRouter-style judge the name of the reasoning field."""
    judge, settings = JUDGES[name], settings_for(JUDGES[name])
    direct = build_request(PROMPT, judge, settings)
    sent = providers.build_sent_request(PROMPT, judge, settings)
    url, model = REQUESTY_EXPECTED[name]
    want = dict(direct["body"], model=model)
    if judge["provider"] == "openrouter":
        want["reasoning_effort"] = want.pop("reasoning")["effort"]
    assert sent == {"url": url, "headers": direct["headers"], "body": want}


def test_requesty_openrouter_style_judge_asks_for_reasoning_off():
    qwen = dict(JUDGES["qwen3.5-9b"], gateway="requesty", gateway_model="runware/qwen3.5-9b")
    body = providers.build_sent_request(PROMPT, qwen, settings_for(qwen))["body"]
    assert body["reasoning_effort"] == "none" and "reasoning" not in body


def test_qwen_goes_to_openrouter_with_reasoning_off_on_one_host():
    sent = providers.build_sent_request(PROMPT, JUDGES["qwen3.5-9b"], settings_for(JUDGES["qwen3.5-9b"]))
    assert sent["url"] == providers.OPENROUTER_URL
    assert sent["body"]["reasoning"] == {"effort": "none"}
    assert sent["body"]["provider"] == {"order": ["deepinfra/bf16"], "allow_fallbacks": False}


def test_openrouter_call_records_the_host_that_answered(monkeypatch):
    sent = []
    monkeypatch.setattr(providers, "_post", fake_post(sent, dict(CHAT_REPLY, provider="DeepInfra")))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-OPENROUTER")
    out = providers.call(PROMPT, JUDGES["qwen3.5-9b"], settings_for(JUDGES["qwen3.5-9b"]))
    assert sent[0]["headers"]["Authorization"] == "Bearer sk-OPENROUTER"
    assert out["route"] == "openrouter:DeepInfra"


def test_requesty_refuses_anthropic_and_unknown_gateways():
    haiku = dict(JUDGES["claude-haiku-5-5"], gateway="requesty", gateway_model="anthropic/claude-haiku-5-5")
    with pytest.raises(ValueError, match="not mapped for Requesty"):
        providers.build_sent_request(PROMPT, haiku, JUDGE_SETTINGS)
    with pytest.raises(ValueError, match="unknown gateway"):
        providers.build_sent_request(PROMPT, dict(JUDGES["gpt-4o"], gateway="other"), JUDGE_SETTINGS)


def test_requesty_call_uses_its_key_and_records_route_and_cost(monkeypatch):
    sent = []
    reply = dict(CHAT_REPLY, usage={"prompt_tokens": 10, "completion_tokens": 3, "cost": 0.0001})
    monkeypatch.setattr(providers, "_post", fake_post(sent, reply))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-OPENAI")                  # not used
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-REQUESTY")
    out = providers.call(PROMPT, JUDGES["gpt-4o"], JUDGE_SETTINGS)
    assert sent[0]["url"] == "https://router.requesty.ai/v1/chat/completions"
    assert sent[0]["headers"]["Authorization"] == "Bearer sk-REQUESTY"
    assert out["route"] == "requesty:openai/gpt-4o-2024-08-06" and out["cost_usd"] == 0.0001


def test_direct_call_has_no_route(monkeypatch):
    sent = []
    monkeypatch.setattr(providers, "_post", fake_post(sent, CHAT_REPLY))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-OPENAI")
    direct = {k: v for k, v in JUDGES["gpt-4o"].items() if not k.startswith("gateway")}
    out = providers.call(PROMPT, direct, JUDGE_SETTINGS)
    assert sent[0]["url"] == providers.OPENAI_CHAT_URL
    assert out["route"] is None and out["cost_usd"] is None


def test_live_rows_record_route_and_cost(items, tmp_path, monkeypatch):
    args, sent = live_cli(items, tmp_path, monkeypatch, "--max-calls", "2")
    with pytest.raises(SystemExit):
        judge_main(args)
    assert all(r["route"] == "requesty:openai/gpt-4o-2024-08-06" and "cost_usd" in r for r in rows(tmp_path))


def test_runs_option_limits_runs_and_a_later_run_adds_the_rest(items, tmp_path, monkeypatch):
    args, sent = live_cli(items, tmp_path, monkeypatch, "--max-calls", "1000")
    judge_main(args + ["--runs", "1"])
    assert {r["run"] for r in rows(tmp_path)} == {0}
    first = len(sent)
    judge_main(args)                                   # config.yaml: gpt-4o runs 3 times
    assert {r["run"] for r in rows(tmp_path)} == {0, 1, 2}
    assert len(sent) == 3 * first                      # run 0 was not paid for twice
