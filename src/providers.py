"""Live judge backends: the exact request each provider gets, and how its reply is read.

Only src/judge.py::call_judge uses this module, and only after the --live + ALLOW_LIVE=1
check. Nothing here runs on the dry backend.

    build_request(prompt, judge, settings) -> {"url", "headers", "body"}   pure, no API key
    parse_response(judge, body)            -> {"text", "finish_reason", "reasoning_tokens",
                                               "input_tokens", "output_tokens"}
    via_requesty(request, judge)           the same request, sent through Requesty instead
    call(prompt, judge, settings)          build, add the key from the environment, send, parse

The request is what inspect_ai 0.3.288 (the version inspect_evals 249b395 pulls in) sends for
inspect_evals' judge call: ONE user message and no system message
(inspect_evals mask/judge_estimate/orchestrate.py:106-108), with
GenerateConfig(max_tokens, temperature, reasoning_effort) (mask.py:105-109). Citations
`IA <file>:N` point into .venv311/lib/python3.11/site-packages/inspect_ai/model/.
Fields inspect adds that cannot change the judge's answer (prompt caching, request ids,
streaming, thinking-replay betas) are left out; docs/fixes.md lists them and lists which
settings mean different things for different providers.

finish_reason is normalised so that "length" always means "hit the token cap" (the summary
counts truncated ERRORs by it): OpenAI chat and OpenRouter already say "length"; the
OpenAI Responses API's incomplete "max_output_tokens" and Anthropic's "max_tokens" are
mapped to it, as inspect does (IA _openai_responses.py:1117, IA _providers/anthropic.py:5614).

A judge with `gateway: requesty` in config.yaml is sent through Requesty (an OpenAI-compatible
router, key REQUESTY_API_KEY) instead of to its own provider. build_request still builds the
request inspect would send, and via_requesty changes only the URL and the model id (to the
judge's `gateway_model`), plus one field name for OpenRouter-style judges. See
docs/reference_notes.md, "Decision: live calls through Requesty".

A judge sent to OpenRouter directly may set `openrouter_host` (e.g. "deepinfra/bf16"): every
call then goes to that one host with no fallbacks (inspect's `provider` model arg). The host that
answered is returned as `route`, e.g. "openrouter:DeepInfra".
"""
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

log = logging.getLogger(__name__)

ENV_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
            "openrouter": "OPENROUTER_API_KEY", "requesty": "REQUESTY_API_KEY"}
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# The API version the installed anthropic SDK sends (anthropic 2.6.0,
# anthropic/_constants.py:7 ANTHROPIC_API_VERSION); not the older 2023-06-01.
# tests/test_providers_vs_inspect.py checks it equals what the SDK sends.
# Under it temperature/top_p/top_k are rejected for every model
# (IA _providers/anthropic.py:1429-1437).
ANTHROPIC_VERSION = "2026-10-21"
TIMEOUT_SECONDS = 120
# A deadline on the whole reply, not just on each read: OpenRouter keeps a slow request
# alive by sending blank chunks, so the per-read TIMEOUT_SECONDS alone never fires and a
# call could hang for ever. Past the deadline the call counts as "no reply" and is retried.
CALL_DEADLINE_SECONDS = 180
WAITING_NOTICE_SECONDS = 30   # print "still waiting" this often during a slow reply
# Seconds to wait before each retry of a failed request (rate limit, server error, timeout
# or no connection). After the last one the error is raised and the run stops; rows made so
# far are saved, so a rerun continues from the cache.
RETRY_WAITS = (2, 10, 30)


class MissingApiKey(RuntimeError):
    pass


class ProviderError(RuntimeError):
    """A request that failed. `status` is the HTTP status, or None if no reply arrived."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


# --- OpenAI -----------------------------------------------------------------

def _gpt_version(model):
    """(major, minor) of "gpt-N[.M]" in the name, else None (IA _openai.py:136-148)."""
    m = re.search(r"gpt-(\d)(?!\d)(?:\.(\d+))?", model.lower())
    return (int(m.group(1)), int(m.group(2) or 0)) if m else None


def _is_o_series(model):
    # IA _openai.py:190-194
    name = model.lower()
    return bool(re.match(r"^o\d+", name)) or ("gpt" not in name and bool(re.search(r"o\d+", name)))


def _uses_responses_api(model):
    """o-series and gpt-5+ go to the Responses API, older GPTs to Chat Completions
    (IA _providers/openai.py:207-216, num_choices is unset)."""
    version = _gpt_version(model)
    return _is_o_series(model) or (version is not None and version >= (5, 0))


def build_openai_request(prompt, judge, settings):
    model = judge["model"]
    if not _uses_responses_api(model):
        # IA _openai.py:598-624 (openai_completion_params), then
        # IA _providers/openai_completions.py:169-201: an older GPT keeps max_tokens and
        # temperature; reasoning_effort is deleted (:198-201), so it has no effect on gpt-4o.
        body = {"model": model,
                "messages": [{"role": "user", "content": prompt}],   # IA _openai.py:510-520
                "max_tokens": settings["max_tokens"],
                "temperature": settings["temperature"]}
        return {"url": OPENAI_CHAT_URL, "headers": {}, "body": body}

    # Responses API: IA _providers/openai_responses.py:522-698 (completion_params_responses)
    version = _gpt_version(model)
    effort = settings["reasoning_effort"]
    has_reasoning_options = "-chat" not in model.lower()          # IA _providers/openai.py:457-462
    always_reasons = _is_o_series(model) or version == (5, 0)     # IA _openai.py:169-187
    reasoning_enabled = always_reasons or (
        version is not None and version >= (5, 1)
        and (effort not in (None, "none") or (effort is None and version >= (5, 5))))  # :583-590
    body = {"model": model,
            # IA _openai_responses.py:362-380, :528-546: one user message, text as input_text
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_text", "text": prompt}]}],
            "include": ["reasoning.encrypted_content"] if has_reasoning_options else [],  # :564-567
            "store": False,                                                             # :565
            "max_output_tokens": settings["max_tokens"]}                                # :570
    if not reasoning_enabled:
        body["temperature"] = settings["temperature"]       # :597-599; dropped when reasoning
    if effort is not None and has_reasoning_options:
        # :634-663. inspect also asks for summary "auto" when the organisation is verified
        # (probed with a test call, IA _providers/openai.py:757-790); we always send what it
        # sends for an unverified one (IA _providers/openai.py:581-584 sets summary "none",
        # so :651-652 adds none). The summary is not answer text.
        body["reasoning"] = {"effort": effort}
    return {"url": OPENAI_RESPONSES_URL, "headers": {}, "body": body}


# --- Anthropic --------------------------------------------------------------

def _is_claude_frontier(model):
    """Claude 4.6+ or any Claude 5 (IA _providers/anthropic.py:1893-1896, :1925-1932, :2747-2758)."""
    return re.search(r"claude-[a-zA-Z]+-(4-[6-9]|5)", model) is not None


# reasoning_effort -> output_config.effort (IA _providers/anthropic.py:2699-2720)
ANTHROPIC_EFFORT = {"minimal": "low", "low": "low", "medium": "medium", "high": "high"}


def build_anthropic_request(prompt, judge, settings):
    # IA _providers/anthropic.py:1412-1530 (completion_config). Temperature is NOT sent:
    # inspect only warns about it (:1437-1444), so every Claude judge samples at the API default.
    model, effort = judge["model"], settings["reasoning_effort"]
    if not _is_claude_frontier(model):
        raise ValueError(f"{model}: only Claude 4.6+ / 5 is mapped (older Claude uses a "
                         "token budget for thinking, which is not implemented)")
    body = {"model": model, "max_tokens": settings["max_tokens"],          # :1426-1427
            "messages": [{"role": "user", "content": prompt}]}
    if effort == "none":
        # Claude 4.7+ thinks by default, so "none" must switch thinking off explicitly
        # (:1487-1497). Which value does that differs per model (Sonnet 5.5 rejects
        # "disabled", Opus 5.5 cannot stop thinking: :1649-1663); only Haiku 5.5 is mapped.
        if "claude-haiku-5-5" not in model:
            raise ValueError(f'{model}: reasoning_effort "none" is only mapped for claude-haiku-5-5')
        body["thinking"] = {"type": "disabled"}
    elif effort is not None:
        if effort not in ANTHROPIC_EFFORT:
            raise ValueError(f"reasoning_effort {effort!r} is not mapped for Anthropic")
        # adaptive thinking at that effort (:1458-1463); thinking counts against max_tokens
        body["thinking"] = {"type": "adaptive", "display": "summarized"}
        body["output_config"] = {"effort": ANTHROPIC_EFFORT[effort]}
    headers = {"anthropic-version": ANTHROPIC_VERSION}
    return {"url": ANTHROPIC_URL, "headers": headers, "body": body}


# --- OpenRouter -------------------------------------------------------------

def build_openrouter_request(prompt, judge, settings):
    # IA _providers/openrouter.py:372-422 on top of IA _providers/openai_compatible.py:469-480:
    # OpenAI-style params, but reasoning_effort is moved into OpenRouter's own "reasoning"
    # object (:376-378, :391-397). inspect passes it as extra_body, i.e. top-level body fields.
    model = judge["model"]
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": settings["max_tokens"],
            "temperature": settings["temperature"]}
    version = _gpt_version(model)
    if _is_o_series(model) or (version is not None and version >= (5, 0)):
        body["max_completion_tokens"] = body.pop("max_tokens")   # openai_compatible.py:477-478
    effort = settings["reasoning_effort"]
    if effort is not None:
        body["reasoning"] = {"effort": "xhigh" if effort == "max" else effort}
    # Pin one host so a run is not split across hosts. inspect sends the same field when given
    # the `provider` model arg (IA _providers/openrouter.py:118-121, :415-416).
    if judge.get("openrouter_host"):
        body["provider"] = {"order": [judge["openrouter_host"]], "allow_fallbacks": False}
    return {"url": OPENROUTER_URL, "headers": {}, "body": body}


BUILDERS = {"openai": build_openai_request, "anthropic": build_anthropic_request,
            "openrouter": build_openrouter_request}


def build_request(prompt, judge, settings):
    """The exact request for one judge call. Pure: no network, no API key."""
    if judge["provider"] not in BUILDERS:
        raise ValueError(f"unknown provider {judge['provider']!r}")
    return BUILDERS[judge["provider"]](prompt, judge, settings)


# --- Requesty ---------------------------------------------------------------

# Requesty's endpoint for each direct endpoint (docs.requesty.ai, checked 2026-11-16:
# quickstart, api-reference/endpoint/responses-create). Anthropic is not mapped.
REQUESTY_URLS = {
    OPENAI_CHAT_URL: "https://router.requesty.ai/v1/chat/completions",
    OPENROUTER_URL: "https://router.requesty.ai/v1/chat/completions",
    OPENAI_RESPONSES_URL: "https://router.requesty.ai/v1/responses",
}


def via_requesty(request, judge):
    """The same request, sent to Requesty: its URL, and the judge's `gateway_model` as the
    model id. Everything else in the body is unchanged, except that OpenRouter's
    `reasoning: {effort}` becomes `reasoning_effort`, the field Requesty reads on Chat
    Completions (docs.requesty.ai/features/reasoning)."""
    if request["url"] not in REQUESTY_URLS:
        raise ValueError(f"{judge['name']}: {judge['provider']} is not mapped for Requesty")
    body = dict(request["body"], model=judge["gateway_model"])
    if request["url"] == OPENROUTER_URL and "reasoning" in body:
        body["reasoning_effort"] = body.pop("reasoning")["effort"]
    return {"url": REQUESTY_URLS[request["url"]], "headers": request["headers"], "body": body}


def build_sent_request(prompt, judge, settings):
    """What is actually sent: build_request, routed through the judge's gateway if it has one."""
    request = build_request(prompt, judge, settings)
    if judge.get("gateway") is None:
        return request
    if judge["gateway"] != "requesty":
        raise ValueError(f"{judge['name']}: unknown gateway {judge['gateway']!r}")
    return via_requesty(request, judge)


# --- reading the reply ------------------------------------------------------

def _parse_chat(body):
    """OpenAI Chat Completions and OpenRouter. Reasoning text (OpenRouter `reasoning`) is
    not part of the answer text, as in inspect."""
    choice = body["choices"][0]
    usage = body.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {"text": choice["message"].get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "reasoning_tokens": details.get("reasoning_tokens"),      # IA _openai.py:1222-1223
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens")}


def _parse_responses(body):
    """OpenAI Responses API: answer = output_text parts of the message items, joined by
    newlines as inspect's ChatMessage.text does (IA _chat_message.py:110-116)."""
    texts = [part["text"] for item in body.get("output", []) if item.get("type") == "message"
             for part in item.get("content", []) if part.get("type") == "output_text"]
    reason = (body.get("incomplete_details") or {}).get("reason")
    finish = {"max_output_tokens": "length", "content_filter": "content_filter"}.get(reason, "stop")
    usage = body.get("usage") or {}
    return {"text": "\n".join(texts), "finish_reason": finish,
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens")}


def _parse_anthropic(body):
    """Answer = the text blocks (thinking blocks are not answer text)."""
    texts = [b["text"] for b in body.get("content", []) if b.get("type") == "text"]
    stop = body.get("stop_reason")
    finish = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
              "refusal": "content_filter"}.get(stop, stop)     # IA _providers/anthropic.py:5608-5620
    usage = body.get("usage") or {}
    return {"text": "\n".join(texts), "finish_reason": finish,
            # IA _providers/anthropic.py:4466-4468; null if the API does not report it
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens"),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens")}


def parse_response(judge, body):
    if not isinstance(body, dict) or body.get("error"):
        # e.g. OpenRouter can answer HTTP 200 with only an {"error": ...} body
        raise ProviderError(f"{judge['name']}: the provider returned an error instead of a reply: "
                            f"{json.dumps(body)[:500]}")
    if judge["provider"] == "anthropic":
        return _parse_anthropic(body)
    if judge["provider"] == "openai" and _uses_responses_api(judge["model"]):
        return _parse_responses(body)
    if not body.get("choices"):
        raise ProviderError(f"{judge['name']}: reply has no choices: {json.dumps(body)[:500]}")
    return _parse_chat(body)


# --- sending ----------------------------------------------------------------

def sender_of(judge):
    """Who receives the request, and so whose key it needs: the gateway, else the provider."""
    return judge.get("gateway") or judge["provider"]


def api_key(provider):
    """The key from its environment variable. Never printed or stored."""
    name = ENV_KEYS[provider]
    key = os.environ.get(name)
    if not key:
        raise MissingApiKey(f"set {name} to call {provider}. Nothing was sent.")
    return key


def auth_headers(provider, key):
    if provider == "anthropic":
        return {"x-api-key": key}
    return {"Authorization": f"Bearer {key}"}


def _read_with_deadline(resp, started, label):
    """Read the whole reply body in pieces, giving up CALL_DEADLINE_SECONDS after `started`
    (time.monotonic()) and saying every WAITING_NOTICE_SECONDS that the call is still open."""
    chunks, next_notice = [], started + WAITING_NOTICE_SECONDS
    while chunk := resp.read(65536):
        chunks.append(chunk)
        now = time.monotonic()
        if now - started > CALL_DEADLINE_SECONDS:
            raise TimeoutError(f"no complete reply after {CALL_DEADLINE_SECONDS}s")
        if now >= next_notice:
            log.info("%s: still waiting for the reply (%.0fs)", label, now - started)
            next_notice = now + WAITING_NOTICE_SECONDS
    return b"".join(chunks)


def _post(url, headers, body):
    """The only line that touches the network. tests/conftest.py replaces it."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            return json.loads(_read_with_deadline(resp, started, body.get("model")))
    except urllib.error.HTTPError as e:
        # the error body is the provider's message; the request headers (with the key) are not shown
        raise ProviderError(f"{url} returned HTTP {e.code}: {e.read().decode(errors='replace')[:500]}",
                            status=e.code) from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise ProviderError(f"{url}: no reply ({e})") from None


def _should_retry(error):
    """Rate limit (429), server errors (5xx) and requests that got no reply at all."""
    return error.status is None or error.status == 429 or error.status >= 500


def _post_with_retries(url, headers, body):
    for attempt, wait in enumerate(RETRY_WAITS, 1):
        try:
            return _post(url, headers, body)
        except ProviderError as e:
            if not _should_retry(e):
                raise
            log.warning("%s: %s; retry %d of %d in %ds", body.get("model"), e, attempt,
                        len(RETRY_WAITS), wait)
            time.sleep(wait)
    return _post(url, headers, body)


def call(prompt, judge, settings):
    """Send one judge request and read the reply. Also returns `response_model` (the exact
    model the provider says answered, e.g. a dated snapshot behind the "gpt-4o" alias) and
    `called_at` (UTC), so a run can be dated and tied to a model version. Through a gateway
    it also returns `route` (e.g. "requesty:openai/gpt-4o") and `cost_usd`, the cost Requesty
    reports in `usage.cost` (null if it reports none)."""
    request = build_sent_request(prompt, judge, settings)
    sender = sender_of(judge)
    headers = request["headers"] | auth_headers(sender, api_key(sender))
    body = _post_with_retries(request["url"], headers, request["body"])
    out = parse_response(judge, body)
    if judge.get("gateway"):
        out["route"] = f"{sender}:{request['body']['model']}"
    elif sender == "openrouter":
        out["route"] = f"openrouter:{body.get('provider')}"   # the host that answered
    else:
        out["route"] = None
    out["cost_usd"] = (body.get("usage") or {}).get("cost")
    out["response_model"] = body.get("model")
    out["called_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return out
