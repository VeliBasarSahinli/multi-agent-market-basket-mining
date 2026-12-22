"""LLM access for every agent.

`LoggedModel` is smolagents' LiteLLMModel with a few additions:
  * every call is recorded in the run log (agent, messages sent, answer, duration, tokens);
  * rate-limit errors (free API tiers!) are retried after the wait time the provider asks for,
    and the wait is shown in the GUI;
  * small open models sometimes produce slightly broken tool calls (Groq error "tool_use_failed"). Repaired are:
      - arguments that are not in the tool's schema (e.g. {"": ""} for a tool without inputs) are dropped;
      - a call whose name or arguments identify exactly one tool is rebuilt;
      - a final report written as plain text is turned into a proper final_answer call.
    JSON that fits no tool is never shown to the user as an answer. Any other broken call is retried.
"""
from __future__ import annotations

import json
import re
import time
import uuid

import litellm
from smolagents import LiteLLMModel
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole

from .config import LLM_MAX_BROKEN_CALLS, LLM_MAX_RETRIES, LLM_MAX_WAIT, REASONING_EFFORT
from .events import EventLog

# LiteLLM prints "Give Feedback / Get Help ..." to the terminal for every exception, also for the ones handled
# below (rate limits, repaired tool calls). They are all recorded in logs/<session>/llm_calls.jsonl instead.
litellm.suppress_debug_info = True


def is_rate_limit(e: Exception) -> bool:
    s = str(e).lower()
    return "rate limit" in s or "ratelimit" in s or "429" in s or "too many requests" in s


def _wait_seconds(e: Exception, attempt: int) -> float:
    """The wait the provider asks for ("try again in 7.5s", "in 14m3.2s", "in 1h2m3s"), else a growing pause."""
    m = re.search(r"try again in (?=\d)(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?", str(e))
    if m and any(m.groups()):
        return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3) or 0) + 1.0
    return min(60.0, 5.0 * 2 ** attempt)


def rate_limit_advice(e: Exception) -> str:
    """For the user: what to do when the wait is too long to sit through (the daily limit is used up)."""
    wait = _wait_seconds(e, 0)
    return (f" (it is free again in about {wait / 60:.0f} minutes; another model can be set in .env)"
            if wait > LLM_MAX_WAIT else "")


def _plain(message) -> dict:
    d = message.dict() if hasattr(message, "dict") else dict(message)
    role = d.get("role")
    d["role"] = getattr(role, "value", role)
    return d


def _tool_call(name: str, arguments) -> ChatMessageToolCall:
    return ChatMessageToolCall(id=f"call_{uuid.uuid4().hex[:12]}", type="function",
                               function=ChatMessageToolCallFunction(name=name, arguments=arguments))


def _message(name: str, arguments) -> ChatMessage:
    return ChatMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=[_tool_call(name, arguments)])


_HARMONY_CALL = re.compile(r"to=functions\.(\w+)")      # gpt-oss' native tool-call format leaking through
# a thought of the model instead of an answer: "We have all steps, now give final answer."
_LEAKED_THOUGHT = re.compile(r"^\W*(we|we'll|let's|let us|need|now|must|should|okay|ok|so)\b|\bfinal answer\b", re.IGNORECASE)
_HARMONY_TOKEN = re.compile(r"<\|[^|<>]*\|>")


def is_leaked_thought(text: str) -> bool:
    return bool(_LEAKED_THOUGHT.search(text))


def _failed_generation(error: Exception) -> str | None:
    """The model's broken output, which Groq returns in `failed_generation` (None: the error has none)."""
    m = re.search(r'"failed_generation"\s*:\s*"(.*)"\s*}\s*}', str(error), re.S)
    if not m:
        return None
    try:
        return json.loads(f'"{m.group(1)}"')
    except json.JSONDecodeError:
        return m.group(1)


def _first_json_object(text: str) -> dict | None:
    i = text.find("{")
    if i == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[i:])     # ignores what follows, e.g. one "}" too many
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _tool_that_fits(args: dict, tools) -> str | None:
    """Name of the ONE tool these arguments fit (gpt-oss sometimes sends a call's arguments without its name)."""
    fits = []
    for t in tools or []:
        inputs = getattr(t, "inputs", None) or {}
        required = {k for k, v in inputs.items() if not v.get("nullable")}
        if args and set(args) <= set(inputs) and required <= set(args):
            fits.append(t.name)
    return fits[0] if len(fits) == 1 else None


def _recover_failed_generation(error: Exception, tools) -> ChatMessage | None:
    """Turn a broken answer of the model into the call it was meant to be. None = do not guess, retry the call."""
    generation = _failed_generation(error)
    if generation is None:
        return None
    names = {t.name for t in tools or []}
    m = re.search(r'"name"\s*:\s*"([^"]+)"', generation) or _HARMONY_CALL.search(generation)
    name = m.group(1) if m else None
    marker = re.search(r'"arguments"\s*:\s*', generation)

    # 1. a call of a real tool, recognised by its name
    if name in names and name != "final_answer":
        args = _first_json_object(generation[marker.end():] if marker else generation)
        if args is None:
            return None
        return _message(name, {k: v for k, v in args.items() if not (k == "name" and v == name)})

    # 2. JSON without a usable tool name: it is a call without its name, or it is nothing we can use.
    #    (Live test of 1 December 2026: the arguments of an ask_user call became the "final answer" of the main
    #    agent and the workflow stopped half-way. JSON is therefore never taken as a text answer.)
    is_json = generation.lstrip().startswith(("{", "[")) or _HARMONY_CALL.search(generation) is not None
    obj = _first_json_object(generation) if is_json else None
    if obj is not None:
        inner = obj["arguments"] if isinstance(obj.get("arguments"), (dict, str)) else obj
        if isinstance(inner, str):
            return _message("final_answer", {"answer": inner}) \
                if name in ("final_answer", "answer") and "final_answer" in names and inner.strip() else None
        fit = _tool_that_fits(inner, tools)
        return _message(fit, inner) if fit else None
    if is_json and name not in ("final_answer", "answer"):
        return None

    # 3. plain text: a final report that was not written as a final_answer call
    if "final_answer" not in names:
        return None
    # a cut-off fragment (e.g. "We") or an empty answer: retry instead of guessing. The report of a task agent may be one
    # short sentence (its numbers are written by code), but only if the sentence is complete.
    short_report = "start_task_agent" not in names and re.fullmatch(r"\S+(\s+\S+){2,}[.!]", generation.strip())
    if not name and len(generation.strip()) < 40 and not short_report:
        return None
    text = generation[marker.end():].strip() if name and marker else generation.strip()
    if name and text.endswith("}"):
        text = text[:-1].rstrip()
    text = _HARMONY_TOKEN.sub(" ", text).strip().strip('"')
    if len(text) < 200 and is_leaked_thought(text):
        return None
    return _message("final_answer", {"answer": text}) if text.strip() else None


def _clean_arguments(msg: ChatMessage, tools) -> None:
    """Drop arguments that are not in the tool's schema (e.g. {"": ""} or {"input": "{}"})."""
    schema = {t.name: t.inputs for t in tools or []}
    for tc in msg.tool_calls or []:
        args = tc.function.arguments
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                continue
        if isinstance(args, dict) and tc.function.name in schema:
            tc.function.arguments = {k: v for k, v in args.items() if k in schema[tc.function.name]}


class LoggedModel(LiteLLMModel):
    def __init__(self, model_id: str, agent_name: str, events: EventLog):
        kwargs = {}
        if "gpt-oss" in model_id:
            kwargs["reasoning_effort"] = REASONING_EFFORT
        super().__init__(model_id=model_id, retry=False, **kwargs)
        self.agent_name = agent_name
        self.events = events

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        sent = [_plain(m) for m in messages] + [{"role": "tools", "content": [t.name for t in tools_to_call_from or []]}]
        rate_limited = broken = 0
        while True:
            start = time.perf_counter()
            try:
                msg = super().generate(messages, stop_sequences=stop_sequences, response_format=response_format,
                                       tools_to_call_from=tools_to_call_from, **kwargs)
            except Exception as e:  # noqa: BLE001 - everything that is not handled is re-raised
                seconds = time.perf_counter() - start
                wait = _wait_seconds(e, rate_limited) if is_rate_limit(e) else 0.0
                if is_rate_limit(e) and rate_limited < LLM_MAX_RETRIES and wait <= LLM_MAX_WAIT:
                    rate_limited += 1
                    self.events.emit("rate_limit", self.agent_name,
                                     f"LLM rate limit reached, waiting {wait:.0f} s", seconds=wait)
                    time.sleep(wait)
                    continue
                if "tool_use_failed" in str(e) or "output_parse_failed" in str(e):
                    raw = _failed_generation(e)
                    recovered = _recover_failed_generation(e, tools_to_call_from)
                    if recovered is not None:
                        _clean_arguments(recovered, tools_to_call_from)
                        self._log(sent, recovered, seconds, 0, 0, note="repaired a malformed tool call", raw=raw)
                        return recovered
                    broken += 1
                    if broken <= LLM_MAX_BROKEN_CALLS:
                        self.events.log_llm_call(self.agent_name, self.model_id, sent, {"raw": raw}, seconds, 0, 0,
                                                 error=f"malformed tool call, retrying ({broken})")
                        continue
                self.events.log_llm_call(self.agent_name, self.model_id, sent, {}, seconds, 0, 0, error=str(e)[:500])
                raise
            seconds = time.perf_counter() - start
            _clean_arguments(msg, tools_to_call_from)
            usage = msg.token_usage
            self._log(sent, msg, seconds, getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0)
            return msg

    def _log(self, sent, msg: ChatMessage, seconds, input_tokens, output_tokens, note=None, raw=None):
        answer = {"content": msg.content,
                  "tool_calls": [{"name": tc.function.name, "arguments": tc.function.arguments}
                                 for tc in (msg.tool_calls or [])]}
        if note:
            answer.update(note=note, raw=raw)      # raw: what the model really sent
        self.events.log_llm_call(self.agent_name, self.model_id, sent, answer, seconds, input_tokens, output_tokens)
