"""local_llm.py
Runs the in-app assistant on a model on this computer, through Ollama
(https://ollama.com), instead of Claude. Nothing leaves the machine.

Select it with CLINTAB_AGENT_MODEL=ollama:<model>, for example
ollama:qwen3:8b or ollama:gemma4:e4b. The model must support tool calls,
except in the scripted mode (scripted.py), which sends no tools.

The conversation is stored in the same block format as a Claude conversation
(text, thinking, tool_use, tool_result), so the rest of the app (the
Assistant tab, the tool-call record, the study script) treats both alike.
This module converts that format to Ollama's chat format and back.

Settings:
  CLINTAB_OLLAMA_URL   default http://127.0.0.1:11434
  CLINTAB_LOCAL_CTX    context window in tokens, default 16384. Larger needs
                       more graphics memory.
  CLINTAB_LOCAL_THINK  on (default) or off: ask the model to think first,
                       for models that can

Standard library only.
"""
import json
import os
import re
import urllib.error
import urllib.request
import uuid

URL = os.environ.get("CLINTAB_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
CTX = int(os.environ.get("CLINTAB_LOCAL_CTX", "16384"))
THINK = os.environ.get("CLINTAB_LOCAL_THINK", "on").strip().lower() not in ("0", "off", "false", "no")
PREFIX = "ollama:"
TIMEOUT = 900                   # seconds for one reply; a local model can be slow
# Ollama's error when a model writes a tool call it can't parse, and the note
# sent with the next try
BAD_CALL = "error parsing tool call"
BAD_CALL_RETRIES = 2
BAD_CALL_NOTE = ("Your last tool call could not be read: its arguments were not valid JSON. "
                 "Make the call again, with arguments that are valid JSON and follow the "
                 "tool's schema.")
# marks thinking written by a local model, which has no Claude signature, so
# it can be left out if the conversation later goes to Claude
LOCAL_SIGNATURE = "local"

_THINK_TAGS = re.compile(r"<think>(.*?)</think>", re.S)


class LocalModelError(RuntimeError):
    """A plain message for the page."""


def is_local(model):
    return str(model or "").startswith(PREFIX)


def model_name(model):
    return str(model)[len(PREFIX):] if is_local(model) else str(model)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def _request(path, body=None, timeout=TIMEOUT):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(URL + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode("utf-8")).get("error") or str(e)
        except ValueError:
            msg = str(e)
        raise LocalModelError(msg) from e
    except (urllib.error.URLError, OSError) as e:
        raise LocalModelError(f"Can't reach Ollama at {URL}. Start the Ollama app, "
                              "then send the message again.") from e


def installed_models(timeout=2):
    """Names of the models Ollama has downloaded, or raises LocalModelError."""
    out = _request("/api/tags", timeout=timeout)
    return [m.get("name") for m in out.get("models") or []]


def available(timeout=5):
    """The downloaded models as [{"name", "tools"}]; tools is whether Ollama
    says the model can call tools. Raises LocalModelError if Ollama can't be
    reached. Embedding-only models are left out."""
    out = []
    for name in sorted(installed_models(timeout=timeout)):
        try:
            caps = _request("/api/show", {"model": name}, timeout=timeout).get("capabilities")
        except LocalModelError:
            caps = None
        if caps is not None and "completion" not in caps:
            continue
        out.append({"name": name, "tools": "tools" in (caps or [])})
    return out


def check(model):
    """None if the model is ready, else why not (a plain sentence)."""
    name = model_name(model)
    try:
        have = installed_models()
    except LocalModelError as e:
        return str(e)
    wanted = name if ":" in name else name + ":latest"
    if name not in have and wanted not in have:
        return f"Ollama doesn't have {name} yet. Run: ollama pull {name}"
    return None


# ---------------------------------------------------------------------------
# format conversion
# ---------------------------------------------------------------------------
def _tools(tools):
    return [{"type": "function", "function": {"name": t["name"],
                                              "description": t.get("description", ""),
                                              "parameters": t["input_schema"]}}
            for t in tools]


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    return str(content)


def to_ollama(system, messages):
    """Claude-format history to Ollama chat messages."""
    out = [{"role": "system", "content": system}]
    names = {}                                  # tool_use id -> tool name
    for m in messages:
        content = m.get("content")
        if m.get("role") == "assistant":
            blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
            calls = []
            for b in blocks:
                if b.get("type") == "tool_use":
                    names[b.get("id")] = b.get("name")
                    calls.append({"function": {"name": b.get("name"),
                                               "arguments": b.get("input") or {}}})
            msg = {"role": "assistant", "content": _text(blocks)}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        if isinstance(content, str):
            out.append({"role": "user", "content": content})
            continue
        texts = []
        for b in content or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_result":
                body = b.get("content")
                body = body if isinstance(body, str) else json.dumps(body, default=str)
                if b.get("is_error"):
                    body = "ERROR: " + body
                out.append({"role": "tool", "tool_name": names.get(b.get("tool_use_id"), ""),
                            "content": body})
            elif b.get("type") == "text":
                texts.append(b.get("text", ""))
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})
    return out


class Block:
    """One content block, shaped like the Anthropic SDK's."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def to_dict(self):
        return dict(self.__dict__)


class Usage:
    def __init__(self, input_tokens, output_tokens):
        self.input_tokens, self.output_tokens = input_tokens, output_tokens
        self.cache_read_input_tokens = self.cache_creation_input_tokens = 0


class Response:
    def __init__(self, content, stop_reason, usage):
        self.content, self.stop_reason, self.usage = content, stop_reason, usage


def from_ollama(out):
    """An Ollama /api/chat reply to a Claude-shaped response."""
    msg = out.get("message") or {}
    text = msg.get("content") or ""
    thinking = (msg.get("thinking") or "").strip()
    # some models write their thinking inline in <think> tags
    inline = _THINK_TAGS.findall(text)
    if inline:
        thinking = "\n".join([thinking] + [t.strip() for t in inline]).strip()
        text = _THINK_TAGS.sub("", text)
    content = []
    if thinking:
        content.append(Block(type="thinking", thinking=thinking, signature=LOCAL_SIGNATURE))
    if text.strip():
        content.append(Block(type="text", text=text.strip()))
    for c in msg.get("tool_calls") or []:
        fn = c.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_unparsed": args}
        content.append(Block(type="tool_use", id=c.get("id") or "toolu_local_" + uuid.uuid4().hex[:16],
                             name=fn.get("name") or "", input=args if isinstance(args, dict) else {}))
    if any(b.type == "tool_use" for b in content):
        stop = "tool_use"
    elif out.get("done_reason") == "length":
        stop = "max_tokens"
    else:
        stop = "end_turn"
    return Response(content, stop, Usage(int(out.get("prompt_eval_count") or 0),
                                         int(out.get("eval_count") or 0)))


# ---------------------------------------------------------------------------
# the client
# ---------------------------------------------------------------------------
class OllamaClient:
    def __init__(self):
        self._no_think = set()                  # models that refused think=true

    def create(self, model, system, tools, messages, max_tokens, format=None):
        """One chat reply. tools may be empty (no tools field is sent, for
        models without tool support). format: a JSON schema the reply must
        follow (Ollama structured outputs), or None for free text.

        A tool call Ollama can't read (not valid JSON; gpt-oss:120b lost 2 of
        9 study runs to this) is asked for again, up to BAD_CALL_RETRIES
        times, with a note saying why. The note is only in the request, not
        in the saved conversation."""
        name = model_name(model)
        body = {"model": name, "messages": to_ollama(system, messages),
                "stream": False, "options": {"num_ctx": CTX, "num_predict": max_tokens}}
        if tools:
            body["tools"] = _tools(tools)
        if format is not None:
            body["format"] = format
        if THINK and name not in self._no_think:
            body["think"] = True
        for attempt in range(BAD_CALL_RETRIES + 1):
            try:
                return from_ollama(self._chat(body, name))
            except LocalModelError as e:
                if attempt == BAD_CALL_RETRIES or BAD_CALL not in str(e).lower():
                    raise
                if attempt == 0:
                    body["messages"] = body["messages"] + [{"role": "user", "content": BAD_CALL_NOTE}]

    def _chat(self, body, name):
        try:
            return _request("/api/chat", body)
        except LocalModelError as e:
            if "think" not in body or "think" not in str(e).lower():
                raise _plain(e, name) from e
            # the model can't think: ask again without it
            self._no_think.add(name)
            body.pop("think")
            try:
                return _request("/api/chat", body)
            except LocalModelError as e2:
                raise _plain(e2, name) from e2


def _plain(e, name):
    """Ollama's error as a sentence for the page."""
    low = str(e).lower()
    if "not found" in low:
        return LocalModelError(f"Ollama doesn't have {name}. Run: ollama pull {name}")
    if "does not support tools" in low:
        return LocalModelError(f"{name} can't call tools, so it can't run the assistant. "
                               "Pick a model that supports tools.")
    return e
