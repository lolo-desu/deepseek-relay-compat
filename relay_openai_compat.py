import argparse
import copy
import hashlib
import json
import os
import re
import threading
import uuid
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_UPSTREAM_BASE_URL = "https://your-upstream.example.com/v1"
DEFAULT_UPSTREAM_MODEL = "your-model-name"
DEFAULT_UPSTREAM_API_KEY_ENV = "CLAUDECODE_ONEAPI_API_KEY"
DEFAULT_ALLOWED_MODELS = ("your-model-name",)
DEFAULT_RELAY_API_KEY = ""
DEFAULT_ANTHROPIC_MODEL_ALIASES = (
    "claude-sonnet-4-5",
    "claude-3-7-sonnet-20250219",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--upstream-base-url", default=DEFAULT_UPSTREAM_BASE_URL)
    parser.add_argument("--upstream-model", default=DEFAULT_UPSTREAM_MODEL)
    parser.add_argument("--upstream-api-key-env", default=DEFAULT_UPSTREAM_API_KEY_ENV)
    parser.add_argument("--allowed-models", nargs="+", default=list(DEFAULT_ALLOWED_MODELS),
                        help="Space-separated model IDs exposed through the relay.")
    parser.add_argument("--relay-api-key", default=DEFAULT_RELAY_API_KEY,
                        help="API key required by clients. Empty or 'none' disables auth.")
    return parser.parse_args()


def _message_key(message):
    normalized = {
        "role": message.get("role"),
        "content": message.get("content"),
        "tool_calls": _normalize_tool_calls(message.get("tool_calls")),
    }
    payload = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalize_tool_calls(tool_calls):
    if isinstance(tool_calls, list):
        return [_normalize_tool_calls(item) for item in tool_calls]
    if isinstance(tool_calls, dict):
        return {
            key: _normalize_tool_calls(value)
            for key, value in tool_calls.items()
            if key != "index"
        }
    return tool_calls


_DSML_TOOL_CALLS_RE = re.compile(
    r"<\s*[\|｜]DSML[\|｜]tool_calls\s*>[\s\S]*?<\s*/\s*[\|｜]DSML[\|｜]tool_calls\s*>",
    re.IGNORECASE,
)
_DSML_INVOKE_RE = re.compile(
    r"<\s*[\|｜]DSML[\|｜]invoke\b([^>]*)>([\s\S]*?)<\s*/\s*[\|｜]DSML[\|｜]invoke\s*>",
    re.IGNORECASE,
)
_DSML_PARAMETER_RE = re.compile(
    r"<\s*[\|｜]DSML[\|｜]parameter\b([^>]*)>([\s\S]*?)<\s*/\s*[\|｜]DSML[\|｜]parameter\s*>",
    re.IGNORECASE,
)
_DSML_ATTR_RE = re.compile(r'(\w+)="([\s\S]*?)"')


def _parse_dsml_attributes(raw_attrs):
    return {key: value for key, value in _DSML_ATTR_RE.findall(raw_attrs or "")}


def _parse_dsml_parameter_value(raw_value, attrs):
    value = (raw_value or "").strip()
    if attrs.get("json") == "true":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    if attrs.get("string") == "true":
        return value
    if value == "true":
        return True
    if value == "false":
        return False
    if re.fullmatch(r"-?\d+(?:\.\d+)?", value):
        return float(value) if "." in value else int(value)
    return value


def _extract_dsml_tool_calls(content):
    if not isinstance(content, str) or "DSML" not in content:
        return []

    tool_calls = []
    for raw_attrs, raw_body in _DSML_INVOKE_RE.findall(content):
        attrs = _parse_dsml_attributes(raw_attrs)
        name = attrs.get("name")
        if not name:
            continue

        arguments = {}
        for param_attrs_raw, param_value_raw in _DSML_PARAMETER_RE.findall(raw_body):
            param_attrs = _parse_dsml_attributes(param_attrs_raw)
            param_name = param_attrs.get("name")
            if not param_name:
                continue
            arguments[param_name] = _parse_dsml_parameter_value(param_value_raw, param_attrs)

        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )

    return tool_calls


def _strip_dsml_tool_calls(content):
    if not isinstance(content, str):
        return content
    return _DSML_TOOL_CALLS_RE.sub("", content).strip()


def _normalize_upstream_message(message):
    if not isinstance(message, dict):
        return message, False

    if message.get("tool_calls"):
        return message, False

    extracted_tool_calls = _extract_dsml_tool_calls(message.get("content"))
    if not extracted_tool_calls:
        return message, False

    normalized = copy.deepcopy(message)
    normalized["content"] = _strip_dsml_tool_calls(normalized.get("content"))
    normalized["tool_calls"] = extracted_tool_calls
    return normalized, True


def _normalize_upstream_payload(payload):
    normalized = copy.deepcopy(payload)
    for choice in normalized.get("choices", []):
        message = choice.get("message")
        normalized_message, extracted = _normalize_upstream_message(message)
        if isinstance(normalized_message, dict):
            choice["message"] = normalized_message
        if extracted and choice.get("finish_reason") in {None, "stop"}:
            choice["finish_reason"] = "tool_calls"
    return normalized


class ReasoningCache:
    def __init__(self):
        self._items = {}
        self._lock = threading.Lock()

    def store_from_message(self, message):
        if not isinstance(message, dict):
            return
        if message.get("role") != "assistant":
            return
        reasoning_content = message.get("reasoning_content")
        if not reasoning_content:
            return
        with self._lock:
            self._items[_message_key(message)] = reasoning_content

    def inject_into_messages(self, messages):
        patched = []
        with self._lock:
            for message in messages:
                current = copy.deepcopy(message)
                if current.get("role") == "assistant" and not current.get("reasoning_content"):
                    cached = self._items.get(_message_key(current))
                    if cached:
                        current["reasoning_content"] = cached
                patched.append(current)
        return patched

    def lookup(self, message):
        with self._lock:
            return self._items.get(_message_key(message))


def _read_json_body(handler):
    content_length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(content_length)
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


def _json_bytes(payload):
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _send_json(handler, status_code, payload):
    body = _json_bytes(payload)
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _upstream_headers(api_key):
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }


def _resolve_upstream_model(handler, requested_model=None):
    if requested_model:
        if requested_model in handler.server.anthropic_model_aliases:
            return handler.server.upstream_model
        if requested_model not in handler.server.allowed_models:
            raise ValueError(f"Model not allowed: {requested_model}")
        return requested_model
    return handler.server.upstream_model


def _prepare_upstream_payload(handler, body):
    payload = copy.deepcopy(body)
    payload["model"] = _resolve_upstream_model(handler, body.get("model"))
    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    payload["messages"] = handler.server.reasoning_cache.inject_into_messages(messages)
    return payload


def _is_anthropic_request(handler):
    return bool(handler.headers.get("anthropic-version"))


def _request_path(handler):
    path = urllib.parse.urlsplit(handler.path).path
    while path.startswith("/v1/v1/"):
        path = path[3:]
    if path == "/v1/v1":
        path = "/v1"
    return path


def _public_anthropic_models(handler):
    models = []
    for model_id in handler.server.anthropic_model_aliases:
        models.append(
            {
                "type": "model",
                "id": model_id,
                "display_name": model_id,
                "created_at": "2026-01-01T00:00:00Z",
            }
        )
    for model_id in handler.server.allowed_models:
        if model_id not in handler.server.anthropic_model_aliases:
            models.append(
                {
                    "type": "model",
                    "id": model_id,
                    "display_name": model_id,
                    "created_at": "2026-01-01T00:00:00Z",
                }
            )
    return models


def _public_model_id(handler, requested_model=None):
    if requested_model:
        return requested_model
    return handler.server.anthropic_model_aliases[0]


def _public_openai_model_id(handler, requested_model=None):
    if requested_model and requested_model in handler.server.allowed_models:
        return requested_model
    return handler.server.upstream_model


def _set_public_openai_model(payload, model_id):
    if isinstance(payload, dict) and model_id:
        payload["model"] = model_id
    return payload


def _thinking_signature(reasoning_text):
    digest = hashlib.sha256(reasoning_text.encode("utf-8")).hexdigest()
    return f"sig_{digest[:32]}"


def _last_user_message_index(messages):
    last_index = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_index = index
    return last_index


def _apply_deepseek_reasoning_rules(handler, messages):
    patched = []
    last_user_index = _last_user_message_index(messages)
    for index, message in enumerate(messages):
        current = copy.deepcopy(message)
        if current.get("role") != "assistant":
            patched.append(current)
            continue

        if "reasoning_content" not in current:
            cached = handler.server.reasoning_cache.lookup(current)
            if cached is not None:
                current["reasoning_content"] = cached
            elif index > last_user_index:
                current["reasoning_content"] = ""
        patched.append(current)
    return patched


def _flatten_anthropic_content(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    parts = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts)


def _anthropic_system_to_messages(system_content):
    if system_content is None:
        return []
    text = _flatten_anthropic_content(system_content)
    if not text:
        return []
    return [{"role": "system", "content": text}]


def _anthropic_tools_to_openai(tools):
    if not isinstance(tools, list):
        return None

    mapped = []
    for tool in tools:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        mapped.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
        )
    return mapped or None


def _anthropic_tool_choice_to_openai(tool_choice):
    if isinstance(tool_choice, str):
        return tool_choice
    if not isinstance(tool_choice, dict):
        return None

    choice_type = tool_choice.get("type")
    if choice_type == "auto":
        return "auto"
    if choice_type == "any":
        return "required"
    if choice_type == "tool" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    return None


def _anthropic_messages_to_openai(messages):
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")

    converted = []
    pending_assistant = None

    def flush_pending_assistant():
        nonlocal pending_assistant
        if pending_assistant is None:
            return
        openai_message = {"role": "assistant", "content": "".join(pending_assistant["text_parts"])}
        if pending_assistant["tool_calls"]:
            openai_message["tool_calls"] = pending_assistant["tool_calls"]
        if pending_assistant["saw_thinking_block"]:
            openai_message["reasoning_content"] = (
                pending_assistant["reasoning_content"] if pending_assistant["reasoning_content"] is not None else ""
            )
        if openai_message.get("content") or openai_message.get("tool_calls") or openai_message.get("reasoning_content") is not None:
            converted.append(openai_message)
        pending_assistant = None

    for message in messages:
        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")
        if role != "assistant":
            flush_pending_assistant()
        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            converted.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            if pending_assistant is None:
                pending_assistant = {
                    "text_parts": [],
                    "tool_calls": [],
                    "reasoning_content": None,
                    "saw_thinking_block": False,
                }
            text_parts = pending_assistant["text_parts"]
            tool_calls = pending_assistant["tool_calls"]
            reasoning_content = pending_assistant["reasoning_content"]
            saw_thinking_block = pending_assistant["saw_thinking_block"]
        else:
            text_parts = []
            tool_calls = []
            reasoning_content = None
            saw_thinking_block = False
        emitted_tool_result = False
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
            elif role == "assistant" and block_type == "thinking":
                saw_thinking_block = True
                if isinstance(block.get("thinking"), str):
                    reasoning_content = block["thinking"]
                elif reasoning_content is None:
                    reasoning_content = ""
            elif role == "assistant" and block_type == "redacted_thinking":
                saw_thinking_block = True
                if reasoning_content is None:
                    reasoning_content = ""
            elif role == "assistant" and block_type == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {
                            "name": block.get("name", "tool"),
                            "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                        },
                    }
                )
            elif role == "user" and block_type == "tool_result":
                emitted_tool_result = True
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", ""),
                        "content": _flatten_anthropic_content(block.get("content")) or str(block.get("content", "")),
                    }
                )

        if role == "assistant":
            pending_assistant["reasoning_content"] = reasoning_content
            pending_assistant["saw_thinking_block"] = saw_thinking_block
            continue

        openai_message = {"role": role, "content": "".join(text_parts)}
        should_append_message = bool(openai_message.get("content") or role != "assistant")
        if role == "user" and emitted_tool_result and not openai_message.get("content"):
            should_append_message = False
        if should_append_message:
            converted.append(openai_message)

    flush_pending_assistant()

    return converted


def _prepare_anthropic_upstream_payload(handler, body):
    payload = {
        "model": _resolve_upstream_model(handler, body.get("model")),
        "messages": _anthropic_system_to_messages(body.get("system")) + _anthropic_messages_to_openai(body.get("messages", [])),
        "stream": bool(body.get("stream")),
    }
    if "max_tokens" in body:
        payload["max_tokens"] = body["max_tokens"]
    if "temperature" in body:
        payload["temperature"] = body["temperature"]
    if "top_p" in body:
        payload["top_p"] = body["top_p"]
    if "stop_sequences" in body:
        payload["stop"] = body["stop_sequences"]

    tools = _anthropic_tools_to_openai(body.get("tools"))
    if tools:
        payload["tools"] = tools
    tool_choice = _anthropic_tool_choice_to_openai(body.get("tool_choice"))
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    payload["messages"] = _apply_deepseek_reasoning_rules(handler, payload["messages"])
    return payload


def _map_stop_reason(finish_reason):
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "tool_calls":
        return "tool_use"
    return "end_turn"


def _anthropic_message_id():
    return f"msg_{uuid.uuid4().hex}"


def _openai_message_to_anthropic_content(message):
    content = []
    reasoning_text = message.get("reasoning_content")
    if isinstance(reasoning_text, str) and reasoning_text:
        content.append(
            {
                "type": "thinking",
                "thinking": reasoning_text,
                "signature": _thinking_signature(reasoning_text),
            }
        )

    text = message.get("content")
    if isinstance(text, str) and text:
        content.append({"type": "text", "text": text})

    for tool_call in message.get("tool_calls", []) or []:
        function = tool_call.get("function", {})
        arguments = function.get("arguments", "{}")
        try:
            parsed_arguments = json.loads(arguments)
        except (TypeError, json.JSONDecodeError):
            parsed_arguments = {}
        content.append(
            {
                "type": "tool_use",
                "id": tool_call.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                "name": function.get("name", "tool"),
                "input": parsed_arguments,
            }
        )
    return content


def _openai_payload_to_anthropic(payload, model_id):
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = payload.get("usage") or {}
    return {
        "id": _anthropic_message_id(),
        "type": "message",
        "role": "assistant",
        "model": model_id,
        "content": _openai_message_to_anthropic_content(message),
        "stop_reason": _map_stop_reason(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def _write_sse(handler, event_name, payload):
    handler.wfile.write(f"event: {event_name}\n".encode("utf-8"))
    handler.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
    handler.wfile.flush()


def _merge_delta_tool_calls(state, delta_tool_calls):
    if not isinstance(delta_tool_calls, list):
        return

    tool_calls = state.setdefault("tool_calls", [])
    for raw_tool_call in delta_tool_calls:
        if not isinstance(raw_tool_call, dict):
            continue

        tool_index = raw_tool_call.get("index")
        if not isinstance(tool_index, int) or tool_index < 0:
            tool_index = len(tool_calls)

        while len(tool_calls) <= tool_index:
            tool_calls.append(
                {
                    "id": None,
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                }
            )

        tool_call = tool_calls[tool_index]
        if raw_tool_call.get("id"):
            tool_call["id"] = raw_tool_call["id"]
        if raw_tool_call.get("type"):
            tool_call["type"] = raw_tool_call["type"]

        function = raw_tool_call.get("function")
        if isinstance(function, dict):
            merged_function = tool_call.setdefault("function", {"name": "", "arguments": ""})
            if isinstance(function.get("name"), str) and function["name"]:
                merged_function["name"] = function["name"]
            if isinstance(function.get("arguments"), str):
                merged_function["arguments"] = merged_function.get("arguments", "") + function["arguments"]


def _extract_chunk_messages(chunk, states):
    for choice in chunk.get("choices", []):
        index = choice.get("index", 0)
        delta = choice.get("delta", {})
        state = states.setdefault(
            index,
            {"role": "assistant", "content_parts": [], "reasoning_parts": [], "tool_calls": []},
        )
        if "role" in delta:
            state["role"] = delta["role"]
        content = delta.get("content")
        if isinstance(content, str):
            state["content_parts"].append(content)
        reasoning_content = delta.get("reasoning_content")
        if isinstance(reasoning_content, str):
            state["reasoning_parts"].append(reasoning_content)
        if "tool_calls" in delta:
            _merge_delta_tool_calls(state, delta.get("tool_calls"))


def _store_streamed_messages(handler, states):
    for state in states.values():
        message = {
            "role": state["role"],
            "content": "".join(state["content_parts"]),
        }
        if state["tool_calls"]:
            message["tool_calls"] = state["tool_calls"]
        reasoning = "".join(state["reasoning_parts"])
        if reasoning:
            message["reasoning_content"] = reasoning
        handler.server.reasoning_cache.store_from_message(message)


def _forward_stream(handler, request, model_id):
    states = {}
    with urllib.request.urlopen(request, timeout=300) as response:
        handler.send_response(response.status)
        handler.send_header("Content-Type", response.headers.get("Content-Type", "text/event-stream; charset=utf-8"))
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.close_connection = True
        handler.end_headers()

        while True:
            line = response.readline()
            if not line:
                break

            decoded = line.decode("utf-8", errors="replace").strip()
            if not decoded.startswith("data: "):
                handler.wfile.write(line)
                handler.wfile.flush()
                continue
            data = decoded[6:]
            if data == "[DONE]":
                handler.wfile.write(line)
                handler.wfile.flush()
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                handler.wfile.write(line)
                handler.wfile.flush()
                continue
            chunk = _set_public_openai_model(chunk, model_id)
            handler.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False, separators=(',', ':'))}\n\n".encode("utf-8"))
            handler.wfile.flush()
            _extract_chunk_messages(chunk, states)

    _store_streamed_messages(handler, states)


def _forward_anthropic_stream(handler, request, model_id):
    states = {}
    message_id = _anthropic_message_id()
    with urllib.request.urlopen(request, timeout=300) as response:
        handler.send_response(response.status)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.close_connection = True
        handler.end_headers()

        _write_sse(
            handler,
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )
        finish_reason = None
        output_tokens = 0
        next_content_index = 0
        thinking_block_open = False
        thinking_block_closed = False
        text_block_open = False
        text_block_closed = False
        tool_blocks = {}
        thinking_index = None
        text_index = None

        def close_thinking_block(choice_index):
            nonlocal thinking_block_closed
            if not thinking_block_open or thinking_block_closed:
                return
            reasoning_text = "".join(states.get(choice_index, {}).get("reasoning_parts", []))
            _write_sse(
                handler,
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": thinking_index,
                    "delta": {"type": "signature_delta", "signature": _thinking_signature(reasoning_text)},
                },
            )
            _write_sse(handler, "content_block_stop", {"type": "content_block_stop", "index": thinking_index})
            thinking_block_closed = True

        def close_text_block():
            nonlocal text_block_closed
            if not text_block_open or text_block_closed:
                return
            _write_sse(handler, "content_block_stop", {"type": "content_block_stop", "index": text_index})
            text_block_closed = True

        while True:
            line = response.readline()
            if not line:
                break

            decoded = line.decode("utf-8", errors="replace").strip()
            if not decoded.startswith("data: "):
                continue
            data = decoded[6:]
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue

            _extract_chunk_messages(chunk, states)
            usage = chunk.get("usage") or {}
            output_tokens = usage.get("completion_tokens", output_tokens)
            for choice in chunk.get("choices", []):
                choice_index = choice.get("index", 0)
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    if not thinking_block_open:
                        thinking_index = next_content_index
                        next_content_index += 1
                        _write_sse(
                            handler,
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": thinking_index,
                                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                            },
                        )
                        thinking_block_open = True
                    _write_sse(
                        handler,
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": thinking_index,
                            "delta": {"type": "thinking_delta", "thinking": reasoning},
                        },
                    )
                text = delta.get("content")
                if isinstance(text, str) and text:
                    close_thinking_block(choice_index)
                    if not text_block_open:
                        text_index = next_content_index
                        next_content_index += 1
                        _write_sse(
                            handler,
                            "content_block_start",
                            {"type": "content_block_start", "index": text_index, "content_block": {"type": "text", "text": ""}},
                        )
                        text_block_open = True
                        text_block_closed = False
                    _write_sse(
                        handler,
                        "content_block_delta",
                        {"type": "content_block_delta", "index": text_index, "delta": {"type": "text_delta", "text": text}},
                    )

                for raw_tool_call in delta.get("tool_calls") or []:
                    if not isinstance(raw_tool_call, dict):
                        continue
                    close_thinking_block(choice_index)
                    close_text_block()

                    tool_index = raw_tool_call.get("index")
                    if not isinstance(tool_index, int) or tool_index < 0:
                        continue

                    state = states.get(choice_index, {})
                    merged_tool_calls = state.get("tool_calls") or []
                    if tool_index >= len(merged_tool_calls):
                        continue
                    merged_tool_call = merged_tool_calls[tool_index]
                    tool_block = tool_blocks.get((choice_index, tool_index))
                    if tool_block is None:
                        content_index = next_content_index
                        next_content_index += 1
                        tool_block = {"content_index": content_index, "closed": False}
                        tool_blocks[(choice_index, tool_index)] = tool_block
                        _write_sse(
                            handler,
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": content_index,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": merged_tool_call.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                                    "name": merged_tool_call.get("function", {}).get("name", "tool"),
                                    "input": {},
                                },
                            },
                        )

                    arguments_delta = raw_tool_call.get("function", {}).get("arguments")
                    if isinstance(arguments_delta, str) and arguments_delta:
                        _write_sse(
                            handler,
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": tool_block["content_index"],
                                "delta": {"type": "input_json_delta", "partial_json": arguments_delta},
                            },
                        )
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

        if thinking_block_open and not thinking_block_closed:
            close_thinking_block(next(iter(states.keys()), 0))
        if text_block_open and not text_block_closed:
            close_text_block()
        for tool_block in sorted(tool_blocks.values(), key=lambda item: item["content_index"]):
            if not tool_block["closed"]:
                _write_sse(handler, "content_block_stop", {"type": "content_block_stop", "index": tool_block["content_index"]})
                tool_block["closed"] = True
        _write_sse(
            handler,
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": _map_stop_reason(finish_reason), "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        )
        _write_sse(handler, "message_stop", {"type": "message_stop"})

    _store_streamed_messages(handler, states)


def _forward_json(handler, request, model_id):
    with urllib.request.urlopen(request, timeout=300) as response:
        raw_body = response.read()
        payload = _normalize_upstream_payload(json.loads(raw_body.decode("utf-8")))
        payload = _set_public_openai_model(payload, model_id)
        for choice in payload.get("choices", []):
            message = choice.get("message")
            if isinstance(message, dict):
                handler.server.reasoning_cache.store_from_message(message)

        body = _json_bytes(payload)

        handler.send_response(response.status)
        handler.send_header("Content-Type", response.headers.get("Content-Type", "application/json; charset=utf-8"))
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)


def _forward_anthropic_json(handler, request, model_id):
    with urllib.request.urlopen(request, timeout=300) as response:
        raw_body = response.read()
        payload = _normalize_upstream_payload(json.loads(raw_body.decode("utf-8")))
        for choice in payload.get("choices", []):
            message = choice.get("message")
            if isinstance(message, dict):
                handler.server.reasoning_cache.store_from_message(message)

        anthropic_payload = _openai_payload_to_anthropic(payload, model_id)
        body = _json_bytes(anthropic_payload)
        handler.send_response(response.status)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)


def _proxy_chat_completions(handler):
    api_key = os.environ.get(handler.server.upstream_api_key_env)
    if not api_key:
        _send_json(
            handler,
            500,
            {"error": {"message": f"Missing required env var: {handler.server.upstream_api_key_env}", "type": "configuration_error"}},
        )
        return

    try:
        body = _read_json_body(handler)
        upstream_payload = _prepare_upstream_payload(handler, body)
    except (json.JSONDecodeError, ValueError) as error:
        _send_json(handler, 400, {"error": {"message": str(error), "type": "invalid_request_error"}})
        return

    upstream_url = handler.server.upstream_base_url.rstrip("/") + "/chat/completions"
    request = urllib.request.Request(
        upstream_url,
        data=_json_bytes(upstream_payload),
        headers=_upstream_headers(api_key),
        method="POST",
    )

    requested_model = _public_openai_model_id(handler, body.get("model"))
    try:
        if upstream_payload.get("stream"):
            _forward_stream(handler, request, requested_model)
        else:
            _forward_json(handler, request, requested_model)
    except urllib.error.HTTPError as error:
        body = error.read()
        handler.send_response(error.code)
        handler.send_header("Content-Type", error.headers.get("Content-Type", "application/json; charset=utf-8"))
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)


def _proxy_anthropic_messages(handler):
    api_key = os.environ.get(handler.server.upstream_api_key_env)
    if not api_key:
        _send_json(
            handler,
            500,
            {"error": {"message": f"Missing required env var: {handler.server.upstream_api_key_env}", "type": "configuration_error"}},
        )
        return

    try:
        body = _read_json_body(handler)
        upstream_payload = _prepare_anthropic_upstream_payload(handler, body)
    except (json.JSONDecodeError, ValueError) as error:
        _send_json(handler, 400, {"error": {"message": str(error), "type": "invalid_request_error"}})
        return

    upstream_url = handler.server.upstream_base_url.rstrip("/") + "/chat/completions"
    request = urllib.request.Request(
        upstream_url,
        data=_json_bytes(upstream_payload),
        headers=_upstream_headers(api_key),
        method="POST",
    )

    requested_model = _public_model_id(handler, body.get("model"))
    try:
        if upstream_payload.get("stream"):
            _forward_anthropic_stream(handler, request, requested_model)
        else:
            _forward_anthropic_json(handler, request, requested_model)
    except urllib.error.HTTPError as error:
        body = error.read()
        handler.send_response(error.code)
        handler.send_header("Content-Type", error.headers.get("Content-Type", "application/json; charset=utf-8"))
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)


def _models_payload(handler):
    models = []
    for model_id in handler.server.allowed_models:
        models.append({
            "id": model_id,
            "object": "model",
            "created": 0,
            "owned_by": "relay",
        })
    return {
        "object": "list",
        "data": models,
    }


def _anthropic_models_payload(handler):
    public_models = _public_anthropic_models(handler)
    return {
        "data": public_models,
        "has_more": False,
        "first_id": public_models[0]["id"],
        "last_id": public_models[-1]["id"],
    }


def _anthropic_model_payload(handler, model_id):
    public_model_ids = {item["id"] for item in _public_anthropic_models(handler)}
    if model_id not in public_model_ids and model_id != handler.server.upstream_model:
        return None
    return {
        "type": "model",
        "id": model_id,
        "display_name": model_id,
        "created_at": "2026-01-01T00:00:00Z",
    }


class RelayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _check_auth(self):
        relay_key = self.server.relay_api_key
        if not relay_key or relay_key.lower() == "none":
            return True
        auth_header = self.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
        else:
            token = auth_header or self.headers.get("x-api-key", "")
        return token == relay_key

    def _require_auth(self):
        if not self._check_auth():
            _send_json(self, 401, {"error": {"message": "Invalid or missing API key", "type": "authentication_error"}})
            return False
        return True

    def do_GET(self):
        if not self._require_auth():
            return
        path = _request_path(self)
        if path in {"/openai/v1/models", "/openai/models"}:
            _send_json(self, 200, _models_payload(self))
            return
        if path in {"/v1/models", "/models"}:
            payload = _anthropic_models_payload(self) if _is_anthropic_request(self) else _models_payload(self)
            _send_json(self, 200, payload)
            return
        if path.startswith("/v1/models/"):
            model_id = urllib.parse.unquote(path.rsplit("/", 1)[-1])
            payload = _anthropic_model_payload(self, model_id)
            if payload is None:
                _send_json(self, 404, {"error": {"message": "Model not found", "type": "not_found_error"}})
                return
            _send_json(self, 200, payload)
            return
        _send_json(self, 404, {"error": {"message": "Not found", "type": "invalid_request_error"}})

    def do_POST(self):
        if not self._require_auth():
            return
        path = _request_path(self)
        if path in {"/v1/messages", "/messages"}:
            _proxy_anthropic_messages(self)
            return
        if path in {"/v1/chat/completions", "/chat/completions"}:
            _proxy_chat_completions(self)
            return
        _send_json(self, 404, {"error": {"message": "Not found", "type": "invalid_request_error"}})

    def log_message(self, format_string, *args):
        return


def create_server(
    host=DEFAULT_HOST,
    port=DEFAULT_PORT,
    upstream_base_url=DEFAULT_UPSTREAM_BASE_URL,
    upstream_model=DEFAULT_UPSTREAM_MODEL,
    upstream_api_key_env=DEFAULT_UPSTREAM_API_KEY_ENV,
    allowed_models=DEFAULT_ALLOWED_MODELS,
    relay_api_key=DEFAULT_RELAY_API_KEY,
    anthropic_model_aliases=DEFAULT_ANTHROPIC_MODEL_ALIASES,
):
    server = ThreadingHTTPServer((host, port), RelayHandler)
    server.upstream_base_url = upstream_base_url
    server.upstream_model = upstream_model
    server.upstream_api_key_env = upstream_api_key_env
    server.allowed_models = tuple(allowed_models)
    server.relay_api_key = relay_api_key
    server.anthropic_model_aliases = tuple(anthropic_model_aliases)
    server.reasoning_cache = ReasoningCache()
    return server


def main():
    args = parse_args()
    server = create_server(
        host=args.host,
        port=args.port,
        upstream_base_url=args.upstream_base_url,
        upstream_model=args.upstream_model,
        upstream_api_key_env=args.upstream_api_key_env,
        allowed_models=args.allowed_models,
        relay_api_key=args.relay_api_key,
    )
    print(
        f"Relay listening on http://{args.host}:{args.port}/v1 using model {args.upstream_model} "
        f"and env var {args.upstream_api_key_env}",
        flush=True,
    )
    if args.relay_api_key and args.relay_api_key.lower() != "none":
        print(f"Relay API key auth enabled", flush=True)
    else:
        print(f"Relay API key auth DISABLED (no key set)", flush=True)
    print(f"Allowed models: {', '.join(args.allowed_models)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
