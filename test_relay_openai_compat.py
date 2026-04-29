import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from relay_openai_compat import create_server


TEST_API_KEY_ENV = "TEST_CLAUDECODE_ONEAPI_API_KEY"
ANTHROPIC_ALIAS_MODEL = "claude-sonnet-4-5"


class StubUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(content_length).decode("utf-8"))
        self.server.requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": body,
            }
        )

        if self.path == "/v1/chat/completions":
            if body.get("stream"):
                last_message_content = (body.get("messages") or [{}])[-1].get("content")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.end_headers()
                if last_message_content == "text only stream":
                    chunks = [
                        'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n',
                        'data: {"choices":[{"index":0,"delta":{"content":"plain text"}}]}\n\n',
                        'data: [DONE]\n\n',
                    ]
                elif last_message_content == "stream tool please":
                    first_tool_chunk = {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_bili",
                                            "type": "function",
                                            "function": {
                                                "name": "bilibili_transcript",
                                                "arguments": '{"bvid":"BV1',
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                    second_tool_chunk = {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {
                                                "arguments": 'GN4y1M7P5"}',
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                    finish_chunk = {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"completion_tokens": 12},
                    }
                    chunks = [
                        f'data: {json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})}\n\n',
                        f'data: {json.dumps(first_tool_chunk)}\n\n',
                        f'data: {json.dumps(second_tool_chunk)}\n\n',
                        f'data: {json.dumps(finish_chunk)}\n\n',
                        'data: [DONE]\n\n',
                    ]
                else:
                    chunks = [
                        'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n',
                        'data: {"choices":[{"index":0,"delta":{"reasoning_content":"internal-thought"}}]}\n\n',
                        'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n',
                        'data: [DONE]\n\n',
                    ]
                for chunk in chunks:
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
                return

            if body.get("messages", [{}])[-1].get("content") == "force-upstream-error":
                error_body = json.dumps({"error": {"message": "boom", "type": "upstream_error"}}).encode("utf-8")
                self.send_response(422)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(error_body)))
                self.end_headers()
                self.wfile.write(error_body)
                return

            if body.get("messages", [{}])[-1].get("content") == "tool please":
                response_body = {
                    "id": "chatcmpl-tool",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "need-tool-thought",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_bili",
                                        "type": "function",
                                        "function": {
                                            "name": "bilibili_transcript",
                                            "arguments": '{"bvid":"BV1GN4y1M7P5"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 12},
                }
                encoded = json.dumps(response_body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return

            if body.get("messages", [{}])[-1].get("content") == "dsml tool please":
                response_body = {
                    "id": "chatcmpl-dsml-tool",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "<｜DSML｜tool_calls>\n"
                                    "<｜DSML｜invoke name=\"shell_exec\">\n"
                                    "<｜DSML｜parameter name=\"command\" string=\"true\">"
                                    "ps aux | grep -i chrom | grep -v grep"
                                    "</｜DSML｜parameter>\n"
                                    "</｜DSML｜invoke>\n"
                                    "</｜DSML｜tool_calls>"
                                ),
                                "reasoning_content": "need-tool-thought",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 12},
                }
                encoded = json.dumps(response_body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return

            response_body = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "answer",
                            "reasoning_content": "cached-thought",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
            encoded = json.dumps(response_body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format_string, *args):
        return


class RelayServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ[TEST_API_KEY_ENV] = "test-secret"

        cls.upstream_server = ThreadingHTTPServer(("127.0.0.1", 0), StubUpstreamHandler)
        cls.upstream_server.requests = []
        cls.upstream_thread = threading.Thread(target=cls.upstream_server.serve_forever, daemon=True)
        cls.upstream_thread.start()

        upstream_port = cls.upstream_server.server_address[1]
        cls.relay_server = create_server(
            host="127.0.0.1",
            port=0,
            upstream_base_url=f"http://127.0.0.1:{upstream_port}/v1",
            upstream_model="your-model-name",
            upstream_api_key_env=TEST_API_KEY_ENV,
            allowed_models=("your-model-name", "public-model", ANTHROPIC_ALIAS_MODEL),
            relay_api_key="relay-secret",
        )
        cls.relay_thread = threading.Thread(target=cls.relay_server.serve_forever, daemon=True)
        cls.relay_thread.start()
        cls.relay_port = cls.relay_server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.relay_server.shutdown()
        cls.relay_server.server_close()
        cls.upstream_server.shutdown()
        cls.upstream_server.server_close()
        os.environ.pop(TEST_API_KEY_ENV, None)

    def setUp(self):
        self.upstream_server.requests.clear()

    def _request(self, path, body):
        import urllib.request

        request = urllib.request.Request(
            f"http://127.0.0.1:{self.relay_port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer relay-secret"},
            method="POST",
        )
        return urllib.request.urlopen(request, timeout=10)

    def _anthropic_request(self, path, body=None):
        import urllib.parse
        import urllib.request

        data = None if body is None else json.dumps(body).encode("utf-8")
        encoded_path = urllib.parse.quote(path, safe="/?=&")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.relay_port}{encoded_path}",
            data=data,
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
                "x-api-key": "relay-secret",
            },
            method="POST" if body is not None else "GET",
        )
        return urllib.request.urlopen(request, timeout=10)

    def test_models_endpoint_returns_configured_model(self):
        import urllib.request

        request = urllib.request.Request(
            f"http://127.0.0.1:{self.relay_port}/openai/v1/models",
            headers={"Authorization": "Bearer relay-secret"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["data"][0]["id"], "your-model-name")

    def test_default_models_endpoint_returns_configured_model(self):
        import urllib.request

        request = urllib.request.Request(
            f"http://127.0.0.1:{self.relay_port}/v1/models",
            headers={"Authorization": "Bearer relay-secret"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["data"][0]["id"], "your-model-name")

    def test_duplicate_v1_prefix_is_normalized_for_models(self):
        import urllib.request

        request = urllib.request.Request(
            f"http://127.0.0.1:{self.relay_port}/v1/v1/models",
            headers={"Authorization": "Bearer relay-secret"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["data"][0]["id"], "your-model-name")

    def test_anthropic_models_endpoint_returns_anthropic_shape(self):
        with self._anthropic_request("/v1/models") as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["data"][0]["type"], "model")
        self.assertEqual(payload["data"][0]["id"], ANTHROPIC_ALIAS_MODEL)
        self.assertEqual(payload["first_id"], ANTHROPIC_ALIAS_MODEL)

    def test_anthropic_model_details_endpoint_returns_model(self):
        with self._anthropic_request(f"/v1/models/{ANTHROPIC_ALIAS_MODEL}") as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["type"], "model")
        self.assertEqual(payload["id"], ANTHROPIC_ALIAS_MODEL)

    def test_anthropic_models_endpoint_supports_query_string(self):
        with self._anthropic_request("/v1/models?limit=20") as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["data"][0]["id"], ANTHROPIC_ALIAS_MODEL)

    def test_non_stream_request_forces_model_and_forwards_api_key(self):
        with self._request(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        self.assertEqual(upstream_request["path"], "/v1/chat/completions")
        self.assertEqual(upstream_request["authorization"], "Bearer test-secret")
        self.assertEqual(upstream_request["body"]["model"], "your-model-name")
        self.assertEqual(payload["model"], "your-model-name")
        self.assertEqual(payload["choices"][0]["message"]["reasoning_content"], "cached-thought")

    def test_non_stream_response_uses_requested_public_model_name(self):
        with self._request(
            "/v1/chat/completions",
            {"model": "public-model", "messages": [{"role": "user", "content": "hi"}]},
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        self.assertEqual(upstream_request["body"]["model"], "public-model")
        self.assertEqual(payload["model"], "public-model")

    def test_disallowed_model_is_rejected(self):
        import urllib.error

        with self.assertRaises(urllib.error.HTTPError) as context:
            self._request(
                "/v1/chat/completions",
                {"model": "not-allowed", "messages": [{"role": "user", "content": "hi"}]},
            )

        self.assertEqual(context.exception.code, 400)
        payload = json.loads(context.exception.read().decode("utf-8"))
        self.assertIn("Model not allowed", payload["error"]["message"])

    def test_anthropic_request_accepts_x_api_key_auth(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": ANTHROPIC_ALIAS_MODEL,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
            },
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["type"], "message")
        self.assertEqual(payload["model"], ANTHROPIC_ALIAS_MODEL)

    def test_reasoning_content_is_reinjected_on_followup_turn(self):
        with self._request(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "first turn"}]},
        ) as response:
            json.loads(response.read().decode("utf-8"))

        with self._request(
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "first turn"},
                    {"role": "assistant", "content": "answer"},
                    {"role": "user", "content": "second turn"},
                ]
            },
        ) as response:
            json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        assistant_message = upstream_request["body"]["messages"][1]
        self.assertEqual(assistant_message["reasoning_content"], "cached-thought")

    def test_tool_call_followup_reinjects_reasoning_content_without_index(self):
        with self._request(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "tool please"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "bilibili_transcript",
                            "description": "Lookup transcript",
                            "parameters": {"type": "object", "properties": {"bvid": {"type": "string"}}},
                        },
                    }
                ],
            },
        ) as response:
            json.loads(response.read().decode("utf-8"))

        with self._request(
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "tool please"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_bili",
                                "type": "function",
                                "function": {
                                    "name": "bilibili_transcript",
                                    "arguments": '{"bvid":"BV1GN4y1M7P5"}',
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_bili", "content": "transcript"},
                ]
            },
        ) as response:
            json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        assistant_message = upstream_request["body"]["messages"][1]
        self.assertEqual(assistant_message["reasoning_content"], "need-tool-thought")

    def test_dsml_tool_calls_are_normalized_to_openai_tool_calls(self):
        with self._request(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "dsml tool please"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "shell_exec",
                            "description": "Run shell command",
                            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                        },
                    }
                ],
            },
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))

        choice = payload["choices"][0]
        message = choice["message"]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(message["content"], "")
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "shell_exec")
        self.assertEqual(
            json.loads(message["tool_calls"][0]["function"]["arguments"]),
            {"command": "ps aux | grep -i chrom | grep -v grep"},
        )

    def test_anthropic_messages_map_to_upstream_chat_completions(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "max_tokens": 256,
                "system": "system prompt",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
            },
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        self.assertEqual(upstream_request["body"]["model"], "your-model-name")
        self.assertEqual(upstream_request["body"]["messages"][0], {"role": "system", "content": "system prompt"})
        self.assertEqual(upstream_request["body"]["messages"][1], {"role": "user", "content": "hello"})
        self.assertEqual(payload["type"], "message")
        self.assertEqual(payload["model"], "claude-sonnet-4-5")
        self.assertEqual(payload["content"][0]["type"], "thinking")
        self.assertEqual(payload["content"][0]["thinking"], "cached-thought")
        self.assertTrue(payload["content"][0]["signature"].startswith("sig_"))
        self.assertEqual(payload["content"][1]["type"], "text")
        self.assertEqual(payload["content"][1]["text"], "answer")

    def test_duplicate_v1_prefix_is_normalized_for_messages(self):
        import urllib.request

        body = {
            "model": ANTHROPIC_ALIAS_MODEL,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.relay_port}/v1/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
                "x-api-key": "relay-secret",
            },
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(payload["model"], ANTHROPIC_ALIAS_MODEL)

    def test_anthropic_tools_and_tool_choice_map_upstream(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": ANTHROPIC_ALIAS_MODEL,
                "max_tokens": 64,
                "tool_choice": {"type": "tool", "name": "bilibili_transcript"},
                "tools": [
                    {
                        "name": "bilibili_transcript",
                        "description": "Summarize Bilibili transcript",
                        "input_schema": {
                            "type": "object",
                            "properties": {"bvid": {"type": "string"}},
                            "required": ["bvid"],
                        },
                    }
                ],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "tool please"}]}],
            },
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        self.assertEqual(upstream_request["body"]["tool_choice"]["function"]["name"], "bilibili_transcript")
        self.assertEqual(upstream_request["body"]["tools"][0]["function"]["name"], "bilibili_transcript")
        self.assertEqual(payload["stop_reason"], "tool_use")
        self.assertEqual(payload["content"][0]["type"], "thinking")
        self.assertEqual(payload["content"][0]["thinking"], "need-tool-thought")
        self.assertEqual(payload["content"][1]["type"], "tool_use")
        self.assertEqual(payload["content"][1]["name"], "bilibili_transcript")
        self.assertEqual(payload["content"][1]["input"]["bvid"], "BV1GN4y1M7P5")

    def test_anthropic_tool_loop_keeps_reasoning_content_after_last_user(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 256,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "use a tool"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "hidden"},
                            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "tool result"}]}],
                    },
                ],
            },
        ) as response:
            json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        assistant_message = upstream_request["body"]["messages"][1]
        self.assertEqual(assistant_message["reasoning_content"], "hidden")
        self.assertEqual(assistant_message["tool_calls"][0]["function"]["name"], "lookup")

    def test_split_assistant_messages_are_merged_for_followup_replay(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": ANTHROPIC_ALIAS_MODEL,
                "max_tokens": 128,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "start"}]},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": "plan"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "vite"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "result"}]},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": "done"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "summary"}]},
                    {"role": "user", "content": [{"type": "text", "text": "follow up"}]},
                ],
            },
        ) as response:
            json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        messages = upstream_request["body"]["messages"]
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[1]["reasoning_content"], "plan")
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["name"], "lookup")
        self.assertEqual(messages[3]["role"], "assistant")
        self.assertEqual(messages[3]["content"], "summary")
        self.assertEqual(messages[3]["reasoning_content"], "done")

    def test_anthropic_previous_turn_keeps_reasoning_content_before_last_user(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": ANTHROPIC_ALIAS_MODEL,
                "max_tokens": 256,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "first turn"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "cached-thought"},
                            {"type": "text", "text": "answer"},
                        ],
                    },
                    {"role": "user", "content": [{"type": "text", "text": "second turn"}]},
                ],
            },
        ) as response:
            json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        assistant_message = upstream_request["body"]["messages"][1]
        self.assertEqual(assistant_message["content"], "answer")
        self.assertEqual(assistant_message["reasoning_content"], "cached-thought")

    def test_streaming_response_is_passthrough_and_cached(self):
        with self._request(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "stream please"}], "stream": True},
        ) as response:
            stream_text = response.read().decode("utf-8")

        self.assertIn('data: {"choices":[{"index":0,"delta":{"content":"hello"}}],"model":"your-model-name"}', stream_text)

        with self._request(
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "stream please"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "follow up"},
                ]
            },
        ) as response:
            json.loads(response.read().decode("utf-8"))

        upstream_request = self.upstream_server.requests[-1]
        assistant_message = upstream_request["body"]["messages"][1]
        self.assertEqual(assistant_message["reasoning_content"], "internal-thought")

    def test_streaming_response_uses_requested_public_model_name(self):
        with self._request(
            "/v1/chat/completions",
            {"model": "public-model", "messages": [{"role": "user", "content": "stream please"}], "stream": True},
        ) as response:
            stream_text = response.read().decode("utf-8")

        self.assertIn('"model":"public-model"', stream_text)

    def test_anthropic_stream_is_translated_to_anthropic_sse(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 256,
                "stream": True,
                "messages": [{"role": "user", "content": [{"type": "text", "text": "stream please"}]}],
            },
        ) as response:
            stream_text = response.read().decode("utf-8")

        self.assertIn("event: message_start", stream_text)
        self.assertIn("thinking_delta", stream_text)
        self.assertIn("signature_delta", stream_text)
        self.assertIn("event: content_block_delta", stream_text)
        self.assertIn('"text": "hello"', stream_text)
        self.assertIn("event: message_stop", stream_text)

    def test_text_only_anthropic_stream_uses_text_index_zero(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 256,
                "stream": True,
                "messages": [{"role": "user", "content": [{"type": "text", "text": "text only stream"}]}],
            },
        ) as response:
            stream_text = response.read().decode("utf-8")

        self.assertIn('event: content_block_start\ndata: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}', stream_text)
        self.assertNotIn('"index": 1, "content_block": {"type": "text", "text": ""}', stream_text)

    def test_anthropic_stream_emits_tool_use_blocks(self):
        with self._anthropic_request(
            "/v1/messages",
            {
                "model": ANTHROPIC_ALIAS_MODEL,
                "max_tokens": 256,
                "stream": True,
                "messages": [{"role": "user", "content": [{"type": "text", "text": "stream tool please"}]}],
            },
        ) as response:
            stream_text = response.read().decode("utf-8")

        self.assertIn('"content_block": {"type": "tool_use", "id": "call_bili", "name": "bilibili_transcript", "input": {}}', stream_text)
        self.assertIn('"delta": {"type": "input_json_delta", "partial_json": "{\\"bvid\\":\\"BV1"}', stream_text)
        self.assertIn('"delta": {"type": "input_json_delta", "partial_json": "GN4y1M7P5\\"}"}', stream_text)
        self.assertIn('"stop_reason": "tool_use"', stream_text)
        self.assertIn("event: message_stop", stream_text)

    def test_upstream_http_error_is_forwarded(self):
        import urllib.error

        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._request(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "force-upstream-error"}]},
            )

        self.assertEqual(raised.exception.code, 422)
        error_payload = json.loads(raised.exception.read().decode("utf-8"))
        self.assertEqual(error_payload["error"]["message"], "boom")


if __name__ == "__main__":
    unittest.main()
