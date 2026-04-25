# DeepSeek Relay for Claude Code and OpenAI Clients

This project is a small Python relay that lets Anthropic-style and OpenAI-style clients talk to a DeepSeek model exposed through an OpenAI-compatible upstream.

It was built to make Claude Code / CC Switch work with DeepSeek through OneAPI while keeping thinking enabled, preserving tool calls, and replaying prior `reasoning_content` correctly on follow-up turns.

## What it supports

- Anthropic Messages API compatible entrypoint:
  - `POST /v1/messages`
  - `GET /v1/models`
  - `GET /v1/models/{id}`
- OpenAI Chat Completions compatible entrypoint:
  - `POST /v1/chat/completions`
  - `GET /openai/v1/models`
- Streaming and non-streaming responses
- Anthropic tool use ↔ OpenAI `tool_calls` translation
- Re-injection of DeepSeek `reasoning_content` for follow-up turns

## Why this relay exists

DeepSeek thinking mode is stricter than many clients expect. In practice, tool-heavy Claude sessions can fail unless the relay preserves prior assistant reasoning and translates tool streaming in the exact shape Anthropic expects.

This relay specifically fixes:

- `The model's tool call could not be parsed`
- `The reasoning_content in the thinking mode must be passed back to the API.`

## Files

- `relay_openai_compat.py` — main relay server
- `test_relay_openai_compat.py` — regression tests for Anthropic/OpenAI compatibility behavior
- `relay-openai-compat.service.example` — example systemd user service
- `relay-openai-compat.env.example` — example environment file
- `DEPLOYMENT.md` — VPS deployment guide

## Requirements

- Python 3.10+
- No third-party Python dependencies are required
- A reachable OpenAI-compatible upstream
- An upstream API key exposed through an environment variable

## Default runtime settings

Current defaults in code:

- Host: `127.0.0.1`
- Port: `8787`
- Upstream base URL: `https://your-upstream.example.com/v1`
- Upstream model: `your-model-name`
- Upstream API key env var: `CLAUDECODE_ONEAPI_API_KEY`
- Public Anthropic aliases:
  - `claude-sonnet-4-5`
  - `claude-3-7-sonnet-20250219`

## Local run

Set your API key env var first:

```bash
export CLAUDECODE_ONEAPI_API_KEY='replace-me'
```

Then start the relay:

```bash
python relay_openai_compat.py \
  --host 127.0.0.1 \
  --port 8787 \
    --upstream-base-url https://your-upstream.example.com/v1 \
  --upstream-model 'your-model-name' \
  --upstream-api-key-env CLAUDECODE_ONEAPI_API_KEY
```

## Verify locally

Run the regression suite:

```bash
python -m unittest test_relay_openai_compat.py
```

Check the advertised models:

```bash
curl http://127.0.0.1:8787/v1/models
curl http://127.0.0.1:8787/openai/v1/models
```

## Client wiring

### Anthropic-style clients

Point the client at the relay base URL and use one of the public aliases such as `claude-sonnet-4-5`.

### OpenAI-style clients

Point the client at the relay base URL and use the OpenAI chat-completions path. The relay forwards to the configured upstream model and keeps DeepSeek `reasoning_content` in the backend payload.

## Known status

### Confirmed working

- Claude Code / CC Switch via Anthropic Messages
- Tool calling through translated Anthropic `tool_use`
- Streaming tool argument deltas
- Follow-up turns after tool usage with reasoning replay preserved

### Not fully validated yet

- End-to-end compatibility with arbitrary third-party OpenAI clients that expose their own “thinking” UX differently
- One observed trailing `</tool_calls>` text artifact in a successful follow-up response
- Upstream behavior where some web-search side requests may reject `tool_choice`

So the relay is architecturally compatible with OpenAI-style clients, but broad real-client compatibility with visible thinking still needs targeted regression testing client by client.
