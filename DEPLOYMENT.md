# VPS Deployment Guide

This guide assumes a Linux VPS with systemd user services available.

## 1. Copy the project

Recommended target path:

```bash
mkdir -p ~/apps
cd ~/apps
git clone <your-public-repo-url> deepseek-relay
cd deepseek-relay
```

## 2. Create the environment file

Copy the example and fill in your real key:

```bash
cp relay-openai-compat.env.example ~/.config/opencode/relay-openai-compat.env
```

Then edit:

```bash
mkdir -p ~/.config/opencode
nano ~/.config/opencode/relay-openai-compat.env
```

Expected content:

```bash
CLAUDECODE_ONEAPI_API_KEY=replace-with-your-real-key
```

## 3. Install the user service

Create the user service directory and copy the example:

```bash
mkdir -p ~/.config/systemd/user
cp relay-openai-compat.service.example ~/.config/systemd/user/relay-openai-compat.service
```

If your checkout path is not `~/apps/deepseek-relay`, edit the service file and adjust `WorkingDirectory` and `ExecStart`.

## 4. Start and enable auto-start

```bash
systemctl --user daemon-reload
systemctl --user enable --now relay-openai-compat.service
loginctl enable-linger "$USER"
```

`enable-linger` keeps the user service running across reboots even without an active login session.

## 5. Check logs and health

```bash
systemctl --user status relay-openai-compat.service
journalctl --user -u relay-openai-compat.service -f
curl http://127.0.0.1:8787/v1/models
curl http://127.0.0.1:8787/openai/v1/models
```

## 6. Optional reverse proxy

If you want remote access, place Nginx or Caddy in front of the relay instead of binding the relay directly to a public interface.

Recommended pattern:

- Keep the relay bound to `127.0.0.1`
- Put TLS and auth at the reverse proxy layer
- Restrict external access if the endpoint is only for your own tools

## 7. Upgrade flow

```bash
cd ~/apps/deepseek-relay
git pull
systemctl --user restart relay-openai-compat.service
```

## Notes

- The relay uses only Python standard library modules.
- The service example intentionally references an external env file so secrets are not committed into the repository.
- If you want a different upstream model, base URL, or env var name, update the service command-line flags accordingly.
