# OpenClaw Local Deployment

This directory keeps OpenClaw installed and stores its state under this workspace:

- CLI package: `node_modules/openclaw`
- State/config: `.openclaw`
- Wrapper: `bin/openclaw`

Common commands:

```bash
cd /path/to/sio-lio/openclaw
./bin/openclaw --help
./bin/openclaw onboard
./bin/openclaw doctor
./bin/openclaw gateway run --port 18789 --verbose
./bin/start-gateway
./bin/stop-gateway
```

The wrapper exports:

```bash
OPENCLAW_HOME=/path/to/sio-lio/openclaw
OPENCLAW_STATE_DIR=/path/to/sio-lio/openclaw/.openclaw
OPENCLAW_CONFIG_PATH=/path/to/sio-lio/openclaw/.openclaw/openclaw.json
```

Local notes:

- `npm audit --omit=dev` is clean with the pinned local dependency tree.
- `acpx` is disabled in `openclaw.json` because its default Codex ACP binary requires `glibc >= 2.34`, while this machine is Ubuntu 20.04 (`glibc 2.31`).
