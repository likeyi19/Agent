# Manual researcher Web service

The manual service uses `config/operator-manual.json` under
`/home/likeyi/program/agent-data`. New AI Research conversations default to
OpenAI GPT-6.2 Sol with Medium reasoning effort. Conda activation supplies
credentials and native runtime bindings.

## Start on the host

```bash
systemctl --user start agent-manual-web.service
curl --fail --silent http://127.0.0.1:8000/api/v1/health
```

The launcher starts a detached loopback service. Its log is
`workspaces/researcher-manual/logs/agent-web.log`. Its PID file is
`workspaces/researcher-manual/run/agent-web.pid`. Sessions, accepted Runs,
uploads and results belong to this ManagedWorkspace. The service resolves
shared resources through `resources/library` and sets `TMPDIR` to the
researcher-owned `agent-data/tmp` directory with mode 0700.

Differential accessibility uses `AGENT_EDGER_RSCRIPT`. The launcher defaults
to the `agent-edger` Conda environment’s `bin/Rscript` and honors an explicit path.

The launcher reserves 32 GiB of available host memory and assigns the remaining
whole GiB to native execution. The native worker timeout is 7,200 seconds.
The operator allows one upload at a time and 4 GiB per file. Scientific delivery
allows one transfer, with 4 GiB each for source bytes, delivered bytes and logical
HDF5 content, and a 16 GiB aggregate temporary-storage budget.

## Connect from the local computer

The host listens at **http://127.0.0.1:8000/**. On the local computer, run:

```bash
ssh -N -T -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  -p 22 likeyi@101.6.43.249
```

The destination and port above were observed from this host session's SSH
connection. Use the same SSH key/password or SSH configuration normally used to
reach this host. Keep this terminal open and browse **http://127.0.0.1:8000/**
on the local computer. If local port 8000 is occupied, change only the first
forwarded port to `8001` and open `http://127.0.0.1:8001/`; the host still listens
on 8000. Do not bind the Agent service to a public address.

The current Web application has no separate login/authentication system. SSH
authenticates access to this loopback service. The application rejects foreign
Origin headers for mutations; use the UI and API through the same forwarded URL.
No firewall change is needed.

**Conversation model** lists the configured profiles by provider. Its menu
shows **Reasoning effort** below the model list when the selected profile
supports manual adjustment. Changes apply to the next submitted turn. GPT-5.6 Sol remains selectable for
comparison with the historical scientific validation baseline.
Use **Open by ID** beside recent conversations to reopen a known Session.
Start with **New conversation**. **Recent conversations · this browser** is browser-local history;
an old acceptance entry can remain in that list after its workspace is retired. A new Session starts without accepted results or uploaded
sample data. The `/api/v1/models` and `/api/v1/health` endpoints can confirm the
configured model and instance availability without a model call; the operator file controls the offered profiles and the workspace.

## Investigate a model service failure

Match the failed turn to the adapter event in the operator log. For OpenAI,
look for `openai.request_failed` in the Agent operation diagnostics. Check
`http_status`, `provider_request_id`, `provider_error_type`,
`provider_error_code` and `provider_error_param` when present. The log
retains only recognized values. An HTTP 400 alone cannot identify a schema
problem. `PROVIDER_SCHEMA_INVALID` indicates a rejection of the structured
response format. Check the full registered catalog and the model's format
support before retrying. Avoid logging request payloads or response bodies.

## Stop on the host

Finish or cancel active work in the UI, then stop the service.

```bash
systemctl --user stop agent-manual-web.service
ss -ltnp 'sport = :8000'
```

The service's stop script checks the process identity before sending SIGTERM.
Close the local SSH tunnel when finished.
