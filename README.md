# NpcMemory backend (npcmemory-backend)

Internal service name: `npc-brain`. Backend for the NpcMemory Minecraft plugin. Holds the LLM API key, license keys and monthly
line counters. The model call is any OpenAI-compatible /chat/completions endpoint (OpenRouter,
e-infra, anything else): set `LLM_URL` and `LLM_API_KEY`. It never stores chat, player names or
personas; the local SQLite store holds only license hashes, tiers, notes and counters.

Recommended production provider: OpenRouter Standard pay-as-you-go with `qwen/qwen3.7-flash`
($0.03 input / $0.13 output per 1M tokens, about $0.30-0.60/month for 15,000 short NPC lines).
Keep `LLM_DISABLE_THINKING=1`: on OpenRouter the backend sends `reasoning: {effort: none}`;
on vLLM/e-infra it sends `chat_template_kwargs: {enable_thinking: false}`.

Contract, audit notes, deploy guide and release plan are in the NpcMemory release docs bundle
(`npc-docs`), not in this source repo.

## Run

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env     # fill in LLM_URL, LLM_API_KEY, DEV_LICENSE_KEY
chmod 600 .env
set -a; . ./.env; set +a
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8080
```

Run a single uvicorn worker: the rate limiters are in-memory per process. Behind a reverse
proxy or Cloudflare Tunnel, terminate TLS there and keep plain HTTP bound to localhost. Do not
expose plain HTTP to the internet: the license key travels in a header.

## Configuration (environment, see `.env.example`)

- `LLM_URL`, `LLM_API_KEY`, `MODEL_CHAT`, `MODEL_SUMMARY`: OpenAI-compatible endpoint and models.
- `LLM_DISABLE_THINKING=1`: skips hidden reasoning so it does not eat the reply budget. Sends
  `reasoning: {effort: none}` on OpenRouter (needed for qwen3.7-flash, reasoning defaults on)
  and `chat_template_kwargs: {enable_thinking: false}` on vLLM/e-infra.
- `MODERATION_MODEL`: empty = moderation off. When set, pro_hosted chat runs input and output
  classification; failures fail open.
- `LLM_TIMEOUT_SECONDS` (6.0), `MODERATION_TIMEOUT_SECONDS` (2.5),
  `LLM_REQUEST_BUDGET_SECONDS` (7.0): all below the plugin's 8 s timeout; the request budget is
  shared so input moderation + chat + output moderation cannot blow past the plugin deadline.
- `BRAIN_DB`: SQLite path (WAL mode). Back it up if you care about counters/licenses.
- `DEV_LICENSE_KEY`: unmetered owner/test key, tier pro_hosted, `lines_limit: -1`. Keep the
  value long and secret; rotate if leaked.
- `LINES_LIMIT_DEFAULT` (15000), `SUMMARY_LIMIT_DEFAULT` (1500), `LICENSE_BURST_PER_MIN` (60),
  `OWNER_BURST_PER_MIN` (30), `ALLOW_OWNER_KEY` (1; set 0 on public hosted backends),
  `PLAYER_PER_MIN` (5), `MAX_MESSAGE_CHARS` (300), `MAX_REPLY_CHARS` (200),
  `MAX_INPUT_TOKENS` (2500), `MAX_TOKENS_REPLY` (120), `MAX_TOKENS_SUMMARY` (200),
  `MAX_BODY_BYTES` (1048576), `REFUSAL_TEXT`.

## Endpoints

- `GET /health` -> `{"ok": true}`
- `POST /v1/chat` with `X-License-Key` (pro_hosted, metered) or `X-Owner-Key` (lite/BYO, not
  metered). Errors: 400 malformed (generic, no input echo), 401 auth, 402 monthly cap, 413 body
  too large, 429 rate limited, 502 upstream model error. One line = one successful response;
  failed/402/429 calls are not metered. The backend per-player 5/min limit is scoped to the
  credential (license or owner key), matching the plugin.
- `POST /v1/summarize` same auth, does not consume chat `lines_used` (tracked against its own
  monthly `SUMMARY_LIMIT_DEFAULT` cap); up to 500 turns accepted, newest turns within an
  8000-char prompt budget are used.
- `GET /v1/license` with `X-License-Key` -> `tier`, `lines_used`, `lines_limit`, `reset_at`.

## Licenses

The admin CLI reads the same environment as the server, so source `.env` first (or pass
`BRAIN_DB=...` explicitly):

```sh
set -a; . ./.env; set +a
.venv/bin/python -m app.admin create-license --note "trial: server name"   # prints the key once
.venv/bin/python -m app.admin list-licenses
.venv/bin/python -m app.admin revoke npc_...
```

Keys are stored as sha256 hashes. The plaintext key is shown only when created.

## Tests

```sh
.venv/bin/python -m pytest -q     # 80 tests
```

Tests mock the model call; no network and no API key needed. Suites:
`tests/test_brain.py` (contract), `tests/test_adversarial.py` (19 Dec audit),
`tests/test_shipping.py` (overnight hardening: budgets, limiter bounds, body cap, 400s,
unicode keys, formatting cleanup), `tests/test_release.py` (security headers, revocation,
admin CLI create/list/revoke, unsupported tier rejection, OpenRouter reasoning payload, wrapping-quote cleanup).

Dependencies are pinned in `requirements.txt`. Never commit `.env`, `brain.db` or other
runtime files; they are ignored by `.gitignore`.

## Deployment

Template unit: `npc-brain.service` (production layout `/opt/npc-brain`, `/var/lib/npc-brain`).
See `DEPLOY.md` in the release docs bundle for the mnemosyne deployment and test server
instructions, and `RELEASE-PLAN.md` for the production deploy plan.

## License

AGPL-3.0 (see `LICENSE`).
