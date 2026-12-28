# Hoof Hearted 🏇

AI-powered horse racing handicapper. Fetches live race program data and returns an AI analysis.

## Stack

### API
- **FastAPI** + **Jinja2** + **HTMX** (python web app)
- **OpenAI SDK** → [Google Gemini API](https://ai.google.dev/gemini-api/docs/openai) (free tier, no card required)
- `uv` for dependency management

### UI
- **React 19** + **TypeScript** + **Vite**
- **TanStack Query** server side state mgmt
- **terminal.css** 

## Setup

**Prerequisites:** Python 3.13+, Node 18+, [`uv`](https://docs.astral.sh/uv/), a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone <repo-url>
cd hoof-hearted-app
uv sync
cp .env.example .env   # then fill in your GEMINI_API_KEY (aistudio.google.com/apikey)
```

## Run

**API**
```bash
uv run uvicorn app.main:app --reload
```
API runs at [http://localhost:8000](http://localhost:8000)
API docs at [http://localhost:8000/docs](http://localhost:8000/docs)

**UI**
```bash
cd ui
npm install
npm run dev
```
UI runs at [http://localhost:5173](http://localhost:5173)

## Workflow

1. **`GET /tracks`** — fetch today's available tracks
2. **`GET /program/{track_id}/{race_n}`** — fetch and cache a race program
3. **`POST /analyze/{track_id}/{race_n}`** — run AI analysis (uses cache if available)

`track_id` is the BRIS code (e.g. `kee`, `op`, `cd`) — case insensitive.

`/tracks` lists every US and Canadian thoroughbred track racing today that has Brisnet data (speed
figures, win probabilities). Harness, greyhound, overseas and simulcast cards are left out because
the feed has no such data for them.

## Environment

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Gemini API key — create at [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `MODEL` | Primary model (default: `gemini-3.5-flash-lite`) |
| `MODEL_UPGRADE` | Fallback when the primary is retired, times out, or is still rate-limited/overloaded after one retry (default: `gemini-3.1-flash-lite`) |
| `REASONING_EFFORT` / `REASONING_EFFORT_UPGRADE` | Reasoning effort for each (defaults: `high` / `medium`) |
| `MODEL_PROTOTYPE` | Optional dev model (default: `gemini-3.5-flash-lite`) |
| `DEV` | Set to `true` to use `MODEL_PROTOTYPE` |
| `VITE_API_URL` | UI API base URL (default: `http://localhost:8000`) |
| `ANALYZE_API_KEY` | Optional shared secret required as `X-API-Key` on `/analyze*` routes. Unset by default; set before deploying anywhere public. |
| `ALLOWED_ORIGINS` | Comma-separated extra CORS origins, beyond `localhost:5173`/`4173` |
| `CACHE_TTL_SECONDS` | How long a fetched race program stays cached in memory (default: `300`) |

**Free tier limits:** Google sets free quotas per project and per model, and shows yours only in
[AI Studio](https://aistudio.google.com/rate-limit). Third-party reports put Flash-Lite around 500
requests/day; the larger Flash models get far fewer. Keep the key's project off billing to stay on
the free tier. Google may use free-tier prompts to improve its products.