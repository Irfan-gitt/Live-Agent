# Live restaurant receptionist

A guest can ask about the menu, reserve two tables for the same time, or change an upcoming visit by voice. Staff can manage seating and follow up on requests from the same application. This is a working, single-call prototype for one restaurant.

[Evaluation](EVALUATION.md) | [Code walkthrough](WALKTHROUGH.md) | [Render deployment](resturant/README.md)

**Try a race between the guest and the host.** Ask for table T03 for four tomorrow at 6 PM under Alex. When the receptionist asks for approval, disable T03 in the staff panel. Say yes. The API should reject the request, leave the reservation list unchanged, and avoid silently assigning another table. The [automated test](tests/test_bookings.py) runs this scenario against a temporary database.

## Architecture

```mermaid
flowchart TD
    Browser["Browser · LiveKit JS"] -->|"POST /api/call + session cookie"| Server["FastAPI · call admission and tokens"]
    Server -->|"room and two participant identities"| Room["LiveKit Cloud · private room"]
    Browser <-->|"audio and transcript events"| Room
    Room <-->|"WebRTC"| Voice["Pipecat · one VoiceCall per guest"]
    Voice --> STT["Cartesia streaming STT"]
    STT --> Graph["LangGraph · input, proposal, validation, execution"]
    CLI["Optional text CLI"] --> Graph
    Graph <-->|"tool proposals"| Gateway["Groq / OpenRouter"]
    Graph -->|"11 tools via HTTP"| API["FastAPI · restaurant routes"]
    Staff["Staff panel"] <-->|"admin operations and refresh events"| API
    API <--> DB[("SQLite · tables, reservations, access, waitlist, tickets")]
    API --> Menu["Menu CSV · BM25 or optional hybrid retrieval"]
    Graph -->|"complete reply"| TTS["Cartesia streaming TTS"]
    TTS --> Voice
```

The voice server includes the restaurant routes in one FastAPI app. LiveKit handles media. The model proposes tool calls, and the restaurant API checks ownership and current inventory. The CLI uses the same graph and HTTP tools.

## Run locally

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). Run commands from the repository root. The package spellings `resturant` and `resurant_api` match the source tree.

```sh
uv sync --locked
```

For a full voice call, set these variables in a private root `.env` file. Use credentials from a single LiveKit project.

```dotenv
LIVEKIT_URL=wss://YOUR-PROJECT.livekit.cloud
LIVEKIT_API_KEY=
LIVEKIT_API_SECRET=
CARTESIA_API_KEY=
GROQ_API_KEY=
ADMIN_PASSWORD=
```

`OPENROUTER_API_KEY1` enables a secondary chat provider. LangSmith tracing is optional. Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT` to enable it. The application defaults to hiding trace inputs and outputs.

```sh
uv run --locked uvicorn resturant.voice.server:app --host 127.0.0.1 --port 8000
```

Open [voice reception](http://127.0.0.1:8000/) and allow microphone access. Use the [staff panel](http://127.0.0.1:8000/admin) in another tab or inspect [API docs](http://127.0.0.1:8000/docs). The first startup initializes `resturant.db` from the table CSV. Later staff changes live in SQLite.

**Text only.** With the combined server already running, use `uv run --locked python -m resturant.main` in a second terminal. Alternatively, run only `uv run --locked uvicorn resurant_api.main:app --port 8000` alongside the CLI. Chat needs a provider key. The standalone restaurant API and offline tests require no cloud credentials.

**Tests and timings**

```sh
uv run --locked pytest -q tests
uv run --locked python -m resturant.evaluate
```

Both commands use temporary databases. Add `--live` to the evaluation command to send synthetic prompts to the configured chat providers. This uses API credits. See [the report](EVALUATION.md) for the exact scoring rules.

## Engineering decisions

| Decision | What it buys | Trade-off |
|---|---|---|
| One LangGraph agent with explicit validation nodes | One conversation owns the booking proposal. A matching approval can execute it without another model call. | Free-form model statements can still be wrong. Check the API record. |
| Recheck inside a SQLite write transaction | Two guests cannot reserve the same table for overlapping visits through the booking route. Multi-table writes commit together. | SQLite serializes writers. A single file limits deployment options. |
| Session-bound ownership | A booking ID and guest name alone cannot read, modify or cancel a booking. The model never needs the session secret. | Lost cookies and prior CLI sessions require staff assistance. |
| Provider fallback with a cooldown | A failed chat provider can be skipped for 30 seconds. A speech failure does not rerun the booking graph. | A fallback can be slower. Midstream failures leave the transcript visible without replaying speech. |
| One active call per worker | Keeps resource usage predictable on a small host. A second call receives HTTP 409. | Run one worker. The in-memory check does not coordinate multiple replicas. |
| Lightweight menu search on Render | BM25 and aliases avoid loading embedding models on a 512 MB host. | Semantic matching and cross-encoder reranking require the optional local setup. |

For local hybrid search use `uv sync --locked --extra hybrid-menu` and start the app with `uv run --locked --extra hybrid-menu uvicorn resturant.voice.server:app --port 8000`. The first search may download models. Local speech fallback also needs the `local-speech` extra and the voice assets named in [fallback.py](resturant/fallback.py).

## Known limitations

- **Use synthetic data on Render Free.** Its filesystem is ephemeral. Redeploys and restarts can erase reservations and ownership records. Use durable storage before taking real bookings.
- Calls last up to ten minutes. Conversation memory is in process. A reconnected guest can use the same ownership cookie but starts a new conversation.
- Hours and seating rules are restaurant-specific. Visits use India Standard Time and last 90 minutes. Suggestions respect service hours. Direct bookings do not enforce every opening and closing boundary.
- The staff panel uses one shared password. Waitlist removal checks the guest name and entry ID without booking-style ownership. A handoff creates a staff ticket and does not itself notify anyone.
- Input filters are heuristic. The graph collects the model reply before speech synthesis. Speech streams, but the UI receives the completed reply. No output-content filter is enabled.
- Public deployment still needs abuse controls, retention policies, and load tests. The live checks used synthetic English speech and one call at a time.
