# Restaurant voice reception on Render

Deploy the repository root as a Python web service with Python 3.11 and uv.
Use one worker so the single-call limit applies across the service.

**Build command**

```sh
uv sync --locked --no-dev --no-install-project
```

**Start command**

```sh
.venv/bin/python -m uvicorn resturant.voice.server:app --host 0.0.0.0 --port "$PORT" --workers 1
```

Set these Render environment variables before deploying.

- `LIVEKIT_URL` is the project's `wss://` address.
- `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` must belong to that same project.
- `CARTESIA_API_KEY` enables streaming speech recognition and synthesis.
- `GROQ_API_KEY` enables chat and backup speech. `OPENROUTER_API_KEY1` is optional.
- `ADMIN_PASSWORD` protects staff operations.

Use the same names in a local, untracked `.env`. Keep keys out of Git and browser code. The same
process serves the call page at `/`, staff panel at `/admin` and restaurant API.
The voice agent uses the loopback API on the Render port.

On Render the menu uses BM25 and aliases. No embedding models load on startup.
For local hybrid search install `uv sync --extra hybrid-menu`. Run tests locally
with `uv run pytest -q tests/test_livekit.py`.

## Check the call

Open the HTTPS page and allow microphone access. The browser uses the
LiveKit JS SDK. FastAPI creates a random room for two standard participants.
The bot connects through Pipecat with its own identity. Only the guest's
room-scoped token reaches the browser. Tokens allow 90 seconds to join.
The application ends calls after ten minutes and deletes rooms on hang-up.
An absent guest times out after 60 seconds.

Check that the timer advances, ask about opening hours, and test mute,
interruption, transcript and hang-up. The HttpOnly booking cookie links
subsequent calls in the same browser session.

For a 503 response, check the three LiveKit variables and redeploy after
saving changes. A 409 means another call is active. For a 502 or 504, check
the service logs and the LiveKit project dashboard for room access or quota
errors. Do not paste credentials or meeting tokens into logs.
The build uses the repository lockfile. No separate bot worker is needed.

**Storage warning** — [Render Free](https://render.com/docs/free) uses an
ephemeral filesystem. SQLite reservations and ownership records can disappear
on restart or redeploy. Use durable storage before accepting real bookings.
