"""Private, two-participant LiveKit rooms scoped to one reception call."""

import logging
import os
from contextlib import asynccontextmanager
from datetime import timedelta
from uuid import uuid4

from aiohttp import ClientError
from livekit import api

log = logging.getLogger(__name__)
CALL_SECONDS = 600
BOT = "reception"
GUEST = "guest"


def configured():
    return all(
        os.getenv(key, "").strip()
        for key in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    )


def meeting_token(room, identity):
    # Expiry limits initial admission. The server separately limits call length.
    grants = api.VideoGrants(
        room_join=True,
        room=room,
        can_subscribe=True,
        can_publish=True,
        can_publish_sources=["microphone"],
        can_publish_data=identity == BOT,
    )
    return (
        api.AccessToken()
        .with_identity(identity)
        .with_grants(grants)
        .with_ttl(timedelta(seconds=90))
        .to_jwt()
    )


@asynccontextmanager
async def private_room():
    name = "reception-" + uuid4().hex
    async with api.LiveKitAPI() as client:
        await client.room.create_room(
            api.CreateRoomRequest(
                name=name,
                max_participants=2,
                empty_timeout=60,
                departure_timeout=10,
            )
        )
        try:
            yield (
                os.environ["LIVEKIT_URL"],
                name,
                meeting_token(name, BOT),
                meeting_token(name, GUEST),
            )
        finally:
            try:
                await client.room.delete_room(api.DeleteRoomRequest(room=name))
            except (api.TwirpError, ClientError, TimeoutError):
                log.warning(
                    "LiveKit room cleanup failed. Empty-room expiry remains active."
                )
