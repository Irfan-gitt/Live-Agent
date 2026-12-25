"""Short-lived Daily rooms. Only the guest credential crosses the browser boundary."""

import logging
import os
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx

log = logging.getLogger(__name__)
CALL_SECONDS = 600


async def meeting_token(client, room, role, expires):
    result = await client.post(
        "meeting-tokens",
        json={
            "properties": {
                "room_name": room,
                "exp": expires,
                "eject_at_token_exp": True,
                "user_name": role,
                "user_id": role,
                "is_owner": False,
                "start_video_off": True,
                "enable_screenshare": False,
                "permissions": {"canSend": ["audio"], "canAdmin": False},
            }
        },
    )
    result.raise_for_status()
    return result.json()["token"]


@asynccontextmanager
async def private_room():
    name = "reception-" + uuid4().hex
    expires = int(time.time()) + CALL_SECONDS
    headers = {"Authorization": "Bearer " + os.environ["DAILY_API_KEY"].strip()}
    async with httpx.AsyncClient(
        base_url="https://api.daily.co/v1/", headers=headers, timeout=8
    ) as client:
        try:
            result = await client.post(
                "rooms",
                json={
                    "name": name,
                    "privacy": "private",
                    "properties": {
                        "max_participants": 2,
                        "exp": expires,
                        "eject_at_room_exp": True,
                        "enable_knocking": False,
                        "enable_screenshare": False,
                        "start_video_off": True,
                    },
                },
            )
            result.raise_for_status()
            url = result.json()["url"]
            bot = await meeting_token(client, name, "Reception", expires)
            guest = await meeting_token(client, name, "Guest", expires)
            yield url, bot, guest
        finally:
            try:
                result = await client.delete(f"rooms/{name}", timeout=4)
                if result.status_code != 404:
                    result.raise_for_status()
            except httpx.HTTPError:
                log.warning("Daily cleanup failed. Room expiry remains active.")
