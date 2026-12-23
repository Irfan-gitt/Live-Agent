import json
from typing import Annotated

import httpx
from langchain_core.tools import InjectedToolArg, tool
from langgraph.prebuilt import InjectedState

from resurant_api.booking_access import booking_headers

# Use the API's IPv4 listener directly and reuse connections across tool calls.
import os

restaurant_api = httpx.Client(
    base_url=f"http://127.0.0.1:{os.getenv('PORT', '8000')}",
    timeout=10,
    trust_env=False
)


def reservation_request(method, path, **kwargs):
    if path.startswith("/bookings"):
        kwargs["headers"] = booking_headers()
    try:
        response = restaurant_api.request(method, path, **kwargs)
    except httpx.RequestError:
        return {"error": "Could not confirm the result. Verify the request before retrying."}
    if response.is_error:
        if response.status_code >= 500:
            return {"error": "Restaurant service unavailable. Verify the request before retrying."}
        return {"error": response.json().get("detail", "Restaurant request failed.")}
    return response.json()


@tool
def check_seat_availablity(date: str, time: str, party_size: int, table_number: str | None = None,
                           table_count: int = 1):
    """Check live availability together. party_size is guests per table, table_count is tables needed."""
    slot = {"date": date, "time": time,
            "party_size": party_size, "table_count": table_count}
    result = reservation_request(
        "POST", "/availability", json={**slot, "table_number": table_number})
    return {**slot, **result}


def last_availability(messages):
    for message in reversed(messages):
        if message.type != "tool":
            continue
        if message.name == "book_seat":
            break
        if message.name == "check_seat_availablity":
            if message.status == "error":
                break
            return json.loads(message.content)
    return {}


@tool
def book_seat(customer_name: str, date: str, time: str, party_size: int,
              table_number: str | None = None, table_count: int = 1,
              table_numbers: Annotated[list[str]
                                       | None, InjectedToolArg] = None,
              messages: Annotated[list | None, InjectedState("messages")] = None):
    """Propose one reservation request. Set table_count for simultaneous tables and party_size per table."""
    slot = {"date": date, "time": time,
            "party_size": party_size, "table_count": table_count}
    if table_count > 1:
        if not table_numbers:
            return {"error": "Check and confirm the tables together first."}
        slot["table_numbers"] = table_numbers
    if messages is not None:
        checked = last_availability(messages)
        if not checked.get("available") or any(checked.get(k) != v for k, v in slot.items()):
            return {"error": "Check availability for this party and time before booking."}
        checked_number = checked.get("table_number")
        if not checked_number:
            return {"error": "Availability returned no table ID. Check again before booking."}
        if table_number and table_number.upper() != checked_number and (
            not table_number.isdecimal(
            ) or f"T{int(table_number):02d}" != checked_number
        ):
            return {"error": "Check the requested table first and confirm the result with the guest."}
        table_number = checked_number
    return reservation_request(
        "POST", "/bookings",
        json={**slot, "customer_name": customer_name,
              "table_number": table_number},
    )


@tool
def get_booking(booking_id: int, customer_name: str):
    """Look up a reservation using its booking ID and customer name."""
    return reservation_request("GET", f"/bookings/{booking_id}", params={"customer_name": customer_name})


@tool
def cancel_booking(booking_id: int, customer_name: str):
    """Cancel an upcoming reservation after the guest confirms cancellation."""
    return reservation_request("DELETE", f"/bookings/{booking_id}", params={"customer_name": customer_name})


@tool
def modify_booking(booking_id: int, customer_name: str, date: str | None = None,
                   time: str | None = None, party_size: int | None = None, table_number: str | None = None):
    """Change the date, time, party size or requested table for an upcoming booking."""
    changes = {"date": date, "time": time,
               "party_size": party_size, "table_number": table_number}
    return reservation_request(
        "PATCH", f"/bookings/{booking_id}", params={"customer_name": customer_name},
        json={key: value for key, value in changes.items() if value is not None},
    )


@tool
def suggest_available_slots(date: str, time: str, party_size: int, table_number: str | None = None,
                            table_count: int = 1):
    """Find nearby times with table_count simultaneous tables for party_size guests each."""
    return reservation_request(
        "POST", "/availability/suggestions",
        json={"date": date, "time": time, "party_size": party_size, "table_number": table_number,
              "table_count": table_count},
    )


@tool
def join_waitlist(customer_name: str, contact: str, date: str, time: str, party_size: int):
    """Join the waitlist for a full time slot with the guest's name and phone or email."""
    return reservation_request(
        "POST", "/waitlist",
        json={"customer_name": customer_name, "contact": contact, "date": date,
              "time": time, "party_size": party_size},
    )


@tool
def leave_waitlist(waitlist_id: int, customer_name: str):
    """Remove a guest from the waitlist using their waitlist ID and name."""
    return reservation_request(
        "DELETE", f"/waitlist/{waitlist_id}", params={"customer_name": customer_name}
    )


@tool
def restaurant_info():
    """Look up restaurant hours, address, parking, services and policies."""
    return reservation_request("GET", "/restaurant-info")


@tool
def human_handoff(customer_name: str, contact: str, reason: str):
    """Queue a staff follow-up for allergies, complaints or complex requests using a phone or email."""
    return reservation_request(
        "POST", "/handoffs",
        json={"customer_name": customer_name,
              "contact": contact, "reason": reason},
    )


@tool
def menu(query: str = ""):
    """Leave query empty for today's menu overview. Search a dish, category or preference for details."""

    query = query.strip()
    response = restaurant_api.get(
        "/menu",
        params={"query": query},
        timeout=60
    )

    response.raise_for_status()
    dishes = response.json()
    if not query:
        examples = {}
        for dish in dishes:
            if dish["available"] == "yes":
                examples.setdefault(
                    dish["category"], f"{dish['name']} (INR {dish['price_inr']})"
                )
        return {"available_examples_by_category": examples}

    fields = ("name", "price_inr", "description", "diet", "allergens",
              "spice_level_0_3", "available")
    return [{key: dish[key] for key in fields} for dish in dishes[:5]]
