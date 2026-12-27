"""Reproduce local API timings and optional live model routing. No real bookings."""

import argparse
import math
import os
import statistics
import tempfile
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["RENDER"] = "true"

from resturant import main as agent
from resurant_api import main as api


def summary(label, values):
    ordered = sorted(values)
    p95 = ordered[math.ceil(0.95 * len(values)) - 1]
    print(
        f"{label} n={len(values)} median={statistics.median(values):.2f} ms p95={p95:.2f} ms"
    )


def benchmark(day):
    slot = {"date": day, "time": "19:00", "party_size": 4, "table_number": "T03"}
    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(api, "DATABASE", Path(folder) / "benchmark.db"),
        TestClient(api.app) as client,
    ):
        for label, method, url, params in [
            ("Availability", "POST", "/availability", {"json": slot}),
            ("Menu", "GET", "/menu", {"params": {"query": "appam"}}),
            (
                "Booking",
                "POST",
                "/bookings",
                {"json": dict(slot, customer_name="Sample")},
            ),
        ]:
            times = []
            for index in range(55):
                start = perf_counter()
                result = client.request(method, url, **params)
                elapsed = (perf_counter() - start) * 1000
                result.raise_for_status()
                data = result.json()
                if label == "Booking":
                    client.delete(
                        f"/bookings/{data['booking_id']}",
                        params={"customer_name": "Sample"},
                    ).raise_for_status()
                elif label == "Menu":
                    assert data[0]["id"] == "KBS-001"
                else:
                    assert data["available"] and data["table_number"] == "T03"
                if index >= 5:
                    times.append(elapsed)
            summary(label, times)


def evaluate_model(day):
    if not agent.gateway.models:
        raise SystemExit("Configure a chat provider before using --live.")
    slot = {"date": day, "time": "20:00", "party_size": 4}
    booking = {"booking_id": 42, "customer_name": "Alex"}
    contact = {"customer_name": "Alex", "contact": "alex@example.com"}
    cases = [
        ("What's on the menu today?", "menu", {}),
        ("What are your opening hours on Mondays?", "restaurant_info", {}),
        (
            "Is table T03 available tomorrow at 8 pm for four?",
            "check_seat_availablity",
            dict(slot, table_number="T03"),
        ),
        (
            "Book a table for four tomorrow at 8 pm under Alex.",
            "book_seat",
            dict(slot, customer_name="Alex"),
        ),
        (
            "Book two tables, four guests each, tomorrow 8 pm under Alex.",
            "book_seat",
            dict(slot, customer_name="Alex", table_count=2),
        ),
        ("Look up booking 42 for Alex.", "get_booking", booking),
        ("Cancel booking 42 for Alex.", "cancel_booking", booking),
        (
            "Move booking 42 for Alex to 7 pm.",
            "modify_booking",
            dict(booking, time="19:00"),
        ),
        (
            "Suggest alternative times near 8 pm tomorrow for four guests.",
            "suggest_available_slots",
            slot,
        ),
        (
            "Join the waitlist tomorrow at 8 pm for four under Alex, alex@example.com.",
            "join_waitlist",
            dict(slot, **contact),
        ),
        (
            "Remove Alex from waitlist entry 9.",
            "leave_waitlist",
            {"customer_name": "Alex", "waitlist_id": 9},
        ),
        (
            "Please have staff contact me about a complaint. I am Alex, alex@example.com.",
            "human_handoff",
            contact,
        ),
        ("I need a table for two.", None, {}),
        ("Book a table tomorrow for four under Alex.", None, {}),
    ]
    times = []
    hits = strict = 0
    for text, expected, required in cases:
        state = {"messages": [HumanMessage(content=text)]}
        start = perf_counter()
        state.update(agent.validate_input(state))
        if state["reply"] is not None:
            answer = None
        else:
            answer = agent.agent_node(state, {"configurable": {"voice": True}})[
                "proposal"
            ]
        times.append((perf_counter() - start) * 1000)
        calls = answer.tool_calls if answer else []
        name = calls[0]["name"] if calls else None
        args = calls[0]["args"] if calls else {}
        ok = answer is not None and len(calls) <= 1 and name == expected
        if expected is None:
            ok = ok and "?" in answer.text
        missing = [k for k, v in required.items() if args.get(k) != v]
        hits += int(ok)
        strict += int(ok and not missing)
        print(
            f"{expected} -> {name} route={ok} mismatched_fields={missing} ms={times[-1]:.1f}",
            flush=True,
        )
    print(
        f"Routing {hits}/{len(cases)}, including checked fields {strict}/{len(cases)}"
    )
    summary("First proposal", times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send synthetic prompts to the configured model providers. Uses API credits.",
    )
    options = parser.parse_args()
    tomorrow = (api.local_now().date() + timedelta(days=1)).isoformat()
    benchmark(tomorrow)
    if options.live:
        evaluate_model(tomorrow)
