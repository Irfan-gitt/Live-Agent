import csv
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import date as Date
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, StringConstraints

if __package__:
    from .rag import MENU, search_menu
else:
    from rag import MENU, search_menu


ROOT = Path(__file__).resolve().parent.parent
DATABASE = ROOT / "resturant.db"
LOCAL_TIME = timezone(timedelta(hours=5, minutes=30))


@asynccontextmanager
async def lifespan(app: FastAPI):
    with closing(sqlite3.connect(DATABASE)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS waitlist (
                waitlist_id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_name TEXT NOT NULL COLLATE NOCASE,
                contact TEXT NOT NULL,
                party_size INTEGER NOT NULL,
                start_time TEXT NOT NULL,
                UNIQUE(customer_name, contact, party_size, start_time)
            );
            CREATE TABLE IF NOT EXISTS handoffs (
                ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_name TEXT NOT NULL,
                contact TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)
    yield


app = FastAPI(title="Restaurant chatbot tools", lifespan=lifespan)


PartySize = Annotated[int, Field(gt=0, le=2**31 - 1)]
SeatTime = Annotated[str, Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")]
VISIT = timedelta(minutes=90)


class SeatRequest(BaseModel):
    party_size: PartySize
    date: Date
    time: SeatTime


class BookingChanges(BaseModel):
    party_size: PartySize | None = None
    date: Date | None = None
    time: SeatTime | None = None


NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BookingRequest(SeatRequest):
    customer_name: NonBlank


class WaitlistRequest(BookingRequest):
    contact: NonBlank


class HandoffRequest(BaseModel):
    customer_name: NonBlank
    contact: NonBlank
    reason: NonBlank


@app.get("/menu", operation_id="get_menu")
def get_menu(query: str = "", limit: Annotated[int, Query(ge=1, le=50)] = 5):
    """Return ranked dishes for a search, or the full menu when query is blank."""
    return search_menu(query, limit)


def local_now():
    return datetime.now(LOCAL_TIME).replace(tzinfo=None)


def find_table(db: sqlite3.Connection, request: SeatRequest, exclude_id=None):
    start = datetime.combine(request.date, time.fromisoformat(request.time))
    if start <= local_now():
        raise HTTPException(
            422, "Choose a future time in India Standard Time.")
    try:
        end = start + VISIT
    except OverflowError:
        raise HTTPException(422, "The reservation end date is out of range.")
    table = db.execute(
        """
        SELECT table_number FROM restaurant_tables AS t
        WHERE capacity >= ? AND NOT EXISTS (
            SELECT 1 FROM reservations AS r WHERE r.table_number = t.table_number
            AND r.booking_id IS NOT ?
            AND r.start_time < ? AND r.end_time > ?
        )
        ORDER BY capacity, table_number LIMIT 1
        """,
        (request.party_size, exclude_id, end.isoformat(), start.isoformat()),
    ).fetchone()
    return table, start, end


@app.post("/availability", operation_id="check_availability")
def check_availability(request: SeatRequest):
    """Check for one table that fits the party for a 90-minute visit."""
    with closing(sqlite3.connect(DATABASE)) as db:
        table, _, _ = find_table(db, request)
        return {"available": table is not None}


@app.post("/bookings", status_code=201, operation_id="book_seat")
def book_seat(request: BookingRequest):
    """Reserve one available table under the customer's name."""
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        table, start, end = find_table(db, request)
        if table is None:
            raise HTTPException(
                409, "No table is available for this party and time.")
        reservation = db.execute(
            """
            INSERT INTO reservations (table_number, customer_name, party_size, start_time, end_time)
            VALUES (?, ?, ?, ?, ?)
            """,
            (table[0], request.customer_name, request.party_size,
             start.isoformat(), end.isoformat()),
        )
        return {"booking_id": reservation.lastrowid, "table_number": table[0],
                "start_time": start, "end_time": end}


def lookup_booking(db, booking_id, customer_name):
    db.row_factory = sqlite3.Row
    row = db.execute(
        "SELECT * FROM reservations WHERE booking_id = ?", (booking_id,)
    ).fetchone()
    if row is None or row["customer_name"].strip().casefold() != customer_name.strip().casefold():
        raise HTTPException(404, "No booking matches that ID and customer name.")
    return dict(row)


@app.get("/bookings/{booking_id}", operation_id="get_booking")
def get_booking(booking_id: int, customer_name: str):
    with closing(sqlite3.connect(DATABASE)) as db:
        return lookup_booking(db, booking_id, customer_name)


def upcoming_booking(db, booking_id, customer_name):
    db.execute("BEGIN IMMEDIATE")
    booking = lookup_booking(db, booking_id, customer_name)
    if datetime.fromisoformat(booking["start_time"]) <= local_now():
        raise HTTPException(409, "Only upcoming bookings can be changed or cancelled.")
    return booking


@app.delete("/bookings/{booking_id}", operation_id="cancel_booking")
def cancel_booking(booking_id: int, customer_name: str):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        upcoming_booking(db, booking_id, customer_name)
        db.execute("DELETE FROM reservations WHERE booking_id = ?", (booking_id,))
        return {"booking_id": booking_id, "cancelled": True}


@app.patch("/bookings/{booking_id}", operation_id="modify_booking")
def modify_booking(booking_id: int, customer_name: str, changes: BookingChanges):
    if not changes.model_dump(exclude_none=True):
        raise HTTPException(422, "Provide a new date, time or party size.")
    with closing(sqlite3.connect(DATABASE)) as db, db:
        booking = upcoming_booking(db, booking_id, customer_name)
        original = datetime.fromisoformat(booking["start_time"])
        request = SeatRequest(
            date=changes.date or original.date(),
            time=changes.time or original.strftime("%H:%M"),
            party_size=changes.party_size or booking["party_size"],
        )
        table, start, end = find_table(db, request, exclude_id=booking_id)
        if table is None:
            raise HTTPException(409, "No table available. The original booking is still valid.")
        db.execute(
            """UPDATE reservations SET table_number = ?, party_size = ?,
               start_time = ?, end_time = ? WHERE booking_id = ?""",
            (table[0], request.party_size, start.isoformat(), end.isoformat(), booking_id),
        )
        return lookup_booking(db, booking_id, customer_name)


@app.post("/availability/suggestions", operation_id="suggest_available_slots")
def suggest_available_slots(request: SeatRequest):
    """Return up to three nearby start times on the requested day in IST."""
    preferred = datetime.combine(request.date, time.fromisoformat(request.time))
    opening = datetime.combine(request.date, time(11))
    closing_time = time(23, 30) if request.date.weekday() >= 5 else time(23)
    latest = datetime.combine(request.date, closing_time) - VISIT
    candidates = []
    slot = opening
    now = local_now()
    while slot <= latest:
        if slot > now and slot != preferred:
            candidates.append(slot)
        slot += timedelta(minutes=30)

    available = []
    with closing(sqlite3.connect(DATABASE)) as db:
        for slot in sorted(candidates, key=lambda value: abs(value - preferred)):
            candidate = request.model_copy(update={"time": slot.strftime("%H:%M")})
            table, _, _ = find_table(db, candidate)
            if table is not None:
                available.append(candidate.time)
                if len(available) == 3:
                    break
    return {"date": request.date, "party_size": request.party_size, "times": available}


@app.post("/waitlist", operation_id="join_waitlist")
def join_waitlist(request: WaitlistRequest):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        table, start, _ = find_table(db, request)
        if table is not None:
            raise HTTPException(409, "A table is available. Offer to book it instead.")
        if not db.execute("SELECT 1 FROM restaurant_tables WHERE capacity >= ?",
                          (request.party_size,)).fetchone():
            raise HTTPException(409, "Party exceeds single-table capacity. Offer staff assistance.")
        details = (request.customer_name, request.contact, request.party_size, start.isoformat())
        db.execute(
            """INSERT INTO waitlist (customer_name, contact, party_size, start_time)
               VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING""", details
        )
        entry = db.execute(
            """SELECT waitlist_id FROM waitlist WHERE customer_name = ? AND contact = ?
               AND party_size = ? AND start_time = ?""", details
        ).fetchone()
        return {"waitlist_id": entry[0], "status": "waiting", "start_time": start}


@app.delete("/waitlist/{waitlist_id}", operation_id="leave_waitlist")
def leave_waitlist(waitlist_id: int, customer_name: NonBlank):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        result = db.execute(
            "DELETE FROM waitlist WHERE waitlist_id = ? AND customer_name = ?",
            (waitlist_id, customer_name),
        )
        if not result.rowcount:
            raise HTTPException(404, "No waitlist entry matches that ID and customer name.")
        return {"waitlist_id": waitlist_id, "status": "removed"}


@app.get("/restaurant-info", operation_id="restaurant_info")
def restaurant_info():
    with MENU.open(encoding="utf-8-sig", newline="") as source:
        info = {
            row["name"]: row["description"] for row in csv.DictReader(source)
            if row["record_type"] == "restaurant"
        }
    info.setdefault("Parking", "Unconfirmed. Ask restaurant staff.")
    info["Reservation policy"] = (
        f"Visits last {VISIT // timedelta(minutes=1)} minutes. Only upcoming reservations "
        "can be changed or cancelled using the booking ID and customer name."
    )
    return info


@app.post("/handoffs", operation_id="human_handoff")
def human_handoff(request: HandoffRequest):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        details = (request.customer_name, request.contact, request.reason)
        existing = db.execute(
            """SELECT ticket_id FROM handoffs WHERE customer_name = ? AND contact = ?
               AND reason = ? AND status = 'pending'""", details
        ).fetchone()
        if existing:
            return {"ticket_id": existing[0], "status": "pending"}
        ticket = db.execute(
            "INSERT INTO handoffs (customer_name, contact, reason) VALUES (?, ?, ?)", details
        )
        return {"ticket_id": ticket.lastrowid, "status": "pending"}
