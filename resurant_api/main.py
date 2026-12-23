import asyncio
import csv
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import date as Date
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

if __package__:
    from .booking_access import (
        bind_booking,
        booking_access,
        check_owner,
        init_access,
        require_staff,
    )
    from .rag import MENU, search_menu
else:
    from booking_access import (
        bind_booking,
        booking_access,
        check_owner,
        init_access,
        require_staff,
    )
    from rag import MENU, search_menu


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
DATABASE = ROOT / "resturant.db"
LOCAL_TIME = timezone(timedelta(hours=5, minutes=30))


@asynccontextmanager
async def lifespan(app: FastAPI):
    with closing(sqlite3.connect(DATABASE)) as db, db:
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
        db.execute("BEGIN IMMEDIATE")
        columns = {row[1] for row in db.execute("PRAGMA table_info(restaurant_tables)")}
        if not columns:
            db.execute("""CREATE TABLE restaurant_tables (
                table_number TEXT PRIMARY KEY, capacity INTEGER NOT NULL, location TEXT NOT NULL
            )""")
            with MENU.with_name("tables.csv").open(encoding="utf-8-sig", newline="") as source:
                db.executemany(
                    "INSERT INTO restaurant_tables VALUES (:table_number, :capacity, :location)",
                    csv.DictReader(source),
                )
        if "enabled" not in columns:
            db.execute("ALTER TABLE restaurant_tables ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1")
        if "deleted" not in columns:
            db.execute("ALTER TABLE restaurant_tables ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0")
        db.execute("""CREATE TABLE IF NOT EXISTS reservations (
            booking_id INTEGER PRIMARY KEY AUTOINCREMENT,
            table_number TEXT NOT NULL REFERENCES restaurant_tables(table_number),
            customer_name TEXT NOT NULL, party_size INTEGER NOT NULL,
            start_time TEXT NOT NULL, end_time TEXT NOT NULL
        )""")
        init_access(db)
    yield


app = FastAPI(title="Restaurant chatbot tools", lifespan=lifespan)


PartySize = Annotated[int, Field(gt=0, le=2**31 - 1)]
SeatTime = Annotated[str, Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")]
VISIT = timedelta(minutes=90)


TableNumber = Annotated[str, StringConstraints(
    strip_whitespace=True, to_upper=True, pattern=r"^[A-Za-z0-9_-]{1,24}$"
)]


class VisitRequest(BaseModel):
    party_size: PartySize
    date: Date
    time: SeatTime


class SeatRequest(VisitRequest):
    table_number: TableNumber | int | None = None
    table_count: int = Field(default=1, ge=1, le=100)


class BookingChanges(BaseModel):
    party_size: PartySize | None = None
    date: Date | None = None
    time: SeatTime | None = None
    table_number: TableNumber | int | None = None


NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


BookingSession = Annotated[str | None, Depends(booking_access)]


class BookingRequest(SeatRequest):
    customer_name: NonBlank
    table_numbers: list[TableNumber] | None = None


class WaitlistRequest(VisitRequest):
    customer_name: NonBlank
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


def requested_table(db, number, party_size):
    """Resolve a spoken number like 4 to T04, preferring an exact inventory ID."""
    if number is None:
        return None, None
    label = str(number).upper()
    digits = label.removeprefix("T")
    alias = f"T{int(digits):02d}" if digits.isdigit() else label
    row = db.execute(
        """SELECT table_number, enabled, capacity FROM restaurant_tables
           WHERE deleted = 0 AND table_number IN (?, ?)
           ORDER BY table_number = ? DESC LIMIT 1""", (label, alias, label)
    ).fetchone()
    if not row:
        return label, f"Table {label} does not exist."
    if not row[1]:
        return row[0], f"Table {row[0]} is out of service."
    if row[2] < party_size:
        return row[0], f"Table {row[0]} seats only {row[2]} guests."
    return row[0], None


def find_table(db: sqlite3.Connection, request: VisitRequest, exclude_id=None, number=None):
    start = datetime.combine(request.date, time.fromisoformat(request.time))
    if start <= local_now():
        raise HTTPException(
            422, "Choose a future time in India Standard Time.")
    try:
        end = start + VISIT
    except OverflowError:
        raise HTTPException(422, "The reservation end date is out of range.")
    count = getattr(request, "table_count", 1)
    if number is not None and count > 1:
        raise HTTPException(422, "Choose one specific table or request multiple tables without an ID.")
    rows = db.execute(
        """
        SELECT table_number FROM restaurant_tables AS t
        WHERE enabled = 1 AND deleted = 0 AND capacity >= ?
        AND (? IS NULL OR table_number = ?) AND NOT EXISTS (
            SELECT 1 FROM reservations AS r WHERE r.table_number = t.table_number
            AND r.booking_id IS NOT ?
            AND r.start_time < ? AND r.end_time > ?
        )
        ORDER BY capacity, table_number LIMIT ?
        """,
        (request.party_size, number, number, exclude_id, end.isoformat(), start.isoformat(), count),
    ).fetchall()
    numbers = [row[0] for row in rows] if len(rows) == count else None
    return numbers, start, end


@app.post("/availability", operation_id="check_availability")
def check_availability(request: SeatRequest):
    """Check distinct tables for the same 90-minute visit. Party size is per table."""
    with closing(sqlite3.connect(DATABASE)) as db:
        db.execute("BEGIN")
        number, reason = requested_table(db, request.table_number, request.party_size)
        if reason:
            return {"available": False, "table_number": number, "reason": reason}
        table, _, _ = find_table(db, request, number=number)
        if not table:
            if request.table_count > 1:
                return {"available": False, "reason": f"We can't seat {request.table_count} tables of {request.party_size} together at {request.time}."}
            return {"available": False, "table_number": number, "reason": "Unavailable at this time."}
        if request.table_count > 1:
            return {"available": True, "table_numbers": table}
        return {"available": True, "table_number": table[0]}


@app.post("/bookings", status_code=201, operation_id="book_seat")
def book_seat(request: BookingRequest, session: BookingSession):
    """Recheck and reserve all requested tables in one transaction."""
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        number, reason = requested_table(db, request.table_number, request.party_size)
        if reason:
            raise HTTPException(409, reason)
        if request.table_numbers is not None:
            table = request.table_numbers
            if (number is not None or len(table) != request.table_count
                    or len(set(table)) != request.table_count):
                raise HTTPException(422, "Expected distinct table IDs matching the requested count.")
            single = request.model_copy(update={"table_count": 1})
            for label in table:
                match, start, end = find_table(db, single, number=label)
                if not match:
                    raise HTTPException(409, f"Table {label} is no longer available. No tables were booked.")
        else:
            table, start, end = find_table(db, request, number=number)
        if table is None:
            if request.table_count > 1:
                raise HTTPException(409, "Not enough tables are available together.")
            raise HTTPException(
                409, f"Table {number} is unavailable." if number else "No table is available for this party and time.")
        bookings = []
        for label in table:
            reservation = db.execute(
                """INSERT INTO reservations (table_number, customer_name, party_size, start_time, end_time)
                   VALUES (?, ?, ?, ?, ?)""",
                (label, request.customer_name, request.party_size, start.isoformat(), end.isoformat()),
            )
            bind_booking(db, reservation.lastrowid, session)
            bookings.append({"booking_id": reservation.lastrowid, "table_number": label})
        result = bookings[0] if len(bookings) == 1 else {"bookings": bookings}
        return {**result, "start_time": start, "end_time": end}


def lookup_booking(db, booking_id, customer_name, session):
    check_owner(db, booking_id, session)
    db.row_factory = sqlite3.Row
    row = db.execute(
        "SELECT * FROM reservations WHERE booking_id = ?", (booking_id,)
    ).fetchone()
    if row is None or row["customer_name"].strip().casefold() != customer_name.strip().casefold():
        raise HTTPException(404, "No booking matches that ID and customer name.")
    return dict(row)


@app.get("/bookings/{booking_id}", operation_id="get_booking")
def get_booking(booking_id: int, customer_name: str, session: BookingSession):
    with closing(sqlite3.connect(DATABASE)) as db:
        return lookup_booking(db, booking_id, customer_name, session)


def upcoming_booking(db, booking_id, customer_name, session):
    db.execute("BEGIN IMMEDIATE")
    booking = lookup_booking(db, booking_id, customer_name, session)
    if datetime.fromisoformat(booking["start_time"]) <= local_now():
        raise HTTPException(409, "Only upcoming bookings can be changed or cancelled.")
    return booking


@app.delete("/bookings/{booking_id}", operation_id="cancel_booking")
def cancel_booking(booking_id: int, customer_name: str, session: BookingSession):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        upcoming_booking(db, booking_id, customer_name, session)
        db.execute("DELETE FROM reservations WHERE booking_id = ?", (booking_id,))
        return {"booking_id": booking_id, "cancelled": True}


@app.patch("/bookings/{booking_id}", operation_id="modify_booking")
def modify_booking(booking_id: int, customer_name: str, changes: BookingChanges, session: BookingSession):
    if not changes.model_dump(exclude_none=True):
        raise HTTPException(422, "Provide a new date, time or party size.")
    with closing(sqlite3.connect(DATABASE)) as db, db:
        booking = upcoming_booking(db, booking_id, customer_name, session)
        original = datetime.fromisoformat(booking["start_time"])
        request = SeatRequest(
            date=changes.date or original.date(),
            time=changes.time or original.strftime("%H:%M"),
            party_size=changes.party_size or booking["party_size"],
        )
        number, reason = requested_table(db, changes.table_number, request.party_size)
        if reason:
            raise HTTPException(409, reason)
        table, start, end = find_table(db, request, exclude_id=booking_id, number=number)
        if table is None:
            raise HTTPException(409, "No table available. The original booking is still valid.")
        db.execute(
            """UPDATE reservations SET table_number = ?, party_size = ?,
               start_time = ?, end_time = ? WHERE booking_id = ?""",
            (table[0], request.party_size, start.isoformat(), end.isoformat(), booking_id),
        )
        return lookup_booking(db, booking_id, customer_name, session)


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
        db.execute("BEGIN")
        number, reason = requested_table(db, request.table_number, request.party_size)
        if reason:
            return {"table_number": number, "times": [], "reason": reason}
        for slot in sorted(candidates, key=lambda value: abs(value - preferred)):
            candidate = request.model_copy(update={"time": slot.strftime("%H:%M")})
            table, _, _ = find_table(db, candidate, number=number)
            if table is not None:
                available.append(candidate.time)
                if len(available) == 3:
                    break
    return {"date": request.date, "party_size": request.party_size, "table_number": number, "times": available}


@app.post("/waitlist", operation_id="join_waitlist")
def join_waitlist(request: WaitlistRequest):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        table, start, _ = find_table(db, request)
        if table is not None:
            raise HTTPException(409, "A table is available. Offer to book it instead.")
        if not db.execute("SELECT 1 FROM restaurant_tables WHERE enabled = 1 AND deleted = 0 AND capacity >= ?",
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


@app.get("/admin", include_in_schema=False)
def admin_panel():
    return FileResponse(Path(__file__).with_name("admin.html"))


staff = APIRouter(prefix="/admin", dependencies=[Depends(require_staff)], tags=["Staff"])


class TableDetails(BaseModel):
    capacity: PartySize
    location: NonBlank
    enabled: bool = True


class NewTable(TableDetails):
    table_number: TableNumber


@staff.get("/changes")
async def admin_changes():
    async def events():
        # A persistent reader observes commits from both Uvicorn processes and external SQL.
        with closing(sqlite3.connect(DATABASE, timeout=0)) as db:
            previous = None
            while True:
                try:
                    version = db.execute("PRAGMA data_version").fetchone()[0]
                except sqlite3.OperationalError:
                    await asyncio.sleep(0.5)
                    continue
                current = (version, local_now().minute)
                if current != previous:
                    yield "data: refresh\n\n"
                    previous = current
                await asyncio.sleep(0.5)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@staff.get("/overview")
def overview(response: Response):
    response.headers["Cache-Control"] = "no-store"
    with closing(sqlite3.connect(DATABASE)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        now = local_now().isoformat()
        return {
            "now": now,
            "tables": [dict(row) for row in db.execute(
                "SELECT * FROM restaurant_tables WHERE deleted = 0 ORDER BY table_number"
            )],
            "bookings": [dict(row) for row in db.execute(
                "SELECT * FROM reservations WHERE end_time > ? ORDER BY start_time", (now,)
            )],
            "waitlist": [dict(row) for row in db.execute(
                "SELECT * FROM waitlist ORDER BY start_time, waitlist_id"
            )],
            "handoffs": [dict(row) for row in db.execute(
                "SELECT * FROM handoffs WHERE status = 'pending' ORDER BY ticket_id"
            )],
        }


@staff.post("/tables", status_code=201)
def add_table(table: NewTable):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM restaurant_tables WHERE deleted = 0 AND table_number = ? COLLATE NOCASE",
                      (table.table_number,)).fetchone():
            raise HTTPException(409, "That table already exists.")
        db.execute("""INSERT INTO restaurant_tables (table_number, capacity, location, enabled)
                      VALUES (:table_number, :capacity, :location, :enabled)
                      ON CONFLICT(table_number) DO UPDATE SET capacity = excluded.capacity,
                      location = excluded.location, enabled = excluded.enabled, deleted = 0
                      WHERE restaurant_tables.deleted = 1""", table.model_dump())
        return table


@staff.put("/tables/{number}")
def edit_table(number: str, table: TableDetails):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        largest = db.execute(
            "SELECT MAX(party_size) FROM reservations WHERE table_number = ? AND end_time > ?",
            (number, local_now().isoformat()),
        ).fetchone()[0]
        if largest and (not table.enabled or table.capacity < largest):
            raise HTTPException(409, "This change conflicts with an active or upcoming reservation.")
        changed = db.execute(
            "UPDATE restaurant_tables SET capacity = ?, location = ?, enabled = ? WHERE table_number = ? AND deleted = 0",
            (table.capacity, table.location, table.enabled, number),
        )
        if not changed.rowcount:
            raise HTTPException(404, "Table not found.")
        return table


@staff.delete("/tables/{number}")
def delete_table(number: str):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        last_end = db.execute(
            "SELECT MAX(end_time) FROM reservations WHERE table_number = ?", (number,)
        ).fetchone()[0]
        if last_end and last_end > local_now().isoformat():
            raise HTTPException(409, "Release or move active bookings and move or cancel upcoming reservations first.")
        # Preserve the foreign key for completed visits.
        if last_end:
            query = "UPDATE restaurant_tables SET deleted = 1, enabled = 0 WHERE table_number = ? AND deleted = 0"
        else:
            query = "DELETE FROM restaurant_tables WHERE table_number = ? AND deleted = 0"
        if not db.execute(query, (number,)).rowcount:
            raise HTTPException(404, "Table not found.")
        return {"table_number": number, "deleted": True}


class WalkIn(BaseModel):
    customer_name: NonBlank
    party_size: PartySize


@staff.post("/tables/{number}/seat", status_code=201)
def seat_walk_in(number: str, guest: WalkIn):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        start = local_now()
        end = start + VISIT
        result = db.execute(
            """INSERT INTO reservations (table_number, customer_name, party_size, start_time, end_time)
               SELECT table_number, ?, ?, ?, ? FROM restaurant_tables
               WHERE table_number = ? AND enabled = 1 AND deleted = 0 AND capacity >= ?
               AND NOT EXISTS (SELECT 1 FROM reservations
                   WHERE table_number = ? AND start_time < ? AND end_time > ?)""",
            (guest.customer_name, guest.party_size, start.isoformat(), end.isoformat(),
             number, guest.party_size, number, end.isoformat(), start.isoformat()),
        )
        if not result.rowcount:
            raise HTTPException(409, "This table cannot seat the party for the next 90 minutes.")
        return {"booking_id": result.lastrowid}


@staff.post("/bookings/{booking_id}/release")
def release_table(booking_id: int):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        now = local_now().isoformat()
        changed = db.execute(
            """UPDATE reservations SET end_time = ?
               WHERE booking_id = ? AND start_time <= ? AND end_time > ?""",
            (now, booking_id, now, now),
        )
        if not changed.rowcount:
            raise HTTPException(409, "Only an active reservation can be released.")
        return {"booking_id": booking_id, "end_time": now}


@staff.post("/handoffs/{ticket_id}/resolve")
def resolve_ticket(ticket_id: int):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        changed = db.execute(
            "UPDATE handoffs SET status = 'resolved' WHERE ticket_id = ? AND status = 'pending'",
            (ticket_id,),
        )
        if not changed.rowcount:
            raise HTTPException(404, "Ticket is no longer pending.")
        return {"status": "resolved"}


app.include_router(staff)
