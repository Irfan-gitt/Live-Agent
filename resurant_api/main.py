import csv
import sqlite3
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints


ROOT = Path(__file__).resolve().parent.parent
MENU = ROOT / "src" / "data" / "resturant_data.csv"
DATABASE = ROOT / "resturant.db"
LOCAL_TIME = timezone(timedelta(hours=5, minutes=30))
app = FastAPI(title="Restaurant chatbot tools")


class SeatRequest(BaseModel):
    party_size: int = Field(gt=0, le=2**31 - 1)
    date: date
    time: Annotated[str, Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")]


class BookingRequest(SeatRequest):
    customer_name: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1)]


@app.get("/menu", operation_id="get_menu")
def get_menu(query: str = ""):
    """List menu items or search by dish name, alias, or category."""
    term = query.strip().casefold()
    with MENU.open(encoding="utf-8-sig", newline="") as source:
        return [
            row for row in csv.DictReader(source)
            if row["record_type"] == "menu"
            and any(term in row[key].casefold() for key in ("name", "spoken_aliases", "category"))
        ]


def find_table(db: sqlite3.Connection, request: SeatRequest):
    start = datetime.combine(request.date, time.fromisoformat(request.time))
    if start <= datetime.now(LOCAL_TIME).replace(tzinfo=None):
        raise HTTPException(
            422, "Choose a future time in India Standard Time.")
    try:
        end = start + timedelta(minutes=90)
    except OverflowError:
        raise HTTPException(422, "The reservation end date is out of range.")
    table = db.execute(
        """
        SELECT table_number FROM restaurant_tables AS t
        WHERE capacity >= ? AND NOT EXISTS (
            SELECT 1 FROM reservations AS r WHERE r.table_number = t.table_number
            AND r.start_time < ? AND r.end_time > ?
        )
        ORDER BY capacity, table_number LIMIT 1
        """,
        (request.party_size, end.isoformat(), start.isoformat()),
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


@app.get("/menu", operation_id="get_menu")
def get_menu(query: str = ""):
    """Search menu items by name, alias or category."""

    term = query.strip().casefold()

    with MENU.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)

        results = []

        for row in reader:
            if row["record_type"] != "menu":
                continue

            if any(
                term in row[key].casefold()
                for key in ("name", "spoken_aliases", "category")
            ):
                results.append(row)

    return results
