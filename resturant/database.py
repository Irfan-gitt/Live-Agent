import sqlite3
import csv


conn = sqlite3.connect("resturant.db")
conn.execute("PRAGMA foreign_keys = ON")
conn.execute("BEGIN IMMEDIATE")
cursor = conn.cursor()

cursor.execute("""
    CREATE TABLE IF NOT EXISTS restaurant_tables (
        table_number TEXT PRIMARY KEY,
        capacity INTEGER NOT NULL,
        location TEXT NOT NULL
    )
""")


with open("resturant/data/tables.csv", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        cursor.execute("""
            INSERT OR IGNORE INTO restaurant_tables
            (table_number, capacity, location)
            VALUES (?, ?, ?)
        """, (
            row["table_number"],
            int(row["capacity"]),
            row["location"]
        ))

cursor.execute("""
    CREATE TABLE IF NOT EXISTS reservations (
        booking_id INTEGER PRIMARY KEY AUTOINCREMENT,
        table_number TEXT NOT NULL,
        customer_name TEXT NOT NULL,
        party_size INTEGER NOT NULL,
        start_time TEXT NOT NULL,
        end_time TEXT NOT NULL,
        FOREIGN KEY (table_number)
            REFERENCES restaurant_tables(table_number)
    )
""")


conn.commit()
conn.close()
