from tools import book_table
import sqlite3

conn = sqlite3.connect("resturant.db")
cursor = conn.cursor()

cursor.execute("SELECT * FROM restaurant_tables")

tables = cursor.fetchall()


conn.close()


result = book_table(
    customer_name="Alex",
    party_size=4,
    date="2026-12-12",
    time="19:00"
)

print(result)
