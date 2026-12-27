import sqlite3

conn = sqlite3.connect("resturant.db")

cursor = conn.cursor()
cursor.execute("SELECT * FROM reservations")

for row in cursor.fetchall():
    print(row)

conn.close()
