import sqlite3

conn = sqlite3.connect("resturant.db")
cursor = conn.cursor()

cursor.execute("SELECT * FROM restaurant_tables")

tables = cursor.fetchall()

for table in tables:
    print(table)

conn.close()
