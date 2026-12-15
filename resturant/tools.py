from langchain_core.tools import tool
import httpx


@tool
def check_seat_availablity(date: str, time: str, party_size: int):
    """Checks wheather the seat is available for booking or not should call first before any booking querys"""

    response = httpx.post(
        "http://localhost:8000/availability",
        json={
            "date": date,
            "time": time,
            "party_size": party_size
        },
        timeout=10
    )

    response.raise_for_status()
    return response.json()


@tool
def book_seat(customer_name: str, date: str, time: str, party_size: int):
    """Books the seat for the given date, time and party size should call after check_seat_availablity tool"""

    response = httpx.post("http://localhost:8000/bookings",
                          json={
                              "customer_name": customer_name,
                              "date": date,
                              "time": time,
                              "party_size": party_size
                          },
                          timeout=10
                          )

    response.raise_for_status()
    return response.json()
