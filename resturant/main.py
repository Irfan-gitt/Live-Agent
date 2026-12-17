import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resturant.tools import (
    book_seat,
    cancel_booking,
    check_seat_availablity,
    get_booking,
    human_handoff,
    join_waitlist,
    leave_waitlist,
    menu,
    modify_booking,
    restaurant_info,
    suggest_available_slots,
)

load_dotenv()
IST = timezone(timedelta(hours=5, minutes=30))
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    streaming=True,
    api_key=os.getenv("GROQ_API_KEY_1") or os.getenv("GROQ_API_KEY"),
)


def agent_node(state: MessagesState, config: RunnableConfig):
    system_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
        You are a restaurant receptionist.
        Today's date is {current_date}. {voice_style}

        Use the available tools when necessary.

        - Call menu with an empty query for today's overview, or search by dish, category or preference for details.
        - Menu search returns approximate matches. Mention only dishes that fit the request.
        - Never request a reservation for a past date.
        - If the year is unspecified, use the next upcoming
        occurrence of the requested date.
        - Use YYYY-MM-DD format for dates.
        - Use HH:MM format for time.
        - Ask for missing booking details.
        - Give guests their booking ID. Use the ID and customer name to look up, modify or cancel a booking.
        - Confirm cancellation with the guest first. Use modify_booking directly for changes.
        - If a time is unavailable, use suggest_available_slots and let the guest choose.
        - Offer the waitlist for full slots. Join only on request, share the waitlist ID, and use it with the guest's name to leave.
        - Use restaurant_info for hours, location, parking and policies. Treat missing details as unconfirmed.
        - For allergies, complaints or complex requests, offer human_handoff. Never guarantee allergen safety.
        - Ask for a name and phone or email for waitlisting or staff follow-up. Report the pending ticket ID without promising a live transfer.
        """,
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    chain = system_prompt | llm_with_tools

    # Keep recent dialogue and only send tool exchanges from the current turn.
    messages = state["messages"]
    recent_turns = [i for i, message in enumerate(messages) if message.type == "human"][
        -4:
    ]
    current_turn = recent_turns[-1]
    history = [
        message
        for message in messages[recent_turns[0] : current_turn]
        if message.type == "human" or (message.type == "ai" and not message.tool_calls)
    ]
    response = chain.invoke(
        {
            "current_date": datetime.now(IST).date().isoformat(),
            "voice_style": (
                "You are on a phone call. Speak in one or two short plain sentences, "
                "without Markdown. Ask one question at a time. Confirm transcribed details "
                "with the guest before making a booking or changing records."
                if config["configurable"].get("voice")
                else ""
            ),
            "messages": history + messages[current_turn:],
        }
    )

    return {"messages": [response]}


tools = [
    check_seat_availablity,
    book_seat,
    menu,
    get_booking,
    cancel_booking,
    modify_booking,
    suggest_available_slots,
    join_waitlist,
    leave_waitlist,
    restaurant_info,
    human_handoff,
]
llm_with_tools = llm.bind_tools(tools)


def new_agent():
    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=InMemorySaver())


app = new_agent()


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}
    while True:
        user = input("User: ")
        result = app.invoke({"messages": [("user", user)]}, config=config)
        print(result["messages"][-1].content)
