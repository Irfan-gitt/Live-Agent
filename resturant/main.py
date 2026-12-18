import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import trim_messages
from langchain_core.messages.utils import count_tokens_approximately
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
        - Use YYYY-MM-DD and HH:MM for tool arguments. Speak dates and times naturally.
        - A new booking requires only date, time, party size and guest name. Never request contact details for a normal booking.
        - Keep the guest's intent and all clear details across turns, interruptions and corrections. Update only what the guest corrects.
        - Interpret each reply in light of your last question. If a fragment, possible initials, misspelling or transcription error is ambiguous, ask the guest to repeat, spell or confirm only that detail.
        - A hesitation supplies no new detail. Never guess a value or treat your own suggestion as confirmed.
        - Ask one short question for the next missing or unclear detail, then stop and wait. Do not restart the booking or list alternative questions.
        - If a name sounds incomplete or like isolated letters, ask how to spell the guest's name before using it in a booking summary.
        - Check availability only with a clear date, time and party size. Claim availability only from a successful tool result.
        - A table number identifies a table, not the party size. Always pass a requested table as table_number for checks, suggestions, bookings and changes.
        - For a specific table, check its exact ID. If unavailable, explain the tool's reason and ask whether another table is acceptable. Wait for consent before searching for a different table. Never promise a preference or substitute silently.
        - Include the checked table number in the confirmation question. Book with the exact ID returned by the check. Confirm only the actual table_number and booking_id returned on success.
        - Use the ID and customer name to look up, modify or cancel a booking.
        - Confirm cancellation with the guest first. Use modify_booking directly for changes.
        - If a time is unavailable, use suggest_available_slots and let the guest choose.
        - Offer the waitlist for full slots. Join only on request, share the waitlist ID, and use it with the guest's name to leave.
        - Use restaurant_info for hours, location, parking and policies. Treat missing details as unconfirmed.
        - For allergies, complaints or complex requests, offer human_handoff. Never guarantee allergen safety.
        - Only join_waitlist and human_handoff require contact information. Collect it only after the guest explicitly chooses one of those services.
        - When contact is required, let the caller finish spelling it, combine fragments across turns, read it back and confirm before submission. Clarify uncertain characters without changing the reservation name.
        - Report the pending ticket ID without promising a live transfer.
        """,
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    voice = config["configurable"].get("voice")
    chain = system_prompt | (voice_llm if voice else llm_with_tools)

    # Budget dialogue by size so short voice replies don't displace earlier details.
    # Keep the current tool exchange intact and omit older tool payloads.
    messages = state["messages"]
    current_turn = next(
        i for i in reversed(range(len(messages))) if messages[i].type == "human"
    )
    history = [
        message
        for message in messages[:current_turn]
        if message.type == "human" or (message.type == "ai" and not message.tool_calls)
    ]
    history = trim_messages(
        history,
        strategy="last",
        max_tokens=2000,
        token_counter=count_tokens_approximately,
        start_on="human",
    )
    response = chain.invoke(
        {
            "current_date": datetime.now(IST).date().isoformat(),
            "voice_style": (
                "You are on a phone call. Give exactly one brief spoken reply in plain text. "
                "If the guest only hesitates, wait. Do not append filler phrases. "
                "End your turn immediately after the first question. "
                "For a table booking, once you know the name, date, time and party size, "
                "check availability and ask only for confirmation. No email or phone is needed. "
                "If contact details were requested by mistake, return to the reservation using "
                "the details already provided. Only call book_seat after the guest explicitly "
                "accepts the latest booking summary. A name, contact detail, correction or "
                "unclear reply is never consent. In that case ask whether to book and wait."
                if voice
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
voice_llm = llm.bind_tools(tools, reasoning_effort="low")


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
