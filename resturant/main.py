from datetime import datetime
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_groq import ChatGroq

from tools import check_seat_availablity, book_seat
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
load_dotenv()


current_date = datetime.now().strftime("%Y-%m-%d")


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
graph = StateGraph(MessagesState)


def agent_node(state: MessagesState):

    system_prompt = ChatPromptTemplate.from_messages([
        ("system", """
        You are a restaurant receptionist.
        Today's date is {current_date}.

        Use the available tools when necessary.

        - Never request a reservation for a past date.
        - If the year is unspecified, use the next upcoming
        occurrence of the requested date.
        - Use YYYY-MM-DD format for dates.
        - Use HH:MM format for time.
        - Ask for missing booking details.
        """),
        MessagesPlaceholder(variable_name="messages")
    ])

    chain = system_prompt | llm_with_tools

    response = chain.invoke({
        "current_date": datetime.now().strftime("%Y-%m-%d"),
        "messages": state["messages"]
    })

    return {"messages": [response]}


def check_menu():
    pass


tools = [check_seat_availablity, book_seat]
llm_with_tools = llm.bind_tools(tools)


def orchastrator():
    pass


def main():
    user_input = input("user: ")


graph = StateGraph(MessagesState)

# Create tool node
tool_node = ToolNode(tools)

# Register nodes
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

# Define edges
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")

# Compile graph
memory = InMemorySaver()
app = graph.compile(checkpointer=memory)
config = {"configurable": {"thread_id": "1"}}

while True:
    user = input("User: ")
    result = app.invoke({
        "messages": [
            ("user", user)
        ]
    }, config=config)

    print(result["messages"][-1].content)
