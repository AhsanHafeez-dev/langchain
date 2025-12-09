# 1. Imports and Setup
from langchain_core.tools import tool
from dotenv import load_dotenv
load_dotenv()
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from typing import TypedDict, List
from typing_extensions import Annotated # <--- ADD THIS
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END,START
from langgraph.prebuilt import ToolNode,tools_condition

# 2. Define State (CORRECTED)
class AgentState(TypedDict):
    # Explicitly use the add_messages reducer to ensure full history is preserved
    messages: Annotated[List[BaseMessage], add_messages]

# 3. Define Tool
@tool
def get_current_weather(location: str) -> str:
    """Returns the current weather in a given location."""
    # Replace this with a real API call
    print(f"tool is being called with arguemnt {location} ")
    if "Boston" in location:
        return "It's sunny and 75°F in Boston."
    else:
        return f"Weather data for {location} is not 76F."

tools = [get_current_weather]

# 4. Initialize LLM and Bind Tools
# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash") # Use a supported model
llm= ChatAnthropic(model_name='claude-3-5-haiku-latest')
llm_with_tools = llm.bind_tools(tools)

def chat_node(state:AgentState):
    """ LLM Node that might answer or request a tool call"""
    messages = state['messages']
    response  = llm_with_tools.invoke(messages)
    return {'messages':[response]}

tool_node  = ToolNode(tools)

graph = StateGraph(AgentState)
graph.add_node('chat_node',chat_node)
graph.add_node('tools',tool_node)

graph.add_edge(START,'chat_node')
graph.add_conditional_edges("chat_node",tools_condition)

chat=graph.compile()

response = chat.invoke({"messages":[HumanMessage(content="what is the weather of lahore")]})
print(response)