from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
import random

class AgentState(TypedDict):
    task: str
    result: str
    attempts: int
    status: str
    error: str
    max_attempts: int

def unreliable_tool(task: str) -> str:
    """
    A tool that simulates a 30% chance of failure.
    On success, it uses an LLM to compute the answer.
    """
    if random.random() < 0.3:
        raise ValueError("Unreliable tool failed")
    llm = ChatOpenAI()
    prompt = f"Compute the answer to the following task: {task}"
    response = llm.invoke({"input": prompt})
    return response.content.strip()

def build_agent_graph(tool: Tool, max_attempts: int) -> StateGraph:
    """
    Builds a LangGraph that executes a task using the provided tool,
    verifies the result with an LLM judge, and retries on failure.
    """
    llm = ChatOpenAI()

    def execute_task(state: AgentState) -> AgentState:
        try:
            result = tool.run(state["task"])
            state["result"] = result
            state["error"] = ""
            state["status"] = "executed"
        except Exception as e:
            state["result"] = ""
            state["error"] = str(e)
            state["status"] = "failed"
        return state

    def verify_result(state: AgentState) -> AgentState:
        if state["status"] != "executed":
            return state
        prompt = (
            f"Task: {state['task']}\n"
            f"Result: {state['result']}\n"
            "Is the result correct? Respond with 'success' or 'failed'."
        )
        try:
            response = llm.invoke({"input": prompt})
            verdict = response.content.strip().lower()
            if verdict.startswith("success"):
                state["status"] = "success"
            else:
                state["status"] = "failed"
        except Exception as e:
            state["error"] = str(e)
            state["status"] = "failed"
        return state

    def handle_error(state: AgentState) -> AgentState:
        state["attempts"] += 1
        if state["attempts"] >= max_attempts:
            state["status"] = "max_attempts_reached"
        else:
            state["status"] = "retrying"
        return state

    def condition_fn(state: AgentState):
        if state["status"] == "success":
            return "END"
        if state["status"] == "failed" and state["attempts"] < max_attempts:
            return "handle_error"
        return "END"

    builder = StateGraph(AgentState)
    builder.add_node("execute_task", execute_task)
    builder.add_node("verify_result", verify_result)
    builder.add_node("handle_error", handle_error)

    builder.set_entry_point("execute_task")
    builder.add_conditional_edges(
        "verify_result",
        condition_fn,
        {"handle_error": "handle_error", "END": END},
    )
    builder.add_edge("handle_error", "execute_task")

    return builder.compile()
