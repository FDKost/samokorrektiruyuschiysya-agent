import pytest
from langchain.tools import Tool
from agent import build_agent_graph, AgentState
from langchain_openai import ChatOpenAI

class DummyResponse:
    def __init__(self, content):
        self.content = content

def dummy_invoke(self, *args, **kwargs):
    return DummyResponse("success")

@pytest.fixture
def dummy_llm(monkeypatch):
    monkeypatch.setattr(ChatOpenAI, "invoke", dummy_invoke)

def make_failing_tool(fail_times: int):
    counter = {"count": 0}

    def tool(task: str) -> str:
        if counter["count"] < fail_times:
            counter["count"] += 1
            raise ValueError("Simulated failure")
        return f"Answer to {task}"

    return tool

def test_success_on_first_try(dummy_llm):
    tool = Tool(
        name="always_success",
        func=lambda task: f"Answer to {task}",
        description="Always succeeds.",
    )
    graph = build_agent_graph(tool, max_attempts=3)
    initial_state = {
        "task": "2+2",
        "result": "",
        "attempts": 0,
        "status": "start",
        "error": "",
        "max_attempts": 3,
    }
    final_state = graph.invoke(initial_state)
    assert final_state["attempts"] == 0
    assert final_state["status"] == "success"
    assert "Answer" in final_state["result"]

def test_retry_and_success(dummy_llm):
    tool = Tool(
        name="fail_twice_then_succeed",
        func=make_failing_tool(2),
        description="Fails twice then succeeds.",
    )
    graph = build_agent_graph(tool, max_attempts=5)
    initial_state = {
        "task": "2+2",
        "result": "",
        "attempts": 0,
        "status": "start",
        "error": "",
        "max_attempts": 5,
    }
    final_state = graph.invoke(initial_state)
    assert final_state["attempts"] == 2
    assert final_state["status"] == "success"
    assert "Answer" in final_state["result"]

def test_max_attempts_reached(dummy_llm):
    tool = Tool(
        name="always_fail",
        func=lambda task: (_ for _ in ()).throw(ValueError("Always fails")),
        description="Always fails.",
    )
    graph = build_agent_graph(tool, max_attempts=3)
    initial_state = {
        "task": "2+2",
        "result": "",
        "attempts": 0,
        "status": "start",
        "error": "",
        "max_attempts": 3,
    }
    final_state = graph.invoke(initial_state)
    assert final_state["attempts"] == 3
    assert final_state["status"] == "max_attempts_reached"
    assert final_state["result"] == ""
