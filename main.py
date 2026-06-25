import argparse
import os
from dotenv import load_dotenv
from langchain.tools import Tool
from agent import unreliable_tool, build_agent_graph

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Self-correcting agent demo.")
    parser.add_argument("task", type=str, help="Task description to execute.")
    parser.add_argument(
        "--max_attempts",
        type=int,
        default=3,
        help="Maximum number of attempts before giving up.",
    )
    args = parser.parse_args()

    tool = Tool(
        name="unreliable_tool",
        func=unreliable_tool,
        description="Computes the answer to a task but may fail 30% of the time.",
    )

    graph = build_agent_graph(tool, args.max_attempts)

    initial_state = {
        "task": args.task,
        "result": "",
        "attempts": 0,
        "status": "start",
        "error": "",
        "max_attempts": args.max_attempts,
    }

    final_state = graph.invoke(initial_state)

    print("\n=== Final Result ===")
    print(f"Attempts: {final_state['attempts']}")
    print(f"Status: {final_state['status']}")
    if final_state["result"]:
        print(f"Result: {final_state['result']}")
    if final_state["error"]:
        print(f"Error: {final_state['error']}")

if __name__ == "__main__":
    main()
