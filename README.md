# Self-Correcting Agent Demo

This repository demonstrates a simple self‑correcting agent built with **LangGraph** and **LangChain 1.x**.  
The agent executes a user‑supplied task, verifies the result with an LLM judge, and retries on failure up to a maximum number of attempts.

## Features

- **Typed state** (`AgentState`) with fields: `task`, `result`, `attempts`, `status`, `error`, `max_attempts`.
- **Three nodes**:
  - `execute_task` – runs the task via an unreliable tool.
  - `verify_result` – uses an LLM to judge success.
  - `handle_error` – increments attempts and prepares for a retry.
- **Retry loop**: `START → execute_task → verify_result → (success → END, failed & attempts<max → handle_error → execute_task, max_attempts → END)`.
- **Unreliable tool** – fails ~30 % of the time to demonstrate retry logic.
- **CLI** – run the agent from the command line, passing a task description and optional maximum attempts.

## Prerequisites

- Python 3.10+
- An OpenAI API key (or any provider supported by `langchain-openai`).

## Installation

```bash
git clone https://github.com/your-username/self-correcting-agent.git
cd self-correcting-agent
python -m venv .venv
source .venv/bin/activate   # On Windows use `.venv\Scripts\activate`
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root with your API key:

```
OPENAI_API_KEY=your_api_key_here
```

You can copy the example file:

```bash
cp .env.example .env
```

## Usage

Run the agent with a task description:

```bash
python main.py "Compute 2 + 2"
```

Optional arguments:

- `--max_attempts N` – maximum number of retries (default: 3).

Example:

```bash
python main.py "Compute 2 + 2" --max_attempts 5
```

The CLI will output the number of attempts, final status, and the result (if any).

## Running Tests

The test suite uses `pytest` and mocks the LLM to avoid external calls.

```bash
pytest
```

## Project Structure

```
.
├── agent.py          # Graph definition and tool
├── main.py           # CLI entry point
├── README.md
├── requirements.txt
├── .env.example
└── tests/
    └── test_agent.py
```

## Extending the Agent

- Replace `unreliable_tool` with any function or LangChain tool.
- Swap the LLM in `verify_result` for a different provider.
- Add more nodes or modify the graph to suit your workflow.

Enjoy experimenting with self‑correcting agents!
