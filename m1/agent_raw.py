"""A refund agent in plain Python, using the OpenAI Responses API.

Run:  python agent_raw.py
"""
import json
import os
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()  # loads OPENAI_API_KEY and OPENAI_MODEL from .env

# 1. Model and parameters
client = OpenAI()  # reads OPENAI_API_KEY
MODEL = os.environ["OPENAI_MODEL"]

# 2. System instructions
SYSTEM = """You are a refund assistant for Globomantics.
Goal: resolve refund requests end to end.
Rules:
- Always look up the order before you decide.
- Approve only delivered orders under $500.
- Never invent order details.
Finish with a decision, a short reason, and a reply to the customer."""


# 3. Structured output
class RefundDecision(BaseModel):
    decision: Literal["approve", "deny", "escalate"]
    reason: str
    reply: str


# 4. A tool the agent can call
def get_order(order_id: str) -> dict:
    """Look up an order (mock data for the demo)."""
    return {"id": order_id, "status": "delivered", "total": 129.0}


TOOLS = [{
    "type": "function",
    "name": "get_order",
    "description": "Look up an order by its ID",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    "strict": True,
}]


# 5. The execution loop
def run_agent(ticket: str, max_steps: int = 5) -> RefundDecision:
    items = [{"role": "user", "content": ticket}]
    for step in range(1, max_steps + 1):
        response = client.responses.parse(
            model=MODEL, instructions=SYSTEM, input=items,
            tools=TOOLS, text_format=RefundDecision, max_output_tokens=800,
        )
        items += response.output  # keep the model's turn in the history
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            print(f"[step {step}] model answered")
            return response.output_parsed  # a validated RefundDecision
        for call in calls:
            args = json.loads(call.arguments)
            print(f"[step {step}] model called {call.name}({args})")
            result = get_order(**args)
            print(f"[step {step}] tool returned {result}")
            items.append({"type": "function_call_output",
                          "call_id": call.call_id, "output": json.dumps(result)})
    raise RuntimeError("Step limit reached")


if __name__ == "__main__":
    decision = run_agent("Order 48213 arrived damaged. Can I get a refund?")
    print(decision.model_dump_json(indent=2))