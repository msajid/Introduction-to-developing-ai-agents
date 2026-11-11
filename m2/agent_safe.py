"""The refund agent with validated arguments and human approval.

Run:  python agent_safe.py           (damaged-order ticket, asks you to approve)
      python agent_safe.py 900       (asks for a $900 refund, which validation rejects)
"""
import asyncio
import sys
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import Field
from agent_framework import Agent, Message, tool
from agent_framework.openai import OpenAIChatClient

load_dotenv()  # loads OPENAI_API_KEY and OPENAI_MODEL

SYSTEM = """You are a refund assistant for Globomantics.
Goal: resolve refund requests end to end.
Rules:
- Always look up the order before you decide.
- Approve only delivered orders under $500.
- Use issue_refund to pay refunds. Never invent order details.
- If the customer names an amount, pass exactly that amount; never lower it
  yourself. If issue_refund rejects it, decline and explain why.
- If no amount is named, refund the order total.
Reply to the customer in two or three friendly sentences."""

ORDERS = {"48213": {"status": "delivered", "total": 129.00}}  # mock order system
ALLOWED_REASONS = {"damaged", "not_delivered", "wrong_item"}


@tool(approval_mode="never_require")  # read-only
def get_order(order_id: Annotated[str, Field(description="The order ID")]) -> str:
    """Look up an order by its ID."""
    order = ORDERS.get(order_id)
    result = f"Order {order_id}: {order}" if order else f"Order {order_id} not found"
    print(f"\n[DEBUG] get_order({order_id}) -> {result}")  
    return result


@tool(approval_mode="always_require")
def issue_refund(
    order_id: Annotated[str, Field(pattern=r"^\d{5}$")],
    amount: Annotated[float, Field(gt=0, le=500)],
    reason: Annotated[Literal["damaged", "not_delivered", "wrong_item"],
                      Field(description="Refund reason category")],
) -> str:
    """Issue a refund. Always requires human approval."""
    if reason not in ALLOWED_REASONS:  # allowlist, not blocklist
        raise ValueError("Unsupported refund reason")
    order = ORDERS.get(order_id)  # check the source of truth
    if order is None or amount > order["total"]:
        raise ValueError("Refund exceeds the order total")
    result = f"Refunded ${amount:.2f} for order {order_id}"
    print(f"\n[DEBUG] issue_refund({order_id}, {amount}, {reason}) -> {result}")
    return result


client = OpenAIChatClient()
client.function_invocation_configuration.update({
    "max_iterations": 5, "max_function_calls": 10, "max_duration_seconds": 60.0,
})
agent = Agent(client=client, name="RefundAgent", instructions=SYSTEM,
              tools=[get_order, issue_refund])


async def ask_supervisor(name: str, arguments) -> bool:
    """Stand-in for your approval UI: ask in the terminal."""
    answer = input(f"\nApprove {name}({arguments})? [y/N] ")
    return answer.strip().lower() == "y"


async def main(ticket: str) -> None:
    session = agent.create_session()
    result = await agent.run(ticket, session=session)

    while result.user_input_requests:
        request = result.user_input_requests[0]
        call = request.function_call
        approved = await ask_supervisor(call.name, call.arguments)
        reply = Message(role="user",
                        contents=[request.to_function_approval_response(approved)])
        result = await agent.run(reply, session=session)

    print(f"\nAgent: {result.text}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ticket = f"Please refund ${sys.argv[1]} on order 48213. It arrived damaged."
    else:
        ticket = "Order 48213 arrived damaged. Can I get a refund?"
    asyncio.run(main(ticket))