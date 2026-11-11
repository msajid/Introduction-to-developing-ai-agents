"""Function tools, progressive exposure, tool errors, validation, and approval.

Run:  python tools_demo.py         (wrong order ID, then a refund you approve)
      python tools_demo.py 900     (a $900 refund that validation rejects)
"""
import asyncio
import sys
import warnings
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import Field
from agent_framework import Agent, FunctionInvocationContext, Message, tool
from agent_framework.openai import OpenAIChatClient

load_dotenv()  # loads OPENAI_API_KEY and OPENAI_MODEL
warnings.filterwarnings("ignore", category=FutureWarning)  # add_tools is experimental

ORDERS = {
    "48213": {"customer_id": "C-102", "status": "item_returned", "total": 129.00},
    "51007": {"customer_id": "C-215", "status": "in_transit", "total": 640.00},
}
ALLOWED_REASONS = {"damaged", "not_delivered", "wrong_item"}

SYSTEM = """You are a refund assistant for Globomantics.
Help customers with damaged or missing orders.
Always look up the order first. Load the policy tools before you decide on a refund.
Use issue_refund to pay refunds. Never invent order details.
If a tool returns an error, explain it and tell the customer what to do next."""


@tool(approval_mode="never_require")
def get_order(
    order_id: Annotated[str, Field(description="The 5-digit order ID")],
    ctx: FunctionInvocationContext,  # injected, hidden from the model
) -> str:
    """Look up one of the signed-in customer's orders."""
    customer_id = ctx.kwargs["customer_id"]  # from your app, not the model
    print(f"  [tool] get_order({order_id!r}) for {customer_id}")
    order = ORDERS.get(order_id)
    if order is None or order["customer_id"] != customer_id:
        return (f"Error: order {order_id} not found for this customer. "
                "Ask them to check the order ID.")  # recoverable error
    ctx.add_tools(issue_refund)  # gate: unlock the action tool
    return f"Order {order_id}: status={order['status']}, total=${order['total']:.2f}"


@tool(approval_mode="never_require")
def check_refund_policy(
    status: Annotated[str, Field(description="The order status")],
    total: Annotated[float, Field(description="The order total in dollars")],
) -> str:
    """Check whether an order qualifies for a refund."""
    print(f"  [tool] check_refund_policy({status!r}, {total})")
    if status in ["delivered", "item_returned"] and total < 500:
        return "Eligible: full refund after return."
    return "Not eligible. Escalate to a person."


@tool(approval_mode="never_require")
def load_policy_tools(ctx: FunctionInvocationContext) -> str:
    """Load the refund policy tools. Call this before deciding on a refund."""
    print("  [tool] load_policy_tools()")
    ctx.add_tools([check_refund_policy])  # expose more tools on demand
    return "Loaded check_refund_policy. You can call it now."


@tool(approval_mode="always_require")  # moves money, so a person approves it
def issue_refund(
    order_id: Annotated[str, Field(pattern=r"^\d{5}$")],
    amount: Annotated[float, Field(gt=0, le=500)],
    reason: Annotated[Literal["damaged", "not_delivered", "wrong_item"],
                          Field(description="Refund reason category")],
) -> str:
    """Issue a refund. Always requires human approval."""
    print(f"  [tool] issue_refund({order_id!r}, {amount}, {reason!r})")
    if reason not in ALLOWED_REASONS:  # allowlist, not blocklist
        raise ValueError("Unsupported refund reason")
    order = ORDERS.get(order_id)  # check the source of truth
    if order is None or amount > order["total"]:
        raise ValueError("Refund exceeds the order total")
    return f"Refunded ${amount:.2f} for order {order_id}"


client = OpenAIChatClient()  # reads OPENAI_API_KEY and OPENAI_MODEL
client.function_invocation_configuration.update({
    "max_iterations": 5, "max_function_calls": 10, "max_duration_seconds": 60.0,
})
agent = Agent(
    client=client,
    name="RefundAgent",
    instructions=SYSTEM,
    tools=[get_order, load_policy_tools],  # start small
)
KWARGS = {"customer_id": "C-102"}  # from your app's sign-in


def ask_supervisor(name: str, arguments) -> bool:
    """Stand-in for your approval UI: ask in the terminal."""
    return input(f"\n  Approve {name}({arguments})? [y/N] ").strip().lower() == "y"


async def ask(ticket: str) -> None:
    print(f"\nCustomer: {ticket}")
    session = agent.create_session()
    result = await agent.run(ticket, session=session, function_invocation_kwargs=KWARGS)
    while result.user_input_requests:  # the run paused for approval
        request = result.user_input_requests[0]
        approved = ask_supervisor(request.function_call.name, request.function_call.arguments)
        reply = Message(role="user", contents=[request.to_function_approval_response(approved)])
        result = await agent.run(reply, session=session, function_invocation_kwargs=KWARGS,
                                 tools=[issue_refund])  # added tools reset each run
    print(f"Agent: {result.text}")


async def main() -> None:
    if sys.argv[1:]:
        await ask(f"Please refund ${sys.argv[1]} on order 48213. It arrived damaged.")
        return
    await ask("Order 99999 arrived damaged. Can I get a refund?")  # wrong ID
    await ask("Sorry, it's order 48213. It arrived damaged.")      # happy path


if __name__ == "__main__":
    asyncio.run(main())