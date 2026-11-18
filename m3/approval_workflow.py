"""Route large refunds to a supervisor with a workflow.

The agent proposes a refund. Your code decides whether a person must approve it.
Small refunds go through automatically. Larger ones pause the workflow until a
supervisor approves, edits, or rejects them.

Run:  python approval_workflow.py
"""

import asyncio
import json
import warnings
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import Never

from agent_framework import (
    Agent,
    Executor,
    WorkflowBuilder,
    WorkflowContext,
    handler,
    response_handler,
    tool,
)
from agent_framework.openai import OpenAIChatClient

load_dotenv()
warnings.filterwarnings("ignore", message=".*experimental.*")

# Mock data: two orders for customer C102.
ORDERS = {
    "48213": {"customer_id": "C102", "status": "delivered", "total": 129.00},
    "50190": {"customer_id": "C102", "status": "delivered", "total": 34.50},
}
AUTO_APPROVE_LIMIT = 50.00  # refunds above this need a supervisor


class RefundProposal(BaseModel):
    """What the agent proposes. Structured output, so code can check it."""

    order_id: str
    amount: float = Field(description="Refund amount in dollars, never more than the order total.")
    reason: Literal["damaged", "not_delivered", "wrong_item"]
    summary: str = Field(description="One sentence for the supervisor.")

@dataclass
class ApprovalRequest:
    """What the supervisor sees."""

    proposal: RefundProposal

@dataclass
class SupervisorDecision:
    """What the supervisor sends back: more than yes or no."""

    action: Literal["approve", "reject"]
    amount: float | None = None  # set when the supervisor edits the amount
    note: str = ""



@tool
def get_order(order_id: str) -> str:
    """Look up an order by its five-digit ID."""
    order = ORDERS.get(order_id)
    return json.dumps(order) if order else f"Error: order {order_id} not found. Ask the customer to check the ID."


def issue_refund(order_id: str, amount: float, approved_by: str) -> str:
    # In a real app, this calls your payments system.
    return f"Refunded ${amount:.2f} for order {order_id} ({approved_by})."

refund_agent = Agent(
    client=OpenAIChatClient(),
    name="RefundAgent",
    instructions=(
        "You review refund tickets for an online store. Look up the order first, "
        "then propose a refund. Never propose more than the order total."
    ),
    tools=[get_order],
)

class ProposeRefund(Executor):
    """Step 1: the agent reads the ticket and proposes a refund."""

    @handler
    async def propose(self, ticket: str, ctx: WorkflowContext[RefundProposal]) -> None:
        result = await refund_agent.run(ticket, options={"response_format": RefundProposal})
        await ctx.send_message(result.value)


class RefundGate(Executor):
    """Step 2: code, not the model, decides whether a person must approve."""

    @handler
    async def check(self, proposal: RefundProposal, ctx: WorkflowContext[Never, str]) -> None:
        if proposal.amount <= AUTO_APPROVE_LIMIT:
            await ctx.yield_output(issue_refund(proposal.order_id, proposal.amount, "auto-approved"))
        else:
            # Pause the workflow and ask a person.
            await ctx.request_info(ApprovalRequest(proposal), SupervisorDecision)

    @response_handler
    async def on_decision(
        self,
        request: ApprovalRequest,
        decision: SupervisorDecision,
        ctx: WorkflowContext[Never, str],
    ) -> None:
        p = request.proposal
        if decision.action == "reject":
            await ctx.yield_output(f"Refund for order {p.order_id} rejected: {decision.note}")
            return
        amount = decision.amount if decision.amount is not None else p.amount
        await ctx.yield_output(issue_refund(p.order_id, amount, "approved by supervisor"))


def build_workflow():
    propose = ProposeRefund(id="propose_refund")
    gate = RefundGate(id="refund_gate")
    return WorkflowBuilder(start_executor=propose).add_edge(propose, gate).build()


def ask_supervisor(request: ApprovalRequest) -> SupervisorDecision:
    """Stands in for your approval UI."""
    p = request.proposal
    print(f"\n[approval needed] ${p.amount:.2f} refund for order {p.order_id} ({p.reason})")
    print(f"  {p.summary}")
    choice = input("  approve, edit, or reject? ").strip().lower()
    if choice.startswith("e"):
        return SupervisorDecision("approve", amount=float(input("  new amount: $")))
    if choice.startswith("a"):
        return SupervisorDecision("approve")
    return SupervisorDecision("reject", note=input("  reason: "))


async def handle(ticket: str) -> None:
    print(f"\nCustomer: {ticket}")
    workflow = build_workflow()
    result = await workflow.run(ticket)
    # While the workflow is paused, collect answers and resume it.
    while requests := result.get_request_info_events():
        answers = {r.request_id: ask_supervisor(r.data) for r in requests}
        result = await workflow.run(responses=answers)
    for output in result.get_outputs():
        print(f"Result: {output}")


async def main() -> None:
    await handle("Order 50190 arrived with a cracked screen protector. Can I get a refund?")
    await handle("Order 48213 arrived damaged. I'd like a full refund, please.")


if __name__ == "__main__":
    asyncio.run(main())