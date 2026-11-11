"""The orders MCP server.

Started for you over stdio by mcp_demo_all.py and mcp_demo_progressive.py.
Run `python mcp_server.py http` to serve it over streamable HTTP instead.
"""
import sys
from typing import Annotated, Literal

from pydantic import Field
from mcp.server.mcpserver import MCPServer

server = MCPServer(" -orders", version="1.0.0")

ORDERS = {
    "48213": {"customer_id": "C-102", "status": "item_returned", "total": 129.00},
    "51007": {"customer_id": "C-215", "status": "in_transit", "total": 640.00},
}
ALLOWED_REASONS = {"damaged", "not_delivered", "wrong_item"}


@server.tool()
def get_order(order_id: str) -> dict:
    """Look up a   order by its ID."""
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": f"Order {order_id} not found. Ask the customer to check the order ID."}
    return {"order_id": order_id, **order}


@server.tool()
def list_orders(customer_id: str) -> list[dict]:
    """List a customer's orders."""
    return [{"order_id": oid, **o} for oid, o in ORDERS.items() if o["customer_id"] == customer_id]


@server.tool()
def check_refund_policy(status: str, total: float) -> str:
    """Check whether an order qualifies for a refund."""
    if status in ["delivered", "item_returned"] and total < 500:
        return "Eligible: full refund after return."
    return "Not eligible. Escalate to a person."


@server.tool()
def issue_refund(
    order_id: Annotated[str, Field(pattern=r"^\d{5}$")],
    amount: Annotated[float, Field(gt=0, le=500)],
    reason: Annotated[Literal["damaged", "not_delivered", "wrong_item"],
                              Field(description="Refund reason category")],
) -> str:
    """Issue a refund. Moves money."""
    if reason not in ALLOWED_REASONS:
        raise ValueError("Unsupported refund reason")
    order = ORDERS.get(order_id)
    if order is None or amount > order["total"]:
        raise ValueError("Refund exceeds the order total")
    return f"Refunded ${amount:.2f} for order {order_id}"


@server.tool()
def cancel_order(order_id: str) -> str:
    """Cancel an order."""
    return f"Order {order_id} cancelled."


if __name__ == "__main__":
    if sys.argv[1:] == ["http"]:
        server.run(transport="streamable-http", host="127.0.0.1", port=8000)
    else:
        server.run(transport="stdio")
  