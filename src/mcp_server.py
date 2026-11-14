"""
OPTIONAL (advanced): the same tools exposed through MCP, so any MCP client
(Claude Desktop, an MCP-aware agent, ...) can call them.

    python -m src.mcp_server            # stdio transport
"""
try:                                       # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
except ImportError:                        # mcp 2.x renamed the class
    from mcp.server.mcpserver import MCPServer as _Server
from . import tools
from .bootstrap import ensure_ready
from .rag.retriever import retrieve

mcp = _Server("insurance-assistant")


@mcp.tool()
def get_claim_status(claim_id: str) -> dict:
    """Return the full claim record (status, amounts, reason) for a claim ID like CLM300210."""
    return tools.get_claim(claim_id)


@mcp.tool()
def get_policy_details(policy_id: str) -> dict:
    """Return policy details (product, sum insured, co-pay, waiting period) for an ID like POL200000."""
    return tools.get_policy(policy_id)


@mcp.tool()
def get_claim_documents(claim_id: str) -> dict:
    """List a claim's documents and which are missing, pending or rejected."""
    return tools.get_claim_documents(claim_id)


@mcp.tool()
def analyze_claim(claim_id: str) -> dict:
    """Claim + policy + customer + hospital + documents + interactions + data observations in one call."""
    return tools.get_claim_context(claim_id)


@mcp.tool()
def check_hospital_network(hospital_id: str) -> dict:
    """Return hospital details including network status for an ID like HOSP1009."""
    return tools.get_hospital(hospital_id)


@mcp.tool()
def get_customer_interactions(customer_id: str, limit: int = 10) -> dict:
    """Recent support interactions for a customer ID like CUST132435."""
    return tools.get_customer_interactions(customer_id=customer_id, limit=limit)


@mcp.tool()
def claim_statistics(group_by: str = "claim_status") -> dict:
    """Claim counts and amounts grouped by claim_status, policy_type, rejection_reason or product_name."""
    return tools.claim_stats(group_by)


@mcp.tool()
def search_policy_documents(query: str, product_name: str | None = None) -> list[dict]:
    """Hybrid search + rerank over the policy documents; optionally limited to one product."""
    r = retrieve(query, product_name)
    return [{"citation": c.citation, "text": c.text, "relevance": round(s, 3)} for c, s in r.results]


if __name__ == "__main__":
    ensure_ready()
    mcp.run()
