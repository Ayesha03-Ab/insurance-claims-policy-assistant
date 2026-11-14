"""
Structured-data tools. Each function answers one kind of question from the
database and returns a plain dict/list, so the router (LangGraph) or an MCP
server can call it later without changes.

Rule: facts come from the database, never from the LLM.
"""
from datetime import date
from .config import PROBLEM_VERIFICATION
from .db import get_connection


def _clean_id(value: str) -> str:
    return str(value).strip().upper()


def _one(sql: str, params: tuple = ()) -> dict | None:
    with get_connection() as con:
        row = con.execute(sql, params).fetchone()
    return dict(row) if row else None


def _all(sql: str, params: tuple = ()) -> list[dict]:
    with get_connection() as con:
        return [dict(r) for r in con.execute(sql, params).fetchall()]


# --------------------------------------------------------------------- lookups
def get_claim(claim_id: str) -> dict:
    claim = _one("SELECT * FROM claims WHERE claim_id = ?", (_clean_id(claim_id),))
    return claim or {"error": f"Claim {claim_id} not found"}


def get_policy(policy_id: str) -> dict:
    policy = _one("SELECT * FROM policies WHERE policy_id = ?", (_clean_id(policy_id),))
    return policy or {"error": f"Policy {policy_id} not found"}


def get_customer(customer_id: str) -> dict:
    cust = _one("SELECT * FROM customers WHERE customer_id = ?", (_clean_id(customer_id),))
    return cust or {"error": f"Customer {customer_id} not found"}


def get_hospital(hospital_id: str | None) -> dict:
    if not hospital_id:
        return {"info": "No hospital linked to this claim (e.g. motor or travel claim)"}
    hosp = _one("SELECT * FROM hospitals WHERE hospital_id = ?", (_clean_id(hospital_id),))
    return hosp or {"error": f"Hospital {hospital_id} not found"}


def get_claim_documents(claim_id: str) -> dict:
    """All documents for a claim, plus the ones that need attention."""
    docs = _all(
        "SELECT document_type, upload_status, verification_status, file_type "
        "FROM claim_documents WHERE claim_id = ?", (_clean_id(claim_id),))
    if not docs:
        return {"claim_id": _clean_id(claim_id), "documents": [], "problem_documents": [],
                "info": "No document records found for this claim"}
    problems = [d for d in docs
                if d["upload_status"] == "Missing"
                or d["verification_status"] in PROBLEM_VERIFICATION]
    return {"claim_id": _clean_id(claim_id), "documents": docs, "problem_documents": problems}


def get_customer_interactions(customer_id: str | None = None, claim_id: str | None = None,
                              limit: int = 10) -> dict:
    """Recent interactions for a customer or for a specific claim."""
    if claim_id:
        rows = _all("SELECT * FROM customer_interactions WHERE claim_id = ? "
                    "ORDER BY interaction_date DESC LIMIT ?", (_clean_id(claim_id), limit))
    elif customer_id:
        rows = _all("SELECT * FROM customer_interactions WHERE customer_id = ? "
                    "ORDER BY interaction_date DESC LIMIT ?", (_clean_id(customer_id), limit))
    else:
        return {"error": "Provide a customer_id or a claim_id"}
    return {"interactions": rows, "count": len(rows),
            **({} if rows else {"info": "No interactions recorded"})}


# ------------------------------------------------------------------ statistics
_GROUPABLE = {"claim_status": "c.claim_status",
              "policy_type": "c.policy_type",
              "rejection_reason": "c.rejection_or_adjustment_reason",
              "product_name": "p.product_name"}


def claim_stats(group_by: str = "claim_status", policy_type: str | None = None,
                claim_status: str | None = None) -> dict:
    """Counts of claims grouped by one allowed column. Column names are
    checked against an allow-list, so no user text ever reaches the SQL."""
    if group_by not in _GROUPABLE:
        return {"error": f"group_by must be one of {list(_GROUPABLE)}"}
    sql = (f"SELECT {_GROUPABLE[group_by]} AS {group_by}, COUNT(*) AS claims, "
           "SUM(c.claim_amount) AS total_claimed, SUM(c.approved_amount) AS total_approved, "
           "ROUND(AVG(c.claim_amount)) AS avg_claimed "
           "FROM claims c JOIN policies p ON c.policy_id = p.policy_id WHERE 1=1")
    params: list = []
    if policy_type:
        sql += " AND c.policy_type = ?"; params.append(policy_type)
    if claim_status:
        sql += " AND c.claim_status = ?"; params.append(claim_status)
    sql += f" GROUP BY {_GROUPABLE[group_by]} ORDER BY claims DESC"
    return {"group_by": group_by, "rows": _all(sql, tuple(params))}


def top_claims(n: int = 5, claim_status: str | None = None,
               policy_type: str | None = None) -> dict:
    """Highest-value claims, optionally filtered."""
    n = max(1, min(int(n), 20))
    sql = ("SELECT claim_id, policy_type, claim_status, claim_amount, approved_amount, "
           "diagnosis_or_loss_type FROM claims WHERE 1=1")
    params: list = []
    if claim_status:
        sql += " AND claim_status = ?"; params.append(claim_status)
    if policy_type:
        sql += " AND policy_type = ?"; params.append(policy_type)
    sql += " ORDER BY claim_amount DESC LIMIT ?"; params.append(n)
    return {"rows": _all(sql, tuple(params))}


def get_customer_claims(customer_id: str, limit: int = 10) -> dict:
    rows = _all("SELECT claim_id, policy_id, policy_type, claim_date, claim_status, claim_amount "
                "FROM claims WHERE customer_id = ? ORDER BY claim_date DESC LIMIT ?",
                (_clean_id(customer_id), limit))
    return {"claims": rows, "count": len(rows)}


def get_customer_policies(customer_id: str) -> dict:
    rows = _all("SELECT policy_id, product_name, policy_type, policy_status, sum_insured, "
                "policy_start_date, policy_end_date FROM policies WHERE customer_id = ?",
                (_clean_id(customer_id),))
    return {"policies": rows, "count": len(rows)}


# ------------------------------------------------------------------- hospitals
def find_hospitals(city: str | None = None, specialty: str | None = None,
                   network_status: str | None = None, limit: int = 10) -> dict:
    sql, params = "SELECT * FROM hospitals WHERE 1=1", []
    for col, val in (("city", city), ("specialty", specialty), ("network_status", network_status)):
        if val:
            sql += f" AND {col} = ?"; params.append(val)       # col comes from this fixed tuple
    total = _one(sql.replace("SELECT *", "SELECT COUNT(*) AS n"), tuple(params))["n"]
    rows = _all(sql + " LIMIT ?", tuple(params) + (limit,))
    return {"total_matches": total, "shown": len(rows), "hospitals": rows}


def hospital_stats() -> dict:
    return {"by_network_status": _all(
        "SELECT network_status, COUNT(*) AS hospitals FROM hospitals GROUP BY network_status")}


def known_values() -> dict:
    """Lookup lists used by the router to recognise cities, specialties, products."""
    return {
        "cities": [r["city"] for r in _all("SELECT DISTINCT city FROM hospitals")],
        "specialties": [r["specialty"] for r in _all("SELECT DISTINCT specialty FROM hospitals")],
        "products": [r["product_name"] for r in _all("SELECT DISTINCT product_name FROM policies")],
        "statuses": [r["claim_status"] for r in _all("SELECT DISTINCT claim_status FROM claims")],
    }


# ------------------------------------------------------- combined claim context
MEDICAL_DOCS = {"Prescription", "Discharge Summary", "Diagnostic Report", "Hospital Bill"}


def _to_date(s: str) -> date:
    return date.fromisoformat(s)


def _data_flags(claim: dict, policy: dict, docs: dict) -> list[str]:
    """Factual observations the assistant should surface instead of hiding.
    The dataset is synthetic, so conflicts are common; we report, not decide."""
    flags = []
    cd, start, end = (_to_date(claim["claim_date"]), _to_date(policy["policy_start_date"]),
                      _to_date(policy["policy_end_date"]))
    if cd < start or cd > end:
        flags.append(f"Claim date {cd} is outside the policy period {start} to {end}.")
    else:
        days_in = (cd - start).days
        if days_in < policy["waiting_period_days"]:
            flags.append(f"Claim was filed {days_in} days after policy start, inside the "
                         f"{policy['waiting_period_days']}-day waiting period.")
    if policy["policy_status"] != "Active":
        flags.append(f"Policy status is {policy['policy_status']}.")
    if claim["claim_status"] == "Pending Documents" and not docs["problem_documents"]:
        flags.append("Claim is 'Pending Documents' but no document is missing, pending or rejected.")
    if claim["policy_type"] == "Motor" and any(
            d["document_type"] in MEDICAL_DOCS for d in docs["documents"]):
        flags.append("Motor claim has medical-type documents attached.")
    if claim["manual_review_flag"] == 1:
        flags.append("Claim is flagged for manual review.")
    if claim["fraud_risk_score"] >= 0.7:
        flags.append(f"High fraud risk score ({claim['fraud_risk_score']}).")
    return flags


def get_claim_context(claim_id: str) -> dict:
    """Everything the 'Analyze claim X' question needs from the database.
    `product_name` is returned so the RAG step can search only that policy."""
    claim = get_claim(claim_id)
    if "error" in claim:
        return claim
    policy = get_policy(claim["policy_id"])
    docs = get_claim_documents(claim["claim_id"])
    return {
        "claim": claim,
        "policy": policy,
        "customer": get_customer(claim["customer_id"]),
        "hospital": get_hospital(claim["hospital_id"]),
        "documents": docs,
        "interactions": get_customer_interactions(claim_id=claim["claim_id"], limit=5),
        "data_flags": _data_flags(claim, policy, docs),
        "product_name": policy.get("product_name"),
    }
