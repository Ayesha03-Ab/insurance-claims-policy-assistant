"""
Deterministic (template) answers built only from tool results and retrieved
passages. Used when no LLM is configured, and as a safe fallback if the LLM
call fails. Also formats the CONTEXT block that is given to the LLM.
"""
import json
from . import router as R


def inr(x) -> str:
    try:
        return f"₹{int(x):,}"
    except (TypeError, ValueError):
        return str(x)


def body(chunk_text: str) -> str:
    """Passage text without the 'Product - Section' title line."""
    return chunk_text.split("\n", 1)[1].strip() if "\n" in chunk_text else chunk_text


def policy_lines(retrievals: list[dict], limit: int = 6) -> list[str]:
    seen, out = set(), []
    for r in retrievals:
        for c in r["chunks"]:
            if c["chunk_id"] in seen:
                continue
            seen.add(c["chunk_id"])
            out.append(f"- [{c['citation']}] {' '.join(body(c['text']).split())}")
    return out[:limit]


# ----------------------------------------------------------------- per route
def _claim_lookup(d):
    c = d["claim"]
    lines = [f"Claim {c['claim_id']} status: {c['claim_status']}.",
             f"- Type: {c['policy_type']} | Diagnosis/loss: {c['diagnosis_or_loss_type']}",
             f"- Claim date: {c['claim_date']} | Policy: {c['policy_id']} | Customer: {c['customer_id']}",
             f"- Claimed: {inr(c['claim_amount'])} | Approved: {inr(c['approved_amount'])}"]
    if c.get("rejection_or_adjustment_reason"):
        lines.append(f"- Reason recorded: {c['rejection_or_adjustment_reason']}")
    if c.get("hospital_id"):
        lines.append(f"- Hospital: {c['hospital_id']}")
    lines.append(f"- Fraud risk score: {c['fraud_risk_score']} | Manual review: {'Yes' if c['manual_review_flag'] else 'No'}")
    return "\n".join(lines)


def _docs_lines(docs: dict) -> list[str]:
    if not docs["documents"]:
        return ["- No document records found for this claim."]
    lines = []
    for p in docs["problem_documents"]:
        why = "not uploaded" if p["upload_status"] == "Missing" else f"verification {p['verification_status'].lower()}"
        lines.append(f"- {p['document_type']}: {why}")
    ok = [x["document_type"] for x in docs["documents"] if x not in docs["problem_documents"]]
    if not lines:
        lines.append("- No missing, pending or rejected documents.")
    if ok:
        lines.append(f"- Uploaded and verified: {', '.join(ok)}")
    return lines


def _claim_documents(d):
    docs = d["documents"]
    head = (f"Claim {docs['claim_id']}: {len(docs['problem_documents'])} of {len(docs['documents'])} "
            "documents need attention." if docs["documents"] else f"Claim {docs['claim_id']}: no document records found.")
    return "\n".join([head, *_docs_lines(docs)]) if docs["documents"] else head


def _claim_analysis(d, retrievals):
    c, p = d["claim"], d["policy"]
    out = [f"Analysis of claim {c['claim_id']}",
           f"- Status: {c['claim_status']} | {c['policy_type']} claim for {c['diagnosis_or_loss_type']}, "
           f"claimed {inr(c['claim_amount'])}, approved {inr(c['approved_amount'])}.",
           f"- Policy {p['policy_id']}: {p['product_name']} ({p['policy_status']}), sum insured {inr(p['sum_insured'])}, "
           f"co-pay {p['co_pay_pct']}%, deductible {inr(p['deductible'])}, waiting period {p['waiting_period_days']} days."]
    if c.get("rejection_or_adjustment_reason"):
        out.append(f"- Reason recorded: {c['rejection_or_adjustment_reason']}")
    h = d["hospital"]
    if "hospital_id" in h:
        out.append(f"- Hospital: {h['hospital_name']} ({h['city']}), {h['network_status']}.")
    out += ["", "Documents:", *_docs_lines(d["documents"])]
    pl = policy_lines(retrievals)
    out += ["", "Relevant policy rules:" if pl else "No relevant policy passages were found.", *pl]
    if d["data_flags"]:
        out += ["", "Data observations:", *[f"- {f}" for f in d["data_flags"]]]
    out += ["", "This is a data summary, not a claim decision; a final decision depends on complete assessment."]
    return "\n".join(out)


def _policy_lookup(d):
    p = d["policy"]
    return "\n".join([f"Policy {p['policy_id']}: {p['product_name']} ({p['policy_type']}), status {p['policy_status']}.",
                      f"- Customer: {p['customer_id']} | Period: {p['policy_start_date']} to {p['policy_end_date']}",
                      f"- Sum insured: {inr(p['sum_insured'])} | Annual premium: {inr(p['annual_premium'])}",
                      f"- Co-pay: {p['co_pay_pct']}% | Deductible: {inr(p['deductible'])} | Waiting period: {p['waiting_period_days']} days"])


def _customer_lookup(d):
    c = d["customer"]
    out = [f"Customer {c['customer_id']} ({c.get('customer_name', '')}), {c['city']}, {c['state']}.",
           f"- Age {c['age']}, KYC {c['kyc_status']}, risk segment {c['risk_segment']}, customer since {c['customer_since']}",
           f"- Policies: {d['policies']['count']} | Claims on record: {d['claims']['count']} (latest shown)"]
    for cl in d["claims"]["claims"][:5]:
        out.append(f"  - {cl['claim_id']} {cl['claim_date']} {cl['claim_status']} {inr(cl['claim_amount'])}")
    ints = d["interactions"]["interactions"]
    out.append(f"- Recent interactions: {len(ints)}" if ints else "- No interactions recorded.")
    for i in ints[:5]:
        out.append(f"  - {i['interaction_date']} {i['channel']}: {i['intent']} ({i['sentiment']}, {i['resolution_status']})")
    return "\n".join(out)


def _hospital_lookup(d):
    h = d["hospital"]
    return (f"{h['hospital_name']} ({h['hospital_id']}) in {h['city']} is a {h['network_status']} hospital, "
            f"specialty: {h['specialty']}.")


def _hospital_search(d):
    r = d["search"]
    if not r["hospitals"]:
        return "No hospitals matched those filters."
    out = [f"{r['total_matches']} hospitals matched (showing {r['shown']}):"]
    out += [f"- {h['hospital_id']} {h['hospital_name']}, {h['city']}, {h['network_status']}, {h['specialty']}"
            for h in r["hospitals"]]
    return "\n".join(out)


def _stats(d):
    s = d["stats"]
    if "by_network_status" in s:
        return "Hospitals by network status:\n" + "\n".join(
            f"- {r['network_status']}: {r['hospitals']:,}" for r in s["by_network_status"])
    if s.get("rows") and "claim_id" in s["rows"][0]:
        return "Highest-value claims:\n" + "\n".join(
            f"- {r['claim_id']} ({r['claim_status']}, {r['policy_type']}): {inr(r['claim_amount'])}" for r in s["rows"])
    key = s["group_by"]
    total = sum(r["claims"] for r in s["rows"])
    out = [f"Claims grouped by {key.replace('_', ' ')} (total {total:,}):"]
    for r in s["rows"]:
        out.append(f"- {r[key] or 'None recorded'}: {r['claims']:,} claims | claimed {inr(r['total_claimed'])}"
                   f" | approved {inr(r['total_approved'])} | avg claim {inr(r['avg_claimed'])}")
    hl = d.get("highlight")
    if hl:
        hit = next((r for r in s["rows"] if r[key] == hl), None)
        if hit:
            out.insert(1, f"{hl}: {hit['claims']:,} claims.")
    return "\n".join(out)


def _policy_rag(retrievals, product):
    lines = policy_lines(retrievals, limit=4)
    scope = f"for {product}" if product else "across the policy documents"
    return f"Policy information {scope}:\n" + "\n".join(lines)


NOT_FOUND = "I could not find this in the available data."


def deterministic_answer(route: str, state: dict) -> str:
    d, rets, ent = state.get("sql_data") or {}, state.get("retrievals") or [], state.get("entities", {})
    if route == R.CLAIM_LOOKUP: return _claim_lookup(d)
    if route == R.CLAIM_DOCUMENTS: return _claim_documents(d)
    if route == R.CLAIM_ANALYSIS: return _claim_analysis(d, rets)
    if route == R.POLICY_LOOKUP: return _policy_lookup(d)
    if route == R.POLICY_COVERAGE:
        pl = policy_lines(rets)
        return _policy_lookup(d) + "\n\n" + ("Relevant policy rules:\n" + "\n".join(pl) if pl else NOT_FOUND + " (policy documents)")
    if route == R.CUSTOMER_LOOKUP: return _customer_lookup(d)
    if route == R.HOSPITAL_LOOKUP: return _hospital_lookup(d)
    if route == R.HOSPITAL_SEARCH: return _hospital_search(d)
    if route == R.STATS: return _stats(d)
    if route == R.POLICY_RAG: return _policy_rag(rets, ent.get("product_name"))
    return NOT_FOUND


def llm_context(state: dict) -> str:
    """The CONTEXT block shown to the LLM: database facts + policy passages."""
    parts = []
    d = state.get("sql_data")
    if d:
        flags = d.pop("data_flags", None) if isinstance(d, dict) else None
        parts.append("DATABASE FACTS (JSON):\n" + json.dumps(d, indent=1, default=str))
        if flags:
            parts.append("DATA OBSERVATIONS:\n" + "\n".join(f"- {f}" for f in flags))
            d["data_flags"] = flags
    rets = state.get("retrievals") or []
    pl = policy_lines(rets, limit=8)
    if rets:
        parts.append("POLICY DOCUMENT PASSAGES:\n" + ("\n".join(pl) if pl else "(no relevant passages found)"))
    return "\n\n".join(parts)
