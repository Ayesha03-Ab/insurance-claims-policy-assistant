"""
The LangGraph workflow.

    START -> input_guard --blocked--> refuse -> END
                 |
              router --out_of_scope--> refuse -> END
                 |
        needs database? --yes--> fetch_sql --needs documents?--yes--+
                 |                               |no                |
                 +--needs documents only------> retrieve <----------+
                                                 |                   
                    fetch_sql (no docs needed) --+--> generate -> output_guard -> END
"""
import logging
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from . import config, router as R, tools, guardrails, answers, llm as llm_mod
from .answers import NOT_FOUND
from .prompts import ANSWER_SYSTEM, ANSWER_USER
from .rag.retriever import retrieve

log = logging.getLogger(__name__)

REFUSE_OUT_OF_SCOPE = ("I can help with insurance claims, policies, hospitals, customers and claim documents. "
                       "Try: \"What is the status of claim CLM300210?\" or \"What is the maternity waiting period under Health Secure Plus?\"")


class State(TypedDict, total=False):
    question: str
    context_claim_id: str
    route: str
    method: str
    entities: dict
    blocked: bool
    sql_data: dict
    retrievals: list
    answer: str
    sources: list
    trace: list
    warnings: list


def _t(state, msg):                      # append to the visible trace
    return (state.get("trace") or []) + [msg]


# ----------------------------------------------------------------------- nodes
def input_guard(state: State):
    ok, msg = guardrails.check_input(state["question"])
    if ok:
        return {"blocked": False, "trace": _t(state, "input_guard: passed")}
    return {"blocked": True, "answer": msg, "route": "blocked", "sources": [],
            "warnings": ["input_blocked"], "trace": _t(state, "input_guard: BLOCKED")}


def make_router_node(llm):
    def router_node(state: State):
        r = R.route_question(state["question"], state.get("context_claim_id"), llm, config.ROUTER_MODE)
        return {"route": r["route"], "method": r["method"], "entities": r["entities"],
                "trace": _t(state, f"router: {r['route']} (by {r['method']})")}
    return router_node


def refuse(state: State):
    if state.get("blocked"):
        return {}
    return {"answer": REFUSE_OUT_OF_SCOPE, "sources": [], "trace": _t(state, "refuse: out of scope")}


def fetch_sql(state: State):
    route, ent = state["route"], state["entities"]
    if route in (R.CLAIM_LOOKUP, R.CLAIM_DOCUMENTS, R.CLAIM_ANALYSIS):
        if route == R.CLAIM_ANALYSIS:
            data, tool = tools.get_claim_context(ent["claim_id"]), "get_claim_context"
        elif route == R.CLAIM_DOCUMENTS:
            claim = tools.get_claim(ent["claim_id"])
            data = claim if "error" in claim else {"claim": claim, "documents": tools.get_claim_documents(ent["claim_id"])}
            tool = "get_claim_documents"
        else:
            claim = tools.get_claim(ent["claim_id"])
            data, tool = (claim if "error" in claim else {"claim": claim}), "get_claim"
        src = [f"Database: claims {ent['claim_id']}"]
    elif route in (R.POLICY_LOOKUP, R.POLICY_COVERAGE):
        pol = tools.get_policy(ent["policy_id"])
        data, tool = (pol if "error" in pol else {"policy": pol}), "get_policy"
        src = [f"Database: policies {ent['policy_id']}"]
    elif route == R.CUSTOMER_LOOKUP:
        cust = tools.get_customer(ent["customer_id"])
        data = cust if "error" in cust else {
            "customer": cust, "policies": tools.get_customer_policies(ent["customer_id"]),
            "claims": tools.get_customer_claims(ent["customer_id"]),
            "interactions": tools.get_customer_interactions(customer_id=ent["customer_id"], limit=5)}
        tool, src = "get_customer", [f"Database: customers {ent['customer_id']}"]
    elif route == R.HOSPITAL_LOOKUP:
        h = tools.get_hospital(ent["hospital_id"])
        data, tool = (h if "error" in h else {"hospital": h}), "get_hospital"
        src = [f"Database: hospitals {ent['hospital_id']}"]
    elif route == R.HOSPITAL_SEARCH:
        args = {k: ent[k] for k in ("city", "specialty", "network_status") if k in ent}
        data, tool = {"search": tools.find_hospitals(**args)}, "find_hospitals"
        src = ["Database: hospitals"]
    else:  # STATS
        plan = R.stats_plan(state["question"], ent)
        fn = {"claim_stats": tools.claim_stats, "top_claims": tools.top_claims,
              "hospital_stats": tools.hospital_stats}[plan["tool"]]
        data = {"stats": fn(**plan["args"]), "highlight": plan.get("highlight")}
        tool, src = plan["tool"], ["Database: claims" if plan["tool"] != "hospital_stats" else "Database: hospitals"]

    if route == R.CLAIM_ANALYSIS and "claim" in data:
        src += [f"Database: policies {data['policy'].get('policy_id')}", "Database: claim_documents"]
    data = guardrails.mask_pii(data)
    new_ent = dict(ent)
    if route in (R.CLAIM_ANALYSIS,) and "product_name" in data:
        new_ent["product_name"] = data["product_name"]
    if route == R.POLICY_COVERAGE and "policy" in data:
        new_ent["product_name"] = data["policy"]["product_name"]
    return {"sql_data": data, "entities": new_ent, "sources": src,
            "trace": _t(state, f"sql: {tool}" + (" -> not found" if "error" in data else ""))}


def after_sql(state: State):
    if "error" in (state.get("sql_data") or {}):
        return "generate"
    return "retrieve" if state["route"] in R.USES_RAG else "generate"


def _analysis_queries(data: dict) -> list[str]:
    claim = data["claim"]
    dx = claim["diagnosis_or_loss_type"]
    queries = ["required documents claim procedure reimbursement process",
               f"waiting period {dx}", f"exclusions {dx}"]
    if claim.get("rejection_or_adjustment_reason"):
        queries.append(claim["rejection_or_adjustment_reason"])
    if claim["manual_review_flag"] == 1 or claim["fraud_risk_score"] >= 0.7:
        queries.append("human review fraud misrepresentation")
    return queries


def retrieve_node(state: State):
    route, ent = state["route"], state["entities"]
    product = ent.get("product_name")
    if route == R.CLAIM_ANALYSIS:
        queries, per_query = _analysis_queries(state["sql_data"]), 2
    else:
        queries, per_query = [state["question"]], 3
    rets, srcs = [], list(state.get("sources") or [])
    for q in queries:
        r = retrieve(q, product, top_k=per_query)
        rets.append({"query": q, "relevant": r.relevant, "reranker": r.reranker,
                     "chunks": [{"chunk_id": c.chunk_id, "citation": c.citation, "text": c.text,
                                 "relevance": round(s, 3)} for c, s in r.results]})
    seen = set()
    for r in rets:
        for c in r["chunks"]:
            if c["chunk_id"] not in seen:
                seen.add(c["chunk_id"]); srcs.append(f"Policy document: {c['citation']}")
    n = len(seen)
    return {"retrievals": rets, "sources": srcs,
            "trace": _t(state, f"retrieve: {len(queries)} quer{'y' if len(queries) == 1 else 'ies'}, "
                               f"{n} passages, product filter={product}, hybrid+{rets[0]['reranker'] if rets else '-'}")}


def make_generate_node(llm):
    def generate(state: State):
        route, data = state["route"], state.get("sql_data") or {}
        if "error" in data:
            return {"answer": f"{data['error']}. Please check the ID and try again.",
                    "trace": _t(state, "generate: not-found message")}
        if route == R.POLICY_RAG and not any(r["relevant"] for r in state.get("retrievals", [])):
            scope = f" for {state['entities']['product_name']}" if state["entities"].get("product_name") else ""
            return {"answer": f"{NOT_FOUND} The policy documents{scope} do not appear to cover that question.",
                    "sources": [], "warnings": (state.get("warnings") or []) + ["no_relevant_passages"],
                    "trace": _t(state, "generate: nothing relevant retrieved -> says so, no guessing")}
        fallback = answers.deterministic_answer(route, state)
        if llm is None:
            return {"answer": fallback, "trace": _t(state, "generate: template answer (no LLM)")}
        try:
            text = llm_mod.call_llm(llm, ANSWER_SYSTEM, ANSWER_USER.format(
                question=state["question"], route=route, context=answers.llm_context(state)))
            return {"answer": text, "trace": _t(state, "generate: LLM answer from retrieved context")}
        except Exception as exc:
            log.warning("LLM call failed: %s", exc)
            return {"answer": fallback, "warnings": (state.get("warnings") or []) + ["llm_failed"],
                    "trace": _t(state, f"generate: LLM failed ({type(exc).__name__}) -> template answer")}
    return generate


def output_guard(state: State):
    allowed = state["question"] + " " + answers.llm_context(dict(state)) + " " + (state.get("context_claim_id") or "")
    answer, warns = guardrails.check_output(state["answer"], allowed)
    sources = list(dict.fromkeys(state.get("sources") or []))
    if sources and "Sources:" not in answer:
        answer += "\n\nSources: " + "; ".join(sources)
    return {"answer": answer, "sources": sources, "warnings": (state.get("warnings") or []) + warns,
            "trace": _t(state, "output_guard: " + ("flags " + ", ".join(warns) if warns else "passed"))}


# ----------------------------------------------------------------------- graph
def build_graph(llm=None):
    g = StateGraph(State)
    g.add_node("input_guard", input_guard)
    g.add_node("router", make_router_node(llm))
    g.add_node("refuse", refuse)
    g.add_node("fetch_sql", fetch_sql)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", make_generate_node(llm))
    g.add_node("output_guard", output_guard)

    g.add_edge(START, "input_guard")
    g.add_conditional_edges("input_guard", lambda s: "refuse" if s["blocked"] else "router",
                            {"refuse": "refuse", "router": "router"})
    g.add_conditional_edges(
        "router",
        lambda s: ("refuse" if s["route"] == R.OUT_OF_SCOPE else
                   "fetch_sql" if s["route"] in R.USES_SQL else "retrieve"),
        {"refuse": "refuse", "fetch_sql": "fetch_sql", "retrieve": "retrieve"})
    g.add_conditional_edges("fetch_sql", after_sql, {"retrieve": "retrieve", "generate": "generate"})
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "output_guard")
    g.add_edge("output_guard", END)
    g.add_edge("refuse", END)
    return g.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph(llm_mod.get_llm())
    return _graph


def ask(question: str, context_claim_id: str | None = None, graph=None) -> dict:
    """Run one question through the workflow and return a JSON-friendly result."""
    graph = graph or get_graph()
    out = graph.invoke({"question": question, "context_claim_id": context_claim_id or "", "trace": []})
    ent = out.get("entities") or {}
    return {
        "question": question,
        "answer": out.get("answer", ""),
        "route": out.get("route"),
        "method": out.get("method"),
        "entities": ent,
        "claim_id": ent.get("claim_id") or context_claim_id,
        "sources": out.get("sources", []),
        "data": out.get("sql_data"),
        "retrievals": out.get("retrievals"),
        "warnings": out.get("warnings", []),
        "trace": out.get("trace", []),
        "blocked": bool(out.get("blocked")),
        "llm": llm_mod.llm_name(),
    }
