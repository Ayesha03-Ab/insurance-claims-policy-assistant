"""Streamlit chat UI.  Start the API first, then:  streamlit run app/streamlit_app.py"""
import os
import uuid
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Insurance Intelligence Assistant", page_icon="🛡️", layout="wide")
st.title("🛡️ Insurance Claims & Policy Intelligence Assistant")
st.caption("Answers come from the claims database and the policy documents, with sources shown.")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.history = []
    st.session_state.pending = None

ROUTE_LABELS = {
    "claim_lookup": "🗄️ SQL", "claim_documents": "🗄️ SQL (documents)", "customer_lookup": "🗄️ SQL",
    "policy_lookup": "🗄️ SQL", "hospital_lookup": "🗄️ SQL", "hospital_search": "🗄️ SQL", "stats": "📊 SQL stats",
    "policy_rag": "📚 RAG", "claim_analysis": "🧩 SQL + RAG", "policy_coverage": "🧩 SQL + RAG",
    "out_of_scope": "🚫 out of scope", "blocked": "🛑 blocked by guardrail"}


def call_api(path, **kw):
    try:
        r = requests.request(kw.pop("method", "GET"), f"{API_URL}{path}", timeout=120, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        return {"_error": str(exc)}


with st.sidebar:
    st.header("System")
    health = call_api("/health")
    if "_error" in health:
        st.error(f"API not reachable at {API_URL}.\n\nStart it with:\n`uvicorn src.api:app --port 8000`")
    else:
        st.success("API connected")
        st.write(f"**LLM:** {health['llm']}")
        st.write(f"**Embeddings:** {health['embedder']}")
        st.write(f"**Reranker:** {health['reranker']}")
        st.write(f"**Indexed chunks:** {health['indexed_chunks']}")
    show_details = st.toggle("Show routing, data and trace", value=True)
    st.header("Try an example")
    for ex in (call_api("/examples").get("examples") or []):
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    if st.button("Clear chat"):
        st.session_state.history, st.session_state.session_id = [], str(uuid.uuid4())
        st.rerun()


def render(msg):
    st.markdown(msg["content"])
    if msg["role"] != "assistant" or not msg.get("meta"):
        return
    m = msg["meta"]
    st.caption(f"Route: **{ROUTE_LABELS.get(m['route'], m['route'])}**  |  via {m['method']}  |  LLM: {m['llm']}")
    for w in m["warnings"]:
        st.warning(w)
    if show_details:
        with st.expander("Sources"):
            for s in m["sources"] or ["(none)"]:
                st.write("•", s)
        if m["retrievals"]:
            with st.expander("Retrieved policy passages (hybrid search + rerank)"):
                for r in m["retrievals"]:
                    st.markdown(f"**Query:** {r['query']}  — relevant: {r['relevant']}")
                    for c in r["chunks"]:
                        st.markdown(f"- `{c['relevance']}` **{c['citation']}**: {c['text'].split(chr(10), 1)[-1]}")
        if m["data"]:
            with st.expander("Database result (JSON)"):
                st.json(m["data"])
        with st.expander("Workflow trace"):
            for t in m["trace"]:
                st.write("→", t)


for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        render(msg)

typed = st.chat_input("Ask about a claim, policy, hospital or customer...")
question = typed or st.session_state.pending
st.session_state.pending = None
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Routing and retrieving..."):
            res = call_api("/chat", method="POST", json={"question": question, "session_id": st.session_state.session_id})
        if "_error" in res:
            msg = {"role": "assistant", "content": f"Could not reach the API: {res['_error']}"}
        else:
            msg = {"role": "assistant", "content": res["answer"], "meta": res}
        st.session_state.history.append(msg)
        render(msg)
