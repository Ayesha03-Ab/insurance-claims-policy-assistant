import pandas as pd
import pytest
from src import tools
from src.config import DATA_DIR
from src.rag.chunker import load_all_chunks
from src.rag.keyword_search import KeywordIndex


# ---------------------------------------------------------------- structured
def test_claim_lookup_is_case_insensitive():
    assert tools.get_claim("clm300500")["claim_status"] == "Under Review"

def test_unknown_claim_returns_error_not_crash():
    assert "error" in tools.get_claim("CLM999999")

def test_claim_matches_csv():
    csv = pd.read_csv(DATA_DIR / "claims.csv").set_index("claim_id")
    for cid in ["CLM300000", "CLM300210", "CLM350000"]:
        assert tools.get_claim(cid)["claim_amount"] == csv.loc[cid, "claim_amount"]

def test_motor_claim_has_no_hospital():
    ctx = tools.get_claim_context("CLM300500")
    assert "info" in ctx["hospital"]
    assert ctx["product_name"] == "Motor Protect Comprehensive"

def test_context_reports_data_conflicts():
    flags = " ".join(tools.get_claim_context("CLM300500")["data_flags"])
    assert "outside the policy period" in flags
    assert "Motor claim has medical-type documents" in flags

def test_claim_with_no_interactions_is_handled():
    out = tools.get_customer_interactions(claim_id="CLM300500")
    assert out["count"] == 0 and "info" in out

def test_problem_documents_rule():
    d = tools.get_claim_documents("CLM300000")
    types = {x["document_type"] for x in d["problem_documents"]}
    assert "Claim Form" in types and "Discharge Summary" in types

def test_stats_match_pandas():
    csv = pd.read_csv(DATA_DIR / "claims.csv")
    got = {r["claim_status"]: r["claims"] for r in tools.claim_stats("claim_status")["rows"]}
    assert got == csv.claim_status.value_counts().to_dict()

def test_stats_rejects_unsafe_column():
    assert "error" in tools.claim_stats("claim_id; DROP TABLE claims")


# -------------------------------------------------------------- unstructured
def test_chunking_counts():
    chunks = load_all_chunks()
    assert len(chunks) == 150
    assert len({c.product_name for c in chunks}) == 10

@pytest.fixture(scope="module")
def index():
    return KeywordIndex()

def test_maternity_waiting_period_found(index):
    hit, _ = index.search("maternity waiting period", product_name="Health Secure Plus", top_k=3)[0]
    assert "24-month" in hit.text and hit.product_name == "Health Secure Plus"

def test_eval_gold_set_retrieval(index):
    """Seed questions from evaluation_questions.csv: retrieval must return
    chunks, and only from the product the question names."""
    # the file's first line is a junk header ("0,1,2,3,4"), so skip it
    ev = pd.read_csv(DATA_DIR / "evaluation_questions.csv", skiprows=1, header=None,
                     names=["id", "product", "question", "expected", "category"])
    for _, r in ev.iterrows():
        hits = index.search(r.question, product_name=r["product"], top_k=3)
        assert hits, r.id
        assert all(h.product_name == r["product"] for h, _ in hits)
