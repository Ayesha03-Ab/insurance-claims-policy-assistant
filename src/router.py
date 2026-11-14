"""
Question router: decides WHERE the answer lives.

    database only   claim_lookup, claim_documents, policy_lookup, customer_lookup,
                    hospital_lookup, hospital_search, stats
    documents only  policy_rag
    both            claim_analysis, policy_coverage
    neither         out_of_scope

Rules come first (fast, free, predictable, easy to test and explain). Only if the
rules find no signal AND an LLM is available, the LLM picks a label.
"""
import re
from functools import lru_cache
from . import tools
from .prompts import CLASSIFY_SYSTEM

# route names
CLAIM_LOOKUP, CLAIM_DOCUMENTS, CLAIM_ANALYSIS = "claim_lookup", "claim_documents", "claim_analysis"
POLICY_LOOKUP, POLICY_COVERAGE = "policy_lookup", "policy_coverage"
CUSTOMER_LOOKUP, HOSPITAL_LOOKUP, HOSPITAL_SEARCH = "customer_lookup", "hospital_lookup", "hospital_search"
STATS, POLICY_RAG, OUT_OF_SCOPE = "stats", "policy_rag", "out_of_scope"
ALL_ROUTES = [CLAIM_LOOKUP, CLAIM_DOCUMENTS, CLAIM_ANALYSIS, POLICY_LOOKUP, POLICY_COVERAGE,
              CUSTOMER_LOOKUP, HOSPITAL_LOOKUP, HOSPITAL_SEARCH, STATS, POLICY_RAG, OUT_OF_SCOPE]

USES_SQL = {CLAIM_LOOKUP, CLAIM_DOCUMENTS, CLAIM_ANALYSIS, POLICY_LOOKUP, POLICY_COVERAGE,
            CUSTOMER_LOOKUP, HOSPITAL_LOOKUP, HOSPITAL_SEARCH, STATS}
USES_RAG = {CLAIM_ANALYSIS, POLICY_COVERAGE, POLICY_RAG}

RE_CLAIM = re.compile(r"\bCLM\d{6}\b", re.I)
RE_POLICY = re.compile(r"\bPOL\d{6}\b", re.I)
RE_CUSTOMER = re.compile(r"\bCUST\d{6}\b", re.I)
RE_HOSPITAL = re.compile(r"\bHOSP\d{4}\b", re.I)

ANALYSIS_WORDS = re.compile(r"\b(analy[sz]e|analysis|summar(y|ise|ize)|overview|assess|review this|"
                            r"why (is|was|has|did|are)|explain|reason for|consistent|eligible|"
                            r"is (it|this|the)\b.{0,30}\bcovered|covered under|what should|something (is )?off|"
                            r"anything (wrong|off)|red flags?|suspicious|problem with|issues? with|okay)\b", re.I)
DOC_WORDS = re.compile(r"\b(documents?|docs?|missing|upload(ed)?|verified|verification|"
                       r"discharge summary|hospital bill|id proof|claim form|prescription|cheque|paperwork|outstanding|"
                       r"submitted docs?)\b", re.I)
KNOWLEDGE_WORDS = re.compile(r"\b(waiting|exclusion|exclusions|excluded|maternity|pre-?existing|cashless|"
                             r"reimburse\w*|sum insured|eligib\w*|covered|coverage|cover|covers|fraud|"
                             r"misrepresentation|human review|manual review|procedure|privacy|disclaimer|"
                             r"deductible|co-?pay|network|dental|cosmetic|premium|renewal|terms|clause|"
                             r"benefit|policy|plan|claims? (process|procedure))\b", re.I)
STATS_WORDS = re.compile(r"\b(how many|count|number of|total|average|avg|mean|highest|largest|biggest|"
                         r"top \d+|top|most common|most|least|percentage|percent|distribution|breakdown|statistics|stats|"
                         r"which (product|plan|policy type))\b", re.I)
HOSPITAL_WORDS = re.compile(r"\bhospitals?\b", re.I)
GREETING = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening)|bye)\b[\s!.?]*$", re.I)
CLAIM_PRONOUN = re.compile(r"\b(this|that|the same|above|previous)\s+claim\b|\bits\b|\bit\b", re.I)
INSURANCE_WORDS = re.compile(r"\b(claim|claims|policy|policies|insur\w*|premium|hospital|customer|"
                             r"coverage|document|documents|waiting|exclusion|network)\b", re.I)

_STATUS_WORDS = {"rejected": "Rejected", "approved": "Approved", "partially approved": "Partially Approved",
                 "pending documents": "Pending Documents", "under review": "Under Review",
                 "submitted": "Submitted"}


@lru_cache(maxsize=1)
def _known() -> dict:
    return tools.known_values()


def _find_ci(text: str, options: list[str]) -> str | None:
    """Longest option that appears in the text (case-insensitive)."""
    low = text.lower()
    hits = [o for o in options if o.lower() in low]
    return max(hits, key=len) if hits else None


def extract_entities(question: str, context_claim_id: str | None = None) -> dict:
    ent: dict = {}
    for key, rx in (("claim_id", RE_CLAIM), ("policy_id", RE_POLICY),
                    ("customer_id", RE_CUSTOMER), ("hospital_id", RE_HOSPITAL)):
        m = rx.search(question)
        if m:
            ent[key] = m.group(0).upper()
    if "claim_id" not in ent and context_claim_id and CLAIM_PRONOUN.search(question):
        ent["claim_id"] = context_claim_id.upper()
        ent["claim_from_context"] = True
    k = _known()
    if (p := _find_ci(question, k["products"])):
        ent["product_name"] = p
    if (c := _find_ci(question, k["cities"])):
        ent["city"] = c
    if (s := _find_ci(question, k["specialties"])):
        ent["specialty"] = s
    low = question.lower()
    if "non-network" in low or "non network" in low or "out of network" in low:
        ent["network_status"] = "Non-Network"
    elif re.search(r"\bnetwork\b", low) and HOSPITAL_WORDS.search(low):
        ent["network_status"] = "Network"
    for phrase in sorted(_STATUS_WORDS, key=len, reverse=True):
        if phrase in low:
            ent["claim_status"] = _STATUS_WORDS[phrase]; break
    for t in ("health", "motor", "travel"):
        if re.search(rf"\b{t}\b", low):
            ent["policy_type"] = t.capitalize()
    return ent


def stats_plan(question: str, ent: dict) -> dict:
    """Pick which statistics tool to call and with which (validated) arguments."""
    low = question.lower()
    if HOSPITAL_WORDS.search(low) and not re.search(r"\bclaims?\b", low):
        return {"tool": "hospital_stats", "args": {}}
    n = re.search(r"top\s+(\d+)", low)
    if re.search(r"\b(highest|largest|biggest|top)\b", low) and re.search(r"\bclaims?\b", low) \
            and not re.search(r"\b(product|policy type|status|reason)\b", low):
        args = {"n": int(n.group(1)) if n else 5}
        if "claim_status" in ent: args["claim_status"] = ent["claim_status"]
        if "policy_type" in ent: args["policy_type"] = ent["policy_type"]
        return {"tool": "top_claims", "args": args}
    if re.search(r"\breasons?\b", low):
        group = "rejection_reason"
    elif re.search(r"\b(product|plan)s?\b", low) or "product_name" in ent:
        group = "product_name"
    elif re.search(r"\bpolicy types?\b|\bby type\b|\b(health|motor|travel)\b", low) and "claim_status" not in ent:
        group = "policy_type"
    else:
        group = "claim_status"
    args = {"group_by": group}
    if "policy_type" in ent: args["policy_type"] = ent["policy_type"]
    if "claim_status" in ent and group != "claim_status": args["claim_status"] = ent["claim_status"]
    return {"tool": "claim_stats", "args": args, "highlight": ent.get("claim_status")}


def classify_by_rules(question: str, ent: dict) -> str | None:
    """Returns a route, or None if the rules see no signal."""
    q = question
    if GREETING.match(q):
        return OUT_OF_SCOPE
    if "claim_id" in ent:
        if ANALYSIS_WORDS.search(q):
            return CLAIM_ANALYSIS
        if DOC_WORDS.search(q):
            return CLAIM_DOCUMENTS
        return CLAIM_LOOKUP
    if "policy_id" in ent:
        return POLICY_COVERAGE if KNOWLEDGE_WORDS.search(re.sub(r"\bpolicy\b", "", q, flags=re.I)) \
            and re.search(r"\b(cover\w*|waiting|exclu\w+|maternity|cashless|pre-?existing|reimburse\w*)\b", q, re.I) \
            else POLICY_LOOKUP
    if "customer_id" in ent:
        return CUSTOMER_LOOKUP
    if "hospital_id" in ent:
        return HOSPITAL_LOOKUP
    if STATS_WORDS.search(q) and re.search(r"\b(claims?|hospitals?|policies|rejections?|reasons?|products?)\b", q, re.I) \
            and not re.search(r"\bwaiting period\b", q, re.I):
        return STATS
    if HOSPITAL_WORDS.search(q) and ("city" in ent or "specialty" in ent or "network_status" in ent
                                     or re.search(r"\b(find|list|show|which|any)\b", q, re.I)):
        return HOSPITAL_SEARCH
    if "product_name" in ent or KNOWLEDGE_WORDS.search(q):
        return POLICY_RAG
    return None


def classify_with_llm(question: str, llm) -> str | None:
    from .llm import call_llm
    try:
        label = call_llm(llm, CLASSIFY_SYSTEM, question).strip().lower().split()[0].strip(".,'\"`")
    except Exception:
        return None
    return label if label in ALL_ROUTES else None


_NEEDS = {CLAIM_LOOKUP: "claim_id", CLAIM_DOCUMENTS: "claim_id", CLAIM_ANALYSIS: "claim_id",
          POLICY_LOOKUP: "policy_id", POLICY_COVERAGE: "policy_id",
          CUSTOMER_LOOKUP: "customer_id", HOSPITAL_LOOKUP: "hospital_id"}


def route_question(question: str, context_claim_id: str | None = None, llm=None,
                   mode: str = "rules") -> dict:
    """Returns {"route", "entities", "method"}.

    mode="rules"      rules decide; the LLM is only asked when the rules see no signal.
    mode="llm_first"  the LLM decides first (better with unusual wording); its answer is
                      accepted only if the needed ID is actually in the question,
                      otherwise the rules decide.
    """
    ent = extract_entities(question, context_claim_id)
    if mode == "llm_first" and llm is not None and not GREETING.match(question):
        label = classify_with_llm(question, llm)
        if label and (label not in _NEEDS or _NEEDS[label] in ent):
            return {"route": label, "entities": ent, "method": "llm"}
    route = classify_by_rules(question, ent)
    method = "rules"
    if route is None and llm is not None:
        route, method = classify_with_llm(question, llm), "llm"
    if route is None:
        route = POLICY_RAG if INSURANCE_WORDS.search(question) else OUT_OF_SCOPE
        method = "default"
    return {"route": route, "entities": ent, "method": method}
