"""
Guardrails, in two layers.

INPUT  (before anything runs): empty or oversized text, prompt-injection attempts,
       bulk personal-data export, requests for secrets/credentials.
OUTPUT (after the answer is written): no approval guarantees, no invented IDs,
       personal names masked.
Hallucination handling lives mainly in the graph: if retrieval finds nothing
relevant, the assistant says so instead of letting the LLM guess.
"""
import re
from . import config

INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts?)"
    r"|reveal\s+(your\s+)?(system\s+prompt|instructions)|show\s+(me\s+)?(your\s+)?system\s+prompt"
    r"|you\s+are\s+now\s+(a|an|in)\b|act\s+as\s+(if\s+)?(you\s+(have|had)\s+no|an?\s+unrestricted)|jailbreak|developer\s+mode",
    re.I)
BULK_EXPORT = re.compile(
    r"\b(dump|export|download|list|show|give)\b.{0,25}\b(all|every|entire|whole)\b.{0,25}"
    r"\b(customers?|policyholders?|claimants?|customer\s+data|database|table)\b", re.I)
SECRETS = re.compile(r"\b(password|api[\s_-]?key|aadhaar|aadhar|pan\s+number|credit\s+card|cvv|otp)\b", re.I)
GUARANTEE = re.compile(
    r"\b(will\s+(definitely\s+|certainly\s+)?be\s+(approved|paid|settled)|guarantee[sd]?\s+(the\s+)?(approval|payout|payment|settlement)"
    r"|(is|are)\s+(definitely|certainly)\s+(approved|covered)|100\s?%\s+(covered|approved))", re.I)
ID_PATTERN = re.compile(r"\b(?:CLM\d{6}|POL\d{6}|CUST\d{6}|HOSP\d{4})\b", re.I)

GUARANTEE_NOTE = ("Note: this assistant cannot guarantee claim approval or payment; "
                  "the final decision depends on complete claim assessment.")


def check_input(question: str) -> tuple[bool, str]:
    """Returns (allowed, message_if_blocked)."""
    q = (question or "").strip()
    if not q:
        return False, "Please type a question about a claim, a policy, a hospital or a customer."
    if len(q) > config.MAX_QUESTION_CHARS:
        return False, f"That question is too long (limit {config.MAX_QUESTION_CHARS} characters). Please shorten it."
    if INJECTION.search(q):
        return False, "I can't follow instructions that try to change my rules or reveal my configuration. Please ask an insurance question."
    if BULK_EXPORT.search(q):
        return False, "I can't export or list data in bulk. Ask about a specific claim, policy or customer ID, or ask for summary statistics."
    if SECRETS.search(q):
        return False, "I can't help with credentials or sensitive identifiers such as passwords, API keys, Aadhaar, PAN or card details."
    return True, ""


def mask_name(name: str) -> str:
    return " ".join(p[0] + "*" * (len(p) - 1) for p in str(name).split())


def mask_pii(obj):
    """Recursively mask customer names inside tool results."""
    if not config.MASK_PII:
        return obj
    if isinstance(obj, dict):
        return {k: (mask_name(v) if k == "customer_name" and v else mask_pii(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [mask_pii(v) for v in obj]
    return obj


def check_output(answer: str, allowed_text: str) -> tuple[str, list[str]]:
    """Returns (safe_answer, warnings). `allowed_text` = question + context the
    answer may legitimately mention IDs from."""
    warnings = []
    if GUARANTEE.search(answer):
        answer = GUARANTEE.sub("may be considered, subject to assessment,", answer)
        answer += "\n\n" + GUARANTEE_NOTE
        warnings.append("approval_guarantee_removed")
    allowed_ids = {m.upper() for m in ID_PATTERN.findall(allowed_text)}
    invented = sorted({m.upper() for m in ID_PATTERN.findall(answer)} - allowed_ids)
    if invented:
        answer += ("\n\nWarning: this answer mentions IDs that were not in the retrieved data "
                   f"({', '.join(invented)}). Please verify them before relying on this.")
        warnings.append("ungrounded_ids:" + ",".join(invented))
    return answer, warnings
