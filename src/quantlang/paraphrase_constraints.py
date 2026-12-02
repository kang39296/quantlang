"""Mechanical eligibility for revised 3B; semantic approval remains human work."""
import math
import re
from collections import Counter

from .prompts import serialize

REVISION = "paraphrase-v4-hard-length-human-review"


def token_bounds(original_tokens, variant):
    if original_tokens < 1:
        raise ValueError("Empty original question")
    if variant == "short":
        return (7 * original_tokens + 9) // 10, 17 * original_tokens // 20
    if variant == "long":
        return (13 * original_tokens + 9) // 10, 8 * original_tokens // 5
    raise ValueError("Unknown variant")


def structure_issues(original, text, language):
    """Conservative flags, not a claim of semantic equivalence."""
    issues = []
    labels = lambda s: Counter(re.findall(r"(?:Statement|명제)\s*\d+", s, re.I))
    if labels(original) != labels(text):
        issues.append("statement_labels_changed")
    numbers = lambda s: Counter(re.findall(r"\d+(?:[.,]\d+)*", s))
    if numbers(original) != numbers(text):
        issues.append("numeric_literals_changed")
    blanks = lambda s: len(re.findall(r"_{2,}", s))
    if blanks(original) != blanks(text):
        issues.append("blank_count_changed")
    if "?" in original and "?" not in text:
        issues.append("question_mark_missing")
    if original.rstrip().endswith((":", "：")) and not text.rstrip().endswith((":", "：")):
        issues.append("open_question_stem_closed")
    if language == "ko" and re.search(r"[가-힣]", original) and not re.search(r"[가-힣]", text):
        issues.append("Korean_text_missing")
    han = lambda s: set(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", s))
    if han(text) - han(original):
        issues.append("new_Han_characters")
    if re.match(r"\s*(?:```|\{|(?:Answer|정답|해설)\s*[:：])", text, re.I):
        issues.append("output_format_or_answer_prefix")
    return issues


def assess_variant(tok, source, text, variant):
    original = source["question"]
    n = len(tok.encode(original, add_special_tokens=False))
    low, high = token_bounds(n, variant)
    size = len(tok.encode(text, add_special_tokens=False)) if text.strip() else 0
    original_input = len(tok.encode(serialize(tok, source), add_special_tokens=False))
    variant_input = len(tok.encode(serialize(tok, source, question=text), add_special_tokens=False))
    issues = structure_issues(original, text, source["language"]) if text.strip() else ["missing_text"]
    if not low <= size <= high:
        issues.append("question_token_target_miss")
    ordered = variant_input < original_input if variant == "short" else variant_input > original_input
    if not ordered:
        issues.append("serialized_input_order_failure")
    return {"eligible": not issues, "issues": issues,
            "question_tokens": size, "target_min": low, "target_max": high,
            "original_question_tokens": n, "input_tokens": variant_input,
            "original_input_tokens": original_input,
            "question_token_ratio": size / n, "serialized_order_met": ordered}


def require_pair(tok, source, short, long):
    checks = {v: assess_variant(tok, source, t, v) for v, t in [("short", short), ("long", long)]}
    if not all(c["eligible"] for c in checks.values()):
        raise ValueError("Paraphrase mechanical eligibility failed: " + str(checks))
    return checks
