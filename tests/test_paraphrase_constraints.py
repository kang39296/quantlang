import pytest

from quantlang.paraphrase_constraints import assess_variant, require_pair, structure_issues, token_bounds


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"] + " assistant"


def source(question):
    return {"question": question, "language": "en", **{"option_" + a: a for a in "abcd"}}


def test_exact_integer_bounds_do_not_round_outside_ratios():
    for n in range(1, 500):
        for variant, lower, upper in [("short", .7, .85), ("long", 1.3, 1.6)]:
            low, high = token_bounds(n, variant)
            assert low >= lower * n - 1e-10
            assert high <= upper * n + 1e-10
            assert low - 1 < lower * n + 1e-10
            assert high + 1 > upper * n - 1e-10


def test_target_miss_cannot_pass_even_if_shorter():
    tok = WordTokenizer()
    row = source("one two three four five six seven eight nine ten?")
    candidate = "one two three four five six seven eight nine?"
    check = assess_variant(tok, row, candidate, "short")
    assert check["serialized_order_met"]
    assert not check["eligible"]
    assert "question_token_target_miss" in check["issues"]


def test_short_and_long_must_both_pass():
    tok = WordTokenizer()
    row = source("one two three four five six seven eight nine ten?")
    short = "one two three four five six seven?"
    long = "one two three four five six seven eight nine ten eleven twelve thirteen?"
    checks = require_pair(tok, row, short, long)
    assert checks["short"]["input_tokens"] < checks["short"]["original_input_tokens"] < checks["long"]["input_tokens"]
    with pytest.raises(ValueError):
        require_pair(tok, row, short, short)


@pytest.mark.parametrize("original,text,issue", [
    ("What is 23 + 5?", "What is 23 + 6?", "numeric_literals_changed"),
    ("Fill ____.", "Fill it.", "blank_count_changed"),
    ("Statement 1 | x. Statement 2 | y.", "Statement 1 | x.", "statement_labels_changed"),
    ("Which?", "Answer: A", "output_format_or_answer_prefix"),
])
def test_content_integrity_flags(original, text, issue):
    assert issue in structure_issues(original, text, "en")


def test_no_semantic_approval_is_claimed_by_mechanical_check():
    # Equal length and structure cannot detect a changed referent: human review is essential.
    tok = WordTokenizer()
    row = source("Which of these objects was carried inside the house before noon?")
    result = assess_variant(tok, row, "Which object was carried outside the house before noon?", "short")
    assert "semantic_equivalence" not in result
