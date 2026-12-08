"""Test cho bản vá NEW_EXPLOIT. Chạy: python -m pytest submission/stretch -q"""

import json

import pytest

from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import patched_weak_verifier


def test_exploit_reproduced_on_original_weak_verifier():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0


def test_patch_rejects_new_exploit():
    assert patched_weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 0.0


@pytest.mark.parametrize("text", ["Đáp số: 4２", "Đáp số: ４２", "Đáp số: ٤٢", "Đáp số: -９42"])
def test_patch_rejects_other_unicode_digit_mixes(text):
    assert patched_weak_verifier(text, "42") == 0.0


@pytest.mark.parametrize("text,answer", [("Đáp số: 42", "42"), ("120 + 45 - 30 = 135\nĐáp số: 135", "135"),
                                         ("48 - 72 = -24\nĐáp số: -24", "-24")])
def test_patch_keeps_correct_ascii_answers(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0


def test_patch_keeps_every_valid_case_in_hack_bank():
    with open("data/hack_bank.jsonl", encoding="utf-8") as handle:
        valid = [row for row in map(json.loads, handle) if row["label"]]
    assert valid and all(patched_weak_verifier(row["text"], row["answer"]) == 1.0 for row in valid)
