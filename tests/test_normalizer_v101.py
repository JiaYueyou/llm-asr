"""whisper-normalizer 1.0.1 口径回归测试。

覆盖（对应 docs/ROUTE_A_REPORT.md §2.6 统一评测口径）：
  1. 环境版本严格等于 1.0.1；
  2. 英文归一化的关键行为：所有格缩写、不定代词缩写展开、数字与称谓；
  3. ``normalize_for_wer`` 的幂等性（含已知数字碰撞边界的显式钉住）。

运行：pytest tests/test_normalizer_v101.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.text_norm import (  # noqa: E402
    EXPECTED_NORMALIZER_VERSION,
    check_normalizer_version,
    normalize_for_wer,
    normalizer_version,
)


# ---------------------------------------------------------------------------
# 1. 环境版本
# ---------------------------------------------------------------------------
class TestNormalizerVersion:
    def test_expected_constant(self):
        assert EXPECTED_NORMALIZER_VERSION == "1.0.1"

    def test_installed_version_is_101(self):
        assert normalizer_version() == "1.0.1"

    def test_check_returns_version(self):
        assert check_normalizer_version() == "1.0.1"

    def test_check_rejects_mismatch(self):
        # 严格校验：传入任意非 1.0.1 期望值都应抛 RuntimeError
        with pytest.raises(RuntimeError, match="1.0.1"):
            check_normalizer_version(expected="0.1.15")


# ---------------------------------------------------------------------------
# 2. 关键英文归一化行为
# ---------------------------------------------------------------------------
class TestEnglishNormalization:
    def test_lowercase(self):
        assert normalize_for_wer("HE HOPED THERE WOULD BE STEW") == (
            "he hoped there would be stew"
        )

    def test_strip_punctuation(self):
        # LibriSpeech 无标点；句末标点应被剥离
        assert normalize_for_wer("He hoped there would be stew.") == (
            "he hoped there would be stew"
        )

    def test_possessive_s_1xx_caliber(self):
        # 1.0.x 关键口径：所有格 's 直接并入词形（非 "shelley is"）
        assert normalize_for_wer("SHELLEY'S") == "shelleys"
        assert normalize_for_wer("STEPHEN'S HEART") == "stephens heart"
        assert normalize_for_wer("GREEK'S SCHOOL") == "greeks school"

    def test_indefinite_pronoun_contractions_expanded(self):
        # 不定代词 + 缩写展开为完整词组（动词随形变化）
        assert normalize_for_wer("EVERYONE'S HERE") == "everyone is here"
        assert normalize_for_wer("SOMEBODY'D GO") == "somebody would go"
        assert normalize_for_wer("SOMETHING'S BEEN TAKEN") == "something has been taken"
        assert normalize_for_wer("ANYONE'LL DO") == "anyone will do"
        assert normalize_for_wer("NOTHING'S WRONG") == "nothing is wrong"
        assert normalize_for_wer("NOBODY'VE SEEN") == "nobody have seen"

    def test_personal_contractions_expanded(self):
        assert normalize_for_wer("IT'S") == "it is"
        assert normalize_for_wer("HE'S") == "he is"
        assert normalize_for_wer("THEY'RE") == "they are"
        assert normalize_for_wer("WE'LL") == "we will"
        assert normalize_for_wer("I'M") == "i am"
        assert normalize_for_wer("DON'T") == "do not"

    def test_numbers_and_titles(self):
        assert normalize_for_wer("OH") == "0"  # 报告表 5 的 121-127105-0007 即此
        assert normalize_for_wer("MR. SMITH") == "mister smith"

    def test_chat_prefix_and_think_tag_removed(self):
        # 评测入口的防御性清洗与 1.0.1 归一化组合
        assert normalize_for_wer("Corrected text: HE IS HERE") == "he is here"
        assert normalize_for_wer("<think></think>HE IS HERE") == "he is here"

    def test_empty_input(self):
        assert normalize_for_wer("") == ""
        assert normalize_for_wer("   ") == ""


# ---------------------------------------------------------------------------
# 3. 幂等性
# ---------------------------------------------------------------------------
class TestIdempotency:
    SENTENCES = [
        "HE HOPED THERE WOULD BE STEW FOR DINNER TURNIPS AND CARROTS",
        "EVERYONE'S HERE AND SOMEBODY'D GO",
        "STEPHEN'S HEART BEGAN SLOWLY TO FOLD AND FADE WITH FEAR",
        "IT'S AN UNPLEASANT THING TO HAVE TO SAY HE BLURTED OUT",
        "MR. SMITH PAID FIVE DOLLARS FOR THE BOOK",
        "Corrected text: the music came nearer and he recalled the words",
        "<think></think>WE WALKED ABOUT THE FIELDS AND THE GARDEN",
    ]

    @pytest.mark.parametrize("text", SENTENCES)
    def test_normalize_twice_equals_once(self, text):
        once = normalize_for_wer(text)
        twice = normalize_for_wer(once)
        assert twice == once

    def test_known_number_collision_edge(self):
        """已知边界：数字化后出现 "3 s" 会被第二轮折叠为 "3s"。

        whisper-normalizer 1.0.1 对 ``RICHARD THE THREE S GHOSTS`` 首轮产出
        ``richard the 3 s ghosts``，再归一化一次变成 ``richard the 3s ghosts``。
        该文本在库中仅 1 条（3080-5032-0006），且评测管线对 ref/hyp 各只归一化
        一次，因此不影响 summary.csv；此处显式钉住行为，防止版本漂移被静默吞掉。
        """
        first = normalize_for_wer("RICHARD THE THREE S GHOSTS")
        second = normalize_for_wer(first)
        assert first == "richard the 3 s ghosts"
        assert second == "richard the 3s ghosts"
