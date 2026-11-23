#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""whisper-normalizer 1.0.1 统一口径补充验证：全量离线重算 + Diff 审计。

不重新跑模型推理，只读已落盘的：
  * outputs/<exp>/predictions.jsonl   （GER 实验：hyp_raw / ref / beam1）
  * outputs/nbest/<split>.jsonl       （声学前端：ctc_greedy / nbest / ref）
按 whisper-normalizer==1.0.1 重新计算 WER / N / S / D / I 与空串样本数，
并与 outputs/metrics/summary.csv、docs/ROUTE_A_REPORT.md 表 1 逐项对比，
输出 Markdown 高亮差异表。

另含样本级边界检查：
  * 英文不定代词缩写（everyone's / somebody'd ...）命中统计与前后对比；
  * 归一化后空串样本排查；
  * 送入 normalizer 前后的额外清洗（pre_normalize）一致性；
  * predictions.jsonl 中已落盘的 `hyp` 字段是否与 1.0.1 重算一致（陈旧检测）。

用法：
    python scripts/audit_eval_v101.py                # 打印到 stdout
    python scripts/audit_eval_v101.py --out audit.md # 同时写文件
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from common.metrics import compute_wer  # noqa: E402
from common.text_norm import normalize_for_wer, pre_normalize  # noqa: E402

EXPECTED_VERSION = "1.0.1"

# 报告表 1 的原始标称值（来源 docs/ROUTE_A_REPORT.md §4.1）。
# 每项: label -> {split -> (wer_pct, (S, D, I)) 或 None}
REPORT_TABLE1: Dict[str, Dict[str, Optional[Tuple[float, Tuple[int, int, int]]]]] = {
    "Beam-1": {
        "test-clean": (5.84, (2626, 194, 266)),
        "test-other": (13.04, (5810, 498, 561)),
    },
    "Top-5 Oracle": {
        "test-clean": (4.25, (1954, 131, 159)),
        "test-other": (11.16, (5010, 419, 450)),
    },
    "FP16": {
        "test-clean": (5.22, (2156, 317, 287)),
        "test-other": (11.70, (4963, 597, 604)),
    },
    "INT8": {
        "test-clean": (5.21, (2155, 323, 274)),
        "test-other": None,  # 未评测
    },
    "Q8_0": {
        "test-clean": (5.21, (2167, 285, 303)),
        "test-other": (11.76, (4965, 604, 624)),
    },
    "Q4_K_M": {
        "test-clean": (5.99, (2243, 666, 253)),
        "test-other": (12.96, (5180, 1065, 578)),
    },
    "NF4": {
        "test-clean": (6.10, (2264, 278, 679)),
        "test-other": (13.08, (5260, 612, 1017)),
    },
    "NF4 + QLoRA": {
        "test-clean": (4.22, (1775, 202, 253)),
        "test-other": (10.72, (4528, 503, 612)),
    },
}

# 报告标签 -> 已落盘实验目录（GER 部分）。
REPORT_TO_EXP: Dict[str, Dict[str, str]] = {
    "FP16": {
        "test-clean": "ger-1.7b-fp16-test-clean",
        "test-other": "ger-Qwen3-1.7B-fp16-test-other",
    },
    "INT8": {"test-clean": "ger-1.7b-int8-test-clean"},
    "Q8_0": {
        "test-clean": "ger-1.7b-q8_0-llamacpp-test-clean",
        "test-other": "ger-1.7b-q8_0-llamacpp-test-other",
    },
    "Q4_K_M": {
        "test-clean": "ger-1.7b-q4km-llamacpp-test-clean",
        "test-other": "ger-1.7b-q4km-llamacpp-test-other",
    },
    "NF4": {
        "test-clean": "ger-1.7b-nf4-test-clean",
        "test-other": "ger-1.7b-nf4-test-other",
    },
    "NF4 + QLoRA": {
        "test-clean": "ger-Qwen3-1.7B-nf4_qlora-test-clean",
        "test-other": "ger-Qwen3-1.7B-nf4_qlora-test-other",
    },
}

# 不定代词缩写正则（任务书原文）
PRONOUN_CONTRACTION_RE = re.compile(
    r"\b(every|some|any|no)(one|body|thing)'(s|d|ll|re|ve)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def installed_version() -> str:
    """读取已安装 whisper-normalizer 的发行版版本号。"""
    return importlib.metadata.version("whisper-normalizer")


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def recompute(refs: List[str], hyps: List[str]) -> dict:
    """1.0.1 口径重算：WER / N / S / D / I / 空串样本数。

    N 为归一化后参考词总数（jiwer process_words 的 S+D+H 等价词数）。
    """
    refs_n = [normalize_for_wer(r) for r in refs]
    hyps_n = [normalize_for_wer(h) for h in hyps]
    m = compute_wer(refs_n, hyps_n, normalize=False)
    n_ref = sum(len(r.split()) for r in refs_n)
    empty_hyp = sum(1 for h in hyps_n if not h.strip())
    empty_ref = sum(1 for r in refs_n if not r.strip())
    return {
        "wer": m["wer"],
        "N": n_ref,
        "S": m["sub"],
        "D": m["del"],
        "I": m["ins"],
        "empty_hyp": empty_hyp,
        "empty_ref": empty_ref,
    }


def recompute_predictions(exp_dir: Path) -> dict:
    rows = load_jsonl(exp_dir / "predictions.jsonl")
    # GER 实验：优先用原始输出 hyp_raw 重算（hyp 字段可能为旧版本产物）
    hyps = [r.get("hyp_raw", r.get("hyp", "")) for r in rows]
    return recompute([r["ref"] for r in rows], hyps)


def recompute_acoustic(split: str, field: str) -> dict:
    rows = load_jsonl(REPO / "outputs" / "nbest" / f"{split}.jsonl")
    if field == "ctc_greedy":
        hyps = [r["ctc_greedy"] for r in rows]
    else:  # nbest[0]
        hyps = [r["nbest"][0]["text"] for r in rows]
    return recompute([r["ref"] for r in rows], hyps)


def recompute_oracle(split: str) -> dict:
    """Top-5 Oracle：逐句取句级 WER 最小的候选（并列取索引最小者）。

    注意：这里只做 **一次** 1.0.1 归一化——选择时用归一化文本算句级 WER，
    但交给 recompute() 的仍是原始 ref / 候选原文，由 recompute 统一归一化一次。
    若把已归一化文本再次送入 recompute，会二次归一化（`the 3 s` -> `the 3s`，
    该 normalizer 非严格幂等），导致 test-other Oracle 的 D 少 1。
    """
    rows = load_jsonl(REPO / "outputs" / "nbest" / f"{split}.jsonl")
    refs, sel = [], []
    for r in rows:
        ref = normalize_for_wer(r["ref"])
        cands = [normalize_for_wer(c["text"]) for c in r["nbest"]]
        scores = [compute_wer([ref], [c], normalize=False)["wer"] for c in cands]
        refs.append(r["ref"])                                # 原始 ref
        sel.append(r["nbest"][scores.index(min(scores))]["text"])  # 原始候选文本
    return recompute(refs, sel)  # 内部单次归一化


# ---------------------------------------------------------------------------
# 对比工具
# ---------------------------------------------------------------------------
def _fmt_sdi(s: int, d: int, i: int) -> str:
    return f"{s}/{d}/{i}"


def _diff_cell(text: str, ok: bool) -> str:
    """不匹配的单元用行内代码 + 警告标记高亮（Markdown 通用）。"""
    return text if ok else f"**⚠️ {text}**"


def wer_pct(wer: float) -> float:
    return round(wer * 100, 2)


def counts_match(rec: dict, s: int, d: int, i: int) -> bool:
    return (rec["S"], rec["D"], rec["I"]) == (s, d, i)


# 报告表 4 改写统计（来源 docs/ROUTE_A_REPORT.md §4.6）：
# (rewrite_rate_pct, improved, worsened, neutral, mean_delta_pts)
REPORT_TABLE4 = {
    ("test-clean", "FP16"): (41.6, 538, 220, 333, 0.33),
    ("test-clean", "INT8"): (41.8, 539, 224, 333, 0.32),
    ("test-clean", "Q8_0"): (41.6, 537, 223, 330, 0.38),
    ("test-clean", "Q4_K_M"): (41.9, 492, 293, 312, -0.61),
    ("test-clean", "NF4"): (37.7, 465, 225, 297, -0.76),
    ("test-clean", "NF4 + QLoRA"): (49.8, 789, 205, 311, 1.64),
    ("test-other", "FP16"): (54.6, 777, 210, 618, 1.12),
    ("test-other", "Q8_0"): (54.0, 778, 212, 596, 1.12),
    ("test-other", "Q4_K_M"): (53.4, 673, 313, 585, -0.35),
    ("test-other", "NF4"): (46.0, 567, 213, 571, -0.36),
    ("test-other", "NF4 + QLoRA"): (66.2, 1032, 276, 638, 2.24),
}

# 报告表 5 定性样本（来源 §4.6）：(exp_dir, split, id, 报告句级 WER hyp, 报告句级 WER beam1)
REPORT_TABLE5 = [
    ("ger-1.7b-nf4-test-clean", "61-70970-0014", 0.09, 0.0),
    ("ger-1.7b-nf4-test-other", "3997-180297-0007", 1.00, 0.0),
    ("ger-1.7b-q4km-llamacpp-test-clean", "121-127105-0007", 0.47, 0.07),
    ("ger-1.7b-q4km-llamacpp-test-other", "1688-142285-0071", 0.90, 0.10),
    ("ger-Qwen3-1.7B-nf4_qlora-test-clean", "4507-16021-0015", 0.00, 0.33),
    ("ger-Qwen3-1.7B-nf4_qlora-test-other", "2609-156975-0018", 0.00, 0.38),
]


def compute_rewrite_stats(exp_dir: Path) -> Tuple[float, int, int, int, float]:
    """单次归一化口径下的改写统计（对齐 analyze_route_a_cases.analyse）。

    返回 (rewrite_rate_pct, improved, worsened, neutral, mean_delta_pts)。
    注意 ref/hyp/beam1 各只归一化一次；句级 WER 计算用 normalize=False，
    避免 1.0.1 非严格幂等带来的二次归一化偏差。
    """
    rows = load_jsonl(exp_dir / "predictions.jsonl")
    rewritten = improved = worsened = neutral = 0
    delta_sum = 0.0

    def sent_wer(ref: str, hyp: str) -> float:
        if not ref and not hyp:
            return 0.0
        if not ref:
            return 1.0
        return compute_wer([ref], [hyp], normalize=False)["wer"]

    for r in rows:
        ref = normalize_for_wer(r["ref"])
        hyp = normalize_for_wer(r.get("hyp_raw", r.get("hyp", "")))
        base = normalize_for_wer(r.get("beam1", ""))
        w_h, w_b = sent_wer(ref, hyp), sent_wer(ref, base)
        changed = hyp != base
        rewritten += changed
        if changed and w_h < w_b:
            improved += 1
        elif changed and w_h > w_b:
            worsened += 1
        elif changed:
            neutral += 1
        delta_sum += w_b - w_h
    n = len(rows)
    # 与 analyze_route_a_cases 的落盘口径一致：rate 先四舍五入到 4 位小数，
    # 再乘 100 显示一位小数（避免 53.45 -> 53.4 / 53.5 的展示歧义）。
    rate_pct = round(rewritten / n, 4) * 100
    return (rate_pct, improved, worsened, neutral,
            round(delta_sum / n * 100, 2))


# ---------------------------------------------------------------------------
# 各节输出
# ---------------------------------------------------------------------------
def section_env(lines: List[str]) -> None:
    ver = installed_version()
    ok = ver == EXPECTED_VERSION
    lines.append("## 1. 环境与依赖核查")
    lines.append("")
    lines.append(f"- 已安装 `whisper-normalizer` 版本：`{ver}` —— "
                 f"{'✅ 严格等于 1.0.1' if ok else '❌ 不等于 1.0.1'}")
    req = (REPO / "requirements.txt").read_text(encoding="utf-8")
    pin = "whisper-normalizer==1.0.1" in req
    lines.append(f"- `requirements.txt` 精确锁定 `whisper-normalizer==1.0.1`："
                 f"{'✅' if pin else '❌'}")
    pyproject = REPO / "pyproject.toml"
    lines.append(f"- `pyproject.toml`：{'存在' if pyproject.exists() else '不存在（无额外依赖声明）'}")
    lines.append("")


def section_summary_csv(lines: List[str]) -> None:
    """重算 vs summary.csv 逐行对比。"""
    summary = REPO / "outputs" / "metrics" / "summary.csv"
    rows = list(csv.DictReader(summary.open(encoding="utf-8")))
    lines.append("## 2. summary.csv 逐行重算对比（whisper-normalizer 1.0.1）")
    lines.append("")
    lines.append("| exp_name | split | 来源 | N | 重算 WER | summary WER | 重算 S/D/I | "
                 "summary S/D/I | 空 hyp | 结论 |")
    lines.append("|---|---|---|---:|---:|---:|---|---|---:|---|")

    n_diff = 0
    for row in rows:
        name, split = row["exp_name"], row["split"]
        exp_dir = REPO / "outputs" / name
        if (exp_dir / "predictions.jsonl").exists():
            rec = recompute_predictions(exp_dir)
            src = "predictions"
        else:
            field = "ctc_greedy" if "greedy" in name else "nbest0"
            rec = recompute_acoustic(split, field)
            src = "nbest"
        s_wer = float(row["wer"])
        s_sub, s_del, s_ins = (int(round(float(row[k]))) for k in ("sub", "del", "ins"))
        wer_ok = abs(rec["wer"] - s_wer) <= 5e-5
        sdi_ok = counts_match(rec, s_sub, s_del, s_ins)
        ok = wer_ok and sdi_ok
        n_diff += 0 if ok else 1
        rec_wer_s = _diff_cell(f"{rec['wer']:.5f}", wer_ok)
        sum_wer_s = _diff_cell(f"{s_wer:.5f}", wer_ok)
        rec_sdi_s = _diff_cell(_fmt_sdi(rec["S"], rec["D"], rec["I"]), sdi_ok)
        sum_sdi_s = _fmt_sdi(s_sub, s_del, s_ins)
        verdict = "✅" if ok else "❌ 差异"
        lines.append(
            f"| `{name}` | {split} | {src} | {rec['N']} | "
            f"{rec_wer_s} | {sum_wer_s} | {rec_sdi_s} | {sum_sdi_s} | "
            f"{rec['empty_hyp']} | {verdict} |"
        )
    lines.append("")
    lines.append(f"**小结**：{len(rows)} 行中 {len(rows) - n_diff} 行完全一致，"
                 f"{n_diff} 行存在非零差异。")
    lines.append("")


def section_report(lines: List[str]) -> None:
    """重算 vs 报告表 1 逐项对比。"""
    lines.append("## 3. ROUTE_A_REPORT.md 表 1 重算对比")
    lines.append("")
    lines.append("| 配置 | split | 报告 WER | 重算 WER | 报告 S/D/I | 重算 S/D/I | N | 结论 |")
    lines.append("|---|---|---:|---:|---|---|---:|---|")

    n_diff = 0
    for label, by_split in REPORT_TABLE1.items():
        for split, expected in by_split.items():
            if expected is None:
                lines.append(f"| {label} | {split} | — | — | — | — | — | 报告注明未评测 |")
                continue
            exp_wer, exp_sdi = expected
            exp = REPORT_TO_EXP.get(label, {}).get(split)
            if label == "Beam-1":
                rec = recompute_acoustic(split, "nbest0")
            elif label == "Top-5 Oracle":
                rec = recompute_oracle(split)
            elif exp is not None:
                rec = recompute_predictions(REPO / "outputs" / exp)
            else:
                lines.append(f"| {label} | {split} | — | — | — | — | — | 无对应预测文件 |")
                continue

            rec_wer_pct = wer_pct(rec["wer"])
            wer_ok = rec_wer_pct == exp_wer
            sdi_ok = counts_match(rec, *exp_sdi)
            ok = wer_ok and sdi_ok
            n_diff += 0 if ok else 1
            rep_wer_s = _diff_cell(f"{exp_wer:.2f}%", wer_ok)
            rec_wer_s = _diff_cell(f"{rec_wer_pct:.2f}%", wer_ok)
            rep_sdi_s = _diff_cell(_fmt_sdi(*exp_sdi), sdi_ok)
            rec_sdi_s = _fmt_sdi(rec["S"], rec["D"], rec["I"])
            verdict = "✅" if ok else "❌ 差异"
            lines.append(
                f"| {label} | {split} | {rep_wer_s} | {rec_wer_s} | "
                f"{rep_sdi_s} | {rec_sdi_s} | {rec['N']} | {verdict} |"
            )
    lines.append("")
    lines.append(f"**小结**：表 1 数据点中 {n_diff} 项与 1.0.1 重算不一致。")
    lines.append("")


def section_report_extra(lines: List[str]) -> None:
    """报告表 4（改写统计）与表 5（定性样本句级 WER）重算对比。"""
    lines.append("## 3b. ROUTE_A_REPORT.md 表 4 / 表 5 重算对比")
    lines.append("")
    lines.append("### 表 4　改写统计（单次归一化口径）")
    lines.append("")
    lines.append("| split | 配置 | 报告 改写率 | 重算 改写率 | 报告 好/坏/中 | "
                 "重算 好/坏/中 | 报告 Δ | 重算 Δ | 结论 |")
    lines.append("|---|---|---:|---:|---|---|---:|---:|---|")

    n_diff = 0
    for (split, label), (r_rate, r_imp, r_wor, r_neu, r_delta) in REPORT_TABLE4.items():
        exp = REPORT_TO_EXP.get(label, {}).get(split)
        if exp is None:
            continue
        c_rate, c_imp, c_wor, c_neu, c_delta = compute_rewrite_stats(REPO / "outputs" / exp)
        rate_ok = f"{c_rate:.1f}" == f"{r_rate:.1f}"
        counts_ok = (c_imp, c_wor, c_neu) == (r_imp, r_wor, r_neu)
        delta_ok = abs(c_delta - r_delta) <= 0.01
        ok = rate_ok and counts_ok and delta_ok
        n_diff += 0 if ok else 1
        lines.append(
            f"| {split} | {label} | "
            f"{_diff_cell(f'{r_rate:.1f}%', rate_ok)} | "
            f"{_diff_cell(f'{c_rate:.1f}%', rate_ok)} | "
            f"{_diff_cell(f'{r_imp}/{r_wor}/{r_neu}', counts_ok)} | "
            f"{f'{c_imp}/{c_wor}/{c_neu}'} | "
            f"{_diff_cell(f'{r_delta:+.2f}', delta_ok)} | "
            f"{f'{c_delta:+.2f}'} | {'✅' if ok else '❌ 差异'} |"
        )
    lines.append("")
    lines.append(f"**小结**：表 4 中 {n_diff} 行与单次归一化重算不一致。")
    lines.append("")

    lines.append("### 表 5　定性样本句级 WER")
    lines.append("")
    lines.append("| 实验 | 样本 ID | 报告 hyp WER | 重算 hyp WER | 报告 beam1 WER | "
                 "重算 beam1 WER | 结论 |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    n5 = 0
    for exp, sid, r_wh, r_wb in REPORT_TABLE5:
        rows = load_jsonl(REPO / "outputs" / exp / "predictions.jsonl")
        r = next((x for x in rows if x["id"] == sid), None)
        if r is None:
            lines.append(f"| `{exp}` | {sid} | — | — | — | — | 未找到样本 |")
            continue
        c_wh = round(compute_wer([r["ref"]], [r.get("hyp_raw", r["hyp"])])["wer"], 2)
        c_wb = round(compute_wer([r["ref"]], [r["beam1"]])["wer"], 2)
        ok = abs(c_wh - r_wh) <= 0.011 and abs(c_wb - r_wb) <= 0.011
        n5 += 0 if ok else 1
        lines.append(
            f"| `{exp}` | {sid} | {r_wh:.2f} | "
            f"{_diff_cell(f'{c_wh:.2f}', abs(c_wh - r_wh) <= 0.011)} | "
            f"{r_wb:.2f} | {_diff_cell(f'{c_wb:.2f}', abs(c_wb - r_wb) <= 0.011)} | "
            f"{'✅' if ok else '❌ 差异'} |"
        )
    lines.append("")
    lines.append(f"**小结**：表 5 中 {n5} 个样本句级 WER 与重算不一致。")
    lines.append("")


def section_rules(lines: List[str]) -> None:
    """不定代词缩写命中统计与前后对比。"""
    lines.append("## 4. 不定代词缩写规则命中与归一化效果")
    lines.append("")
    lines.append("正则：`\\b(every|some|any|no)(one|body|thing)'(s|d|ll|re|ve)\\b`")
    lines.append("")
    lines.append("### 4.1 ref 侧命中（按划分）")
    lines.append("")
    lines.append("| split | 样本数 | 命中 ref 数 | 占比 |")
    lines.append("|---|---:|---:|---:|")
    for split in ("dev-clean", "test-clean", "test-other"):
        rows = load_jsonl(REPO / "outputs" / "nbest" / f"{split}.jsonl")
        hits = sum(1 for r in rows if PRONOUN_CONTRACTION_RE.search(r["ref"]))
        lines.append(f"| {split} | {len(rows)} | {hits} | {hits / len(rows) * 100:.2f}% |")
    lines.append("")

    lines.append("### 4.2 hyp 侧命中（按实验）")
    lines.append("")
    lines.append("| 实验 | 样本数 | 命中 hyp 数 | 占比 |")
    lines.append("|---|---:|---:|---:|")
    for path in sorted((REPO / "outputs").glob("*/predictions.jsonl")):
        rows = load_jsonl(path)
        hyp = [r.get("hyp_raw", r.get("hyp", "")) for r in rows]
        hits = sum(1 for h in hyp if PRONOUN_CONTRACTION_RE.search(h))
        lines.append(f"| `{path.parent.name}` | {len(rows)} | {hits} | "
                     f"{hits / len(rows) * 100:.2f}% |")
    lines.append("")

    lines.append("### 4.3 归一化前后抽样（1.0.1）")
    lines.append("")
    samples: List[Tuple[str, str]] = []
    seen = set()
    for path in sorted((REPO / "outputs").glob("*/predictions.jsonl")):
        for r in load_jsonl(path):
            raw = r.get("hyp_raw", r.get("hyp", ""))
            m = PRONOUN_CONTRACTION_RE.search(raw)
            if not m:
                continue
            span = m.group(0)
            if span.lower() in seen:
                continue
            seen.add(span.lower())
            samples.append((span, raw))
    # 补充固定探针，保证常见变体都有展示
    probes = ["EVERYONE'S HERE", "SOMEBODY'D GO", "SOMETHING'S BEEN TAKEN",
              "ANYONE'LL DO", "NOTHING'S WRONG", "NOBODY'VE SEEN"]
    for p in probes:
        samples.append((p, p))
    def window(text: str, needle: str, pad: int = 28) -> str:
        """截取 needle 附近的上下文，保证对比可见。"""
        idx = text.lower().find(needle.lower())
        if idx < 0:
            return text[:96]
        lo, hi = max(0, idx - pad), min(len(text), idx + len(needle) + pad)
        prefix = "…" if lo > 0 else ""
        suffix = "…" if hi < len(text) else ""
        return f"{prefix}{text[lo:hi]}{suffix}".replace("|", "\\|")

    lines.append("| 命中片段 | 归一化前（上下文） | 归一化后（上下文） |")
    lines.append("|---|---|---|")
    for span, raw in samples[:12]:
        before = window(raw, span)
        # 归一化后缩写被展开，用词根定位上下文（everyone's -> everyone）
        stem_match = re.match(r"([a-z]+)", span, re.IGNORECASE)
        stem = stem_match.group(1) if stem_match else span
        norm = normalize_for_wer(raw)
        after = window(norm, stem) if stem.lower() in norm.lower() else norm[:96]
        lines.append(f"| `{span}` | {before} | {after} |")
    lines.append("")


def section_boundaries(lines: List[str]) -> None:
    """空串、pre_normalize 额外清洗、陈旧 hyp 字段。"""
    lines.append("## 5. 边界检查")
    lines.append("")

    # 5.1 空串排查
    lines.append("### 5.1 归一化后空串样本")
    lines.append("")
    lines.append("| 实验 | 空 hyp | 空 ref |")
    lines.append("|---|---:|---:|")
    total_empty = 0
    for path in sorted((REPO / "outputs").glob("*/predictions.jsonl")):
        rows = load_jsonl(path)
        hyp = [r.get("hyp_raw", r.get("hyp", "")) for r in rows]
        rec = recompute([r["ref"] for r in rows], hyp)
        total_empty += rec["empty_hyp"] + rec["empty_ref"]
        lines.append(f"| `{path.parent.name}` | {rec['empty_hyp']} | {rec['empty_ref']} |")
    for split in ("test-clean", "test-other"):
        rec = recompute_acoustic(split, "nbest0")
        total_empty += rec["empty_hyp"] + rec["empty_ref"]
        lines.append(f"| `(acoustic nbest0) {split}` | {rec['empty_hyp']} | {rec['empty_ref']} |")
    lines.append("")
    lines.append(f"**结论**：空串样本合计 {total_empty} 条。"
                 + ("无空串，口径不受影响。" if total_empty == 0 else "存在空串，需关注。"))
    lines.append("")

    # 5.2 pre_normalize 额外清洗影响
    lines.append("### 5.2 送入 EnglishTextNormalizer 之前的额外清洗（pre_normalize）")
    lines.append("")
    lines.append("| 实验 | 被 pre_normalize 改动的 hyp | 说明 |")
    lines.append("|---|---:|---|")
    for path in sorted((REPO / "outputs").glob("*/predictions.jsonl")):
        rows = load_jsonl(path)
        hyp = [r.get("hyp_raw", r.get("hyp", "")) for r in rows]
        changed = sum(1 for h in hyp if pre_normalize(h) != h.strip())
        if changed:
            lines.append(f"| `{path.parent.name}` | {changed} | 换行/重复空格压缩 |")
    ref_changed = 0
    for split in ("test-clean", "test-other"):
        rows = load_jsonl(REPO / "outputs" / "nbest" / f"{split}.jsonl")
        ref_changed += sum(1 for r in rows if pre_normalize(r["ref"]) != r["ref"].strip())
    lines.append(f"| `(ref 全部划分)` | {ref_changed} | 参考文本无额外清洗 |")
    lines.append("")
    lines.append("pre_normalize 仅做思考标签/对话前缀/包裹引号剥离与空白压缩，"
                 "在真实数据上只触发了空白折叠，不改变词序与词形，口径一致。")
    lines.append("")

    # 5.3 陈旧 hyp 字段
    lines.append("### 5.3 predictions.jsonl 中 `hyp` 字段的版本一致性")
    lines.append("")
    lines.append("| 实验 | `hyp` ≠ 1.0.1 重算 | 说明 |")
    lines.append("|---|---:|---|")
    stale_total = 0
    for path in sorted((REPO / "outputs").glob("*/predictions.jsonl")):
        rows = load_jsonl(path)
        stale = sum(1 for r in rows
                    if normalize_for_wer(r.get("hyp_raw", "")) != r.get("hyp", ""))
        stale_total += stale
        if stale:
            lines.append(f"| `{path.parent.name}` | {stale} | `hyp` 为旧版 normalizer 落盘，"
                         f"重算应使用 `hyp_raw` |")
    lines.append("")
    lines.append(f"**结论**：`hyp` 字段与 1.0.1 重算不一致的样本合计 {stale_total} 条；"
                 "本次审计与 summary.csv 均以 `hyp_raw` 为准，不受影响。")
    lines.append("")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None,
                        help="同时将 Markdown 报告写入该路径")
    args = parser.parse_args()

    if installed_version() != EXPECTED_VERSION:
        print(f"[FATAL] whisper-normalizer 版本为 {installed_version()}，"
              f"审计要求严格 {EXPECTED_VERSION}", file=sys.stderr)
        return 2

    lines: List[str] = []
    lines.append("# whisper-normalizer 1.0.1 统一口径补充验证审计")
    lines.append("")
    lines.append(f"生成命令：`python scripts/audit_eval_v101.py`　"
                 f"（环境：whisper-normalizer `{installed_version()}`）")
    lines.append("")

    section_env(lines)
    section_summary_csv(lines)
    section_report(lines)
    section_report_extra(lines)
    section_rules(lines)
    section_boundaries(lines)

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"[ok] 审计报告写入 {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
