#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""独立测量 wav2vec2 + pyctcdecode Beam-1 基线的全量推理耗时与 RTF。

背景：summary.csv 中 acoustic-beam1-<split> 行原先是补录的，test-clean 的
total_infer_sec 与 greedy 行完全相同（114.936 s），缺少独立计时。本脚本
按 extract_nbest.py 的同一条流水线（wav2vec2 前向 + pyctcdecode 束搜索，
beam_width=32，取 nbest[0] 作为 Beam-1）重跑一次计时，用于补测。

与 extract_nbest.py 的区别：
  * 不写 outputs/nbest 缓存，不写 summary.csv，只输出计时与 WER 复核；
  * 计时范围与 InferenceProfiler.track() 一致（模型加载之后、逐条循环全程）。

用法：
    export HF_HUB_OFFLINE=1
    python scripts/time_acoustic_beam1.py --split test-clean
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from common.metrics import compute_wer  # noqa: E402
from common.profiler import InferenceProfiler, cuda_cleanup  # noqa: E402
from route_a_ger.extract_nbest import (  # noqa: E402
    BEAM_WIDTH,
    N_BEST,
    build_decoder,
    extract_one,
    load_model,
)

logger = logging.getLogger("time_acoustic_beam1")


def main() -> int:
    parser = argparse.ArgumentParser(description="独立计时 wav2vec2 + pyctcdecode Beam-1 基线")
    parser.add_argument("--split", default="test-clean")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="清单路径；默认 data/manifests/<split>.jsonl",
    )
    parser.add_argument("--model", default="facebook/wav2vec2-base-100h")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--beam_width", type=int, default=BEAM_WIDTH)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="计时结果 JSON 输出路径（可选）"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    manifest = args.manifest or Path(f"data/manifests/{args.split}.jsonl")
    records = [json.loads(line) for line in open(manifest, encoding="utf-8")]
    if args.max_samples:
        records = records[: args.max_samples]
    logger.info("split=%s 读入 %d 条样本", args.split, len(records))

    processor, model = load_model(args.device, args.model)
    decoder = build_decoder(processor)

    profiler = InferenceProfiler()
    hyps: list[str] = []
    refs: list[str] = []
    failed = 0
    total_audio = 0.0

    with profiler.track():
        for i, rec in enumerate(records):
            try:
                _, nbest = extract_one(
                    rec["audio_path"],
                    processor,
                    model,
                    decoder,
                    args.device,
                    n_best=N_BEST,
                    beam_width=args.beam_width,
                )
            except Exception as exc:  # noqa: BLE001 - 单条失败不中断计时
                logger.error("样本 %s 失败：%s", rec["id"], exc)
                failed += 1
                continue
            if not nbest:
                failed += 1
                continue
            hyps.append(nbest[0]["text"])  # Beam-1 = 束搜索最高分候选
            refs.append(rec["text"])
            total_audio += rec["duration"]
            if (i + 1) % 500 == 0:
                logger.info("进度 %d/%d", i + 1, len(records))

    infer_sec = profiler.total_infer_sec  # 未取整原值
    stats = profiler.finalize(total_audio_sec=max(total_audio, 1e-6))
    wer = compute_wer(refs, hyps)

    result = {
        "split": args.split,
        "n": len(refs),
        "failed": failed,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_audio_sec": total_audio,
        "total_infer_sec_raw": infer_sec,
        "total_infer_sec": stats["total_infer_sec"],
        "rtf_raw": infer_sec / total_audio,
        "rtf": stats["rtf"],
        "peak_vram_mb": stats["peak_vram_mb"],
        "wer": wer["wer"],
        "sub": wer["sub"],
        "del": wer["del"],
        "ins": wer["ins"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("已写入 %s", args.out)

    del model
    cuda_cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
