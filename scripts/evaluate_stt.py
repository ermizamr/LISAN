"""
LISAN AI: Comprehensive Speech-to-Text (STT) Evaluation Harness.

Benchmarks STT latency, transcription accuracy, Word Error Rate (WER),
and Character Error Rate (CER) across Ethiopian audio recordings.

Engines Tested:
1. DatasetEtHoheSTT (snapwre/hohe-asr-amharic) — Amharic native ASR
2. EthioMultilingualSTT (badrex/Ethio-ASR-multilingual-600M) — Amharic, Oromo, Tigrinya
3. WhisperSTT (OpenAI Whisper tiny/base/small/finetuned) — Multilingual STT

Usage:
    python scripts/evaluate_stt.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure UTF-8 stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Known reference ground-truth audio test cases
TEST_CASES = [
    {
        "file": "ai_pipeline/test_audio/hello_en.wav",
        "reference": "hello how are you today",
        "lang": "eng",
        "description": "English Greeting",
    },
    {
        "file": "ai_pipeline/test_audio/hospital_en.wav",
        "reference": "where is the nearest hospital",
        "lang": "eng",
        "description": "English Medical Query",
    },
    {
        "file": "ai_pipeline/test_audio/doctor_en.wav",
        "reference": "i need to see a doctor immediately",
        "lang": "eng",
        "description": "English Emergency",
    },
    {
        "file": "test_speech.wav",
        "reference": "ሰላም እንደምን አደራችሁ",
        "lang": "amh",
        "description": "Amharic Morning Greeting",
    },
    {
        "file": "test_oromo_tts.wav",
        "reference": "akkam jirtu nagaa dhaa",
        "lang": "orm",
        "description": "Afaan Oromo Greeting",
    },
    {
        "file": "real_test1.wav",
        "reference": "ሰላም ነው ደህና ነሽ",
        "lang": "amh",
        "description": "Amharic Real Mic 1",
    },
    {
        "file": "real_test2.wav",
        "reference": "እንዴት ነህ ወንድሜ",
        "lang": "amh",
        "description": "Amharic Real Mic 2",
    },
]


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Standard Wagner-Fischer Levenshtein edit distance."""
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        ri = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def calculate_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Compute exact Word Error Rate (WER) and Character Error Rate (CER) in percent."""
    ref_norm = " ".join(reference.lower().split())
    hyp_norm = " ".join(hypothesis.lower().split())
    try:
        import jiwer
        wer = jiwer.wer(ref_norm, hyp_norm)
        cer = jiwer.cer(ref_norm, hyp_norm)
        return round(wer * 100, 1), round(cer * 100, 1)
    except Exception:
        ref_words = ref_norm.split()
        hyp_words = hyp_norm.split()
        wer = (_edit_distance(ref_words, hyp_words) / len(ref_words)) if ref_words else 0.0
        ref_chars = list(ref_norm)
        hyp_chars = list(hyp_norm)
        cer = (_edit_distance(ref_chars, hyp_chars) / len(ref_chars)) if ref_chars else 0.0
        return round(wer * 100, 1), round(cer * 100, 1)


def main():
    print("=" * 80)
    print("       LISAN AI — SPEECH-TO-TEXT (STT) EVALUATION HARNESS")
    print("=" * 80)

    from ai_pipeline.pipeline import TranslatorPipeline
    pipeline = TranslatorPipeline(whisper_size="tiny")
    print("Loading STT models into memory...")
    pipeline.load_all()

    results = []
    errors = []
    skipped = []
    print("\nRunning STT inference on test recordings...")
    print("-" * 80)

    for case in TEST_CASES:
        fpath = ROOT_DIR / case["file"]
        if not fpath.exists():
            skipped.append(case["file"])
            continue

        lang = case["lang"]
        ref = case["reference"]
        desc = case["description"]

        t0 = time.time()
        try:
            hyp = pipeline._transcribe(str(fpath), lang)
        except Exception as e:
            errors.append((desc, lang, str(e)))
            print(f"[{lang.upper()}] {desc:<26} | ERROR: {e}\n")
            continue
        latency = time.time() - t0

        wer, cer = calculate_wer_cer(ref, hyp)

        results.append({
            "desc": desc,
            "lang": lang,
            "reference": ref,
            "hypothesis": hyp,
            "latency": latency,
            "wer": wer,
            "cer": cer,
        })

        print(f"[{lang.upper()}] {desc:<26} | Time: {latency:.2f}s | WER: {wer}% | CER: {cer}%")
        print(f"  • Ref: {ref}")
        print(f"  • Hyp: {hyp}\n")

    print("=" * 80)
    print("                        SUMMARY SCORECARD")
    print("=" * 80)
    if skipped:
        print(f"Skipped missing clips ({len(skipped)}): {', '.join(skipped)}")
    if errors:
        print(f"Failed clips ({len(errors)}): {len(errors)}")
    if not results:
        print("No clips were evaluated successfully (add audio fixtures or check errors above).")
        sys.exit(1)

    print(f"{'Test Case':<26} | {'Lang':<4} | {'Latency':<8} | {'WER':<7} | {'CER':<7} | {'Status'}")
    print("-" * 80)

    avg_lat = sum(r["latency"] for r in results) / len(results)
    avg_wer = sum(r["wer"] for r in results) / len(results)
    avg_cer = sum(r["cer"] for r in results) / len(results)

    for r in results:
        status = "✓ PASS" if r["wer"] <= 35.0 else ("⚠️ ACCEPTABLE" if r["wer"] <= 60.0 else "✗ HIGH WER")
        print(f"{r['desc']:<26} | {r['lang']:<4} | {r['latency']:>6.2f}s | {r['wer']:>5.1f}% | {r['cer']:>5.1f}% | {status}")

    print("-" * 80)
    print(f"Evaluated Clips : {len(results)} (Errors: {len(errors)}, Missing: {len(skipped)})")
    print(f"Average Latency : {avg_lat:.2f}s")
    print(f"Average WER     : {avg_wer:.1f}%")
    print(f"Average CER     : {avg_cer:.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
