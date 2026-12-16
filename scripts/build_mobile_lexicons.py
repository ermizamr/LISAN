"""Build compact frequency-ranked unigram lexicons for on-device mobile CTC beam search.

Reads existing HornMT benchmarks, data/lexicon/*_unigrams.txt, and translation_memory.db
to produce small (~150-350 KB) per-language word lists in:
  ethiopian_translator/assets/models/ethio_stt/lexicons/{amh,orm,tir,som}.txt

Format: one word per line, ordered most-frequent first (so the mobile decoder can derive
rank-based log-prior scores with minimal file size and instant load time).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import sqlite3

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "ethiopian_translator" / "assets" / "models" / "ethio_stt" / "lexicons"

LANGS = ("amh", "orm", "tir", "som")
MAX_WORDS_PER_LANG = 25_000
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", flags=re.UNICODE)


def extract_words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text) if len(w) >= 2]


def build_mobile_lexicons() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {lang: Counter() for lang in LANGS}

    # 1. HornMT corpora (high-weight gold vocabulary)
    for lang in LANGS:
        for rel in (f"benchmarks/hornmt_{lang}.txt", f"hornmt/{lang}.txt"):
            fpath = DATA_DIR / rel
            if fpath.exists():
                for line in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
                    for w in extract_words(line):
                        counts[lang][w] += 3

    # 2. Translation memory conversational phrases (high weight for spoken queries)
    tm_db = DATA_DIR / "translation_memory.db"
    if tm_db.exists():
        conn = sqlite3.connect(f"file:{tm_db}?mode=ro", uri=True)
        try:
            for src_lang, src_text, tgt_lang, tgt_text in conn.execute(
                "SELECT src_lang, source_text, tgt_lang, target_text FROM translation_memory"
            ):
                if src_lang in counts and src_text:
                    counts[src_lang].update(extract_words(src_text))
                if tgt_lang in counts and tgt_text:
                    counts[tgt_lang].update(extract_words(tgt_text))
        finally:
            conn.close()

    # 3. Existing unigram files as coverage tail (weight 1)
    for lang in LANGS:
        lex_file = DATA_DIR / "lexicon" / f"{lang}_unigrams.txt"
        if lex_file.exists():
            for line in lex_file.read_text(encoding="utf-8", errors="replace").splitlines():
                w = line.strip().lower()
                if len(w) >= 2 and w not in counts[lang]:
                    counts[lang][w] = 1

    # 4. Write compact top-N frequency-ordered lists
    for lang in LANGS:
        top_words = [w for w, _ in counts[lang].most_common(MAX_WORDS_PER_LANG)]
        out_path = OUT_DIR / f"{lang}.txt"
        out_path.write_text("\n".join(top_words) + "\n", encoding="utf-8")
        size_kb = out_path.stat().st_size / 1024
        print(f"OK {lang}: {len(top_words):,} words -> {out_path.relative_to(ROOT_DIR)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    build_mobile_lexicons()
