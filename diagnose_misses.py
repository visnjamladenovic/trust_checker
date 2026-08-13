"""
diagnose_misses.py
Analyse which real phishing emails the hybrid model misses (predicts as legitimate).

Run after tc_external_eval.py has produced external_eval_cybersectony_phish.csv.
Tells us what the 11% missed phishing have in common, so we know what to add to training.

Usage:
    python diagnose_misses.py
"""

import re
from collections import Counter
from pathlib import Path

import pandas as pd

CSV = Path("trust_check_outputs/external_eval_cybersectony_phish.csv")

df = pd.read_csv(CSV)
print(f"Total phishing emails: {len(df)}")

missed = df[df["predicted_binary"] == 0].copy()
caught = df[df["predicted_binary"] == 1].copy()
print(f"Caught: {len(caught)} ({len(caught)/len(df)*100:.1f}%)")
print(f"Missed: {len(missed)} ({len(missed)/len(df)*100:.1f}%)\n")

# ── 1. Length ────────────────────────────────────────────
missed["len"] = missed["text"].astype(str).str.len()
caught["len"] = caught["text"].astype(str).str.len()
print("=== TEXT LENGTH (chars) ===")
print(f"Missed — median {missed['len'].median():.0f}, mean {missed['len'].mean():.0f}, "
      f"min {missed['len'].min():.0f}, max {missed['len'].max():.0f}")
print(f"Caught — median {caught['len'].median():.0f}, mean {caught['len'].mean():.0f}\n")

# Short messages much more likely to be missed?
short_missed = (missed["len"] < 100).sum()
short_caught = (caught["len"] < 100).sum()
print(f"Very short (<100 chars): {short_missed} missed vs {short_caught} caught")
print(f"  → {short_missed/(short_missed+short_caught)*100:.0f}% of short phishing is missed\n")

# ── 2. Confidence of misses ──────────────────────────────
print("=== P(legitimate) ON MISSED PHISHING ===")
print(missed["score_legitimate"].describe().round(3).to_string())
borderline = missed[missed["score_legitimate"] < 0.7]
confident  = missed[missed["score_legitimate"] >= 0.7]
print(f"\nBorderline misses (0.5-0.7): {len(borderline)} ({len(borderline)/max(1,len(missed))*100:.0f}%)")
print(f"Confident misses  (>=0.7):   {len(confident)} ({len(confident)/max(1,len(missed))*100:.0f}%)\n")

# ── 3. Vocabulary: what words appear in misses but not catches ──
def top_words(series, n=25):
    words = Counter()
    for t in series.astype(str):
        for w in re.findall(r"[a-z]{3,}", t.lower()):
            words[w] += 1
    return words

missed_words = top_words(missed["text"])
caught_words = top_words(caught["text"])
missed_total = sum(missed_words.values()) or 1
caught_total = sum(caught_words.values()) or 1

# words over-represented in misses relative to catches
over = []
for w, c in missed_words.items():
    if c < 5:
        continue
    missed_rate = c / missed_total
    caught_rate = caught_words.get(w, 0) / caught_total
    ratio = missed_rate / (caught_rate + 1e-9)
    over.append((w, c, ratio))

over.sort(key=lambda x: -x[2])
print("=== WORDS OVER-REPRESENTED IN MISSED PHISHING ===")
print("(word, count in misses, how many times more common than in caught)")
for w, c, ratio in over[:20]:
    print(f"  {w}: {c}×  ({ratio:.1f}x more common in misses)")
print()

# ── 4. Samples ───────────────────────────────────────────
print("=== 12 CONFIDENT MISSED PHISHING (model sure they're legit) ===")
for _, row in confident.sort_values("score_legitimate", ascending=False).head(12).iterrows():
    print(f"[P_legit={row['score_legitimate']:.3f}] {str(row['text'])[:200]}")
    print()