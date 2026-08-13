"""
tc_hybrid_prep.py
TrustCheck — build a hybrid training dataset (step 7, Option A / C).

Merges a controlled sample of REAL emails into the synthetic dataset so the
model can learn from real-world examples without abandoning the synthetic base.

Two optional real sources:
  - real phishing   → labelled as a suspicious class (recovers recall)
  - real legitimate → labelled legitimate_message    (pushes FPR down further)

Real emails are held out properly: the emails added to TRAINING are drawn from a
disjoint pool from those used in evaluation. We do this by splitting the real
data here and saving both the training portion (merged into the hybrid dataset)
and a held-out evaluation portion (saved separately, never trained on).

Design choices:
  - Real phishing is mapped to a single suspicious family ("real_phish") under
    the credential_phishing label by default. Real-world phishing is dominated by
    credential/login lures, so this is a reasonable default; adjust REAL_PHISH_LABEL
    if needed.
  - Real legitimate is mapped to a "real_legit" family under legitimate_message.
  - Both get their own family names so the family-stratified split in tc_train.py
    keeps them intact as distinct families.

Usage:
    1. Set the config flags below (how many real emails, which sources).
    2. python tc_hybrid_prep.py
    3. Point tc_train.py DATASET_PATH at the hybrid CSV it produces.
    4. Retrain and evaluate as usual.

Outputs (written to OUTPUT_DIR):
    hybrid_dataset.csv                 — synthetic + real training emails (train on this)
    holdout_real_phishing_eval.csv     — real phishing NOT used in training (for eval)
    holdout_real_legit_eval.csv        — real legitimate NOT used in training (for eval)
"""

import random
from pathlib import Path
from typing import Optional

import pandas as pd
from datasets import load_dataset

# =========================================================
# CONFIG
# =========================================================
SEED = 42
random.seed(SEED)

OUTPUT_DIR = Path("trust_check_outputs")
SYNTHETIC_DATASET = OUTPUT_DIR / "augmented_dataset.csv"
HYBRID_DATASET    = OUTPUT_DIR / "hybrid_dataset.csv"

# How many real emails to add to TRAINING (per source).
# A held-out evaluation pool of equal size is kept separate and never trained on.
#
# CRITICAL: if you add real phishing, you MUST add real legitimate in equal amount.
# Real phishing and real legitimate share the same "real email" style (headers,
# formatting, tokenization). If only real phishing is added, the model learns the
# shortcut "real-email-style text = phishing" and flags ALL real email — including
# legitimate — as phishing. Adding matched real legitimate breaks that shortcut and
# forces the model to learn actual phishing semantics.
N_REAL_PHISHING_TRAIN  = 500    # real phishing added to training (kept the same)
N_REAL_LEGIT_TRAIN     = 1500   # real legitimate increased to rebalance and reduce FPR

# How many real emails to reserve for held-out evaluation (disjoint from training).
N_REAL_PHISHING_EVAL   = 2000
N_REAL_LEGIT_EVAL      = 2000

# Which suspicious label to assign real phishing.
# Real phishing is mostly credential/login lures, so credential_phishing is the default.
REAL_PHISH_LABEL = "credential_phishing"

LABELS = [
    "legitimate_message",
    "credential_phishing",
    "impersonation_or_urgent_action_fraud",
    "malicious_link_or_attachment",
]
label2id = {label: idx for idx, label in enumerate(LABELS)}

# =========================================================
# REAL DATA LOADING
# =========================================================
def load_cybersectony_emails() -> tuple:
    """Returns (legit_df, phish_df) of real emails with a 'text' column."""
    print("Loading cybersectony/PhishingEmailDetectionv2.0...")
    ds = load_dataset("cybersectony/PhishingEmailDetectionv2.0", split="train")
    df = ds.to_pandas()

    # Robustly find label/text columns
    label_col = next((c for c in df.columns if c.lower() in {"labels", "label", "class", "target"}), None)
    text_col  = next((c for c in df.columns if c.lower() in {"content", "text", "body", "message"}), None)
    if label_col is None or text_col is None:
        raise ValueError(f"Could not find label/text columns. Columns: {df.columns.tolist()}")

    df = df[df[label_col].isin([0, 1])]
    df = df[df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")]

    legit = df[df[label_col] == 0][[text_col]].rename(columns={text_col: "text"}).reset_index(drop=True)
    phish = df[df[label_col] == 1][[text_col]].rename(columns={text_col: "text"}).reset_index(drop=True)
    print(f"  Real legit available: {len(legit)} | real phishing available: {len(phish)}")
    return legit, phish


def make_real_rows(texts: list, label: str, family: str) -> pd.DataFrame:
    """Wrap real email texts in the synthetic dataset schema."""
    return pd.DataFrame({
        "message":           [str(t) for t in texts],
        "label":             label,
        "label_id":          label2id[label],
        "family":            family,
        "channel":           "email",
        "context":           "workplace",
        "style":             "real_external",
        "length_bin":        "unknown",
        "difficulty":        "real",
        "required_features": "real-world email added for hybrid training",
        "source":            "real_cybersectony",
        "generator_model":   "none",
    })


# =========================================================
# MAIN
# =========================================================
def main() -> None:
    print("TrustCheck — hybrid dataset preparation\n")

    if not SYNTHETIC_DATASET.exists():
        raise FileNotFoundError(
            f"Synthetic dataset not found at {SYNTHETIC_DATASET}. Run tc_generate.py first."
        )

    synth = pd.read_csv(SYNTHETIC_DATASET)
    print(f"Synthetic dataset: {len(synth)} messages")

    need_real = N_REAL_PHISHING_TRAIN > 0 or N_REAL_LEGIT_TRAIN > 0
    if not need_real:
        print("No real data requested (both N_*_TRAIN are 0). Nothing to do.")
        return

    legit_pool, phish_pool = load_cybersectony_emails()

    hybrid_parts = [synth]

    # ── Real phishing ────────────────────────────────────
    if N_REAL_PHISHING_TRAIN > 0:
        phish_pool = phish_pool.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        n_train = min(N_REAL_PHISHING_TRAIN, len(phish_pool))
        n_eval  = min(N_REAL_PHISHING_EVAL, len(phish_pool) - n_train)

        train_phish = phish_pool.iloc[:n_train]
        eval_phish  = phish_pool.iloc[n_train:n_train + n_eval]

        hybrid_parts.append(make_real_rows(train_phish["text"].tolist(), REAL_PHISH_LABEL, "real_phish"))
        eval_phish.to_csv(OUTPUT_DIR / "holdout_real_phishing_eval.csv", index=False)

        print(f"\nReal phishing → training: {n_train} (label={REAL_PHISH_LABEL}, family=real_phish)")
        print(f"Real phishing → held-out eval: {n_eval} (saved, NOT trained on)")

    # ── Real legitimate (Option C) ───────────────────────
    if N_REAL_LEGIT_TRAIN > 0:
        legit_pool = legit_pool.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        n_train = min(N_REAL_LEGIT_TRAIN, len(legit_pool))
        n_eval  = min(N_REAL_LEGIT_EVAL, len(legit_pool) - n_train)

        train_legit = legit_pool.iloc[:n_train]
        eval_legit  = legit_pool.iloc[n_train:n_train + n_eval]

        hybrid_parts.append(make_real_rows(train_legit["text"].tolist(), "legitimate_message", "real_legit"))
        eval_legit.to_csv(OUTPUT_DIR / "holdout_real_legit_eval.csv", index=False)

        print(f"\nReal legitimate → training: {n_train} (label=legitimate_message, family=real_legit)")
        print(f"Real legitimate → held-out eval: {n_eval} (saved, NOT trained on)")

    # ── Merge and save ───────────────────────────────────
    hybrid = pd.concat(hybrid_parts, ignore_index=True)
    hybrid = hybrid.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    hybrid.to_csv(HYBRID_DATASET, index=False)

    print(f"\n{'='*50}")
    print(f"Hybrid dataset saved: {HYBRID_DATASET}")
    print(f"  Total messages: {len(hybrid)}")
    print(f"  Synthetic:      {len(synth)}")
    print(f"  Real added:     {len(hybrid) - len(synth)}")
    print(f"{'='*50}")
    print("\nLabel distribution:")
    print(hybrid["label"].value_counts().to_string())
    print(f"\nNext: point tc_train.py DATASET_PATH at {HYBRID_DATASET}, then retrain.")


if __name__ == "__main__":
    main()