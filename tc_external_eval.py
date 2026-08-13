"""
tc_external_eval.py
TrustCheck — evaluation on additional real-world datasets.

Tests the trained SecureBERT checkpoint against multiple external datasets to
establish how well the model generalises beyond its synthetic training distribution.

Datasets:
  1. SetFit/enron_spam (ham only)
     Real legitimate business email. FPR test only.

  2. cybersectony/PhishingEmailDetectionv2.0
     200k email rows (legit + phishing). Two columns only: content, labels.
     URL rows (labels 2 and 3) are skipped — email rows only.
     FPR on legit + recall on phishing.

  3. difraud/difraud — config: phishing_email
     2020 email phishing benchmark, manually labeled. 15,272 emails.
     6,074 phishing / 9,198 legitimate.
     FPR on legit + recall on phishing.

  4. difraud/difraud — config: sms
     Real SMS messages (SMS Spam Collection + SMS Phishing Dataset). 6,574 messages.
     1,274 deceptive / 5,300 legitimate.
     Tests SMS generalization — our synthetic data includes SMS channel.

Mapping strategy (binary):
  external "legitimate" → expected prediction: legitimate_message (id=0)
  external "phishing"   → expected prediction: any non-legitimate class
  This gives FPR and recall for each dataset.

Usage:
    python tc_external_eval.py

Prerequisite:
    Run tc_train.py first. CHECKPOINT_DIR must point to the saved SecureBERT checkpoint.

Memory:
    MAX_ROWS_PER_DATASET caps evaluation size. Default 5,000. Reduce if needed.

Outputs (written to OUTPUT_DIR):
    external_eval_summary.csv               — FPR/recall per dataset
    external_eval_{name}.csv                — per-message predictions
    external_eval_{name}_dist.png           — P(legitimate) score distribution
    external_eval_comparison.png            — FPR/recall bar chart across all datasets
    external_eval_full.json                 — full results with FP breakdowns
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# =========================================================
# CONFIG
# =========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

CHECKPOINT_DIR = Path("trust_check_outputs/securebert_best_model")
OUTPUT_DIR     = Path("trust_check_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Cap per dataset to keep RAM and runtime manageable.
# None = use all available rows.
MAX_ROWS_PER_DATASET: Optional[int] = 5000

MAX_LEN    = 128
BATCH_SIZE = 8

# Threshold calibration — must match tc_enron_eval.py when comparing results.
# 0.5 = standard argmax. Lower = more conservative flagging (lower FPR, higher FNR).
LEGIT_THRESHOLD: float = 0.5

# =========================================================
# TAXONOMY
# =========================================================
LABELS = [
    "legitimate_message",
    "credential_phishing",
    "impersonation_or_urgent_action_fraud",
    "malicious_link_or_attachment",
]
LABELS_SHORT = ["legitimate", "phishing", "impersonation", "malicious"]
label2id = {label: idx for idx, label in enumerate(LABELS)}
id2label  = {idx: label for label, idx in label2id.items()}
LEGIT_ID  = label2id["legitimate_message"]

# =========================================================
# DATASET LOADERS
# Each loader returns a DataFrame with columns:
#   text        — message text
#   true_binary — 0 = legitimate, 1 = suspicious
#   source      — dataset name
# =========================================================

def _cap(df: pd.DataFrame) -> pd.DataFrame:
    """Sample down to MAX_ROWS_PER_DATASET if needed."""
    if MAX_ROWS_PER_DATASET and len(df) > MAX_ROWS_PER_DATASET:
        return df.sample(n=MAX_ROWS_PER_DATASET, random_state=SEED).reset_index(drop=True)
    return df.reset_index(drop=True)


def load_enron_ham() -> pd.DataFrame:
    print("  Loading SetFit/enron_spam (ham only)...")
    ds  = load_dataset("SetFit/enron_spam", split="train")
    ham = ds.filter(lambda x: x["label"] == 0).to_pandas()
    ham = ham[ham["text"].notna() & (ham["text"].str.strip() != "")]
    ham = _cap(ham)
    print(f"    {len(ham)} rows")
    return pd.DataFrame({"text": ham["text"], "true_binary": 0, "source": "enron_ham"})


def load_cybersectony() -> List[pd.DataFrame]:
    """Returns [legit_df, phish_df]. URL rows (labels 2/3) are dropped."""
    print("  Loading cybersectony/PhishingEmailDetectionv2.0...")
    ds = load_dataset("cybersectony/PhishingEmailDetectionv2.0", split="train")
    df = ds.to_pandas()
    print(f"    Columns: {df.columns.tolist()}")
    # Column may be 'labels' (ClassLabel) or 'label' depending on version
    label_col = _find_col(df, ["labels", "label", "class", "target"])
    text_col  = _find_col(df, ["content", "text", "body", "message"])
    print(f"    Using text='{text_col}', label='{label_col}', unique: {df[label_col].unique()[:6]}")
    df = df[df[label_col].isin([0, 1])]
    df = df[df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")]
    legit = _cap(df[df[label_col] == 0].copy())
    phish = _cap(df[df[label_col] == 1].copy())
    print(f"    legit={len(legit)}, phish={len(phish)}")
    return [
        pd.DataFrame({"text": legit[text_col].astype(str), "true_binary": 0, "source": "cybersectony_legit"}),
        pd.DataFrame({"text": phish[text_col].astype(str), "true_binary": 1, "source": "cybersectony_phish"}),
    ]


def load_ealvaradob() -> List[pd.DataFrame]:
    """ealvaradob/phishing-dataset — compiled from multiple sources.
    Includes email bodies, SMS messages, and malicious message text.
    Two columns only: text (str), label (0=benign, 1=phishing).
    Config 'email_body' contains email text only.
    """
    print("  Loading ealvaradob/phishing-dataset (email_body config)...")
    ds = load_dataset("ealvaradob/phishing-dataset", "email_body", split="train")
    df = ds.to_pandas()
    print(f"    Columns: {df.columns.tolist()}, rows: {len(df)}")
    df = df[df["text"].notna() & (df["text"].str.strip() != "")]
    legit = _cap(df[df["label"] == 0].copy())
    phish = _cap(df[df["label"] == 1].copy())
    print(f"    legit={len(legit)}, phish={len(phish)}")
    return [
        pd.DataFrame({"text": legit["text"].astype(str), "true_binary": 0, "source": "ealvaradob_legit"}),
        pd.DataFrame({"text": phish["text"].astype(str), "true_binary": 1, "source": "ealvaradob_phish"}),
    ]


def load_ealvaradob_sms() -> List[pd.DataFrame]:
    """ealvaradob/phishing-dataset — SMS config.
    5,971 real SMS messages: 489 spam + 638 smishing + 4,844 ham.
    Tests SMS channel generalization.
    """
    print("  Loading ealvaradob/phishing-dataset (sms config)...")
    ds = load_dataset("ealvaradob/phishing-dataset", "sms", split="train")
    df = ds.to_pandas()
    print(f"    Columns: {df.columns.tolist()}, rows: {len(df)}")
    df = df[df["text"].notna() & (df["text"].str.strip() != "")]
    legit = _cap(df[df["label"] == 0].copy())
    phish = _cap(df[df["label"] == 1].copy())
    print(f"    legit={len(legit)}, phish={len(phish)}")
    return [
        pd.DataFrame({"text": legit["text"].astype(str), "true_binary": 0, "source": "ealvaradob_sms_legit"}),
        pd.DataFrame({"text": phish["text"].astype(str), "true_binary": 1, "source": "ealvaradob_sms_phish"}),
    ]


def _find_col(df: pd.DataFrame, candidates: List[str]) -> str:
    """Return first column name that matches any candidate (case-insensitive)."""
    for col in df.columns:
        if col.lower() in candidates:
            return col
    return df.columns[0]  # fallback


def _to_binary(val) -> int:
    """Map external label values to 0 (legit) or 1 (suspicious)."""
    s = str(val).lower().strip()
    if s in {"1", "phishing", "spam", "smishing", "deceptive", "fraud", "true", "yes"}:
        return 1
    return 0


# =========================================================
# MODEL
# =========================================================
def load_model():
    if not CHECKPOINT_DIR.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {CHECKPOINT_DIR}. Run tc_train.py first."
        )
    print(f"Loading SecureBERT checkpoint from {CHECKPOINT_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR, local_files_only=True)
    model     = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT_DIR, local_files_only=True)
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"Model loaded — running on {device}\n")
    return model, tokenizer, device


def run_inference(model, tokenizer, device, messages: List[str]) -> Tuple[List[int], List[List[float]]]:
    pred_ids   = []
    all_scores = []

    for i in range(0, len(messages), BATCH_SIZE):
        batch = messages[i:i + BATCH_SIZE]
        enc   = tokenizer(batch, truncation=True, padding="max_length",
                          max_length=MAX_LEN, return_tensors="pt")
        enc   = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        pred_ids.extend(preds.tolist())
        all_scores.extend(probs.tolist())

        if (i // BATCH_SIZE) % 50 == 0:
            print(f"    {min(i + BATCH_SIZE, len(messages))}/{len(messages)}...", end="\r")

    print()
    return pred_ids, all_scores


# =========================================================
# EVALUATION
# =========================================================
def evaluate_dataset(model, tokenizer, device, df: pd.DataFrame, name: str) -> dict:
    print(f"\nEvaluating: {name} (n={len(df)})")

    texts    = df["text"].astype(str).tolist()
    true_bin = df["true_binary"].tolist()

    pred_ids, all_scores = run_inference(model, tokenizer, device, texts)
    legit_sc  = [s[LEGIT_ID] for s in all_scores]
    # Apply threshold calibration
    if LEGIT_THRESHOLD != 0.5:
        pred_ids  = [LEGIT_ID if ls >= LEGIT_THRESHOLD else p
                     for ls, p in zip(legit_sc, pred_ids)]
    pred_bin  = [0 if p == LEGIT_ID else 1 for p in pred_ids]
    pred_lbls = [id2label[p] for p in pred_ids]
    legit_scores = legit_sc

    n_legit = sum(1 for t in true_bin if t == 0)
    n_susp  = sum(1 for t in true_bin if t == 1)

    fp = sum(1 for t, p in zip(true_bin, pred_bin) if t == 0 and p == 1)
    tp = sum(1 for t, p in zip(true_bin, pred_bin) if t == 1 and p == 1)

    fpr    = fp / n_legit if n_legit > 0 else None
    recall = tp / n_susp  if n_susp  > 0 else None

    fp_breakdown: dict = {}
    for t, lbl in zip(true_bin, pred_lbls):
        if t == 0 and lbl != "legitimate_message":
            fp_breakdown[lbl] = fp_breakdown.get(lbl, 0) + 1

    if fpr    is not None: print(f"  FPR:    {fpr:.4f} ({fpr*100:.1f}%)")
    if recall is not None: print(f"  Recall: {recall:.4f} ({recall*100:.1f}%)")
    if fp_breakdown:
        for k, v in sorted(fp_breakdown.items(), key=lambda x: -x[1]):
            print(f"    FP → {k}: {v}")

    # Save predictions
    out = df.copy().reset_index(drop=True)
    out["predicted_class"]  = pred_lbls
    out["predicted_binary"] = pred_bin
    out["score_legitimate"] = legit_scores
    out["is_error"] = [(t == 0 and p == 1) or (t == 1 and p == 0)
                       for t, p in zip(true_bin, pred_bin)]
    out.to_csv(OUTPUT_DIR / f"external_eval_{name}.csv", index=False)

    plot_score_distribution(legit_scores, true_bin, pred_bin, name)

    return {
        "dataset":      name,
        "n_total":      len(true_bin),
        "n_legit":      n_legit,
        "n_susp":       n_susp,
        "fpr":          round(fpr, 4)    if fpr    is not None else None,
        "recall":       round(recall, 4) if recall is not None else None,
        "fp_count":     fp,
        "tp_count":     tp,
        "fp_breakdown": fp_breakdown,
    }


# =========================================================
# PLOTS
# =========================================================
def plot_score_distribution(
    legit_scores: List[float],
    true_bin: List[int],
    pred_bin: List[int],
    name: str,
) -> None:
    n_legit = sum(1 for t in true_bin if t == 0)
    n_susp  = sum(1 for t in true_bin if t == 1)
    ncols   = 2 if n_susp > 0 else 1
    bins    = np.linspace(0, 1, 41)

    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4))
    if ncols == 1:
        axes = [axes]

    if n_legit > 0:
        correct = [s for s, t, p in zip(legit_scores, true_bin, pred_bin) if t == 0 and p == 0]
        wrong   = [s for s, t, p in zip(legit_scores, true_bin, pred_bin) if t == 0 and p == 1]
        axes[0].hist(correct, bins=bins, alpha=0.7, color="steelblue", label=f"Correct (n={len(correct)})")
        axes[0].hist(wrong,   bins=bins, alpha=0.7, color="tomato",    label=f"FP (n={len(wrong)})")
        axes[0].axvline(0.5, color="black", linestyle="--", linewidth=1)
        axes[0].set_title("Legit emails — P(legitimate)")
        axes[0].set_xlabel("P(legitimate_message)"); axes[0].set_ylabel("Count")
        axes[0].legend(fontsize=8)

    if n_susp > 0:
        caught = [s for s, t, p in zip(legit_scores, true_bin, pred_bin) if t == 1 and p == 1]
        missed = [s for s, t, p in zip(legit_scores, true_bin, pred_bin) if t == 1 and p == 0]
        axes[1].hist(caught, bins=bins, alpha=0.7, color="steelblue", label=f"Caught (n={len(caught)})")
        axes[1].hist(missed, bins=bins, alpha=0.7, color="tomato",    label=f"Missed (n={len(missed)})")
        axes[1].axvline(0.5, color="black", linestyle="--", linewidth=1)
        axes[1].set_title("Suspicious emails — P(legitimate)")
        axes[1].set_xlabel("P(legitimate_message)"); axes[1].set_ylabel("Count")
        axes[1].legend(fontsize=8)

    fig.suptitle(f"{name} — score distributions", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"external_eval_{name}_dist.png", dpi=160)
    plt.close(fig)


def plot_comparison(results: List[dict]) -> None:
    # Only plot datasets that have at least one of FPR or recall
    plot_results = [r for r in results if r["fpr"] is not None or r["recall"] is not None]
    if not plot_results:
        return

    names   = [r["dataset"] for r in plot_results]
    fprs    = [r["fpr"]    if r["fpr"]    is not None else 0.0 for r in plot_results]
    recalls = [r["recall"] if r["recall"] is not None else 0.0 for r in plot_results]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(9, len(names) * 2), 5))

    bars_fpr    = ax.bar(x - w/2, fprs,    w, label="FPR  (↓ better)", color="tomato",    alpha=0.85)
    bars_recall = ax.bar(x + w/2, recalls, w, label="Recall (↑ better)", color="steelblue", alpha=0.85)

    for bar in list(bars_fpr) + list(bars_recall):
        h = bar.get_height()
        if h > 0.01:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Rate"); ax.set_ylim(0, 1.15)
    ax.set_title("External evaluation — FPR and Recall across datasets")
    ax.legend(); ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "external_eval_comparison.png", dpi=160)
    plt.close(fig)
    print(f"Comparison chart: {OUTPUT_DIR / 'external_eval_comparison.png'}")


# =========================================================
# ENTRY POINT
# =========================================================
DATASET_LOADERS = [
    ("enron_ham",           load_enron_ham),
    ("cybersectony",        load_cybersectony),
    ("ealvaradob_email",    load_ealvaradob),
    ("ealvaradob_sms",      load_ealvaradob_sms),
]


def main() -> None:
    print("TrustCheck — external dataset evaluation")
    print(f"Checkpoint:           {CHECKPOINT_DIR}")
    print(f"Max rows per dataset: {MAX_ROWS_PER_DATASET or 'unlimited'}\n")
    print(f"Using LEGIT_THRESHOLD: {LEGIT_THRESHOLD}")

    model, tokenizer, device = load_model()
    all_results = []

    for loader_name, loader_fn in DATASET_LOADERS:
        print(f"\n{'─'*50}")
        print(f"Dataset group: {loader_name}")
        try:
            result = loader_fn()
            # loader returns either a single df or a list of dfs
            dfs = result if isinstance(result, list) else [result]
            for df in dfs:
                name = df["source"].iloc[0]
                r = evaluate_dataset(model, tokenizer, device, df, name)
                all_results.append(r)
        except Exception as e:
            print(f"  SKIPPED {loader_name}: {e}")

    if not all_results:
        print("\nNo datasets evaluated. Check internet connection.")
        return

    # Summary
    print(f"\n{'='*60}")
    print("EXTERNAL EVALUATION SUMMARY")
    print(f"{'='*60}")
    summary = pd.DataFrame(all_results)[["dataset", "n_total", "n_legit", "n_susp", "fpr", "recall"]]
    print(summary.to_string(index=False))

    summary.to_csv(OUTPUT_DIR / "external_eval_summary.csv", index=False)
    with open(OUTPUT_DIR / "external_eval_full.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    plot_comparison(all_results)

    print(f"\nSummary: {OUTPUT_DIR / 'external_eval_summary.csv'}")
    print(f"Full:    {OUTPUT_DIR / 'external_eval_full.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
