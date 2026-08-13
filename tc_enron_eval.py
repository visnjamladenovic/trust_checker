"""
tc_enron_eval.py
TrustCheck — external false-positive validation on real Enron ham emails.

Loads the trained SecureBERT checkpoint and runs it against genuine business
emails from the Enron corpus (all labelled as legitimate). Measures how often
the model incorrectly flags real email as suspicious (false positive rate),
generates confusion matrices, and saves score distributions for analysis.

Usage:
    python tc_enron_eval.py

Prerequisite:
    Run tc_train.py first. CHECKPOINT_DIR must point to the saved SecureBERT checkpoint.

Config:
    USE_FULL_HAM = True   → evaluate on all available ham emails (~15k)
    USE_FULL_HAM = False  → evaluate on a random sample of SAMPLE_SIZE

Outputs (written to OUTPUT_DIR):
    enron_fpr_report.json               — summary statistics
    enron_predictions.csv               — full per-message predictions
    enron_false_positives.csv           — false-positive messages only
    enron_confusion_matrix.png          — 4-class confusion matrix (counts)
    enron_confusion_matrix_norm.png     — 4-class confusion matrix (normalised)
    enron_score_distribution.png        — P(legitimate) distribution for all emails
"""

import json
import random
from pathlib import Path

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

USE_FULL_HAM = True
SAMPLE_SIZE  = 1000   # only used when USE_FULL_HAM = False

MAX_LEN    = 128
BATCH_SIZE = 8

# Threshold calibration.
# Instead of argmax(softmax), flag as suspicious only if P(legitimate) < LEGIT_THRESHOLD.
# 0.5 = standard argmax behaviour. Lower values = more conservative flagging (lower FPR, higher FNR).
# Set to None to use standard argmax.
LEGIT_THRESHOLD: float = 0.5

# =========================================================
# TAXONOMY  (must match tc_train.py)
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

# =========================================================
# LOAD MODEL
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
    print(f"Model loaded — running on {device}")
    return model, tokenizer, device

# =========================================================
# LOAD ENRON HAM
# =========================================================
def load_enron_ham() -> pd.DataFrame:
    print("\nLoading Enron dataset from HuggingFace (SetFit/enron_spam)...")
    ds = load_dataset("SetFit/enron_spam", split="train")
    print(f"Total rows: {len(ds)}")

    ham_ds = ds.filter(lambda x: x["label"] == 0)
    print(f"Ham (legitimate) emails: {len(ham_ds)}")

    ham_df = ham_ds.to_pandas()
    ham_df = ham_df[ham_df["text"].notna() & (ham_df["text"].str.strip() != "")]
    print(f"After dropping empty: {len(ham_df)}")

    if USE_FULL_HAM:
        result = ham_df.reset_index(drop=True)
        print(f"Using full ham set: {len(result)} emails")
    else:
        n = min(SAMPLE_SIZE, len(ham_df))
        result = ham_df.sample(n=n, random_state=SEED).reset_index(drop=True)
        print(f"Sampled: {len(result)} emails")
    return result

# =========================================================
# INFERENCE
# =========================================================
def run_inference(model, tokenizer, device, messages: list) -> tuple:
    all_pred_ids    = []
    all_pred_labels = []
    all_scores      = []

    for i in range(0, len(messages), BATCH_SIZE):
        batch_msgs = messages[i:i + BATCH_SIZE]
        enc = tokenizer(
            batch_msgs, truncation=True, padding="max_length",
            max_length=MAX_LEN, return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        all_pred_ids.extend(preds.tolist())
        all_pred_labels.extend([id2label[p] for p in preds])
        all_scores.extend(probs.tolist())

        if (i // BATCH_SIZE) % 50 == 0:
            print(f"  Processed {min(i + BATCH_SIZE, len(messages))}/{len(messages)}...")

    return all_pred_ids, all_pred_labels, all_scores

# =========================================================
# VISUALISATIONS
# =========================================================
def plot_confusion_matrix(pred_ids: list, n_total: int) -> None:
    """4-class confusion matrix. True class is always legitimate (id=0)."""
    true_id = label2id["legitimate_message"]

    # Build a (1 x 4) confusion row: how many legitimate emails were predicted as each class
    counts = np.zeros((1, len(LABELS)), dtype=int)
    for p in pred_ids:
        counts[0, p] += 1

    # Raw counts plot
    fig, ax = plt.subplots(figsize=(9, 3))
    im = ax.imshow(counts, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS_SHORT, fontsize=10)
    ax.set_yticks([0])
    ax.set_yticklabels(["legitimate\n(true label)"], fontsize=10)
    ax.set_xlabel("Predicted class", fontsize=11)
    ax.set_title(f"Enron ham evaluation — predicted class distribution (n={n_total})", fontsize=12)
    for j in range(len(LABELS)):
        ax.text(j, 0, str(counts[0, j]), ha="center", va="center", fontsize=11,
                color="white" if counts[0, j] > counts.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "enron_confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Normalised (as % of total)
    counts_norm = counts / n_total
    fig, ax = plt.subplots(figsize=(9, 3))
    im = ax.imshow(counts_norm, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS_SHORT, fontsize=10)
    ax.set_yticks([0])
    ax.set_yticklabels(["legitimate\n(true label)"], fontsize=10)
    ax.set_xlabel("Predicted class", fontsize=11)
    ax.set_title(f"Enron ham evaluation — normalised (n={n_total})", fontsize=12)
    for j in range(len(LABELS)):
        ax.text(j, 0, f"{counts_norm[0, j]:.2f}", ha="center", va="center", fontsize=11,
                color="white" if counts_norm[0, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "enron_confusion_matrix_norm.png", dpi=160)
    plt.close(fig)

    print(f"Confusion matrices saved.")


def plot_score_distribution(scores: list, pred_ids: list) -> None:
    """Distribution of P(legitimate) for all emails, split by predicted class."""
    legit_scores = [scores[i][label2id["legitimate_message"]] for i in range(len(scores))]
    correct_mask = [p == label2id["legitimate_message"] for p in pred_ids]
    fp_mask      = [not c for c in correct_mask]

    correct_scores = [s for s, m in zip(legit_scores, correct_mask) if m]
    fp_scores      = [s for s, m in zip(legit_scores, fp_mask)      if m]

    fig, ax = plt.subplots(figsize=(9, 4))
    bins = np.linspace(0, 1, 41)
    ax.hist(correct_scores, bins=bins, alpha=0.7, label=f"Correctly identified legitimate (n={len(correct_scores)})", color="steelblue")
    ax.hist(fp_scores,      bins=bins, alpha=0.7, label=f"Wrongly flagged as suspicious (n={len(fp_scores)})",         color="tomato")
    ax.set_xlabel("P(legitimate_message)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Enron ham: P(legitimate) score distribution", fontsize=12)
    ax.legend(fontsize=9)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="threshold=0.5")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "enron_score_distribution.png", dpi=160)
    plt.close(fig)
    print(f"Score distribution saved.")

# =========================================================
# ENTRY POINT
# =========================================================
def main() -> None:
    print("TrustCheck — Enron external false-positive evaluation")
    print(f"Mode: {'full ham set' if USE_FULL_HAM else f'sample of {SAMPLE_SIZE}'}")

    model, tokenizer, device = load_model()
    ham_df = load_enron_ham()

    print("\nRunning inference...")
    messages = ham_df["text"].tolist()
    pred_ids, pred_labels, scores = run_inference(model, tokenizer, device, messages)

    # ── Threshold calibration ────────────────────────────
    legit_scores = [s[label2id["legitimate_message"]] for s in scores]
    if LEGIT_THRESHOLD is not None and LEGIT_THRESHOLD != 0.5:
        print(f"\nApplying threshold: flag suspicious only if P(legitimate) < {LEGIT_THRESHOLD}")
        pred_ids_calibrated   = [
            label2id["legitimate_message"] if ls >= LEGIT_THRESHOLD else p
            for ls, p in zip(legit_scores, pred_ids)
        ]
        pred_labels_calibrated = [id2label[p] for p in pred_ids_calibrated]
    else:
        pred_ids_calibrated    = pred_ids
        pred_labels_calibrated = pred_labels

    # ── FPR ──────────────────────────────────────────────
    n_total     = len(pred_ids_calibrated)
    n_false_pos = sum(1 for p in pred_ids_calibrated if p != label2id["legitimate_message"])
    fpr         = n_false_pos / n_total

    print(f"\n{'='*50}")
    print(f"Enron External Validation Results")
    print(f"{'='*50}")
    print(f"Total ham emails evaluated:         {n_total}")
    print(f"Correctly identified as legitimate: {n_total - n_false_pos}")
    print(f"Wrongly flagged as suspicious:      {n_false_pos}")
    print(f"False positive rate (FPR):          {fpr:.4f} ({fpr*100:.2f}%)")

    fp_breakdown: dict = {}
    for lbl in pred_labels_calibrated:
        if lbl != "legitimate_message":
            fp_breakdown[lbl] = fp_breakdown.get(lbl, 0) + 1

    if fp_breakdown:
        print(f"\nFalse positive breakdown by predicted class:")
        for cls, count in sorted(fp_breakdown.items(), key=lambda x: -x[1]):
            print(f"  {cls}: {count} ({count/n_total*100:.1f}%)")

    print(
        "\nNote: A high FPR is expected when training on narrow synthetic data. "
        "Real business email uses vocabulary (contracts, orders, urgency) that overlaps "
        "with the model's fraud patterns. This motivates adding real ham to training "
        "or applying threshold calibration."
    )

    # ── Plots ─────────────────────────────────────────────
    plot_confusion_matrix(pred_ids, n_total)
    plot_score_distribution(scores, pred_ids)

    # ── Save outputs ──────────────────────────────────────
    report = {
        "dataset":                          "SetFit/enron_spam (ham only)",
        "mode":                             "full_ham" if USE_FULL_HAM else f"sample_{SAMPLE_SIZE}",
        "n_evaluated":                      n_total,
        "correctly_identified_legitimate":  n_total - n_false_pos,
        "false_positives":                  n_false_pos,
        "false_positive_rate":              round(fpr, 4),
        "false_positive_breakdown":         fp_breakdown,
        "legit_threshold":                  LEGIT_THRESHOLD,
        "checkpoint":                       str(CHECKPOINT_DIR),
        "interpretation": (
            "All emails are real legitimate business emails from the Enron corpus. "
            "FPR measures how often the model wrongly flags them as suspicious."
        ),
    }
    with open(OUTPUT_DIR / "enron_fpr_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport:          {OUTPUT_DIR / 'enron_fpr_report.json'}")

    ham_df["predicted_class"]   = pred_labels_calibrated
    ham_df["predicted_id"]      = pred_ids_calibrated
    ham_df["is_false_positive"] = ham_df["predicted_id"] != label2id["legitimate_message"]
    ham_df["top_score"]         = [max(s) for s in scores]
    ham_df["score_legitimate"]  = [s[label2id["legitimate_message"]] for s in scores]
    ham_df.to_csv(OUTPUT_DIR / "enron_predictions.csv", index=False)
    print(f"Predictions:     {OUTPUT_DIR / 'enron_predictions.csv'}")

    fp_df = ham_df[ham_df["is_false_positive"]].copy()
    fp_df.to_csv(OUTPUT_DIR / "enron_false_positives.csv", index=False)
    print(f"False positives: {OUTPUT_DIR / 'enron_false_positives.csv'} ({len(fp_df)} rows)")
    print(f"\nDone.")


if __name__ == "__main__":
    main()