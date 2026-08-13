"""
tc_train.py
TrustCheck — model training and evaluation.

Reads the dataset CSV produced by tc_generate.py, applies a family-stratified
train/val/test split, trains TF-IDF+LinearSVC / RoBERTa / SecureBERT /
SecureBERT+Hybrid, and writes evaluation outputs.

Usage:
    python tc_train.py

Prerequisite:
    Run tc_generate.py first. DATASET_PATH must point to the resulting CSV.

Outputs (written to OUTPUT_DIR):
    full_dataset.csv / train_split.csv / val_split.csv / test_split.csv
    results_summary.csv
    {model}_classification_report.json/.txt
    {model}_confusion_matrix.csv / _normalized.csv / _normalized.png
    {model}_binary_confusion_matrix.csv / .png / _binary_report.json
    {model}_misclassifications.csv
    {model}_best_model/                  — saved HuggingFace checkpoint
    prototype_outputs.json
"""

import json
import os
import random
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

# =========================================================
# CONFIG
# =========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Path to the CSV produced by tc_generate.py.
# Set USE_HYBRID = True to train on the hybrid dataset (synthetic + real emails).
USE_HYBRID   = True
DATASET_PATH = Path("trust_check_outputs/hybrid_dataset.csv") if USE_HYBRID \
               else Path("trust_check_outputs/augmented_dataset.csv")

OUTPUT_DIR = Path("trust_check_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Toggle individual models on/off.
RUN_TFIDF_SVM        = True
RUN_ROBERTA_BASE     = True
RUN_SECUREBERT       = True
RUN_SECUREBERT_HYBRID = True

ROBERTA_MODEL_NAME    = "roberta-base"
SECUREBERT_MODEL_NAME = "ehsanaghaei/SecureBERT"

# Split: how many families per class go into each split.
# Legitimate class has 29 families; others have 12.
# We use 20/4/5 for legitimate and 8/2/2 for others to keep test sets balanced.
TRAIN_FAMILIES_PER_CLASS = 8   # for 12-family classes
VAL_FAMILIES_PER_CLASS   = 2
TEST_FAMILIES_PER_CLASS  = 2
TRAIN_FAMILIES_LEGIT     = 20  # for 29-family legitimate class
VAL_FAMILIES_LEGIT       = 4
TEST_FAMILIES_LEGIT      = 5

MAX_LEN    = 128
BATCH_SIZE = 8
EPOCHS     = 3
LR         = 2e-5

# =========================================================
# TAXONOMY
# =========================================================
LABELS = [
    "legitimate_message",
    "credential_phishing",
    "impersonation_or_urgent_action_fraud",
    "malicious_link_or_attachment",
]
label2id = {label: idx for idx, label in enumerate(LABELS)}
id2label  = {idx: label for label, idx in label2id.items()}

FAMILIES = {
    "legitimate_message": [
        # original 12 — system/IT notifications
        "legit_it_maintenance", "legit_payroll_notice", "legit_portal_notice",
        "legit_document_share", "legit_facility_update", "legit_account_notice",
        "legit_schedule_change", "legit_service_alert", "legit_invoice_followup",
        "legit_policy_update", "legit_helpdesk_followup", "legit_mfa_notice",
        # new 12 — human business communication
        "legit_manager_request", "legit_executive_update", "legit_financial_review",
        "legit_vendor_correspondence", "legit_contract_discussion", "legit_project_coordination",
        "legit_hr_communication", "legit_approval_request", "legit_meeting_followup",
        "legit_colleague_favour", "legit_procurement_update", "legit_legal_notice",
        # new 5 — routine file/link/attachment context
        "legit_file_share_routine", "legit_automated_report", "legit_web_resource",
        "legit_resume_document", "legit_data_delivery",
    ],
    "credential_phishing": [
        "phish_mailbox_quota", "phish_password_reset", "phish_unusual_login",
        "phish_doc_reauth", "phish_mfa_reset", "phish_hr_portal",
        "phish_payroll_access", "phish_citizen_account", "phish_shared_doc_login",
        "phish_portal_suspension", "phish_security_review", "phish_admin_confirmation",
    ],
    "impersonation_or_urgent_action_fraud": [
        "imp_admin_override", "imp_invoice_bank_change", "imp_gift_card_request",
        "imp_confidential_purchase", "imp_salary_change", "imp_vendor_update",
        "imp_emergency_transfer", "imp_executive_file_request", "imp_student_records_urgency",
        "imp_case_processing_bypass", "imp_procurement_rush", "imp_callback_suppression",
    ],
    "malicious_link_or_attachment": [
        "mal_download", "mal_zip_invoice", "mal_secure_doc",
        "mal_shared_drive_link", "mal_browser_update", "mal_macro_form",
        "mal_payment_attachment", "mal_tracking_link", "mal_voicemail_link",
        "mal_policy_pdf", "mal_storage_warning", "mal_encrypted_archive",
    ],
}

# Keyword patterns used by the hybrid rule booster.
RULE_PATTERNS = {
    "credential_phishing": [
        r"verify (your )?(password|account|credentials)",
        r"reset (your )?password",
        r"confirm (your )?(login|account|credentials)",
        r"login to avoid suspension",
        r"mailbox (will be )?suspended",
        r"quota (warning|limit)",
        r"re-authenticate",
        r"mfa reset",
        r"credential",
        r"sign in now",
    ],
    "impersonation_or_urgent_action_fraud": [
        r"urgent", r"confidential", r"do not call",
        r"skip (the )?(usual|standard) approval",
        r"bank account", r"invoice change", r"gift card", r"wire transfer",
        r"pay immediately", r"respond only here", r"executive request", r"override",
    ],
    "malicious_link_or_attachment": [
        r"open the attached", r"download", r"attachment", r"zip", r"compressed",
        r"macro", r"enable editing", r"enable content", r"shared file",
        r"secure document", r"click the link", r"open the file",
    ],
}

# =========================================================
# DATA SPLIT
# =========================================================
def split_by_family(df: pd.DataFrame) -> tuple:
    """Family-stratified train/val/test split.

    Every family appears in exactly one split. Challenge families always go to test.
    This is the only valid split for this benchmark — row-indexed splits leak families.
    """
    train_parts, val_parts, test_parts = [], [], []
    for label in LABELS:
        label_df  = df[df["label"] == label].copy()
        families  = sorted(label_df["family"].unique().tolist())
        challenge = [f for f in families if f.startswith("challenge_") or f.startswith("contrastive_")]
        # Real external families (hybrid training) always go to TRAIN — never evaluated on.
        real_fams = [f for f in families if f.startswith("real_")]
        normal    = [f for f in families if f not in challenge and f not in real_fams]
        random.shuffle(normal)

        # Use larger split counts for legitimate class (24+ families vs 12 for others)
        if label == "legitimate_message":
            n_tr, n_va, n_te = TRAIN_FAMILIES_LEGIT, VAL_FAMILIES_LEGIT, TEST_FAMILIES_LEGIT
        else:
            n_tr, n_va, n_te = TRAIN_FAMILIES_PER_CLASS, VAL_FAMILIES_PER_CLASS, TEST_FAMILIES_PER_CLASS

        tr = normal[:n_tr] + real_fams   # real families forced into training
        va = normal[n_tr:n_tr + n_va]
        te = normal[n_tr + n_va:n_tr + n_va + n_te] + challenge

        train_parts.append(label_df[label_df["family"].isin(tr)])
        val_parts.append(  label_df[label_df["family"].isin(va)])
        test_parts.append( label_df[label_df["family"].isin(te)])

    shuffle = lambda parts: pd.concat(parts).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return shuffle(train_parts), shuffle(val_parts), shuffle(test_parts)

# =========================================================
# DATASET (PyTorch)
# =========================================================
class MessageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int):
        self.df  = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        enc = self.tok(
            row["message"], truncation=True, padding="max_length",
            max_length=self.max_len, return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(int(row["label_id"]), dtype=torch.long),
        }

# =========================================================
# METRICS AND SAVE HELPERS
# =========================================================
def compute_summary_metrics(y_true, y_pred) -> dict:
    acc = accuracy_score(y_true, y_pred)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, average="macro",    zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return dict(
        accuracy=acc,
        macro_precision=mp, macro_recall=mr, macro_f1=mf,
        weighted_precision=wp, weighted_recall=wr, weighted_f1=wf,
    )


def to_binary(y):
    """Collapse 4-class label ids to binary: 0 = legitimate, 1 = suspicious."""
    return [0 if label_id == label2id["legitimate_message"] else 1 for label_id in y]


def compute_binary_metrics(y_true_4class, y_pred_4class, out_prefix: str) -> dict:
    """Collapse predictions to binary and compute FPR / FNR in addition to standard metrics."""
    y_true_bin = to_binary(y_true_4class)
    y_pred_bin = to_binary(y_pred_4class)

    acc = accuracy_score(y_true_bin, y_pred_bin)
    p, r, f1, _ = precision_recall_fscore_support(y_true_bin, y_pred_bin, average="binary", zero_division=0)

    legit_mask = [i for i, t in enumerate(y_true_bin) if t == 0]
    susp_mask  = [i for i, t in enumerate(y_true_bin) if t == 1]
    fpr = sum(y_pred_bin[i] for i in legit_mask) / max(1, len(legit_mask))
    fnr = sum(1 for i in susp_mask if y_pred_bin[i] == 0) / max(1, len(susp_mask))

    metrics = dict(
        binary_accuracy=acc, binary_precision=p, binary_recall=r, binary_f1=f1,
        false_positive_rate=fpr, false_negative_rate=fnr,
    )

    # Confusion matrix.
    cm      = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    cm_norm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1], normalize="true")
    bin_labels = ["legitimate", "suspicious"]
    pd.DataFrame(cm, index=bin_labels, columns=bin_labels) \
      .to_csv(OUTPUT_DIR / f"{out_prefix}_binary_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_norm, aspect="auto")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(bin_labels); ax.set_yticklabels(bin_labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{out_prefix} binary confusion matrix (normalised)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=11)
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{out_prefix}_binary_confusion_matrix.png", dpi=160)
    plt.close(fig)

    with open(OUTPUT_DIR / f"{out_prefix}_binary_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"  Binary — acc={acc:.4f} | P={p:.4f} | R={r:.4f} | F1={f1:.4f} | FPR={fpr:.4f} | FNR={fnr:.4f}")
    return metrics


def save_confusion_matrix(y_true, y_pred, model_name: str) -> None:
    cm      = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    cm_norm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))), normalize="true")
    pd.DataFrame(cm,      index=LABELS, columns=LABELS).to_csv(OUTPUT_DIR / f"{model_name}_confusion_matrix.csv")
    pd.DataFrame(cm_norm, index=LABELS, columns=LABELS).to_csv(OUTPUT_DIR / f"{model_name}_confusion_matrix_normalized.csv")

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, aspect="auto")
    ax.set_xticks(range(len(LABELS))); ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=45, ha="right"); ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{model_name} confusion matrix (normalised)")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_name}_confusion_matrix_normalized.png", dpi=160)
    plt.close(fig)


def save_reports(y_true, y_pred, model_name: str) -> None:
    report_dict = classification_report(y_true, y_pred, target_names=LABELS, digits=4, output_dict=True, zero_division=0)
    with open(OUTPUT_DIR / f"{model_name}_classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    with open(OUTPUT_DIR / f"{model_name}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, target_names=LABELS, digits=4, zero_division=0))


def save_misclassifications(df: pd.DataFrame, y_pred, probs, model_name: str) -> None:
    rows = []
    for i, (_, row) in enumerate(df.reset_index(drop=True).iterrows()):
        true_id = int(row["label_id"])
        pred_id = int(y_pred[i])
        if true_id != pred_id:
            out = row.to_dict()
            out["true_label"]      = row["label"]
            out["predicted_label"] = id2label[pred_id]
            out["probabilities"]   = json.dumps({LABELS[j]: float(probs[i][j]) for j in range(len(LABELS))})
            rows.append(out)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"{model_name}_misclassifications.csv", index=False)

# =========================================================
# HYBRID RULE BOOSTER
# =========================================================
def apply_rule_boost(messages, probs: np.ndarray, boost: float = 0.15) -> np.ndarray:
    boosted = probs.copy()
    for i, msg in enumerate(messages):
        ml = msg.lower()
        for cls_name, patterns in RULE_PATTERNS.items():
            for pat in patterns:
                if re.search(pat, ml):
                    boosted[i, label2id[cls_name]] += boost
                    break
        boosted[i] = boosted[i] / boosted[i].sum()
    return boosted

# =========================================================
# PROTOTYPE OUTPUT HELPERS
# =========================================================
def make_risk_level(predicted_label: str, score: float) -> str:
    if predicted_label == "legitimate_message":
        return "Low"
    if predicted_label == "malicious_link_or_attachment":
        return "High" if score >= 0.70 else "Medium to High"
    return "High"


def make_plain_language_explanation(predicted_label: str) -> str:
    return {
        "legitimate_message": (
            "The message looks consistent with a routine institutional or work-related communication "
            "and may contain account-related wording without requiring unsafe action outside the normal workflow."
        ),
        "credential_phishing": (
            "The message appears to push account verification, password entry, or login confirmation "
            "in a way that redirects the user outside a trusted verification workflow."
        ),
        "impersonation_or_urgent_action_fraud": (
            "The message relies on urgency, authority, confidentiality, or workflow bypass to pressure "
            "the user into an unsafe administrative or financial action."
        ),
        "malicious_link_or_attachment": (
            "The message centres on a risky link, file, or download request and asks the user to "
            "interact with content before independent verification."
        ),
    }[predicted_label]


def make_next_step(predicted_label: str) -> str:
    return {
        "legitimate_message": (
            "Use normal caution, but proceed only through the official channel you already expect and trust."
        ),
        "credential_phishing": (
            "Do not sign in through the provided path. Verify the request through an official channel you "
            "already know, then report it if it remains suspicious."
        ),
        "impersonation_or_urgent_action_fraud": (
            "Pause the action. Verify the sender through a second trusted channel before replying, paying, "
            "or sharing sensitive information."
        ),
        "malicious_link_or_attachment": (
            "Do not open the link or file yet. Confirm the legitimacy of the request through an official "
            "source and report it if it remains suspicious."
        ),
    }[predicted_label]

# =========================================================
# TF-IDF + LINEAR SVM
# =========================================================
def run_tfidf_svm(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50_000)),
        ("clf",   CalibratedClassifierCV(LinearSVC(random_state=SEED, max_iter=2000), cv=5)),
    ])
    pipe.fit(train_df["message"], train_df["label"])

    pred   = pipe.predict(test_df["message"])
    probs  = pipe.predict_proba(test_df["message"])
    y_true = [label2id[x] for x in test_df["label"].tolist()]
    y_pred = [label2id[x] for x in pred.tolist()]

    metrics = compute_summary_metrics(y_true, y_pred)
    save_reports(y_true, y_pred, "tfidf_svm")
    save_confusion_matrix(y_true, y_pred, "tfidf_svm")
    save_misclassifications(test_df, y_pred, probs, "tfidf_svm")
    binary = compute_binary_metrics(y_true, y_pred, "tfidf_svm")
    return {**metrics, **binary}

# =========================================================
# TRANSFORMER TRAINING
# =========================================================
def run_transformer(
    model_name: str,
    out_prefix: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hybrid: bool = False,
) -> tuple:
    """Train a transformer, evaluate on test, save outputs.

    Returns (metrics_dict, model, tokenizer, device).
    The model/tokenizer/device are returned so the caller can reuse the
    SecureBERT checkpoint for prototype_outputs without reloading.
    """
    cfg = AutoConfig.from_pretrained(
        model_name,
        num_labels=len(LABELS), id2label=id2label, label2id=label2id,
        problem_type="single_label_classification",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_name, config=cfg, ignore_mismatched_sizes=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = DataLoader(MessageDataset(train_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(MessageDataset(val_df,   tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(MessageDataset(test_df,  tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=False)

    optim    = torch.optim.AdamW(model.parameters(), lr=LR)
    best_dir = OUTPUT_DIR / f"{out_prefix}_best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    def evaluate(loader):
        model.eval()
        total, yt, yp, pr = 0.0, [], [], []
        with torch.no_grad():
            for batch in loader:
                batch  = {k: v.to(device) for k, v in batch.items()}
                out    = model(**batch)
                probs  = torch.softmax(out.logits, dim=1)
                preds  = torch.argmax(probs, dim=1)
                total += float(out.loss.item())
                yt.extend(batch["labels"].cpu().tolist())
                yp.extend(preds.cpu().tolist())
                pr.extend(probs.cpu().tolist())
        return total / max(1, len(loader)), np.array(yt), np.array(yp), np.array(pr)

    print(f"\n{'='*60}")
    print(f" Training: {out_prefix}  |  hybrid={hybrid}")
    print(f"{'='*60}")

    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optim.zero_grad()
            out = model(**batch)
            out.loss.backward()
            optim.step()
            total += float(out.loss.item())
        tr_loss = total / max(1, len(train_loader))
        val_loss, yv, pv, _ = evaluate(val_loader)
        val_acc = accuracy_score(yv, pv)
        print(f"  Ep {epoch+1}/{EPOCHS} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    # Reload best checkpoint before test evaluation.
    tokenizer = AutoTokenizer.from_pretrained(best_dir)
    model     = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)

    _, yt, yp, probs = evaluate(test_loader)
    if hybrid:
        probs = apply_rule_boost(test_df["message"].tolist(), probs)
        yp    = np.argmax(probs, axis=1)

    metrics = compute_summary_metrics(yt.tolist(), yp.tolist())
    save_reports(yt.tolist(), yp.tolist(), out_prefix)
    save_confusion_matrix(yt.tolist(), yp.tolist(), out_prefix)
    save_misclassifications(test_df, yp, probs, out_prefix)
    binary = compute_binary_metrics(yt.tolist(), yp.tolist(), out_prefix)

    return {**metrics, **binary}, model, tokenizer, device

# =========================================================
# PROTOTYPE OUTPUTS
# =========================================================
PROTOTYPE_SAMPLES = [
    "You received an email claiming that your Microsoft 365 account will be suspended unless you verify your password immediately.",
    "You received a chat message that appears to come from the CFO asking you to urgently change the bank account for an invoice.",
    "You received a portal notification from the official IT service channel about a planned maintenance window — no action is required.",
    "You received an email with a zipped attachment that must be opened immediately to review a secure document.",
    "You received a text message saying your account shows unusual activity and you must sign in now through the provided page.",
    "You received a message from the official finance office asking you to review a routine invoice through the approved procurement portal.",
    "A message from the helpdesk asks you to review an attached PDF exported from your own ticket, which you had requested earlier through the official system.",
]


def build_prototype_outputs(model, tokenizer, device) -> None:
    """Run the saved SecureBERT checkpoint on a small set of illustrative messages
    and write human-readable risk assessments to prototype_outputs.json."""
    model.eval()
    outputs = []
    for msg in PROTOTYPE_SAMPLES:
        enc = tokenizer(
            msg, truncation=True, padding="max_length",
            max_length=MAX_LEN, return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        scores   = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_id  = int(np.argmax(scores))
        pred_lbl = id2label[pred_id]
        outputs.append({
            "message":           msg,
            "predicted_class":   pred_lbl,
            "risk_level":        make_risk_level(pred_lbl, float(scores[pred_id])),
            "explanation":       make_plain_language_explanation(pred_lbl),
            "recommended_action":make_next_step(pred_lbl),
            "top_scores":        "; ".join(
                f"{id2label[i]}={scores[i]:.3f}"
                for i in np.argsort(scores)[::-1][:2]
            ),
        })
    with open(OUTPUT_DIR / "prototype_outputs.json", "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False)
    print(f"Prototype outputs saved: {OUTPUT_DIR / 'prototype_outputs.json'}")

# =========================================================
# ENTRY POINT
# =========================================================
def main() -> None:
    warnings.filterwarnings("ignore")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    print("TrustCheck — training and evaluation")
    print(f"Dataset: {DATASET_PATH.resolve()}")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Run tc_generate.py first."
        )

    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {len(df)} messages")
    print(df["label"].value_counts().to_string())

    train_df, val_df, test_df = split_by_family(df)

    # Save splits.
    df.to_csv(      OUTPUT_DIR / "full_dataset.csv",   index=False)
    train_df.to_csv(OUTPUT_DIR / "train_split.csv",    index=False)
    val_df.to_csv(  OUTPUT_DIR / "val_split.csv",      index=False)
    test_df.to_csv( OUTPUT_DIR / "test_split.csv",     index=False)
    print(f"\nSplit: train={len(train_df)} | val={len(val_df)} | test={len(test_df)}")

    rows = []
    securebert_model     = None
    securebert_tokenizer = None
    securebert_device    = None

    if RUN_TFIDF_SVM:
        print("\n" + "="*60)
        print(" MODEL: TF-IDF + Linear SVM")
        print("="*60)
        metrics = run_tfidf_svm(train_df, test_df)
        rows.append({"model": "TF-IDF + Linear SVM", **metrics})

    if RUN_ROBERTA_BASE:
        metrics, _, _, _ = run_transformer(ROBERTA_MODEL_NAME, "roberta_base", train_df, val_df, test_df)
        rows.append({"model": "RoBERTa-base", **metrics})

    if RUN_SECUREBERT:
        metrics, securebert_model, securebert_tokenizer, securebert_device = run_transformer(
            SECUREBERT_MODEL_NAME, "securebert", train_df, val_df, test_df,
        )
        rows.append({"model": "SecureBERT", **metrics})

    if RUN_SECUREBERT_HYBRID:
        metrics, _, _, _ = run_transformer(
            SECUREBERT_MODEL_NAME, "securebert_hybrid", train_df, val_df, test_df, hybrid=True,
        )
        rows.append({"model": "SecureBERT + Hybrid", **metrics})

    results_df = pd.DataFrame(rows)
    results_df.to_csv(OUTPUT_DIR / "results_summary.csv", index=False)

    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(results_df[["model", "accuracy", "macro_f1", "weighted_f1",
                       "false_positive_rate", "false_negative_rate"]].to_string(index=False))

    if securebert_model is not None:
        build_prototype_outputs(securebert_model, securebert_tokenizer, securebert_device)
    else:
        print("Warning: SecureBERT was not run — skipping prototype outputs.")

    print(f"\nDone. All outputs in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()