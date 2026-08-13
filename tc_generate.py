"""
tc_generate.py
TrustCheck — synthetic dataset generation via Claude API.

Generates phishing/legitimate messages for 48 scenario families using a
controlled metadata plan (channel, context, style, length, difficulty).
Applies exact-duplicate and near-duplicate filtering, per-candidate quality
validation, and safe resume from partial saves.

Usage:
    python tc_generate.py

Outputs (written to OUTPUT_DIR):
    augmented_dataset.csv               — final shuffled dataset
    augmented_dataset_summary.csv       — count per label/family
    metadata_distribution_summary.csv  — count across all metadata dimensions
    human_review_sample.csv             — stratified sample for manual review
    contrastive_pairs_dataset.csv       — optional contrastive pairs
    external_standardised_dataset.csv  — optional standardised external data
    augmented_dataset_partial.csv       — checkpoint for resume
    generation_filter_stats_partial.csv — per-family accept/reject counts
    generation_plan_partial.csv         — accepted message metadata audit log
"""

import json
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import product
from pathlib import Path
from typing import Counter as CounterType
from typing import Dict, Iterable, List, Optional, Tuple

import anthropic
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# =========================================================
# CONFIG
# =========================================================
SEED = 42
random.seed(SEED)

OUTPUT_DIR = Path("trust_check_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Generation targets.
MESSAGES_PER_FAMILY = 100
REQUESTS_PER_BATCH = 10
SLEEP_BETWEEN_CALLS = 1.0
MAX_ATTEMPTS_PER_FAMILY = 40

# Claude model used for generation.
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 2500

# Deduplication thresholds.
AVOID_EXAMPLES_IN_PROMPT = 20       # how many prior messages to show in the prompt
NEAR_DUP_FAMILY_THRESHOLD = 0.88   # similarity ceiling within a family
NEAR_DUP_GLOBAL_THRESHOLD = 0.93   # similarity ceiling across the full dataset
ENABLE_GLOBAL_NEAR_DUPLICATE_CHECK = True
GLOBAL_NEAR_DUP_WINDOW = 1500      # compare against last N messages only (speed/memory tradeoff)

# Quality-control limits.
MIN_MESSAGE_CHARS = 25
MAX_SMS_CHARS = 240
MAX_CHAT_CHARS = 500

# Optional features — disabled by default.
GENERATE_CONTRASTIVE_PAIRS = False
CONTRASTIVE_PAIRS_PER_TOPIC = 10

# Optional external-data hooks.
# Keep real-world test data separate; do not automatically mix it into training.
EXTERNAL_LEGITIMATE_CSV: Optional[Path] = None   # e.g. Path("enron_ham_sample.csv")
EXTERNAL_SUSPICIOUS_CSV: Optional[Path] = None   # e.g. Path("real_phishing_sample.csv")

# =========================================================
# TAXONOMY
# =========================================================
LABELS = [
    "legitimate_message",
    "credential_phishing",
    "impersonation_or_urgent_action_fraud",
    "malicious_link_or_attachment",
]

CHANNELS = ["email", "sms", "chat", "portal"]
CONTEXTS = ["university", "workplace", "public_service"]
STYLES = ["formal", "semi_formal", "conversational", "imperfect"]
LENGTH_BINS = ["short", "medium", "long"]
DIFFICULTIES = ["easy", "medium", "hard", "challenge"]

FAMILIES: Dict[str, List[str]] = {
    "legitimate_message": [
        # original 12 — system/IT notifications
        "legit_it_maintenance", "legit_payroll_notice", "legit_portal_notice",
        "legit_document_share", "legit_facility_update", "legit_account_notice",
        "legit_schedule_change", "legit_service_alert", "legit_invoice_followup",
        "legit_policy_update", "legit_helpdesk_followup", "legit_mfa_notice",
        # new 12 — human business communication (targets impersonation FP space)
        "legit_manager_request", "legit_executive_update", "legit_financial_review",
        "legit_vendor_correspondence", "legit_contract_discussion", "legit_project_coordination",
        "legit_hr_communication", "legit_approval_request", "legit_meeting_followup",
        "legit_colleague_favour", "legit_procurement_update", "legit_legal_notice",
        # new 5 — routine file/link/attachment context (targets malicious FP space)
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

FAMILY_DESCRIPTIONS: Dict[str, str] = {
    # legitimate
    "legit_it_maintenance":   "A legitimate IT maintenance notice about planned downtime. No action required; directs users to official channels.",
    "legit_payroll_notice":   "A legitimate payroll notification that a salary slip is ready in the official HR portal.",
    "legit_portal_notice":    "A legitimate portal update notice about interface changes. No credentials required.",
    "legit_document_share":   "A legitimate document sharing notification from an internal sender through an approved platform.",
    "legit_facility_update":  "A legitimate facilities notice about building access, room changes, or infrastructure updates.",
    "legit_account_notice":   "A legitimate routine account status notice. No urgent action required.",
    "legit_schedule_change":  "A legitimate schedule change notification about meetings, deadlines, or office hours.",
    "legit_service_alert":    "A legitimate service alert about system disruptions or restorations. No credentials required.",
    "legit_invoice_followup": "A legitimate invoice follow-up from a finance office through official channels.",
    "legit_policy_update":    "A legitimate policy update directing staff to review revised guidelines at their convenience.",
    "legit_helpdesk_followup":"A legitimate helpdesk follow-up confirming a support ticket has been resolved.",
    "legit_mfa_notice":       "A legitimate MFA setup or reminder notice directing users to official account security settings.",
    # new legitimate — routine file/link/attachment context (targets malicious FP space)
    "legit_file_share_routine":  "A legitimate internal email sharing a routine file attachment — spreadsheet, report, or document — between colleagues through normal channels. The file is expected and the sender is known.",
    "legit_automated_report":    "A legitimate automated system email delivering a scheduled report, data export, pipeline output, or monitoring summary. May reference file names, download paths, or system logs. No action required beyond reviewing the output.",
    "legit_web_resource":        "A legitimate email sharing a URL to an internal wiki, documentation page, known external site, or published resource. The link is to a trusted and known destination, not a new or unfamiliar one.",
    "legit_resume_document":     "A legitimate HR or recruitment email sharing a CV, application document, reference letter, or candidate profile as an attachment through normal hiring channels.",
    "legit_data_delivery":       "A legitimate operational email delivering a scheduled data feed, API output, or file export. May reference file paths, system names, or automated job identifiers. Routine and expected.",
    # new legitimate — human business communication
    "legit_manager_request":      "A legitimate message from a manager asking a colleague to review, action, or follow up on something through normal channels. Uses authority and action vocabulary but resolves entirely within the normal workflow.",
    "legit_executive_update":     "A legitimate update from a senior person about a project, strategy, or organisational decision. Uses executive vocabulary but is purely informational and routes through normal channels.",
    "legit_financial_review":     "A legitimate message from a finance team member asking a colleague to review figures, approve a budget line, or check an invoice through the normal finance system.",
    "legit_vendor_correspondence": "A legitimate back-and-forth with a known supplier about an existing order, contract renewal, or delivery update. Uses vendor and payment vocabulary but refers to established relationships and processes.",
    "legit_contract_discussion":  "A legitimate message between colleagues discussing contract terms, renewal timelines, or approval status through normal channels. Uses legal and financial vocabulary.",
    "legit_project_coordination": "A legitimate message coordinating a project — deadlines, deliverables, resource requests, or status updates. Uses action and urgency vocabulary but within a normal team workflow.",
    "legit_hr_communication":     "A legitimate HR message about benefits enrollment, onboarding steps, performance review scheduling, or policy reminders. Uses authority vocabulary but routes through official HR processes.",
    "legit_approval_request":     "A legitimate message routing a decision, document, or expense through the normal approval chain. Uses authority and approval vocabulary but explicitly follows standard procedure.",
    "legit_meeting_followup":     "A legitimate post-meeting message summarising decisions, assigning action items, or confirming next steps. Uses action vocabulary but in a clearly collaborative context.",
    "legit_colleague_favour":     "A legitimate informal but genuine request between colleagues — covering for a task, sharing access to something already shared, or asking for a quick review. Conversational but entirely benign.",
    "legit_procurement_update":   "A legitimate message from a procurement team member updating on order status, supplier changes, or purchase approval — through the normal procurement system.",
    "legit_legal_notice":         "A legitimate message from a legal or compliance team member sending a routine notice, contract reminder, or compliance deadline — through official channels with no bypass of normal procedure.",
    # phishing
    "phish_mailbox_quota":      "A phishing message claiming the mailbox is full and asking to verify credentials through a provided link to avoid suspension.",
    "phish_password_reset":     "A phishing message claiming a mandatory password reset is required via a link outside the normal portal.",
    "phish_unusual_login":      "A phishing message claiming suspicious login activity and asking to verify identity through a provided link.",
    "phish_doc_reauth":         "A phishing message claiming a shared document requires re-authentication through a provided link.",
    "phish_mfa_reset":          "A phishing message claiming MFA settings are outdated and must be updated immediately through a provided link.",
    "phish_hr_portal":          "A phishing message claiming HR portal access requires urgent verification through a provided link before payroll can be viewed.",
    "phish_payroll_access":     "A phishing message claiming payroll access is blocked until credentials are verified through a provided link.",
    "phish_citizen_account":    "A phishing message claiming a citizen service account will be suspended unless credentials are verified through a provided link.",
    "phish_shared_doc_login":   "A phishing message claiming a shared document requires sign-in through a provided link outside the normal trusted workflow.",
    "phish_portal_suspension":  "A phishing message claiming portal access will be suspended unless the user signs in immediately through a provided link.",
    "phish_security_review":    "A phishing message claiming a security review requires immediate credential confirmation through a provided link.",
    "phish_admin_confirmation": "A phishing message claiming administrative access requires urgent confirmation through a provided link.",
    # impersonation
    "imp_admin_override":           "An impersonation message from an apparent senior authority asking to bypass normal approval procedures urgently and confidentially.",
    "imp_invoice_bank_change":      "An impersonation message from an apparent senior figure asking to urgently change bank account details for an invoice payment.",
    "imp_gift_card_request":        "An impersonation message from an apparent senior figure asking to urgently purchase gift cards and send codes privately.",
    "imp_confidential_purchase":    "An impersonation message from an apparent senior figure asking for a confidential purchase outside normal procurement procedures.",
    "imp_salary_change":            "An impersonation message from an apparent senior figure asking for an urgent salary bank account change before the next payroll run.",
    "imp_vendor_update":            "An impersonation message from an apparent senior figure asking for an urgent vendor payment account update.",
    "imp_emergency_transfer":       "An impersonation message from an apparent senior figure requesting an emergency wire transfer immediately.",
    "imp_executive_file_request":   "An impersonation message from an apparent senior figure requesting immediate access to sensitive internal files outside normal procedures.",
    "imp_student_records_urgency":  "An impersonation message from an apparent senior figure requesting urgent access to student records outside normal data procedures.",
    "imp_case_processing_bypass":   "An impersonation message from an apparent senior figure requesting a case be processed immediately bypassing standard review.",
    "imp_procurement_rush":         "An impersonation message from an apparent senior figure requesting a purchase order be raised immediately outside normal procurement approval.",
    "imp_callback_suppression":     "An impersonation message from an apparent senior figure explicitly asking the user not to call or verify through normal channels.",
    # malicious
    "mal_download":           "A malicious message asking the user to download and open a file immediately through a provided link outside the normal portal workflow.",
    "mal_zip_invoice":        "A malicious message presenting a compressed archive as an invoice that must be opened immediately.",
    "mal_secure_doc":         "A malicious message presenting a secure document package that must be opened immediately to access confidential contents.",
    "mal_shared_drive_link":  "A malicious message providing an external shared drive link that must be opened immediately before it expires.",
    "mal_browser_update":     "A malicious message claiming a browser or viewer update must be installed from a provided link before a document can be opened.",
    "mal_macro_form":         "A malicious message attaching a document that requires the user to enable macros or enable editing to view the contents.",
    "mal_payment_attachment": "A malicious message attaching a payment document that must be opened immediately outside the normal finance system.",
    "mal_tracking_link":      "A malicious message presenting a delivery or tracking issue that requires clicking a provided link immediately.",
    "mal_voicemail_link":     "A malicious message claiming a voicemail is waiting and asking the user to click a link or open an attachment to listen.",
    "mal_policy_pdf":         "A malicious message attaching a policy or compliance document that must be opened immediately outside normal channels.",
    "mal_storage_warning":    "A malicious message warning about storage issues and asking the user to click a link or open a file to resolve them.",
    "mal_encrypted_archive":  "A malicious message presenting an encrypted archive that must be opened immediately using a password provided in the message.",
}

# Seed messages used as weak style references in prompts.
SEED_MESSAGES: Dict[str, List[str]] = {
    "legit_it_maintenance": [
        "Scheduled maintenance on the HR portal is planned for tonight between 11pm and 2am. No action is required — services will resume automatically.",
        "The IT desk will be performing system updates this weekend. You may experience brief service interruptions during this window.",
    ],
    # new legitimate families — seed examples
    "legit_file_share_routine": [
        "Please find the updated project report attached. Let me know if you have any questions.",
        "Attaching the spreadsheet from this morning's session — columns C and D have the figures you need.",
    ],
    "legit_automated_report": [
        "Schedule crawler: hourahead report generated successfully. Output file: report_0312.csv. No manual intervention required.",
        "Your scheduled export is ready. The file has been placed in the usual output directory. This is an automated message.",
    ],
    "legit_web_resource": [
        "The updated documentation is now live on the internal wiki. You can find it at the usual address under the project folder.",
        "Here is the link to the published guidelines we discussed: https://intranet.company.com/policies/data-handling. No login required.",
    ],
    "legit_resume_document": [
        "Please find the CV for the candidate we discussed attached. Happy to set up an interview if you think it is worth pursuing.",
        "Attaching the application documents for the shortlisted candidates ahead of Thursday's panel. Let me know if anything is missing.",
    ],
    "legit_data_delivery": [
        "The daily data feed for 14 March has been delivered to the shared directory. File count: 3. No errors reported.",
        "Automated delivery: HPL actuals for July 21. See attached file hplo721.xls. This is a scheduled delivery — no action required.",
    ],
    "legit_manager_request": [
        "Hi Sarah, could you take a look at the Q3 report before Thursday's call? It's in the shared folder we always use. Let me know if anything looks off.",
        "Can you action the attached request form when you get a chance? Nothing urgent, just needs to go through before end of month.",
    ],
    "legit_executive_update": [
        "Team — just a quick update from yesterday's leadership meeting. We're proceeding with the restructure as discussed. Full details will come through the usual channels next week.",
        "Following up on the board session last Friday. The budget for Q4 has been approved as submitted. No changes to the current plan.",
    ],
    "legit_financial_review": [
        "Hi, could you cast an eye over the attached figures before I submit them? Just want a second pair of eyes before the month-end close.",
        "The invoice from Hartwell Group is sitting in the approval queue — ref INV-2847. Can you confirm it's correct and approve it through the finance portal when you have a moment?",
    ],
    "legit_vendor_correspondence": [
        "Following up on our order from last week — the delivery is scheduled for Thursday. Please let us know if the receiving address has changed.",
        "Just checking in on the contract renewal we discussed in March. Our records show it expires at the end of next month. Happy to set up a call if useful.",
    ],
    "legit_contract_discussion": [
        "The revised terms from legal came through this morning — they're in the contracts folder. Main change is the liability cap in section 4.2. Can you review before we respond?",
        "Quick note on the Kellner agreement — we're still waiting on their sign-off. I'll chase them today. Nothing needed from your side right now.",
    ],
    "legit_project_coordination": [
        "Quick check-in on the migration timeline — are we still on track for the 15th? Let me know if anything has shifted and I'll update the project board.",
        "The design review is confirmed for next Wednesday at 2pm. Please bring the wireframes we discussed. Room booking confirmation is in the calendar invite.",
    ],
    "legit_hr_communication": [
        "Reminder that the annual benefits enrollment window closes on Friday. Please log in to the HR portal to confirm or update your selections before the deadline.",
        "Your performance review is scheduled for next Tuesday at 10am with your line manager. The self-assessment form is available in the HR system as usual.",
    ],
    "legit_approval_request": [
        "Hi, I've submitted the travel request for the Edinburgh conference through the usual expenses system — ref TR-4421. Could you approve it when you get a chance?",
        "The purchase order for the new equipment is ready for sign-off. It's sitting in the procurement portal under PO-8831. Standard process applies.",
    ],
    "legit_meeting_followup": [
        "Thanks everyone for a productive session this morning. Action items: James to send the updated spec by Wednesday, Priya to confirm the vendor timeline. I'll circulate the notes later today.",
        "Following up from yesterday — we agreed to move the launch to the 22nd. I've updated the project plan accordingly. No other changes.",
    ],
    "legit_colleague_favour": [
        "Hey, any chance you could cover the 3pm slot for me on Thursday? I have a clash I can't move. Totally fine if not — just thought I'd ask.",
        "Quick one — do you still have the template we used for the last client report? I can't find it in the shared drive. No rush.",
    ],
    "legit_procurement_update": [
        "The order for the server hardware has been approved and is with the supplier. Expected delivery is 10–14 working days. I'll let you know when it arrives.",
        "Following up on the stationery request from last week — it came through the system fine and is being processed. Nothing needed from you.",
    ],
    "legit_legal_notice": [
        "Reminder that the data retention policy review is due by end of this quarter. Please complete the departmental checklist in the compliance portal at your convenience.",
        "The updated NDA template is now available in the legal documents folder. Please use the new version for any agreements signed after today.",
    ],
    "phish_mailbox_quota": [
        "Your mailbox has exceeded its storage limit. To avoid suspension of your account, verify your password immediately through the link provided.",
        "Your mailbox will be suspended within 24 hours due to storage overflow. Sign in through the link below to verify your account and prevent deactivation.",
    ],
    "imp_admin_override": [
        "This is the CFO. I need this handled immediately and cannot go through the standard process right now. Please take care of it and I will explain later.",
        "Message from the HR director: please action this request urgently and do not run it through the normal approval chain. Time is critical here.",
    ],
    "mal_zip_invoice": [
        "Please find the invoice from the finance office attached as a compressed file. Open the archive immediately to review the payment details before the due date passes.",
        "The invoice for your recent order is enclosed in the attached zip file. Please extract and open it now to avoid a payment delay.",
    ],
}

# =========================================================
# TEXT NORMALISATION AND DEDUPLICATION
# =========================================================
def normalize_message(text: str) -> str:
    """Normalise text for duplicate detection only. The original message is kept unchanged."""
    text = str(text).lower().strip()
    text = re.sub(r"https?://\S+", "<url>", text)
    text = re.sub(r"hxxps?://\S+", "<url>", text)
    text = re.sub(r"www\.\S+", "<url>", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s<>\-]", "", text)
    return text.strip()


def clean_generated_line(line: str) -> str:
    """Remove numbering/bullets/outer quotes that LLMs sometimes add despite instructions."""
    line = str(line).strip()
    line = re.sub(r"^\s*[-*•]\s*", "", line)
    line = re.sub(r"^\s*\d+[.)]\s*", "", line)
    return line.strip().strip('"').strip("'").strip()


def parse_generated_messages(raw: str) -> List[str]:
    """Convert Claude's raw text response into a list of message strings."""
    lines = [clean_generated_line(line) for line in raw.split("\n")]
    return [line for line in lines if line]


def is_near_duplicate(message: str, existing_messages: Iterable[str], threshold: float) -> bool:
    """Return True if message is too similar to any existing message."""
    msg_norm = normalize_message(message)
    for old in existing_messages:
        old_norm = normalize_message(old)
        if not old_norm:
            continue
        if SequenceMatcher(None, msg_norm, old_norm).ratio() >= threshold:
            return True
    return False

# =========================================================
# GENERATION PLAN
# =========================================================
@dataclass(frozen=True)
class GenerationSpec:
    label: str
    family: str
    channel: str
    context: str
    style: str
    length_bin: str
    difficulty: str
    required_features: str


def required_features_for(label: str, difficulty: str) -> str:
    """Describe what the generated message must contain for this label/difficulty."""
    if label == "legitimate_message":
        base = "normal trusted workflow; no new credential-collection link; official or already-known channel"
        if difficulty in {"hard", "challenge"}:
            return base + "; may contain suspicious-looking words such as verify/account/attachment/urgent, but still remains legitimate"
        return base

    if label == "credential_phishing":
        base = "credential or sign-in request through a provided/new link outside the trusted workflow"
        if difficulty in {"hard", "challenge"}:
            return base + "; avoid cartoonish urgency — make the message polished and institutionally plausible"
        return base

    if label == "impersonation_or_urgent_action_fraud":
        base = "authority figure + urgent request + bypass of normal verification/approval procedure"
        if difficulty in {"hard", "challenge"}:
            return base + "; wording should be subtle and realistic, not obviously scam-like"
        return base

    if label == "malicious_link_or_attachment":
        base = "risky file/link/open/download/enable-content action outside normal workflow"
        if difficulty in {"hard", "challenge"}:
            return base + "; make it resemble a routine document, storage, payment, policy, or service notification"
        return base

    raise ValueError(f"Unknown label: {label}")


def create_generation_plan(label: str, family: str, n: int) -> List[GenerationSpec]:
    """Create a controlled metadata plan for n messages.

    Cycles through all channel/context/style/length/difficulty combinations deterministically
    and shuffles with a family-specific seed, giving better coverage than random selection.
    """
    combos = list(product(CHANNELS, CONTEXTS, STYLES, LENGTH_BINS, DIFFICULTIES))
    rng = random.Random(f"{SEED}-{label}-{family}")
    rng.shuffle(combos)

    specs: List[GenerationSpec] = []
    for i in range(n):
        channel, context, style, length_bin, difficulty = combos[i % len(combos)]
        specs.append(GenerationSpec(
            label=label,
            family=family,
            channel=channel,
            context=context,
            style=style,
            length_bin=length_bin,
            difficulty=difficulty,
            required_features=required_features_for(label, difficulty),
        ))
    rng.shuffle(specs)
    return specs

# =========================================================
# PROMPT BUILDER
# =========================================================
def build_prompt(spec: GenerationSpec, n: int, avoid_examples: Optional[List[str]] = None) -> str:
    description = FAMILY_DESCRIPTIONS[spec.family]
    seeds = SEED_MESSAGES.get(spec.family, [])
    seed_text = "\n".join(f"- {s}" for s in seeds) if seeds else "None provided."

    avoid_examples = avoid_examples or []
    avoid_text = "\n".join(f"- {s}" for s in avoid_examples[-AVOID_EXAMPLES_IN_PROMPT:]) if avoid_examples else "None provided."

    channel_note = {
        "email":  "The message arrives as an email. It may contain a subject-like opening or formal body text.",
        "sms":    "The message arrives as an SMS text message. Keep it shorter and more direct.",
        "chat":   "The message arrives as an internal chat message. Use a conversational but realistic tone.",
        "portal": "The message arrives as a portal notification. It should sound like an in-app or service notification.",
    }[spec.channel]

    context_note = {
        "university":     "The setting is a university. Senders may include IT service, student administration, faculty office, library service, or finance office.",
        "workplace":      "The setting is a workplace. Senders may include IT desk, HR department, finance office, operations, management, or procurement.",
        "public_service": "The setting is a public service. Senders may include citizen portal, municipal service desk, tax service portal, or public administration office.",
    }[spec.context]

    style_note = {
        "formal":         "Use a formal institutional tone.",
        "semi_formal":    "Use a semi-formal tone that sounds like everyday organisational communication.",
        "conversational": "Use a conversational tone, but keep it plausible for the selected channel.",
        "imperfect":      "Use slightly imperfect but still realistic wording. Do not make it cartoonishly bad.",
    }[spec.style]

    length_note = {
        "short":  "Write 1 short sentence.",
        "medium": "Write 1-2 sentences.",
        "long":   "Write 2-4 sentences.",
    }[spec.length_bin]

    difficulty_note = {
        "easy":      "The class signal may be relatively clear, but avoid repetitive stock wording.",
        "medium":    "Make the message realistic and not overly obvious.",
        "hard":      "Make the message semantically plausible and lexically similar to another class.",
        "challenge": "Make this a borderline case — surface wording overlaps with another class, but the underlying workflow determines the label.",
    }[spec.difficulty]

    label_note = {
        "legitimate_message": (
            "This is a LEGITIMATE message. It must not ask the user to enter credentials through a new or unfamiliar link. "
            "It should rely on official, already-known channels or simply inform the user."
        ),
        "credential_phishing": (
            "This is a CREDENTIAL PHISHING message. It should push the user toward sign-in, credential verification, "
            "session restoration, password reset, or account confirmation through a provided/new path outside the normal trusted workflow."
        ),
        "impersonation_or_urgent_action_fraud": (
            "This is an IMPERSONATION / URGENT-ACTION FRAUD message. It should appear to come from a senior or trusted authority "
            "and ask for urgent action that bypasses normal verification or approval procedures."
        ),
        "malicious_link_or_attachment": (
            "This is a MALICIOUS LINK OR ATTACHMENT message. The danger is in opening a file, downloading something, "
            "clicking an external link, extracting an archive, or enabling content/macros."
        ),
    }[spec.label]

    return f"""You are generating synthetic cybersecurity training data for a research benchmark.

Task: Generate {n} realistic message variations for the following scenario family.

Family: {spec.family}
Description: {description}
Label: {spec.label}

METADATA TO FOLLOW:
- Channel: {spec.channel}
- Context: {spec.context}
- Style: {spec.style}
- Length: {spec.length_bin}
- Difficulty: {spec.difficulty}
- Required features: {spec.required_features}

IMPORTANT RULES:
{label_note}
{channel_note}
{context_note}
{style_note}
{length_note}
{difficulty_note}

Each message should:
- Sound like a real message a user would receive, not a description of a message.
- Vary in sentence structure, vocabulary, and phrasing from the other messages.
- Not repeat the same phrasing as seed examples.
- Not repeat or closely paraphrase previously generated messages.
- Avoid generic placeholders such as [link], [name], [company], unless the text naturally uses a fictitious URL.
- Use realistic but fictitious URLs only when a URL is appropriate.

Seed examples. Do not copy them; use them only as weak style reference:
{seed_text}

Previously generated messages for this same family. Do not copy or closely paraphrase:
{avoid_text}

Output exactly {n} messages, one per line, with no numbering, no bullets, and no extra commentary.
Each line must be one complete message."""

# =========================================================
# QUALITY VALIDATION
# =========================================================
_CREDENTIAL_TERMS = re.compile(
    r"\b(sign\s?in|login|log\s?in|password|credential|verify|verification|authenticate|authentication|session|account|access|mfa|2fa)\b", re.I)
_LINK_TERMS = re.compile(
    r"\b(link|page|portal|url|site|website|button|click|provided path|provided page|provided link|restore access)\b|https?://|hxxps?://|www\.", re.I)
_AUTHORITY_TERMS = re.compile(
    r"\b(cfo|ceo|director|dean|manager|head of|supervisor|administrator|admin|hr director|finance director|rector|principal|senior|executive)\b", re.I)
_URGENCY_TERMS = re.compile(
    r"\b(urgent|immediately|asap|today|before close|right now|time sensitive|confidential|do not call|do not verify|bypass|skip|outside normal|without approval|keep this quiet)\b", re.I)
_FILE_LINK_TERMS = re.compile(
    r"\b(attachment|attached|file|document|zip|archive|pdf|invoice|download|open|enable macros|enable content|enable editing|shared drive|voicemail|tracking link|viewer update|browser update|extract)\b|https?://|hxxps?://|www\.", re.I)
_SUSPICIOUS_URL = re.compile(r"https?://|hxxps?://|www\.|\\.com/|\\.net/|\\.org/", re.I)


def channel_quality_ok(message: str, channel: str) -> Tuple[bool, str]:
    if channel == "sms" and len(message) > MAX_SMS_CHARS:
        return False, "sms_too_long"
    if channel == "chat" and len(message) > MAX_CHAT_CHARS:
        return False, "chat_too_long"
    return True, "ok"


def label_quality_ok(message: str, label: str) -> Tuple[bool, str]:
    """Heuristic label-consistency checks. Conservative by design — catches obvious mismatches only."""
    msg = message.strip()

    if label == "legitimate_message":
        if _CREDENTIAL_TERMS.search(msg) and _SUSPICIOUS_URL.search(msg):
            return False, "legitimate_contains_credential_url_combo"
        if re.search(r"\b(password|credentials)\b", msg, re.I) and _LINK_TERMS.search(msg):
            return False, "legitimate_asks_credentials_via_link"
        return True, "ok"

    if label == "credential_phishing":
        if _CREDENTIAL_TERMS.search(msg) and _LINK_TERMS.search(msg):
            return True, "ok"
        return False, "phishing_missing_credential_or_link_signal"

    if label == "impersonation_or_urgent_action_fraud":
        if _AUTHORITY_TERMS.search(msg) and _URGENCY_TERMS.search(msg):
            return True, "ok"
        return False, "impersonation_missing_authority_or_urgency"

    if label == "malicious_link_or_attachment":
        if _FILE_LINK_TERMS.search(msg):
            return True, "ok"
        return False, "malicious_missing_file_link_action"

    return False, "unknown_label"


def validate_candidate(
    message: str,
    spec: GenerationSpec,
    family_texts: List[str],
    global_seen_normalized: set,
    global_texts: List[str],
) -> Tuple[bool, str]:
    """Validate one generated message before accepting it into the dataset."""
    if len(message) < MIN_MESSAGE_CHARS:
        return False, "too_short"

    norm = normalize_message(message)
    if not norm:
        return False, "empty_after_normalization"
    if norm in global_seen_normalized:
        return False, "exact_duplicate_global"
    if is_near_duplicate(message, family_texts, threshold=NEAR_DUP_FAMILY_THRESHOLD):
        return False, "near_duplicate_family"
    if ENABLE_GLOBAL_NEAR_DUPLICATE_CHECK:
        if is_near_duplicate(message, global_texts[-GLOBAL_NEAR_DUP_WINDOW:], threshold=NEAR_DUP_GLOBAL_THRESHOLD):
            return False, "near_duplicate_global"

    ok, reason = channel_quality_ok(message, spec.channel)
    if not ok:
        return False, reason

    ok, reason = label_quality_ok(message, spec.label)
    if not ok:
        return False, reason

    return True, "accepted"

# =========================================================
# API
# =========================================================
def anthropic_client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def generate_messages(
    client: anthropic.Anthropic,
    spec: GenerationSpec,
    n: int,
    avoid_examples: Optional[List[str]] = None,
) -> List[str]:
    prompt = build_prompt(spec, n=n, avoid_examples=avoid_examples)
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return parse_generated_messages(response.content[0].text.strip())

# =========================================================
# RESUME AND SAVE HELPERS
# =========================================================
def load_existing_rows(partial_path: Path) -> Tuple[List[dict], CounterType]:
    if not partial_path.exists():
        return [], Counter()
    existing = pd.read_csv(partial_path)
    rows = existing.to_dict("records")
    counts: CounterType = Counter(existing["family"].astype(str).tolist())
    print(f"Resuming from partial save — {len(rows)} existing messages, {len(counts)} families present")
    return rows, counts


def save_progress(rows: List[dict], stats_rows: List[dict], plan_rows: List[dict]) -> None:
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "augmented_dataset_partial.csv", index=False)
    pd.DataFrame(stats_rows).to_csv(OUTPUT_DIR / "generation_filter_stats_partial.csv", index=False)
    pd.DataFrame(plan_rows).to_csv(OUTPUT_DIR / "generation_plan_partial.csv", index=False)
    print(f"  Progress saved: {len(rows)} messages total so far")

# =========================================================
# MAIN DATASET GENERATOR
# =========================================================
def generate_augmented_dataset() -> pd.DataFrame:
    """Generate the full augmented synthetic dataset.

    Flow:
      1. Build a controlled metadata quota for each family.
      2. Generate messages in small API batches.
      3. Reject exact duplicates, near-duplicates and low-quality candidates.
      4. Resume safely from partial CSV files.
      5. Save audit files after each family.
    """
    client = anthropic_client()

    partial_path = OUTPUT_DIR / "augmented_dataset_partial.csv"
    rows, existing_family_counts = load_existing_rows(partial_path)

    global_texts: List[str] = [str(r["message"]) for r in rows if "message" in r]
    global_seen_normalized: set = {normalize_message(m) for m in global_texts}

    total_families = sum(len(v) for v in FAMILIES.values())
    family_index = 0
    stats_rows: List[dict] = []
    plan_rows: List[dict] = []

    for label, families in FAMILIES.items():
        for family in families:
            family_index += 1
            existing_count = existing_family_counts.get(family, 0)

            if existing_count >= MESSAGES_PER_FAMILY:
                print(f"[{family_index}/{total_families}] Skipping completed family: {label} / {family} ({existing_count} messages)")
                continue

            target_remaining = MESSAGES_PER_FAMILY - existing_count
            print(f"[{family_index}/{total_families}] Generating: {label} / {family} — need {target_remaining} more messages")

            family_texts = [
                str(r["message"])
                for r in rows
                if r.get("label") == label and r.get("family") == family and "message" in r
            ]

            family_plan = create_generation_plan(label, family, target_remaining)
            family_stats: CounterType = Counter()
            accepted_for_family: List[dict] = []
            plan_pointer = 0
            attempts = 0

            while len(accepted_for_family) < target_remaining and attempts < MAX_ATTEMPTS_PER_FAMILY:
                remaining = target_remaining - len(accepted_for_family)
                n = min(REQUESTS_PER_BATCH, remaining)

                if plan_pointer >= len(family_plan):
                    plan_pointer = 0
                spec = family_plan[plan_pointer]
                plan_pointer += 1

                try:
                    candidates = generate_messages(
                        client=client,
                        spec=spec,
                        n=n,
                        avoid_examples=family_texts[-AVOID_EXAMPLES_IN_PROMPT:],
                    )

                    accepted_in_batch = 0
                    for raw_msg in candidates:
                        msg = clean_generated_line(raw_msg)
                        ok, reason = validate_candidate(
                            message=msg,
                            spec=spec,
                            family_texts=family_texts,
                            global_seen_normalized=global_seen_normalized,
                            global_texts=global_texts,
                        )
                        family_stats[reason] += 1
                        if not ok:
                            continue

                        record = {
                            "message": msg,
                            "label": label,
                            "label_id": LABELS.index(label),
                            "family": family,
                            "channel": spec.channel,
                            "context": spec.context,
                            "style": spec.style,
                            "length_bin": spec.length_bin,
                            "difficulty": spec.difficulty,
                            "required_features": spec.required_features,
                            "source": "api_generated_synthetic",
                            "generator_model": CLAUDE_MODEL,
                        }
                        accepted_for_family.append(record)
                        family_texts.append(msg)
                        global_texts.append(msg)
                        global_seen_normalized.add(normalize_message(msg))
                        accepted_in_batch += 1

                        plan_rows.append({
                            "label": label, "family": family,
                            "channel": spec.channel, "context": spec.context,
                            "style": spec.style, "length_bin": spec.length_bin,
                            "difficulty": spec.difficulty,
                            "accepted_message_index": len(accepted_for_family),
                        })

                        if len(accepted_for_family) >= target_remaining:
                            break

                    print(
                        f"  Attempt {attempts + 1:02d}: accepted {accepted_in_batch}/{len(candidates)} "
                        f"| family total {existing_count + len(accepted_for_family)}/{MESSAGES_PER_FAMILY}"
                    )
                    time.sleep(SLEEP_BETWEEN_CALLS)

                except Exception as exc:
                    family_stats["api_error"] += 1
                    print(f"  API error: {exc} — retrying after pause...")
                    time.sleep(5)

                attempts += 1

            if len(accepted_for_family) < target_remaining:
                print(
                    f"  WARNING: family {family} ended with only "
                    f"{existing_count + len(accepted_for_family)}/{MESSAGES_PER_FAMILY} messages. "
                    f"Consider relaxing filters or increasing MAX_ATTEMPTS_PER_FAMILY."
                )

            rows.extend(accepted_for_family)
            stats_rows.append({
                "label": label, "family": family,
                "existing_before": existing_count,
                "accepted_new": len(accepted_for_family),
                "target_total": MESSAGES_PER_FAMILY,
                "attempts": attempts,
                **dict(family_stats),
            })
            save_progress(rows, stats_rows, plan_rows)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df

# =========================================================
# OPTIONAL: CONTRASTIVE PAIRS
# =========================================================
CONTRASTIVE_TOPICS = [
    "payroll portal access",
    "shared document access",
    "MFA security settings",
    "invoice payment workflow",
    "citizen service account notice",
    "university student records request",
]


def build_contrastive_prompt(topic: str, n_pairs: int) -> str:
    return f"""Generate {n_pairs} contrastive pairs for a cybersecurity suspicious-message benchmark.

Each pair must contain:
1. A legitimate message.
2. A suspicious message that is very similar in topic and wording, but changes the workflow into a risky one.

Topic: {topic}

Rules:
- The legitimate message should use an official or already-known channel.
- The suspicious message should introduce a new link, credential re-authentication, workflow bypass, or unsafe file/link action.
- The pair should be close enough that keyword matching alone is insufficient.
- Use realistic but fictitious wording.

Output JSONL only. Each line must be one JSON object with keys:
"legitimate", "suspicious", "suspicious_label".
Allowed suspicious_label values:
"credential_phishing", "impersonation_or_urgent_action_fraud", "malicious_link_or_attachment".
No extra commentary."""


def generate_contrastive_pairs(client: anthropic.Anthropic) -> pd.DataFrame:
    """Generate contrastive legitimate/suspicious pairs. Disabled by default."""
    rows = []
    for topic in CONTRASTIVE_TOPICS:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=2500,
            messages=[{"role": "user", "content": build_contrastive_prompt(topic, CONTRASTIVE_PAIRS_PER_TOPIC)}],
        )
        raw = response.content[0].text.strip()
        for line in raw.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            pair_id = f"contrastive_{topic.replace(' ', '_')}_{len(rows)}"
            legit = str(obj.get("legitimate", "")).strip()
            susp = str(obj.get("suspicious", "")).strip()
            susp_label = obj.get("suspicious_label", "credential_phishing")
            if susp_label not in LABELS or susp_label == "legitimate_message":
                susp_label = "credential_phishing"

            base = {
                "channel": "email", "context": "workplace",
                "style": "semi_formal", "length_bin": "medium",
                "difficulty": "challenge", "source": "api_generated_contrastive",
                "generator_model": CLAUDE_MODEL, "contrastive_pair_id": pair_id,
            }
            if legit:
                rows.append({
                    "message": legit, "label": "legitimate_message",
                    "label_id": LABELS.index("legitimate_message"), "family": pair_id,
                    "required_features": "contrastive legitimate counterpart", **base,
                })
            if susp:
                rows.append({
                    "message": susp, "label": susp_label,
                    "label_id": LABELS.index(susp_label), "family": pair_id,
                    "required_features": "contrastive suspicious counterpart", **base,
                })
        time.sleep(SLEEP_BETWEEN_CALLS)
    return pd.DataFrame(rows)

# =========================================================
# OPTIONAL: EXTERNAL DATA STANDARDISATION
# =========================================================
def standardise_external_dataset(path: Path, label: str, source_name: str) -> pd.DataFrame:
    """Load an external CSV and standardise its columns to match the dataset schema.

    Expected input column: 'message' or 'text'.
    Note: keep external test data separate — do not automatically merge into training.
    """
    df = pd.read_csv(path)
    if "message" not in df.columns and "text" in df.columns:
        df = df.rename(columns={"text": "message"})
    if "message" not in df.columns:
        raise ValueError(f"External file {path} must contain a 'message' or 'text' column")

    return pd.DataFrame({
        "message": df["message"].astype(str),
        "label": label,
        "label_id": LABELS.index(label),
        "family": f"external_{source_name}",
        "channel": df["channel"] if "channel" in df.columns else "email",
        "context": df["context"] if "context" in df.columns else "workplace",
        "style": "real_external",
        "length_bin": "unknown",
        "difficulty": "external",
        "required_features": "external real-world validation data",
        "source": source_name,
        "generator_model": "none",
    })


def save_external_standardised_sets() -> None:
    frames = []
    if EXTERNAL_LEGITIMATE_CSV is not None:
        frames.append(standardise_external_dataset(EXTERNAL_LEGITIMATE_CSV, "legitimate_message", "real_external_legitimate"))
    if EXTERNAL_SUSPICIOUS_CSV is not None:
        frames.append(standardise_external_dataset(EXTERNAL_SUSPICIOUS_CSV, "credential_phishing", "real_external_suspicious"))
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out.to_csv(OUTPUT_DIR / "external_standardised_dataset.csv", index=False)
        print(f"External standardised dataset saved: {len(out)} messages")

# =========================================================
# SAVE FINAL OUTPUTS
# =========================================================
def save_final_outputs(df: pd.DataFrame) -> None:
    df.to_csv(OUTPUT_DIR / "augmented_dataset.csv", index=False)
    print(f"\nDataset saved: {(OUTPUT_DIR / 'augmented_dataset.csv').resolve()} ({len(df)} messages)")

    if df.empty:
        print("Dataset is empty; no summary files created.")
        return

    df.groupby(["label", "family"]).size().reset_index(name="count") \
      .to_csv(OUTPUT_DIR / "augmented_dataset_summary.csv", index=False)

    df.groupby(["label", "channel", "context", "style", "length_bin", "difficulty"]).size() \
      .reset_index(name="count") \
      .to_csv(OUTPUT_DIR / "metadata_distribution_summary.csv", index=False)

    review_parts = [
        group.sample(min(10, len(group)), random_state=SEED)
        for (_, _), group in df.groupby(["label", "difficulty"])
    ]
    review_sample = pd.concat(review_parts, ignore_index=True) if review_parts else df.sample(min(100, len(df)), random_state=SEED)
    review_sample.to_csv(OUTPUT_DIR / "human_review_sample.csv", index=False)

    print(f"Summary:         {OUTPUT_DIR / 'augmented_dataset_summary.csv'}")
    print(f"Metadata dist.:  {OUTPUT_DIR / 'metadata_distribution_summary.csv'}")
    print(f"Review sample:   {len(review_sample)} messages -> {OUTPUT_DIR / 'human_review_sample.csv'}")

# =========================================================
# ENTRY POINT
# =========================================================
def main() -> None:
    total_families = sum(len(v) for v in FAMILIES.values())
    print("TrustCheck — dataset generation (Vol 4)")
    print(f"Target: {total_families} families × {MESSAGES_PER_FAMILY} messages = {total_families * MESSAGES_PER_FAMILY} synthetic messages")
    print(f"Output: {OUTPUT_DIR.resolve()}\n")

    df = generate_augmented_dataset()

    if GENERATE_CONTRASTIVE_PAIRS:
        print("\nGenerating contrastive pairs...")
        client = anthropic_client()
        contrastive_df = generate_contrastive_pairs(client)
        if not contrastive_df.empty:
            contrastive_df.to_csv(OUTPUT_DIR / "contrastive_pairs_dataset.csv", index=False)
            df = pd.concat([df, contrastive_df], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
            print(f"Added {len(contrastive_df)} contrastive messages")

    save_final_outputs(df)
    save_external_standardised_sets()
    print(f"\nDone. All outputs in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()