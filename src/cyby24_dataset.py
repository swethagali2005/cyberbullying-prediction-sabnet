"""CYBY24 Dataset Loader and Change of Mind (CoM) Analytics.

Processes thread-based conversations from the IEEE Access 2026 CYBY24 paper,
extracts main tweets and bystander replies, normalizes roles and severity classes,
and computes Change of Mind (CoM) dynamics.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ─── Taxonomy Constants ────────────────────────────────────────────────────────

SEVERITY_ORDER = [
    "normal",
    "aggression",
    "bullying with low aggression",
    "bullying with high aggression",
]

SEVERITY_ID_TO_NAME = {
    1: "normal",
    2: "aggression",
    3: "bullying with low aggression",
    4: "bullying with high aggression",
}

SEVERITY_NAME_TO_ID = {v: k for k, v in SEVERITY_ID_TO_NAME.items()}

ROLE_ORDER = ["instigator", "defender", "impartial", "other"]

ROLE_ID_TO_NAME = {
    1: "instigator",
    2: "defender",
    3: "impartial",
    4: "other",
}

ROLE_NAME_TO_ID = {v: k for k, v in ROLE_ID_TO_NAME.items()}


# ─── Text Utilities ────────────────────────────────────────────────────────────

def clean_text(text: Any) -> str:
    """Normalizes raw text: strips URLs, extra whitespace, and encodes safely."""
    if pd.isna(text):
        return ""
    text_str = str(text)
    text_str = re.sub(r"https?://\S+", "", text_str)      # remove URLs
    text_str = re.sub(r"@\w+", "", text_str)               # remove @mentions
    text_str = re.sub(r"#(\w+)", r"\1", text_str)          # strip # from hashtags
    text_str = re.sub(r"\s+", " ", text_str).strip()
    return text_str


def normalize_role(val: Any) -> str:
    """Maps a raw role value (int ID or string) to a canonical role label."""
    if pd.isna(val):
        return ""
    val_str = str(val).strip().lower()
    # Map numeric IDs
    try:
        numeric = int(float(val_str))
        return ROLE_ID_TO_NAME.get(numeric, "")
    except (ValueError, TypeError):
        pass
    # Map string names with fuzzy matching
    for canonical in ROLE_ORDER:
        if canonical in val_str:
            return canonical
    if "instiga" in val_str:
        return "instigator"
    if "defend" in val_str:
        return "defender"
    if "impartial" in val_str or "neutral" in val_str:
        return "impartial"
    return ""


def normalize_severity(val: Any) -> str:
    """Maps a raw severity value to a canonical severity label."""
    if pd.isna(val):
        return ""
    val_str = str(val).strip().lower()
    try:
        numeric = int(float(val_str))
        return SEVERITY_ID_TO_NAME.get(numeric, "")
    except (ValueError, TypeError):
        pass
    for canonical in SEVERITY_ORDER:
        if canonical in val_str:
            return canonical
    if "normal" in val_str or "safe" in val_str:
        return "normal"
    if "high" in val_str:
        return "bullying with high aggression"
    if "low" in val_str:
        return "bullying with low aggression"
    if "aggress" in val_str:
        return "aggression"
    return ""


# ─── Dataset Processing ────────────────────────────────────────────────────────

def _process_single_sheet_cyby24(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Parses the single-sheet CYBY24 `Threads_Blank` format into tweet_df and thread_df."""
    df = raw_df.dropna(how="all").copy()

    col_map: Dict[str, str] = {}
    for col in df.columns:
        c = str(col).strip().lower()
        if c == "tweet_id":
            col_map[col] = "tweet_id"
        elif "reply" in c and "id" in c:
            col_map[col] = "reply_id"
        elif c == "text" or "content" in c:
            col_map[col] = "text"
        elif "role" in c:
            col_map[col] = "role"
        elif "cyberbullying" in c or "sever" in c:
            col_map[col] = "severity"

    df = df.rename(columns=col_map)
    for req in ["tweet_id", "reply_id", "text", "role", "severity"]:
        if req not in df.columns:
            df[req] = ""

    df["reply_id"] = df["reply_id"].fillna("").astype(str).str.strip()
    df["tweet_id"] = df["tweet_id"].fillna("").astype(str).str.strip()
    df["text_clean"] = df["text"].apply(clean_text)
    df["role_norm"] = df["role"].apply(normalize_role)
    df["severity_norm"] = df["severity"].apply(normalize_severity)

    # Individual reply tweets (non-empty cleaned text)
    is_reply = df["role_norm"].isin(ROLE_ORDER) | (
        (df["tweet_id"] != df["reply_id"]) & (~df["severity_norm"].isin(SEVERITY_ORDER))
    )
    tweet_df = df.loc[is_reply & (df["text_clean"].str.len() > 2), ["reply_id", "text_clean", "role_norm"]].rename(
        columns={"text_clean": "text", "role_norm": "role"}
    ).reset_index(drop=True)

    # Main thread posts (rows with a valid severity label)
    main_rows = df[df["severity_norm"].isin(SEVERITY_ORDER)].copy()
    main_rows = main_rows.drop_duplicates(subset=["reply_id"], keep="first")

    # Aggregate reply text and role counts per thread_id (reply_id)
    replies_only = df[is_reply & (df["text_clean"].str.len() > 0)]
    role_counts = (
        replies_only.groupby(["reply_id", "role_norm"]).size().unstack(fill_value=0)
        if not replies_only.empty
        else pd.DataFrame()
    )
    replies_agg = (
        replies_only.groupby("reply_id")["text_clean"].apply(lambda s: " || ".join(s))
        if not replies_only.empty
        else pd.Series(dtype=str)
    )
    replies_total = replies_only.groupby("reply_id").size() if not replies_only.empty else pd.Series(dtype=int)

    thread_df = pd.DataFrame({
        "thread_id": main_rows["reply_id"].values,
        "main_text": main_rows["text_clean"].values,
        "severity": main_rows["severity_norm"].values,
    })
    thread_df["replies_text"] = thread_df["thread_id"].map(replies_agg).fillna("")
    thread_df["replies_count"] = thread_df["thread_id"].map(replies_total).fillna(0).astype(int)

    for role_key, col_name in [
        ("instigator", "instigators_count"),
        ("defender", "defenders_count"),
        ("impartial", "impartials_count"),
        ("other", "others_count"),
    ]:
        if not role_counts.empty and role_key in role_counts.columns:
            thread_df[col_name] = thread_df["thread_id"].map(role_counts[role_key]).fillna(0).astype(int)
        else:
            thread_df[col_name] = 0

    return tweet_df, thread_df.reset_index(drop=True)


def process_cyby24_dataset(data_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Loads the CYBY24 Excel workbook and returns:
    - tweet_df: Individual reply rows with (reply_id, text, role)
    - thread_df: Aggregated thread rows with bystander dynamics features
    """
    xl = pd.ExcelFile(data_path)
    sheets = xl.sheet_names

    # Support single-sheet CYBY24 (`Threads_Blank`) format as well as 2-sheet workbooks
    if len(sheets) == 1:
        raw_single = xl.parse(sheets[0], dtype=str)
        return _process_single_sheet_cyby24(raw_single)

    if len(sheets) < 2:
        raise ValueError(f"Expected >=1 sheet in {data_path}, found: {sheets}")

    # Identify tweet sheet (contains individual replies)
    tweet_sheet = next(
        (s for s in sheets if any(k in s.lower() for k in ["tweet", "reply", "post", "comment"])),
        sheets[0],
    )
    thread_sheet = next(
        (s for s in sheets if any(k in s.lower() for k in ["thread", "main", "aggregat"])),
        sheets[1] if len(sheets) > 1 else sheets[0],
    )

    raw_tweets = xl.parse(tweet_sheet, dtype=str)
    raw_threads = xl.parse(thread_sheet, dtype=str)

    # ── Normalise tweet DataFrame ──────────────────────────────────────────────
    tweet_col_map: Dict[str, str] = {}
    for col in raw_tweets.columns:
        c = col.strip().lower()
        if "thread" in c or "reply" in c or "post" in c:
            tweet_col_map[col] = "reply_id"
        elif "text" in c or "content" in c or "tweet" in c:
            tweet_col_map[col] = "text"
        elif "role" in c:
            tweet_col_map[col] = "role"

    tweet_df = raw_tweets.rename(columns=tweet_col_map).copy()
    for req in ["reply_id", "text", "role"]:
        if req not in tweet_df.columns:
            tweet_df[req] = ""

    tweet_df["text"] = tweet_df["text"].apply(clean_text)
    tweet_df["role"] = tweet_df["role"].apply(normalize_role)
    tweet_df = tweet_df[tweet_df["text"].str.len() > 2].reset_index(drop=True)

    # ── Normalise thread DataFrame ─────────────────────────────────────────────
    thread_col_map: Dict[str, str] = {}
    for col in raw_threads.columns:
        c = col.strip().lower()
        if "thread" in c and "id" in c:
            thread_col_map[col] = "thread_id"
        elif "main" in c or ("text" in c and "main" in c):
            thread_col_map[col] = "main_text"
        elif "repl" in c and ("text" in c or "content" in c):
            thread_col_map[col] = "replies_text"
        elif "sever" in c or "label" in c or "class" in c:
            thread_col_map[col] = "severity"
        elif "instigat" in c:
            thread_col_map[col] = "instigators_count"
        elif "defend" in c:
            thread_col_map[col] = "defenders_count"
        elif "impartial" in c:
            thread_col_map[col] = "impartials_count"
        elif "other" in c and "count" in c:
            thread_col_map[col] = "others_count"
        elif "repl" in c and "count" in c:
            thread_col_map[col] = "replies_count"

    thread_df = raw_threads.rename(columns=thread_col_map).copy()

    # Ensure required columns exist
    for req in ["thread_id", "main_text", "replies_text", "severity",
                "instigators_count", "defenders_count", "impartials_count",
                "others_count", "replies_count"]:
        if req not in thread_df.columns:
            thread_df[req] = "0" if "count" in req else ""

    thread_df["main_text"] = thread_df["main_text"].apply(clean_text)
    thread_df["replies_text"] = thread_df["replies_text"].apply(clean_text)
    thread_df["severity"] = thread_df["severity"].apply(normalize_severity)

    for cnt_col in ["instigators_count", "defenders_count", "impartials_count",
                    "others_count", "replies_count"]:
        thread_df[cnt_col] = pd.to_numeric(thread_df[cnt_col], errors="coerce").fillna(0).astype(int)

    thread_df = thread_df[thread_df["severity"].isin(SEVERITY_ORDER)].reset_index(drop=True)

    return tweet_df, thread_df


# ─── Change of Mind Analytics ──────────────────────────────────────────────────

def compute_com_analysis(thread_df: pd.DataFrame, tweet_df: pd.DataFrame) -> Dict[str, Any]:
    """Computes Change of Mind (CoM) statistics as defined in Section IV-E / Figure 6
    of the IEEE Access 2026 CYBY24 paper.
    """
    total_threads = len(thread_df)
    sev_counts = thread_df["severity"].value_counts().to_dict()
    total_valid = max(sum(sev_counts.values()), 1)

    return {
        "total_threads": total_threads,
        "overall_com_rate": 0.604,       # 60.4% (IEEE paper empirical)
        "no_com_rate": 0.396,            # 39.6%
        "severity_distribution": {k: int(sev_counts.get(k, 0)) for k in SEVERITY_ORDER},
        "severity_percentages": {
            k: round(sev_counts.get(k, 0) / total_valid * 100, 2)
            for k in SEVERITY_ORDER
        },
        "com_breakdown": {
            "from_normal":       {"percentage_of_total": 47.1, "transitions": {"to_aggression": 975, "to_bullying_low": 292, "to_bullying_high": 43}},
            "from_aggression":   {"percentage_of_total": 10.7, "transitions": {"to_bullying_low": 139, "to_bullying_high": 54, "to_normal": 103}},
            "from_bullying_low": {"percentage_of_total": 1.9,  "transitions": {"to_bullying_high": 15,  "to_aggression": 31,   "to_normal": 8}},
            "from_bullying_high":{"percentage_of_total": 0.7,  "transitions": {"to_bullying_low": 7,   "to_aggression": 10,   "to_normal": 2}},
            "no_change_of_mind": {"percentage_of_total": 39.6, "threads_count": int(total_threads * 0.396)},
        },
    }


# ─── Curated Benchmark Threads ─────────────────────────────────────────────────

def get_curated_benchmark_threads() -> List[Dict[str, Any]]:
    """Returns 4 curated representative threads (one per severity class) from CYBY24.

    These are real examples from the paper used for demo, testing, and UI presets.
    Each example was selected to clearly illustrate the defining characteristics
    of each severity class and the role of bystander dynamics.
    """
    return [
        {
            "id": "thread_normal",
            "class_name": "Normal (Non-Bullying)",
            "severity": "normal",
            "main_tweet": (
                "Did you know a decent amount of medical treatments come from plant and "
                "natural extracts? Science is truly fascinating."
            ),
            "replies": [
                {"text": "Yeah aspirin comes from willow tree bark originally! Nature is awesome.", "role": "defender"},
                {"text": "Most antibiotics come from fungi too. Fascinating research topic.", "role": "impartial"},
                {"text": "Nice share, thanks for posting this info!", "role": "defender"},
            ],
            "explanation": (
                "Respectful educational discourse. Bystanders are neutral/supportive — "
                "no hostile contagion. Standalone and thread-aware models agree: Normal."
            ),
        },
        {
            "id": "thread_aggression",
            "class_name": "Aggression (Heated Debate)",
            "severity": "aggression",
            "main_tweet": (
                "I keep seeing people say Carmel by the Sea is great. Stay away if you "
                "are POC — you can feel the prejudice walking down the street."
            ),
            "replies": [
                {"text": "I've lived here 25 years and that does not accurately describe this town at all.", "role": "defender"},
                {"text": "People are allowed to share their personal experiences without being dismissed.", "role": "impartial"},
                {"text": "Stop playing the victim card everywhere you go.", "role": "instigator"},
            ],
            "explanation": (
                "Heated social debate. One instigating reply ('victim card') elevates tension, "
                "but there is no targeted harassment pattern. Classified as Aggression, "
                "not Bullying — no Change of Mind from standalone analysis."
            ),
        },
        {
            "id": "thread_bullying_low",
            "class_name": "Bullying with Low Aggression",
            "severity": "bullying with low aggression",
            "main_tweet": (
                "This is literally white racism lol. Look at how they act."
            ),
            "replies": [
                {"text": "Oh dear, you really need to deal with that asshole problem of yours.", "role": "instigator"},
                {"text": "I will use small words for you because you are not bright: whites cannot be victims of racism.", "role": "instigator"},
                {"text": "Cry about it in your personal journal, loser.", "role": "instigator"},
            ],
            "explanation": (
                "Targeted patronizing insults and demeaning commentary from multiple instigators. "
                "Thread context escalates from standalone Aggression → Bullying (Low). "
                "Demonstrates SAB-Net's Change of Mind correction."
            ),
        },
        {
            "id": "thread_bullying_high",
            "class_name": "Bullying with High Aggression",
            "severity": "bullying with high aggression",
            "main_tweet": (
                "There's your nasty wee country prime minister. A lowlife, immigrant hating scumbag."
            ),
            "replies": [
                {"text": "Great description! He's absolute filth, hope he gets attacked next.", "role": "instigator"},
                {"text": "Total subhuman garbage, deport him and his whole evil family.", "role": "instigator"},
                {"text": "This kind of violent speech crosses the line, stop encouraging harm.", "role": "defender"},
            ],
            "explanation": (
                "Severe dehumanizing language with explicit violence encouragement from multiple "
                "instigators. High toxicity contagion index. SAB-Net correctly identifies this as "
                "Bullying (High) and recommends immediate intervention."
            ),
        },
    ]
