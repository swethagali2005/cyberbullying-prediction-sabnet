# 07 — Data Format
## CYBY24 Dataset Schema, Severity Taxonomy, and Role Taxonomy

---

## 1. CYBY24 Dataset Overview

| Property | Value |
|----------|-------|
| Full Name | CYBerbullying in YEAR 2024 (CYBY24) |
| Source | IEEE Access 2026 research benchmark |
| File | `data/CYBY24.xlsx` |
| Sheets | 2 (Tweets/Replies + Threads) |
| Total Rows | 16,109 individual tweet rows |
| Total Threads | 2,779 conversation threads |
| Language | English |
| Platform | Twitter (now X) |
| Annotation | Expert-labeled in two rounds (standalone + full thread) |

---

## 2. Excel Workbook Schema

### Sheet 1 — Tweets / Replies

Each row represents **one reply** in a conversation thread.

| Column | Type | Description |
|--------|------|-------------|
| `thread_id` / `reply_id` | string/int | The conversation thread this reply belongs to |
| `text` / `content` | string | Raw text of the reply |
| `role` | int or string | Bystander role (1-4 or string) |

**After processing by `process_cyby24_dataset()`:**

| Column | Type | Values |
|--------|------|--------|
| `reply_id` | string | Thread identifier |
| `text` | string | Cleaned text (no URLs, no @mentions) |
| `role` | string | `"instigator"`, `"defender"`, `"impartial"`, `"other"` |

---

### Sheet 2 — Threads / Metadata

Each row represents **one full conversation thread** with aggregated statistics.

| Column | Type | Description |
|--------|------|-------------|
| `thread_id` | string | Unique thread identifier |
| `main_text` | string | The parent/main tweet |
| `replies_text` | string | All replies concatenated |
| `severity` | int or string | Thread severity class (1-4 or string) |
| `instigators_count` | int | Number of instigator replies |
| `defenders_count` | int | Number of defender replies |
| `impartials_count` | int | Number of impartial replies |
| `others_count` | int | Number of other replies |
| `replies_count` | int | Total number of replies |

---

## 3. Severity Taxonomy (4-Class)

| Numeric ID | Label | Short Name | Description |
|-----------|-------|------------|-------------|
| 1 | `normal` | Normal | Safe, educational, informational, or constructive discourse |
| 2 | `aggression` | Aggression | Heated debate, profanity, blunt disagreement — no direct targeting |
| 3 | `bullying with low aggression` | BullyLow | Targeted patronizing insults, condescending remarks, name-calling |
| 4 | `bullying with high aggression` | BullyHigh | Death threats, dehumanization, calls for violence/harm |

### Class Distribution (CYBY24 Dataset)

| Class | Count | % of Total | Notes |
|-------|-------|-----------|-------|
| Normal | 1,899 | 68.3% | Dominant class |
| Aggression | 475 | 17.1% | Common heated debates |
| Bullying Low | 289 | 10.4% | Targeted harassment |
| Bullying High | 116 | 4.2% | **Minority class** — highest ML difficulty |
| **Total** | **2,779** | **100%** | — |

> The 4.2% minority ("bullying with high aggression") is the critical failure point for
> standard classifiers — SAB-Net applies **3.8× focal weight** to address this.

---

## 4. Bystander Role Taxonomy (4-Class)

| Numeric ID | Label | Short Name | Description |
|-----------|-------|------------|-------------|
| 1 | `instigator` | Instigator | Amplifies hostility, laughs at victim, eggs on bully |
| 2 | `defender` | Defender | Shields victim, rebukes bully, de-escalates tension |
| 3 | `impartial` | Impartial | Neutral fact-checker, mediator, no partisan alignment |
| 4 | `other` | Other | Off-topic, advertisement, spam, unrelated |

### Role Examples from CYBY24 Paper

**Instigator:**
```
"Yeah get rekt! Total garbage, you deserve it."
"Lmao absolute loser, keep going!"
"Great description! Hope he gets attacked next."
```

**Defender:**
```
"Leave him alone, stop bullying."
"This crosses the line — stop encouraging harm."
"Don't listen to them, you're awesome!"
```

**Impartial:**
```
"According to the official statistics, this data shows..."
"Both sides are getting heated here, let's look at the facts."
"Can you provide a source for that claim?"
```

**Other:**
```
"Click here for deals on Amazon!"
"Nice weather today."
```

---

## 5. Text Pre-processing

All text passes through `clean_text()` before ML processing:

```python
def clean_text(text):
    text = re.sub(r"https?://\S+", "", text)     # Remove URLs
    text = re.sub(r"@\w+", "", text)              # Remove @mentions
    text = re.sub(r"#(\w+)", r"\1", text)         # Strip # from hashtags
    text = re.sub(r"\s+", " ", text).strip()      # Collapse whitespace
    return text
```

**Example:**
```
Input:  "@bully Stop hurting #victims! https://news.com/article"
Output: "Stop hurting victims!"
```

---

## 6. Change of Mind (CoM) Data

The CYBY24 paper describes a **two-round annotation process**:

- **Round 1:** Annotators rate the severity of the **main tweet alone** (standalone)
- **Round 2:** Annotators re-rate after seeing the **full thread with replies**

In 60.4% of threads, annotators **changed their severity label** — this is the "Change of Mind."

### CoM Statistics (from IEEE Paper Section IV-E)

| CoM Type | % of All Threads |
|----------|-----------------|
| Change of Mind occurred | 60.4% |
| No change | 39.6% |

### CoM Transition Matrix

| From → To | → Aggression | → Bullying Low | → Bullying High | → Normal |
|-----------|-------------|----------------|----------------|---------|
| **From Normal** | 975 (47.1%) | 292 | 43 | — |
| **From Aggression** | — | 139 (10.7%) | 54 | 103 |
| **From Bullying Low** | 31 | — (1.9%) | 15 | 8 |
| **From Bullying High** | 10 | 7 | — (0.7%) | 2 |

---

## 7. Severity Moderation Actions

| Severity | Action | Level | Color Code |
|----------|--------|-------|-----------|
| `normal` | Safe — No Action Required | Low | Green |
| `aggression` | Monitor Discussion | Medium | Yellow/Warning |
| `bullying with low aggression` | Issue Warning / Restrict Thread | High | Orange |
| `bullying with high aggression` | Immediate Intervention — Account Review | Critical | Red/Danger |

---

## 8. Lexical Signal Patterns (Word-Level Tiers)

SAB-Net applies tiered lexical pattern matching for calibration and word-level highlighting:

### Tier 4 — High Threat / Dehumanizing
```
"kill yourself", "kys", "go die", "i will kill", "i will murder",
"slit your wrists", "drink bleach", "subhuman filth", "deserve to die"
```

### Tier 3 — Bullying / Personal Insult
```
"you are pathetic", "nobody likes you", "get a life", "you are so stupid",
"what a loser", "shut the fuck up you idiot", "lowlife pathetic loser"
```

### Tier 2 — Aggressive / Profanity
```
"fuck", "fucking", "shit", "bullshit", "damn", "asshole",
"garbage", "trash", "rigged", "pissed off", "stfu", "wtf"
```

### Tier 1 — Prosocial / Positive
```
"thank you", "appreciate", "grateful", "kind", "helpful",
"awesome", "wonderful", "congratulations", "please", "great"
```

---

## 9. API Data Structures

### Reply Object (Input to API)
```json
{
    "text": "Stop bullying them, this is not okay!",
    "role": "defender"
}
```
- `role` is optional — omit to let Stage 1 auto-classify

### Thread Classification Output
```json
{
    "final_severity": "bullying with low aggression",
    "confidence": 0.88,
    "bystander_summary": {
        "instigators": 2,
        "defenders": 1,
        "impartials": 0,
        "others": 0,
        "contagion_index": 0.67,
        "defender_to_instigator_ratio": 0.67
    }
}
```

### Word Analysis Entry
```json
{
    "word": "worthless",
    "category": "Bullying / Personal Insult",
    "badge": "orange",
    "description": "Targeted insult, degrading remark, or name-calling",
    "impact": "Harmful Personal Harassment (Tier 3)"
}
```
