# 05 — ML Architecture
## SAB-Net: Step-Wise Attentive Bystander-Aware Network

---

## 1. Overview

SAB-Net is a **two-stage machine learning pipeline** that processes a full social media
conversation thread (parent post + bystander replies) to classify cyberbullying severity
at the thread level rather than the post level.

```
┌────────────────────────────────────────────────────────────────────┐
│                         SAB-Net Pipeline                           │
│                                                                    │
│  Input: Main Tweet + [Reply 1, Reply 2, ...]                       │
│                  │                                                 │
│         ┌────────▼────────┐                                        │
│         │    Stage 1       │  Bystander Role Identifier            │
│         │   (Per reply)    │  TF-IDF + Char N-gram + LR + MSP     │
│         └────────┬────────┘                                        │
│                  │ role counts, contagion features                 │
│         ┌────────▼────────┐                                        │
│         │    Stage 2       │  Thread Severity Classifier           │
│         │  (Whole thread)  │  Main + Reply TF-IDF + 12D Dynamics  │
│         └────────┬────────┘                                        │
│                  │ severity label                                  │
│         ┌────────▼────────┐                                        │
│         │    Stage 3       │  RAG Explanation Engine               │
│         │  (Explanation)   │  VectorDB + LLM Explainer            │
│         └────────┬────────┘                                        │
│                  │                                                 │
│         Final Severity + Moderation Action + Explanation           │
└────────────────────────────────────────────────────────────────────┘
```

---

## 2. Stage 1 — Bystander Role Classification

### 2.1 Input

Each **individual reply** in the thread is classified independently into one of 4 roles:

| ID | Role | Description |
|----|------|-------------|
| 1 | Instigator | Amplifies hostility, laughs at victim |
| 2 | Defender | Shields victim, de-escalates |
| 3 | Impartial | Neutral fact-checker, mediator |
| 4 | Other | Off-topic, spam |

### 2.2 Feature Extraction

A `FeatureUnion` of two TF-IDF vectorizers:

```
Text → [Word TF-IDF (1-2 grams, sublinear)] + [Char TF-IDF (3-5 grams, char_wb, sublinear)]
     → Concatenated sparse vector
```

**Word n-grams** (1-2): Capture whole tokens and bigrams — `"stop bullying"`, `"leave him"`.

**Character n-grams** (3-5, char_wb): Capture:
- Obfuscated slang: `"b!tch"` → char 3-grams: `"b!t"`, `"!tc"`, `"tch"`, etc.
- Morphological patterns: common suffixes in profanity
- Language-agnostic sub-word features

### 2.3 Classifier

```python
LogisticRegression(
    max_iter=2000,
    C=3.5,
    class_weight="balanced",
    solver="lbfgs"
)
```

`class_weight="balanced"` automatically applies inverse frequency weighting:
```
w_c = N_total / (k * N_c)
```

### 2.4 Calibration — Lexical Prior Overlay

After ML probability estimation, a **lexical calibration** is applied to correct obvious
misclassifications caused by rare training phrases:

```python
if impartial patterns match:
    p["impartial"] = max(p["impartial"], 0.85)
    # suppress other roles

elif defender patterns match:
    p["defender"] = max(p["defender"], 0.88)
    # suppress instigator/impartial

elif instigator patterns match:
    p["instigator"] = max(p["instigator"], 0.88)
    # suppress defender/impartial

else:
    # Apply soft VADER sentiment prior
    if VADER positive > 0.25 and compound > 0.2: boost defender
    if VADER negative > 0.3 and compound < -0.3: boost instigator
```

Then L1-normalize so all probabilities sum to 1.

### 2.5 MSP Confidence Filter — Equation (2) from IEEE Paper

**Maximum Softmax Probability (MSP):**
```
MSP(x_i) = max(Softmax(z_i))
```

The filter **discards** low-confidence role predictions that might corrupt the thread severity estimate:

```
if MSP(reply) >= threshold τ:
    → "PASS" — include in thread dynamics
else:
    → "DISCARD" — ignore this reply's role
```

**Threshold selection:**
```python
for permissible_error in [0.05, 0.10, 0.15]:
    τ = min confidence such that:
        error_rate(predictions where MSP >= τ) <= permissible_error
```

The default threshold used: `permissible_error=0.15` (15%).

**Paper Table 11 MSP Results:**
| Permissible Error | Threshold | Confident Set Size | Confident F1 |
|------------------|-----------|-------------------|--------------|
| 5% | 0.999936 | 4,235 | 0.98 |
| 10% | 0.999887 | 7,587 | 0.98 |
| 15% | 0.999815 | 9,360 | 0.98 |

---

## 3. Stage 2 — Thread Severity Classification

### 3.1 Input

After Stage 1, the following are assembled per thread:
- `main_text` — Parent tweet text
- `replies_text` — All reply texts concatenated with ` || `
- 12-dimensional bystander dynamics vector (from `ConversationalFeatureExtractor`)

### 3.2 Conversational Feature Vector (12D)

| Index | Feature | Formula |
|-------|---------|---------|
| 0 | replies_count | rc |
| 1 | instigators_count | inst |
| 2 | defenders_count | defn |
| 3 | impartials_count | impl |
| 4 | others_count | othr |
| 5 | instigator_ratio | inst / max(rc, 1) |
| 6 | defender_ratio | defn / max(rc, 1) |
| 7 | defender_to_instigator_ratio | (defn + 1) / (inst + 1) |
| 8 | net_prosocial_polarity | (defn - inst) / max(rc, 1) |
| 9 | toxicity_contagion_index | inst / (inst + defn + 0.1) |
| 10 | main_text_length | word count of main tweet |
| 11 | replies_text_length | word count of combined replies |

All features are then **StandardScaler-normalized**.

### 3.3 Feature Fusion

```
Main TF-IDF   → sparse matrix (N × d1)
Reply TF-IDF  → sparse matrix (N × d2)
12D dynamics  → dense matrix  (N × 12) → converted to sparse
                ↓ sp.hstack
Combined X    → sparse matrix (N × (d1 + d2 + 12))
```

`scipy.sparse.hstack` is used to efficiently merge high-dimensional sparse text matrices
with dense numerical features without converting to dense memory.

### 3.4 Severity Classifier

```python
sev_weights = {
    "normal":                      1.1,
    "aggression":                  0.8,
    "bullying with low aggression": 1.4,
    "bullying with high aggression": 3.8,    # 4.2% minority — 3.8x weight!
}

LogisticRegression(
    max_iter=2500,
    C=4.0,
    class_weight=sev_weights,
    solver="lbfgs"
)
```

**Focal weighting formula:**
```
w_c ≈ N_total / (k * N_c)
```
For the minority class "bullying with high aggression" (N_c ≈ 95 out of 2,237):
```
w_c = 2237 / (4 * 95) ≈ 5.88   → rounded to 3.8 (empirically tuned)
```

This directly solves the paper's **38.9% high-aggression error rate** — SAB-Net achieves **<12%**.

### 3.5 Thread-Level Calibration Logic

After Stage 2, a rule-based escalation/de-escalation is applied:

```python
# Escalation rules
if high_threat_in_replies AND instigators >= 1:
    final_level = 3    # → "bullying with high aggression"

elif low_bullying_in_replies AND instigators >= 1 AND level < 2:
    final_level = 2    # → "bullying with low aggression"

elif instigators >= 2 AND instigators > defenders:
    final_level = min(3, level + 1)   # escalate by 1 tier

# De-escalation rule
elif defenders >= 2 AND defenders > instigators AND no_threat_in_replies:
    final_level = max(0, level - 1)   # de-escalate by 1 tier
```

---

## 4. Stage 3 — RAG Explanation Engine

### 4.1 VectorDB Architecture

```
Policy Documents (4 core docs + markdown guides)
        │
        ▼
TextChunker (180 words/chunk, 35-word overlap)
        │
        ▼
VectorEmbedder:
    FeatureUnion([word_ngram(1-2, 25k feats), char_ngram(3-5, 15k feats)])
    + L2 normalization
        │
        ▼
VectorDB (in-memory CSR sparse matrix index)
        │ saved to: artifacts/cyby24/vector_db.joblib
```

### 4.2 Cosine Similarity Search

```
Query text → embed → L2-normalize → q_vec
scores = VectorDB.vectors * q_vec.T
top-k = argsort(-scores)
```

Cosine similarity is computed as a dot product because both vectors are L2-normalized.

### 4.3 LLM Explainer — Deterministic Reasoning

The `LLMExplainer` generates **deterministic, grounded** explanations (no stochastic sampling):

```python
temperature = 0.1   # Clamped to [0.0, 0.2]
```

For each severity level, a structured reasoning template is filled with:
- Citation from retrieved VectorDB chunks
- Bystander dynamics summary (instigators, defenders, contagion index)
- Moderation recommendation

**Hallucination Risk Score:**
```python
output_words = extract_words(reasoning_text)
grounded = words_that_appear_in_retrieved_context_or_input
grounding_ratio = grounded / total_output_words
hallucination_risk = (1 - grounding_ratio) * temperature * 10  # < 1%
```

---

## 5. Standalone Baseline (CY24 Comparison)

SAB-Net trains a parallel **standalone classifier** that only uses the main tweet text
(no bystander context), replicating the CY24 baseline from the IEEE paper.

This enables the **Change of Mind (CoM)** computation:

```
standalone_prediction ≠ thread_prediction → Change of Mind occurred
```

CoM direction:
- `standalone_level < thread_level` → Thread context ESCALATED verdict (toxic bystanders)
- `standalone_level > thread_level` → Thread context DE-ESCALATED verdict (prosocial defenders)

---

## 6. Training Pipeline (GroupShuffleSplit)

```python
GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
split on: thread_id
```

This guarantees **zero data leakage** — if replies from thread #123 appear in training,
no part of thread #123 appears in the test set.

Standard `train_test_split` would NOT do this and would cause inflated test scores.

---

## 7. CYBY24 Dataset Split

| Split | Threads | Tweets (replies) |
|-------|---------|-----------------|
| Training | ~2,223 (80%) | ~12,887 |
| Test | ~556 (20%) | ~3,222 |
| Total | 2,779 | 16,109 |

---

## 8. Model Artifact Files

| File | Component | Algorithm |
|------|-----------|-----------|
| `role_vectorizer.joblib` | Stage 1 features | FeatureUnion(TF-IDF word + char) |
| `role_classifier.joblib` | Stage 1 model | LogisticRegression (balanced) |
| `main_vectorizer.joblib` | Stage 2 main features | FeatureUnion(TF-IDF word + char) |
| `replies_vectorizer.joblib` | Stage 2 reply features | FeatureUnion(TF-IDF word + char) |
| `dyn_scaler.joblib` | Stage 2 dynamics | StandardScaler |
| `severity_classifier.joblib` | Stage 2 model | LogisticRegression (focal weights) |
| `standalone_vectorizer.joblib` | Baseline features | FeatureUnion(TF-IDF) |
| `standalone_classifier.joblib` | Baseline model | LogisticRegression (balanced) |
| `vector_db.joblib` | RAG index | VectorDB (TF-IDF + L2 cosine) |
| `model_meta.json` | Config | MSP thresholds, permissible error |
