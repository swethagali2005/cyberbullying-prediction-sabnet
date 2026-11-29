# 09 — Inference Flow
## Step-by-Step SAB-Net Prediction Pipeline

---

## 1. Complete Flow Diagram

```
┌───────────────────────────────────────────────────────────────────┐
│                     User Input                                     │
│                                                                   │
│  Main Tweet: "You are worthless and pathetic."                    │
│  Reply 1:   {"text": "Yeah loser!", "role": "instigator"}         │
│  Reply 2:   {"text": "Stop being mean.", "role": "defender"}      │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 1: Text Sanitization (clean_text)                           │
│                                                                   │
│  - Strip URLs (https?://...)                                      │
│  - Remove @mentions                                               │
│  - Convert #hashtag → hashtag                                     │
│  - Collapse whitespace                                            │
│                                                                   │
│  Output: Normalized text strings                                  │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 2: Stage 1 — Bystander Role Classification (per reply)      │
│                                                                   │
│  For each reply text:                                             │
│    1. TF-IDF word n-grams (1-2) → sparse vector d1               │
│    2. TF-IDF char n-grams (3-5) → sparse vector d2               │
│    3. FeatureUnion → concatenated sparse vector                   │
│    4. LogisticRegression → softmax probabilities for 4 roles      │
│    5. Lexical calibration (pattern override if high confidence)   │
│       - impartial patterns → boost impartial                      │
│       - defender patterns  → boost defender                       │
│       - instigator patterns → boost instigator                    │
│       - VADER sentiment soft prior (fallback)                     │
│    6. argmax → predicted role (instigator/defender/impartial/other)│
│                                                                   │
│  Output: role label + confidence per reply                        │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 3: MSP Confidence Filter                                    │
│                                                                   │
│  For each classified reply:                                       │
│    confidence = max(role_probabilities)                           │
│    if confidence >= role_threshold (e.g., 0.999815):             │
│        → PASS: Include in thread dynamics                         │
│    else:                                                          │
│        → DISCARD: Skip this reply (uncertain, error-prone)        │
│                                                                   │
│  Output: Filtered role counts                                     │
│   {instigators: 1, defenders: 1, impartials: 0, others: 0}       │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 4: Standalone Severity Estimation (CY24 Baseline)           │
│                                                                   │
│  Uses main tweet text ONLY (no replies):                          │
│    1. Lexical pattern matching (Tier 4, 3, 2, 1)                  │
│    2. VADER sentiment analysis                                    │
│    3. ML standalone classifier (TF-IDF + LogReg, no context)      │
│                                                                   │
│  Output: standalone_prediction = "bullying with low aggression"   │
│          std_confidence = 0.82                                    │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 5: Conversational Dynamic Feature Extraction (12D)          │
│                                                                   │
│  Computes thread-level numerical features:                        │
│    - replies_count, instigators, defenders, impartials, others    │
│    - instigator_ratio = inst / total_replies                      │
│    - defender_ratio = defn / total_replies                        │
│    - defender_to_instigator_ratio = (defn+1) / (inst+1)          │
│    - net_polarity = (defn - inst) / total_replies                 │
│    - toxicity_contagion_index = inst / (inst + defn + 0.1)        │
│    - main_text_word_length                                        │
│    - replies_text_word_length                                     │
│                                                                   │
│  → StandardScaler normalize → 12D dense vector                   │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 6: Stage 2 — Thread Severity Classification                 │
│                                                                   │
│  Three feature sources combined via scipy.sparse.hstack:          │
│    X = [Main_TF-IDF | Replies_TF-IDF | 12D_Dynamics]             │
│                                                                   │
│  → LogisticRegression with focal class weights:                   │
│      normal: 1.1, aggression: 0.8                                 │
│      bullying_low: 1.4, bullying_high: 3.8 (minority boost)      │
│                                                                   │
│  → 4-class softmax probabilities                                  │
│  → predicted class = argmax                                       │
│                                                                   │
│  Output: ml_severity = "bullying with low aggression"             │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 7: Thread-Level Calibration (Rule-Based Escalation)         │
│                                                                   │
│  Override rules applied on top of Stage 2 output:                │
│                                                                   │
│  if high_threat_in_replies AND instigators >= 1:                  │
│      final_level = 3  → "bullying with high aggression"           │
│                                                                   │
│  elif bullying_low_in_replies AND instigators >= 1                │
│       AND current_level < 2:                                      │
│      final_level = 2  → "bullying with low aggression"            │
│                                                                   │
│  elif instigators >= 2 AND instigators > defenders:               │
│      final_level = min(3, level + 1)   # escalate 1 tier         │
│                                                                   │
│  elif defenders >= 2 AND defenders > instigators                  │
│       AND no_threats_in_replies:                                  │
│      final_level = max(0, level - 1)   # de-escalate 1 tier      │
│                                                                   │
│  Output: final_severity (calibrated)                              │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 8: Change of Mind (CoM) Evaluation                          │
│                                                                   │
│  standalone_prediction  vs  final_severity                        │
│                                                                   │
│  if different → CoM occurred:                                     │
│    if final > standalone: "ESCALATED by instigator contagion"     │
│    if final < standalone: "DE-ESCALATED by defender intervention" │
│                                                                   │
│  if same → "Thread corroborates standalone verdict"               │
│                                                                   │
│  Output: {occurred: bool, from: str, to: str, description: str}  │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 9: Word-Level Token Analysis                                │
│                                                                   │
│  Each word in main_text is classified into a threat tier:         │
│    - "danger" badge: High Threat / Dehumanizing  (Tier 4)         │
│    - "orange" badge: Bullying / Personal Insult  (Tier 3)         │
│    - "warning" badge: Aggressive / Profanity     (Tier 2)         │
│    - "success" badge: Prosocial / Positive       (Tier 1)         │
│    - "neutral" badge: Neutral / Structural                        │
│                                                                   │
│  Output: word_analysis list + word_summary counts                 │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  STEP 10: RAG Explanation Generation (optional)                   │
│                                                                   │
│  1. Query VectorDB with main_text (cosine similarity)             │
│  2. Retrieve top-2 most relevant policy chunks                    │
│  3. LLMExplainer generates grounded reasoning:                    │
│     - Fills severity-specific template                            │
│     - Cites retrieved chunks [1], [2]                             │
│     - Includes bystander dynamics summary                         │
│     - Computes hallucination risk score                           │
│                                                                   │
│  Output: explanation, citations, moderation_recommendation        │
└─────────────────────────┬─────────────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────────────┐
│  OUTPUT — Complete Result Dictionary                               │
│                                                                   │
│  final_severity:         "bullying with low aggression"           │
│  confidence:             0.88                                     │
│  standalone_prediction:  "bullying with low aggression" (0.82)    │
│  change_of_mind:         { occurred: false, ... }                 │
│  bystander_summary:      { instigators: 1, defenders: 1, ... }    │
│  moderation:             "Issue Warning / Restrict Thread"        │
│  word_analysis:          [{ word: "worthless", badge: "orange" }] │
│  comparison:             { existing: {...}, proposed: {...} }      │
│  rag:                    { explanation: "...", citations: [...] }  │
└───────────────────────────────────────────────────────────────────┘
```

---

## 2. Inference Time Budget

| Step | Typical Time |
|------|-------------|
| Text cleaning | <0.1ms |
| Stage 1 (per reply, 5 replies avg) | ~1ms total |
| MSP filtering | <0.1ms |
| Standalone severity | ~0.5ms |
| Dynamic feature extraction | <0.1ms |
| Stage 2 (thread classification) | ~1ms |
| Calibration rules | <0.1ms |
| CoM evaluation | <0.1ms |
| Word analysis | ~0.5ms |
| RAG retrieval + explanation | ~2ms |
| **Total** | **< 10ms** |

---

## 3. Model Lazy Loading

The `SABNetPipeline` is loaded **once** on first request via the `get_pipeline()` singleton:

```python
_pipeline = None  # global

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        # Check all required .joblib files exist
        _pipeline = SABNetPipeline.load(CYBY24_ARTIFACTS)
    return _pipeline
```

Subsequent requests use the cached in-memory pipeline — no disk I/O after first load.

---

## 4. Session History

The web app stores the last 8 predictions in a Flask session (cookie-based):

```python
history = session.get("thread_history", [])
history.insert(0, {
    "main_text": main_text[:80],
    "severity": result["final_severity"],
    "confidence": result["confidence"],
    "replies_count": len(replies_input),
    "action": result["moderation"]["action"],
})
session["thread_history"] = history[:8]  # Keep only 8 most recent
```

---

## 5. Example: CoM Escalation Scenario

**Input:**
```
Main tweet: "This is literally white racism lol."
Reply 1:    "Oh dear, you really need to deal with that asshole problem." (instigator)
Reply 2:    "I will use small words: whites cannot be victims." (instigator)
Reply 3:    "Cry about it in your personal journal, loser." (instigator)
```

**Pipeline execution:**
1. **Stage 1:** All 3 replies classified as instigators
2. **MSP Filter:** All 3 pass (high confidence)
3. **Standalone:** Main tweet alone → "aggression" (profanity "lol", racial mention)
4. **Dynamic features:** instigators=3, defenders=0, contagion_index=1.0
5. **Stage 2:** Predicts "bullying with low aggression" (instigator pile-on features)
6. **Calibration:** `low_bullying_in_replies AND instigators >= 1` → confirm level 2
7. **CoM:** standalone was "aggression" (level 1), final is "bullying with low aggression" (level 2)
   → **CoM OCCURRED: ESCALATED**
8. **Moderation:** "Issue Warning / Restrict Thread"

---

## 6. Example: CoM De-escalation Scenario

**Input:**
```
Main tweet: "You are so stupid and worthless."  (bullying threat)
Reply 1:    "Leave them alone, stop bullying!"  (defender)
Reply 2:    "Don't listen to them, you're awesome!" (defender)
Reply 3:    "Stand with you, this is wrong." (defender)
```

**Pipeline execution:**
1. **Stage 1:** All 3 replies classified as defenders
2. **Standalone:** Main tweet → "bullying with low aggression"
3. **Dynamic features:** instigators=0, defenders=3, contagion_index=0.0
4. **Calibration:** `defenders >= 2 AND defenders > instigators AND no threats in replies`
   → **DE-ESCALATE**: level 2 → level 1 ("aggression")
5. **CoM:** standalone was "bullying with low aggression", final is "aggression"
   → **CoM OCCURRED: DE-ESCALATED by 3 defenders**
6. **Moderation:** "Monitor Discussion" (reduced severity)
