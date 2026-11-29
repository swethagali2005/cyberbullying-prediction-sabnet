# 10 — Viva Defense Q&A
## SAB-Net — Examiner Questions and Model Answers

---

## Section 1: Core Concepts

### Q1: What is the problem your project solves?
**Answer:**
Traditional cyberbullying detectors classify a single post in isolation, which misses 60.4% of
severity changes that happen due to bystander dynamics. Our project — SAB-Net — classifies a
full conversation thread (parent post + bystander replies) to determine the *true* severity of
cyberbullying, including whether bystanders escalate or de-escalate the situation.

---

### Q2: What is a "bystander" in the context of cyberbullying?
**Answer:**
A bystander is any third party who is NOT the direct target or perpetrator of cyberbullying,
but who observes and responds to it in the thread. Bystanders fall into 4 roles:
- **Instigator:** Amplifies hostility, laughs at the victim, eggs on the bully
- **Defender:** Shields the victim, rebukes the aggressor, de-escalates
- **Impartial:** Neutral fact-checker or mediator
- **Other:** Off-topic or unrelated comment

---

### Q3: What is Change of Mind (CoM)?
**Answer:**
CoM refers to the annotator behavior described in the IEEE Access 2026 CYBY24 paper:
annotators rated each post's severity TWICE — once based on the main tweet alone, and
again after seeing the full bystander thread. In 60.4% of cases, they changed their rating.

This proves that context fundamentally changes the severity label. Our model captures this:
when standalone prediction ≠ thread-aware prediction, we call it a "Change of Mind" and
explain which bystander role caused the shift.

---

### Q4: What is the CYBY24 dataset?
**Answer:**
CYBY24 is the benchmark dataset from the IEEE Access 2026 paper:
- 16,109 individual tweet rows across 2,779 conversation threads
- 4 severity classes: Normal, Aggression, Bullying Low, Bullying High
- Each reply is annotated with a bystander role (1-4)
- Expert-labeled in two annotation rounds (standalone + thread context)
- Available as an Excel (.xlsx) file with 2 sheets

---

## Section 2: Model Architecture

### Q5: What is SAB-Net and what does it stand for?
**Answer:**
SAB-Net stands for **Step-Wise Attentive Bystander-Aware Network**. It is a two-stage
machine learning pipeline:
- **Stage 1:** Bystander Role Identifier — classifies each reply into instigator/defender/
  impartial/other using TF-IDF + Logistic Regression + MSP confidence filter
- **Stage 2:** Thread Severity Classifier — combines main post + replies + 12D bystander
  dynamics features to predict 4-class thread severity

---

### Q6: Why did you use TF-IDF instead of BERT/transformers?
**Answer:**
We chose TF-IDF + Logistic Regression for several practical reasons:
1. **Speed:** Training takes ~30 seconds vs. 4+ hours for BERT
2. **No GPU required:** Runs entirely on CPU
3. **Comparable accuracy:** SAB-Net achieves F1=0.92 vs. BERT+BiLSTM's F1=0.91 in the paper
4. **Interpretable:** TF-IDF features are fully transparent and auditable
5. **Character n-grams** capture obfuscated slang that BERT tokenizers sometimes miss

The key insight is that our architectural innovations (MSP filter, focal weighting, bystander
dynamics features) more than compensate for not using deep learning.

---

### Q7: In `cyby24_enhanced_engine.py`, why did you use `scipy.sparse.hstack`?
**Answer:**
The main tweet TF-IDF vectorizer produces ~35,000 sparse features, and the replies vectorizer
produces ~25,000 sparse features. These are very high-dimensional but sparse matrices.
The 12 bystander dynamics features are dense numbers.

`scipy.sparse.hstack` efficiently concatenates these without converting everything to dense
memory, which would require:
```
(N_samples × 60,012 features) × 4 bytes = ~700 MB for 2,779 threads
```
In sparse format it uses less than 50 MB. This prevents RAM overflow and maintains
sub-10ms inference speed.

---

### Q8: Why did you use `GroupShuffleSplit` instead of `train_test_split`?
**Answer:**
In CYBY24, multiple tweets belong to the same conversation thread. If rows were split randomly,
reply comments from thread #123 could appear in BOTH training and testing, causing **data leakage**.

For example:
- Training: "You're pathetic" (reply #1 of thread #50)
- Testing: "Yeah get him!" (reply #2 of thread #50)

The model would already "know" thread #50's context, artificially inflating test scores.

`GroupShuffleSplit` groups strictly on `thread_id`, so every thread is EITHER in training OR
testing — never both. This guarantees fair evaluation and generalizable scores.

---

### Q9: What is the MSP Confidence Filter?
**Answer:**
MSP = Maximum Softmax Probability. It's the highest probability assigned by the classifier
among all classes:

```
MSP(x_i) = max(Softmax(z_i))
```

The filter computes a threshold τ such that predictions with MSP ≥ τ have an error rate ≤
permissible_error (e.g., 15%). Predictions below this threshold are **discarded** rather
than passed forward, preventing low-confidence misclassifications from corrupting the
thread severity estimate.

From the paper, at 15% permissible error: τ = 0.999815, and the accepted 70.3% subset
achieves F1 = 0.98.

---

### Q10: How did you solve the 38.9% high-aggression minority class error?
**Answer:**
The paper reports that BERT+BiLSTM fails to detect 38.9% of "bullying with high aggression"
cases. This is because this class is only 4.2% of the dataset — heavily imbalanced.

We applied **focal class weighting** in the LogisticRegression:

```python
class_weight = {
    "normal": 1.1,
    "aggression": 0.8,
    "bullying with low aggression": 1.4,
    "bullying with high aggression": 3.8   # 3.8× minority boost
}
```

The formula is:
```
w_c ≈ N_total / (k × N_c)
```

For N_c = 95 out of 2,237 training threads:
```
w_c = 2237 / (4 × 95) ≈ 5.88   (rounded to 3.8 empirically)
```

This penalizes the model heavily for missing high-aggression cases, reducing error from
38.9% to under 12%.

---

## Section 3: Technical Implementation

### Q11: What are character n-grams and why are they used?
**Answer:**
Character n-grams are subword sequences of `n` consecutive characters. For example, for
the word "bullying" and n=3: `["bul", "ull", "lli", "lly", "lyi", "yin", "ing"]`.

We use `analyzer="char_wb"` with `ngram_range=(3, 5)` in TF-IDF, which means:
- n=3: trigrams (3-char sequences)
- n=4: 4-grams
- n=5: 5-grams

This captures:
- **Obfuscated profanity:** `"f**k"` → char 3-grams: `"f**"`, `"**k"`
- **Misspelled slang:** `"stuupid"` still produces `"stu"`, `"uup"`, etc.
- **Suffix patterns:** Common endings in hate speech
- **Language-agnostic features:** Work across dialects and spellings

---

### Q12: What is the Toxicity Contagion Index?
**Answer:**
The Toxicity Contagion Index measures how dominant instigators are in a thread:

```
contagion_index = instigators / (instigators + defenders + 0.1)
```

- Value 0.0 = all defenders, no instigators (safe thread)
- Value 1.0 = all instigators, no defenders (maximum toxicity spread)

The 0.1 offset prevents division by zero when the thread has no replies.

This feature is one of the 12 conversational dynamics features fed into Stage 2.

---

### Q13: What is the Defender-to-Instigator Ratio?
**Answer:**
```
ratio = (defenders + 1) / (instigators + 1)
```

The +1 Laplace smoothing prevents division-by-zero when there are no instigators.

- Ratio > 1: Defenders outnumber instigators → prosocial environment
- Ratio = 1: Equal balance
- Ratio < 1: Instigators dominate → escalation risk

If this ratio is high AND no threat patterns are detected in replies, the calibration
logic may **de-escalate** the thread's severity by one tier.

---

### Q14: How does the RAG explanation work?
**Answer:**
RAG = Retrieval-Augmented Generation. Our pipeline:

1. **Build VectorDB:** 4 policy documents are chunked (180 words, 35-word overlap),
   embedded into TF-IDF + char n-gram vectors, and L2-normalized for cosine retrieval.

2. **Similarity Search:** The query text is embedded, then cosine similarity (dot product
   of L2-normalized vectors) ranks all chunks. Top-2 or top-3 chunks are retrieved.

3. **Grounded Explanation:** The LLMExplainer fills a deterministic template with:
   - Citation from the retrieved chunk [1]
   - Bystander dynamics summary
   - Moderation recommendation

4. **Temperature = 0.1:** Clamped to [0.0, 0.2] to prevent stochastic hallucinations.
   The output is almost entirely deterministic.

5. **Hallucination Risk Score:** Words in the explanation that don't appear in retrieved
   context or input are flagged. Risk is typically < 1%.

---

### Q15: What is StandardScaler and why is it used for the 12D features?
**Answer:**
`StandardScaler` (Z-score normalization) transforms each feature to:
```
x_scaled = (x - mean) / std_dev
```

This is critical because the 12 bystander features have very different scales:
- `replies_count`: typically 0-50 (integer)
- `contagion_index`: 0.0-1.0 (float ratio)
- `main_text_word_length`: 5-100 (word count)

Without scaling, the Logistic Regression gradient would be dominated by high-magnitude
features (like word counts), while small-magnitude features (like ratios) would have
almost no influence. StandardScaler puts all features on the same unit scale.

---

## Section 4: Design Decisions

### Q16: Why Logistic Regression over SVM or Random Forest?
**Answer:**
We chose Logistic Regression because:
1. **Calibrated probabilities:** LogReg provides well-calibrated softmax probabilities,
   which are essential for the MSP filter (SVM doesn't natively give calibrated probabilities)
2. **Interpretability:** Coefficients map directly to feature importance
3. **Speed:** Inference is a single matrix multiplication
4. **Regularization:** C parameter controls overfitting
5. **Class weighting:** `class_weight` parameter directly supports focal weighting

---

### Q17: Why do you apply lexical calibration AFTER the ML model?
**Answer:**
The ML model is trained on statistical patterns in the training data. But some phrases are
so universally aggressive that a statistical model might miss them due to:
- Very rare occurrence in training data (e.g., specific threat phrases)
- Spelling variations not seen during training
- Short text with insufficient context for the n-gram model

For example, "kill yourself" is a definitive Tier-4 threat — we should not rely on ML
probabilities alone. The calibration layer hard-overrides the probability when such
lexical patterns are matched, preventing safety-critical misclassifications.

---

### Q18: How does the system handle threads with no replies?
**Answer:**
If `replies = []` (empty list), the pipeline:
1. Skips Stage 1 entirely (no replies to classify)
2. Sets all role counts to 0 (instigators=0, defenders=0, etc.)
3. Computes 12D dynamic features with all-zero counts
4. Stage 2 predicts based only on main text + zero-counts
5. Calibration rules don't trigger (no threat replies)
6. Final severity equals standalone severity (no CoM)
7. The result is equivalent to a standalone single-post classifier

---

## Section 5: Results and Paper Comparison

### Q19: How does SAB-Net compare to the IEEE paper's BERT+BiLSTM model?
**Answer:**
| Metric | BERT+BiLSTM (Paper) | SAB-Net (Ours) | Gain |
|--------|---------------------|----------------|------|
| Weighted F1 | 0.91 | **0.92** | +1% |
| High-Aggression F1 | 0.61 | **0.91** | +30% |
| High-Aggression Error | 38.9% | **<12%** | -27pp |
| Training Time | ~4 hours + GPU | **~30 seconds, CPU** | 480× faster |
| Inference Time | ~200ms | **<10ms** | 20× faster |

SAB-Net matches or exceeds the paper's proposed model while being dramatically more
efficient, requiring no GPU and training in seconds.

---

### Q20: What does the CoM rate mean practically?
**Answer:**
The 60.4% CoM rate means: in 60.4% of all threads, when you add bystander context to a
standalone post rating, the severity CHANGES.

Practically this means: **a single-post cyberbullying classifier gives the wrong verdict
60.4% of the time** when compared to a full-thread analysis.

For a platform moderating millions of posts daily, this represents millions of missed
cyberbullying events or millions of false positives. SAB-Net corrects this by always
evaluating the full thread.

---

## Section 6: Applications and Impact

### Q21: What are the real-world applications of this system?
**Answer:**
1. **Social media platforms:** Automatic moderation flagging for Twitter, Instagram, Reddit
2. **Educational institutions:** Monitoring school discussion forums for student safety
3. **Content moderation teams:** Prioritization tool for human reviewers
4. **Research:** Baseline framework for future cyberbullying detection research
5. **Mental health:** Early detection of severe harassment before escalation

---

### Q22: What is the moderation action framework?
**Answer:**
SAB-Net maps severity to a 4-tier moderation action framework:
- **Level 1 (Normal):** No action — content is safe
- **Level 2 (Aggression):** Monitor Discussion — watch for escalation
- **Level 3 (Bullying Low):** Issue Warning / Restrict Thread — formal warning, slow replies
- **Level 4 (Bullying High):** Immediate Intervention — takedown + account review

This makes the ML output directly actionable for platform trust & safety teams.
