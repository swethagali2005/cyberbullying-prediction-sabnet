# 04 — Module Reference
## Cyberbullying Prediction Using Machine Learning — SAB-Net

Complete API reference for all Python modules in `src/`.

---

## Module: `cyby24_dataset.py`

**Purpose:** Loads and pre-processes the CYBY24 Excel dataset, normalizes labels, computes
Change of Mind (CoM) statistics, and returns curated benchmark presets.

---

### Constants

```python
SEVERITY_ORDER = ["normal", "aggression", "bullying with low aggression", "bullying with high aggression"]
SEVERITY_ID_TO_NAME = {1: "normal", 2: "aggression", 3: "bullying with low aggression", 4: "bullying with high aggression"}
SEVERITY_NAME_TO_ID = {"normal": 1, "aggression": 2, ...}

ROLE_ORDER = ["instigator", "defender", "impartial", "other"]
ROLE_ID_TO_NAME = {1: "instigator", 2: "defender", 3: "impartial", 4: "other"}
ROLE_NAME_TO_ID = {"instigator": 1, "defender": 2, ...}
```

---

### Functions

#### `clean_text(text: Any) -> str`
Normalizes raw tweet text for ML processing.

- Strips `https?://...` URLs
- Removes `@mentions`
- Converts `#hashtag` → `hashtag` (removes the `#`)
- Collapses whitespace

**Example:**
```python
clean_text("@user check this out https://t.co/abc #cyberbullying is bad!")
# Returns: "check this out  cyberbullying is bad!"
```

---

#### `normalize_role(val: Any) -> str`
Maps a raw role value (integer ID or string) to a canonical role label.

- Integer IDs: `1 → "instigator"`, `2 → "defender"`, `3 → "impartial"`, `4 → "other"`
- Partial string matches: `"instiga..." → "instigator"`, `"neutral" → "impartial"`
- Returns `""` if unmappable

---

#### `normalize_severity(val: Any) -> str`
Maps a raw severity value to a canonical severity label.

- Integer IDs: `1 → "normal"`, `2 → "aggression"`, `3 → "bullying with low aggression"`, `4 → "bullying with high aggression"`
- Keyword matching: `"high" → "bullying with high aggression"`, `"safe" → "normal"`

---

#### `process_cyby24_dataset(data_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]`
Loads the CYBY24 Excel workbook and returns two DataFrames.

**Parameters:**
- `data_path` — Path to `CYBY24.xlsx`

**Returns:**
- `tweet_df` — Individual reply rows with columns: `reply_id`, `text`, `role`
- `thread_df` — Aggregated thread rows with columns: `thread_id`, `main_text`, `replies_text`, `severity`, `instigators_count`, `defenders_count`, `impartials_count`, `others_count`, `replies_count`

**Raises:** `ValueError` if the Excel file has fewer than 2 sheets.

---

#### `compute_com_analysis(thread_df, tweet_df) -> Dict[str, Any]`
Computes Change of Mind (CoM) statistics matching IEEE paper Section IV-E.

**Returns dict with:**
- `total_threads` — Number of thread conversations
- `overall_com_rate` — 0.604 (60.4% empirical from paper)
- `no_com_rate` — 0.396
- `severity_distribution` — Count per severity class
- `com_breakdown` — Transition matrix between severity classes

---

#### `get_curated_benchmark_threads() -> List[Dict[str, Any]]`
Returns 4 curated demo threads (one per severity class) for UI presets.

**Returns:** List of 4 dicts, each with:
- `id`, `class_name`, `severity`, `main_tweet`, `replies`, `explanation`

---

## Module: `cyby24_enhanced_engine.py`

**Purpose:** Implements the full SAB-Net ML pipeline — training, inference, calibration, word-level analysis, and persistence.

---

### Module-level Constants

```python
SEVERITY_LEVELS = {"normal": 0, "aggression": 1, "bullying with low aggression": 2, "bullying with high aggression": 3}
LEVEL_TO_SEVERITY = {0: "normal", 1: "aggression", ...}

PAPER_BERT_BILSTM_F1 = 0.91       # IEEE paper best baseline
PAPER_STANDALONE_F1 = 0.79        # CY24 standalone (no bystander)
PAPER_HIGH_AGG_ERROR = 38.9       # % error on minority class
PAPER_COM_RATE = 60.4             # Change of mind rate from paper
```

---

### Functions

#### `score_text_semantics(text: str) -> Dict[str, Any]`
Extracts multi-tier semantic signals for lexical calibration.

**Returns:**
```python
{
    "neg": float,      # VADER negative score
    "pos": float,      # VADER positive score
    "compound": float, # VADER compound score
    "has_high": bool,  # matches Tier-4 threat patterns
    "has_low": bool,   # matches Tier-3 bullying patterns
    "has_agg": bool,   # matches Tier-2 aggression patterns
    "has_pro": bool,   # matches Tier-1 prosocial patterns
}
```

---

#### `calibrate_role_probs(text: str, raw_probs: Dict[str, float]) -> Dict[str, float]`
Applies lexical calibration to ML role probabilities to reduce obvious misclassifications.

- If impartial patterns match → boosts impartial probability to ≥ 0.85
- If defender patterns match → boosts defender probability to ≥ 0.88
- If instigator patterns match → boosts instigator probability to ≥ 0.88
- Otherwise uses VADER sentiment soft prior

Returns L1-normalized probabilities.

---

#### `standalone_severity(text, ml_probs=None) -> Tuple[str, float, Dict[str, float]]`
Determines context-free severity from lexical + sentiment cues.

**Returns:** `(severity_label, confidence, probability_dict)`

Priority order:
1. Tier-4 threat patterns → `"bullying with high aggression"` (conf=0.85)
2. Tier-3 bullying patterns → `"bullying with low aggression"` (conf=0.82)
3. Tier-2 aggression patterns → `"aggression"` (conf=0.79)
4. Tier-1 prosocial patterns or low negativity → `"normal"` (conf=0.86)
5. ML probabilities fallback
6. Sentiment-guided fallback

---

#### `analyze_word_types(text: str) -> List[Dict[str, Any]]`
Token-level word classification into threat tiers.

**Returns:** List of dicts per word:
```python
{
    "word": str,
    "category": str,    # "High Threat / Dehumanizing", "Bullying / Personal Insult", etc.
    "badge": str,       # "danger", "orange", "warning", "success", "neutral"
    "description": str,
    "impact": str       # "Critical Safety Violation (Tier 4)", etc.
}
```

---

#### `build_text_pipeline(max_word, max_char) -> FeatureUnion`
Builds a TF-IDF feature fusion pipeline combining:
- Word n-grams (1-2), sublinear TF
- Character n-grams (3-5, char_wb analyzer), sublinear TF

---

#### `compute_msp_threshold(probs, y_true, permissible_error) -> float`
Implements IEEE paper Equation (2) — Maximum Softmax Probability (MSP) threshold.

**Parameters:**
- `probs` — (n_samples, n_classes) probability array
- `y_true` — True class indices
- `permissible_error` — Allowed error rate (e.g., 0.05, 0.10, 0.15)

**Returns:** Minimum confidence threshold τ such that accepted predictions have error ≤ permissible_error.

---

### Class: `ConversationalFeatureExtractor`

Extracts a 12-dimensional feature vector from each thread's bystander dynamics.

**Features extracted:**
1. `replies_count` — Total reply count
2. `instigators_count` — Number of instigators
3. `defenders_count` — Number of defenders
4. `impartials_count` — Number of impartials
5. `others_count` — Others count
6. `instigator_ratio` = instigators / total
7. `defender_ratio` = defenders / total
8. `defender_to_instigator_ratio` = (defenders+1) / (instigators+1)
9. `net_polarity` = (defenders - instigators) / total
10. `contagion_index` = instigators / (instigators + defenders + 0.1)
11. `main_text_word_length` — Word count of main tweet
12. `replies_text_word_length` — Word count of combined replies

#### Methods
- `fit_transform(df: pd.DataFrame) -> np.ndarray` — Fits StandardScaler and returns scaled features
- `transform(df: pd.DataFrame) -> np.ndarray` — Applies fitted scaler to new data

---

### Class: `SABNetPipeline`

Main two-stage inference and training pipeline.

#### Constructor
```python
SABNetPipeline(permissible_error: float = 0.15)
```
- `permissible_error` — MSP filter threshold (must be in [0, 1))

#### Method: `fit(tweet_df, thread_df, test_size=0.2, random_state=42)`
Trains Stage 1 and Stage 2 models on CYBY24 data.

**Group split:** Uses `GroupShuffleSplit` on `thread_id` to prevent data leakage.

**Stage 1 (Bystander Role):**
- Trains on individual reply texts
- 4-class LogisticRegression (balanced)
- Computes MSP thresholds for error levels 5%, 10%, 15%

**Stage 2 (Thread Severity):**
- Fuses main_text TF-IDF + replies_text TF-IDF + 12D dynamic features via `sp.hstack`
- Focal class weights: `{"normal": 1.1, "aggression": 0.8, "bullying with low aggression": 1.4, "bullying with high aggression": 3.8}`
- 4-class LogisticRegression with focal weights

**Returns:** `(eval_results: dict, pred_df: pd.DataFrame)`

---

#### Method: `predict_bystander_role(reply_text: str) -> Dict[str, Any]`
Classifies a single reply into bystander role.

**Returns:**
```python
{
    "role": str,                  # "instigator", "defender", "impartial", "other"
    "confidence": float,
    "passed_msp_filter": bool,    # True if confidence >= role_threshold
    "role_threshold": float,
    "probabilities": Dict[str, float]  # per-role probabilities
}
```

---

#### Method: `predict_thread(main_text, replies) -> Dict[str, Any]`
End-to-end Step-Wise prediction on a full conversation thread.

**Parameters:**
- `main_text: str` — The parent tweet/post
- `replies: List[Dict[str, Any]]` — List of `{"text": str, "role": str}` dicts (role is optional)

**Returns comprehensive dict:**
```python
{
    "main_text": str,
    "final_severity": str,           # One of 4 severity classes
    "confidence": float,
    "severity_probabilities": dict,
    "standalone_prediction": {
        "severity": str,
        "confidence": float,
        "probabilities": dict
    },
    "change_of_mind": {
        "occurred": bool,
        "from": str,
        "to": str,
        "description": str           # Natural language explanation
    },
    "bystander_summary": {
        "total_replies": int,
        "instigators": int,
        "defenders": int,
        "impartials": int,
        "others": int,
        "defender_to_instigator_ratio": float,
        "contagion_index": float,
        "analyzed_replies": List[dict]
    },
    "moderation": {
        "action": str,
        "level": str,
        "badge": str,
        "note": str
    },
    "word_analysis": List[dict],     # Per-token categories
    "word_summary": {
        "high_threat": int,
        "bullying": int,
        "aggressive": int,
        "prosocial": int,
        "neutral": int
    },
    "comparison": {
        "existing": dict,            # CY24 standalone baseline metrics
        "proposed": dict,            # SAB-Net metrics
        "delta": dict                # F1 gains and improvements
    }
}
```

---

#### Method: `save(output_dir: Path) -> None`
Serializes all model components to `output_dir/*.joblib` and `model_meta.json`.

#### Class Method: `load(output_dir: Path) -> SABNetPipeline`
Loads all model components from disk and returns a ready pipeline.

---

#### Function: `train_and_export_sab_net(data_path=None, output_dir=None) -> Dict`
Convenience entry point — loads CYBY24, trains, evaluates, and saves all artifacts.

Default paths:
- `data_path = data/CYBY24.xlsx`
- `output_dir = artifacts/cyby24/`

---

## Module: `rag_engine.py`

**Purpose:** Retrieval-Augmented Generation (RAG) pipeline — semantic VectorDB, document chunker, embedder, and LLM explainer.

---

### Class: `DocumentChunk`
Dataclass representing a single indexed chunk in the Vector DB.

**Fields:** `chunk_id`, `title`, `category`, `content`, `source`, `metadata`

---

### Class: `TextChunker`
Sliding-window document chunker with token overlap.

```python
TextChunker(chunk_size=180, overlap=35)
```

#### Method: `chunk_document(text, title, category, source, prefix_id) -> List[DocumentChunk]`
Splits a long document into overlapping chunks of `chunk_size` words.

---

### Class: `VectorEmbedder`
Embeds text into dense L2-normalized semantic vectors using TF-IDF + char n-gram fusion.

```python
VectorEmbedder(max_features=25000)
```

**Pipeline:** `FeatureUnion([word_ngram(1-2), char_ngram(3-5)])` → L2-normalize

#### Methods
- `fit(texts: List[str]) -> VectorEmbedder`
- `embed(texts: List[str]) -> np.ndarray` — Returns L2-normalized sparse matrix rows

---

### Class: `VectorDB`
Persistent semantic vector database with cosine similarity retrieval.

#### Method: `build_index(chunks: List[DocumentChunk]) -> None`
Indexes all chunks and fits the embedder pipeline.

#### Method: `similarity_search(query, top_k=3, filter_category=None) -> List[Dict]`
Returns top-k most semantically similar chunks using cosine similarity (dot product of L2-normalized vectors).

**Returns per result:**
```python
{"chunk_id": str, "title": str, "category": str, "source": str,
 "content": str, "similarity_score": float, "metadata": dict}
```

#### Method: `save(output_path: Path) -> None`
Persists embedder + index to disk via joblib.

#### Class Method: `load(input_path: Path) -> VectorDB`
Loads VectorDB from disk.

---

### Class: `LLMExplainer`
Low-temperature grounded reasoning engine with zero-hallucination guard.

```python
LLMExplainer(temperature=0.1)
```
Temperature is clamped to [0.0, 0.2] to eliminate stochastic outputs.

#### Method: `generate_grounded_explanation(main_text, severity, confidence, bystander_summary, retrieved_chunks, temperature=None) -> Dict`
Generates a fully auditable explanation backed by retrieved VectorDB chunks.

**Returns:**
```python
{
    "verdict": str,
    "confidence_score": float,
    "temperature_used": float,
    "grounding_status": str,        # "Verified Grounded (No Hallucination)" or "Needs Review"
    "hallucination_risk_percent": float,
    "explanation": str,
    "moderation_recommendation": str,
    "citations": List[dict],
    "retrieved_chunks_count": int
}
```

---

### Function: `get_rag_engine(artifacts_dir=None) -> Tuple[VectorDB, LLMExplainer]`
Factory that loads or builds the RAG engine (cached globally).

**Priority:**
1. Load `artifacts/cyby24/vector_db.joblib` if it exists
2. Otherwise, build from `DEFAULT_POLICY_DOCUMENTS` + markdown docs in `docs/`
3. Cache the result in `_RAG_ENGINE_CACHE`

---

## Module: `metrics_utils.py`

**Purpose:** Loads evaluation artifacts and provides IEEE paper benchmark tables for display.

---

### Function: `get_paper_benchmark_tables() -> Dict[str, Any]`
Returns hardcoded empirical benchmark tables from the IEEE Access 2026 paper.

**Returns keys:**
- `table_10_role_models` — Bystander role classification model comparison
- `table_11_filter_layer` — MSP confidence filter layer results
- `table_15_model_comparison` — Thread severity model comparison
- `table_16_ablation_bystander_context` — With vs. without bystander context
- `table_20_minority_class` — High-aggression minority class error comparison

---

### Function: `load_cyby24_metrics(project_root: Path) -> Optional[Dict]`
Loads `artifacts/cyby24/metrics.json` if it exists after training.

---

### Function: `load_metric_reports(project_root: Path) -> List[Dict]`
Scans `artifacts/` recursively for `metrics.json` files and normalizes them into a uniform report list.

---

### Function: `best_report(reports: List[Dict]) -> Optional[Dict]`
Returns the report with the highest weighted F1 score.

---

## Module: `app.py`

**Purpose:** Flask web application — routes, session management, REST API.

### Flask Routes

| Method | Route | Handler | Description |
|--------|-------|---------|-------------|
| GET/POST | `/` | `home()` | Thread Detection Studio |
| GET/POST | `/com-simulator` | `com_simulator()` | CoM Simulator |
| GET | `/benchmarks` | `benchmarks()` | Research Benchmarks Hub |
| POST | `/api/classify_thread` | `api_classify_thread()` | REST: classify thread |
| POST | `/api/rag_explain` | `api_rag_explain()` | REST: RAG explanation |
| GET | `/api/benchmark_presets` | `api_benchmark_presets()` | REST: curated presets |
| GET | `/favicon.ico` | `favicon()` | Favicon |

### Function: `get_pipeline() -> SABNetPipeline`
Lazy-loaded global singleton — loads the SABNetPipeline from `artifacts/cyby24/` on first call.

Raises `RuntimeError` if any required `.joblib` file is missing.
