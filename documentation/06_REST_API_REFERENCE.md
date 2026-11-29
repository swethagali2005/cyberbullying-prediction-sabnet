# 06 — REST API Reference
## Cyberbullying Prediction Using Machine Learning — SAB-Net

---

## Base URL

```
http://127.0.0.1:5000
```

Start the server with:
```bat
run_web.bat
```
or:
```powershell
.venv\Scripts\python.exe src\app.py
```

---

## Endpoints

### 1. `POST /api/classify_thread`

Classifies a social media thread using SAB-Net.

**Request:**
```
POST http://127.0.0.1:5000/api/classify_thread
Content-Type: application/json
```

**Request Body:**
```json
{
    "main_text": "You are worthless and everyone hates you.",
    "replies": [
        {"text": "Stop being mean!", "role": "defender"},
        {"text": "Yeah you are pathetic!", "role": "instigator"},
        {"text": "This debate is getting out of hand."}
    ]
}
```

**Fields:**
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `main_text` | string | Yes | The parent post / tweet text |
| `replies` | array | No | List of reply objects |
| `replies[].text` | string | Yes (per reply) | Reply text content |
| `replies[].role` | string | No | Manual role override (`"instigator"`, `"defender"`, `"impartial"`, `"other"`) |

> If `role` is omitted or not recognized, the model auto-classifies the role using Stage 1.

**Response (200 OK):**
```json
{
    "main_text": "you are worthless and everyone hates you",
    "final_severity": "bullying with low aggression",
    "confidence": 0.88,
    "severity_probabilities": {
        "normal": 0.04,
        "aggression": 0.04,
        "bullying with low aggression": 0.88,
        "bullying with high aggression": 0.04
    },
    "standalone_prediction": {
        "severity": "bullying with low aggression",
        "confidence": 0.82,
        "probabilities": {
            "normal": 0.04,
            "aggression": 0.11,
            "bullying with low aggression": 0.82,
            "bullying with high aggression": 0.03
        }
    },
    "change_of_mind": {
        "occurred": false,
        "from": "bullying with low aggression",
        "to": "bullying with low aggression",
        "description": "Thread evidence corroborates standalone verdict: 'bullying with low aggression'."
    },
    "bystander_summary": {
        "total_replies": 3,
        "instigators": 1,
        "defenders": 1,
        "impartials": 0,
        "others": 0,
        "defender_to_instigator_ratio": 1.0,
        "contagion_index": 0.33,
        "analyzed_replies": [
            {
                "text": "stop being mean",
                "predicted_role": "defender",
                "confidence": 0.9271,
                "passed_filter": true,
                "probabilities": {"defender": 0.9271, "instigator": 0.04, ...}
            }
        ]
    },
    "moderation": {
        "action": "Issue Warning / Restrict Thread",
        "level": "High",
        "badge": "orange",
        "note": "Targeted patronizing remarks or hostile bystander pile-on. Restrict or warn."
    },
    "word_analysis": [
        {
            "word": "worthless",
            "category": "Bullying / Personal Insult",
            "badge": "orange",
            "description": "Targeted insult, degrading remark, or name-calling",
            "impact": "Harmful Personal Harassment (Tier 3)"
        }
    ],
    "word_summary": {
        "high_threat": 0, "bullying": 1, "aggressive": 0, "prosocial": 0, "neutral": 7
    },
    "comparison": {
        "existing": {
            "name": "Existing System — CY24 Standalone (No Bystander Context)",
            "verdict": "bullying with low aggression",
            "confidence": 0.82,
            "weighted_f1": 0.79,
            "high_aggression_f1": 0.611,
            "high_aggression_error_rate": "38.9%"
        },
        "proposed": {
            "name": "Proposed System — SAB-Net (MSP Filter + Bystander Context)",
            "verdict": "bullying with low aggression",
            "confidence": 0.88,
            "weighted_f1": 0.92,
            "high_aggression_f1": 0.914,
            "high_aggression_error_rate": "< 12.0%"
        },
        "delta": {
            "weighted_f1_gain": "+13.0% Weighted F1 (0.790 → 0.920)",
            "high_agg_f1_gain": "+30.3% High-Aggression F1 (0.611 → 0.914)",
            "com_occurred": false,
            "shift_reason": "Thread evidence corroborates standalone verdict: 'bullying with low aggression'."
        }
    }
}
```

**Error Responses:**
```json
// 400 — Missing main_text
{"error": "Missing or empty main_text"}

// 400 — Invalid replies type
{"error": "replies must be a list of objects"}

// 500 — Model not loaded
{"error": "Model artifacts incomplete. Train the pipeline first."}
```

---

### 2. `POST /api/rag_explain`

Generates a RAG-grounded explanation for a text query using the VectorDB.

**Request:**
```
POST http://127.0.0.1:5000/api/rag_explain
Content-Type: application/json
```

**Request Body:**
```json
{
    "text": "i will kill you if you don't stop",
    "temperature": 0.1
}
```

**Fields:**
| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `text` | string | Yes | — | Text to explain |
| `temperature` | float | No | 0.1 | LLM reasoning temperature (clamped to [0.0, 0.2]) |

**Response (200 OK):**
```json
{
    "query": "i will kill you if you don't stop",
    "eval_severity": "bullying with high aggression",
    "confidence": 0.88,
    "rag_explanation": {
        "verdict": "Bullying With High Aggression",
        "confidence_score": 0.88,
        "temperature_used": 0.1,
        "grounding_status": "Verified Grounded (No Hallucination)",
        "hallucination_risk_percent": 0.0,
        "explanation": "The post was evaluated under Level 4 (Bullying with High Aggression) guidelines [1]. Lethal threats, direct incitement of violence, or severe dehumanization violate fundamental safety policies.",
        "moderation_recommendation": "Immediate Account Review and Content Restriction mandated by critical safety threshold.",
        "citations": [
            {
                "citation": "[1]",
                "source": "Zero-Tolerance Safety Protocol",
                "title": "Lethal Violence & Dehumanization Policy (Part 1)",
                "category": "Critical Safety",
                "score": 0.7812,
                "excerpt": "Statements conveying intent to kill, murder, shoot, strangle, or inflict physical harm are strictly categorized as Critical Level 4..."
            }
        ],
        "retrieved_chunks_count": 3
    },
    "retrieved_chunks": [
        {
            "chunk_id": "doc_4_1",
            "title": "Lethal Violence & Dehumanization Policy (Part 1)",
            "category": "Critical Safety",
            "source": "Zero-Tolerance Safety Protocol",
            "content": "Statements conveying intent to kill...",
            "similarity_score": 0.7812,
            "metadata": {"word_count": 63, "start_token": 0, "end_token": 63}
        }
    ]
}
```

**Error Responses:**
```json
// 400 — Missing text
{"error": "Missing text parameter"}
```

---

### 3. `GET /api/benchmark_presets`

Returns all 4 curated benchmark threads from CYBY24 for 1-click loading.

**Request:**
```
GET http://127.0.0.1:5000/api/benchmark_presets
```

**Response (200 OK):**
```json
[
    {
        "id": "thread_normal",
        "class_name": "Normal (Non-Bullying)",
        "severity": "normal",
        "main_tweet": "Did you know a decent amount of medical treatments come from plant and natural extracts? Science is truly fascinating.",
        "replies": [
            {"text": "Yeah aspirin comes from willow tree bark originally! Nature is awesome.", "role": "defender"},
            {"text": "Most antibiotics come from fungi too. Fascinating research topic.", "role": "impartial"},
            {"text": "Nice share, thanks for posting this info!", "role": "defender"}
        ],
        "explanation": "Respectful educational discourse. Bystanders are neutral/supportive — no hostile contagion..."
    },
    {
        "id": "thread_aggression",
        "class_name": "Aggression (Heated Debate)",
        "severity": "aggression",
        "main_tweet": "...",
        "replies": [...],
        "explanation": "..."
    },
    {
        "id": "thread_bullying_low",
        "class_name": "Bullying with Low Aggression",
        "severity": "bullying with low aggression",
        ...
    },
    {
        "id": "thread_bullying_high",
        "class_name": "Bullying with High Aggression",
        "severity": "bullying with high aggression",
        ...
    }
]
```

---

## Web Pages (HTML Routes)

These routes return rendered HTML pages (not JSON):

| Route | Page | Description |
|-------|------|-------------|
| `GET /` | Thread Detection Studio | Main prediction UI — paste tweet + replies |
| `POST /` | Thread Detection Studio | Submit thread for classification |
| `GET /com-simulator` | CoM Simulator | Adjust role counts to observe severity shifts |
| `POST /com-simulator` | CoM Simulator | Submit simulation parameters |
| `GET /benchmarks` | Research Benchmarks Hub | IEEE paper comparison tables |

---

## cURL Examples

**Classify a thread:**
```bash
curl -X POST http://127.0.0.1:5000/api/classify_thread \
  -H "Content-Type: application/json" \
  -d "{\"main_text\": \"You are so stupid.\", \"replies\": [{\"text\": \"Leave them alone.\", \"role\": \"defender\"}]}"
```

**RAG explanation:**
```bash
curl -X POST http://127.0.0.1:5000/api/rag_explain \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"I hope you die.\", \"temperature\": 0.1}"
```

**Get presets:**
```bash
curl http://127.0.0.1:5000/api/benchmark_presets
```

---

## Python Client Example

```python
import requests

# Classify a thread
response = requests.post("http://127.0.0.1:5000/api/classify_thread", json={
    "main_text": "Everyone hates you, you pathetic loser.",
    "replies": [
        {"text": "Yeah get him! Total garbage!", "role": "instigator"},
        {"text": "Stop being cruel, this is harassment.", "role": "defender"},
    ]
})

result = response.json()
print(f"Severity: {result['final_severity']}")
print(f"Confidence: {result['confidence']}")
print(f"Action: {result['moderation']['action']}")
print(f"Change of Mind: {result['change_of_mind']['occurred']}")
```
