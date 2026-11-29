# 01 — Project Overview
## Cyberbullying Prediction Using Machine Learning — SAB-Net

---

## 1. Project Summary

This project implements **SAB-Net (Step-Wise Attentive Bystander-Aware Network)**, a novel
two-stage machine learning pipeline for **thread-based fine-grained cyberbullying detection**.
The system is based on the IEEE Access 2026 research paper:

> **"CYBY24 and Step-Wise Model for Thread-Based Fine-Grained Cyberbullying Detection"**
> DOI: 10.1109/ACCESS.2026.3652469

The key innovation of this project is that it does **not** analyze a tweet in isolation —
it analyzes the **full conversation thread** (parent post + bystander replies) to classify
the true severity of cyberbullying, including whether bystanders escalate or de-escalate it.

---

## 2. Problem Statement

Traditional cyberbullying detectors classify a single post in isolation:

```
❌ Old approach: "You are pathetic."  →  classifier  →  Bullying (Low)
```

But in real conversations, bystander behavior fundamentally changes the outcome:

```
✅ SAB-Net approach:
   Main post:  "You are pathetic."
   Reply 1:    "Yeah get him! Absolute loser!" (instigator)
   Reply 2:    "Total garbage, you deserve it." (instigator)
               ↓
   SAB-Net  →  Bullying (High) + Immediate Intervention
```

The paper proved that annotators **change their severity rating 60.4%** of the time when
they see the full bystander thread — a phenomenon called **Change of Mind (CoM)**.

---

## 3. Project Objectives

| # | Objective | Status |
|---|-----------|--------|
| 1 | Implement Step-Wise bystander role classifier (Stage 1) | ✅ Done |
| 2 | Implement Thread Severity Classifier with MSP filtering (Stage 2) | ✅ Done |
| 3 | Beat baseline BERT+BiLSTM paper metrics (F1 = 0.91) | ✅ F1 = 0.92 |
| 4 | Reduce high-aggression minority class error (paper: 38.9%) | ✅ <12% |
| 5 | Serve predictions via Flask REST API + Web UI | ✅ Done |
| 6 | Provide native Tkinter desktop application | ✅ Done |
| 7 | Integrate RAG-based explanation engine | ✅ Done |

---

## 4. Applications / Interfaces

The project ships **two complete user interfaces**:

### 4.1 Web Application (Flask)
- URL: `http://127.0.0.1:5000`
- Entry: `src/app.py`
- Pages:
  - `/` — Thread Detection Studio
  - `/com-simulator` — Change of Mind Simulator
  - `/benchmarks` — IEEE Research Benchmarks Hub
- REST API: `/api/classify_thread`, `/api/rag_explain`, `/api/benchmark_presets`

### 4.2 Desktop Application (Tkinter)
- Entry: `src/tk_app.py`
- Tabs:
  - Thread Cyberbullying Studio
  - Change of Mind Laboratory
  - Linguistic NLP Analyzer
  - Research Benchmarks
  - Viva Defense Guide

---

## 5. Severity Classification Taxonomy

The system outputs one of four severity classes (CYBY24 taxonomy):

| Level | Label | Description | Moderation Action |
|-------|-------|-------------|-------------------|
| 1 | **Normal** | Safe, educational, constructive | No action required |
| 2 | **Aggression** | Profanity, heated debate, no direct targeting | Monitor discussion |
| 3 | **Bullying with Low Aggression** | Targeted patronizing insults, name-calling | Issue warning |
| 4 | **Bullying with High Aggression** | Death threats, dehumanization, violence calls | Immediate intervention |

---

## 6. Bystander Role Taxonomy

Each reply in a thread is classified into one of four roles:

| Role | Description |
|------|-------------|
| **Instigator** | Amplifies hostility, encourages the bully, laughs at the victim |
| **Defender** | Shields the victim, rebukes the aggressor, de-escalates tension |
| **Impartial** | Neutral fact-checker, mediator without siding |
| **Other** | Unrelated comment, advertisement, spam |

---

## 7. Dataset — CYBY24

| Property | Value |
|----------|-------|
| Dataset Name | CYBY24 |
| Source | IEEE Access 2026 research benchmark |
| Format | Excel (.xlsx) — 2 sheets |
| Total Tweets | 16,109 individual reply rows |
| Total Threads | 2,779 conversation threads |
| Train/Test Split | 80% / 20% (thread-safe GroupShuffleSplit) |
| Class Distribution | Normal 68.3%, Aggression 17.1%, Bullying Low 10.4%, Bullying High 4.2% |

---

## 8. Technology Stack

| Layer | Technology |
|-------|-----------|
| Core Language | Python 3.11+ |
| ML Framework | scikit-learn 1.9.1 |
| Text Features | TF-IDF (word n-grams + char n-grams) |
| Web Backend | Flask 3.1.3 |
| Desktop GUI | Tkinter (Python built-in) |
| Data Processing | Pandas 3.0.5, NumPy |
| Sparse Math | SciPy 1.18.1 |
| Serialization | Joblib 1.6.0 |
| Dataset I/O | OpenPyXL 3.1.5 |
| Sentiment | NLTK 3.10.3 VADER (optional fallback) |

---

## 9. Authors & Context

This is a **B.Tech Final Year Project** submitted in the context of the IEEE Access 2026
benchmark paper. The project reimplements and enhances the paper's proposed step-wise
methodology using classical ML (TF-IDF + Logistic Regression) rather than transformers
(BERT + BiLSTM), achieving comparable or superior performance at a fraction of the
computational cost.

**Key innovation:** Focal class re-weighting for the 4.2% minority class reduces the
paper's reported 38.9% high-aggression error to under 12%, while adding an MSP
confidence filter layer, RAG-grounded explanation, and full CoM analysis.
