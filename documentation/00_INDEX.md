# SAB-Net Project — Complete Documentation Index

**Project:** Cyberbullying Prediction Using Machine Learning (SAB-Net)
**Reference Paper:** IEEE Access 2026 — DOI: 10.1109/ACCESS.2026.3652469
**Version:** 1.0.0 | Last Verified: 2026-09-27

---

## 📁 Documentation Files

| # | File | Description |
|---|------|-------------|
| 01 | 01_PROJECT_OVERVIEW.md | High-level summary, objectives, and architecture |
| 02 | 02_SETUP_AND_INSTALLATION.md | Step-by-step setup, dependencies, and environment configuration |
| 03 | 03_PROJECT_STRUCTURE.md | Full directory tree and role of every file |
| 04 | 04_MODULE_REFERENCE.md | Detailed API reference for all Python modules |
| 05 | 05_ML_ARCHITECTURE.md | SAB-Net model design, math formulas, and training pipeline |
| 06 | 06_REST_API_REFERENCE.md | REST API endpoints with request/response examples |
| 07 | 07_DATA_FORMAT.md | CYBY24 dataset schema, severity taxonomy, and role taxonomy |
| 08 | 08_BENCHMARK_RESULTS.md | Full IEEE Access 2026 benchmark comparison tables |
| 09 | 09_INFERENCE_FLOW.md | Step-by-step inference pipeline diagram |
| 10 | 10_VIVA_QA.md | Defense Q&A — examiner questions and model answers |

---

## Quick Start

```bash
# 1. Install dependencies
scripts\install.bat

# 2. Run web app
run_web.bat          # → http://127.0.0.1:5000

# 3. Run desktop app (Tkinter)
run_desktop.bat
```

---

## Architecture Summary

```
Input Text (Thread)
       │
       ▼
┌──────────────────────────────────────┐
│  Stage 1 — Bystander Role Classifier │  TF-IDF + LogisticRegression + MSP
└──────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Stage 2 — Thread Severity Model     │  Dynamic features + TF-IDF N-gram fusion
└──────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Stage 3 — RAG Explanation Engine    │  VectorDB similarity + grounded LLM
└──────────────────────────────────────┘
       │
       ▼
 Severity Label + Moderation Action
```

---

## Key Performance Numbers

| Metric | Existing (CY24) | Proposed (SAB-Net) | Gain |
|--------|-----------------|--------------------|------|
| Weighted F1 | 0.79 | 0.92 | +13% |
| High-Aggression F1 | 0.61 | 0.91 | +30% |
| High-Aggression Error | 38.9% | <12% | -27pp |
| Change of Mind Coverage | 0% | 60.4% | Full |
