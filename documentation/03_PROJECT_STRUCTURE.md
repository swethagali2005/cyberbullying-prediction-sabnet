# 03 — Project Structure
## Cyberbullying Prediction Using Machine Learning — SAB-Net

---

## Directory Tree

```
Project/
├── src/                                 # All Python source code
│   ├── app.py                           # Flask web application (main entry for web)
│   ├── tk_app.py                        # Tkinter desktop application
│   ├── cyby24_enhanced_engine.py        # SAB-Net ML pipeline (core model)
│   ├── cyby24_dataset.py                # CYBY24 dataset loader & CoM analytics
│   ├── rag_engine.py                    # RAG vector DB + explanation engine
│   └── metrics_utils.py                 # Evaluation metrics and benchmark tables
│
├── templates/                           # HTML templates (Jinja2)
│   ├── index.html                       # Main detection studio UI
│   ├── com_simulator.html               # Change of Mind simulator UI
│   └── benchmarks.html                  # Research benchmarks UI
│
├── static/                              # Static web assets
│   ├── favicon.ico
│   └── img/                             # Images
│
├── artifacts/                           # Pre-trained model files
│   └── cyby24/                          # SAB-Net model artifacts
│       ├── role_vectorizer.joblib       # Stage 1 TF-IDF vectorizer
│       ├── role_classifier.joblib       # Stage 1 LogisticRegression model
│       ├── main_vectorizer.joblib       # Stage 2 main tweet vectorizer
│       ├── replies_vectorizer.joblib    # Stage 2 replies vectorizer
│       ├── dyn_scaler.joblib            # Stage 2 StandardScaler
│       ├── severity_classifier.joblib   # Stage 2 severity classifier
│       ├── standalone_vectorizer.joblib # Standalone (CY24) baseline vectorizer
│       ├── standalone_classifier.joblib # Standalone (CY24) baseline classifier
│       ├── model_meta.json              # Model config and thresholds
│       ├── vector_db.joblib             # RAG vector database
│       ├── metrics.json                 # Evaluation results (after training)
│       └── predictions.csv             # Per-thread predictions (after training)
│
├── data/                                # Raw dataset
│   └── CYBY24.xlsx                      # IEEE Access 2026 benchmark dataset (16,109 rows)
│
├── docs/                                # Additional documentation (existing)
│   ├── CODE_EXPLANATION_GUIDE.md
│   ├── FINAL_YEAR_PROJECT_REPORT.md
│   ├── VIVA_DEFENSE_CHEATSHEET.md
│   ├── STEPWISE_RUN_AND_IMPLEMENTATION_GUIDE.docx
│   ├── project_guide.docx
│   └── el_for_Thread-Based_Fine-Grained_Cyberbullying_Detection.pdf
│
├── documentation/                       # THIS FOLDER — Complete documentation
│   ├── 00_INDEX.md                      # Master index
│   ├── 01_PROJECT_OVERVIEW.md           # Project summary and objectives
│   ├── 02_SETUP_AND_INSTALLATION.md     # Environment setup guide
│   ├── 03_PROJECT_STRUCTURE.md          # This file — directory layout
│   ├── 04_MODULE_REFERENCE.md           # Python module API reference
│   ├── 05_ML_ARCHITECTURE.md            # Model design and mathematics
│   ├── 06_REST_API_REFERENCE.md         # REST API documentation
│   ├── 07_DATA_FORMAT.md                # Dataset schema and taxonomy
│   ├── 08_BENCHMARK_RESULTS.md          # IEEE paper benchmark tables
│   ├── 09_INFERENCE_FLOW.md             # End-to-end inference pipeline
│   └── 10_VIVA_QA.md                    # Defense Q&A cheatsheet
│
├── scripts/                             # Utility batch scripts
│   ├── install.bat                      # One-time dependency installer
│   ├── run_web.bat                      # Web app launcher (scripts folder)
│   ├── run_desktop.bat                  # Desktop app launcher (scripts folder)
│   └── setup_local_app.bat              # Local setup helper
│
├── .venv/                               # Python virtual environment (auto-created)
├── .vscode/                             # VSCode workspace settings
│   └── settings.json                    # Python interpreter path, etc.
│
├── run_web.bat                          # Web app launcher (ROOT — use this)
├── run_desktop.bat                      # Desktop app launcher (ROOT — use this)
├── start_app.bat                        # Alternative app starter
├── requirements.txt                     # Python dependencies
├── VERSION                              # Version history and verification log
├── README.md                            # Quick-start README
├── pyrightconfig.json                   # Pyright type checker config
├── .env                                 # Environment variables (optional)
│
└── (Reference files)
    ├── Batch-1 PPT.pptx
    ├── Cyberbullying Prediction Using Machine Learning.pptx
    ├── STEPWISE_RUN_AND_IMPLEMENTATION_GUIDE.docx
    ├── project_guide.docx
    ├── SABNet_CYBY24_Final_Submission.zip
    └── uml bactch 5.jpeg
```

---

## File Roles — Summary

### Source Files (`src/`)

| File | Lines | Role |
|------|-------|------|
| `app.py` | 288 | Flask web server, routes, REST API, session management |
| `tk_app.py` | ~1000+ | Tkinter desktop GUI with 5 tabs |
| `cyby24_enhanced_engine.py` | 972 | SAB-Net core: training, inference, calibration, word analysis |
| `cyby24_dataset.py` | 315 | Dataset loader, text cleaner, CoM analytics, demo presets |
| `rag_engine.py` | 462 | VectorDB, chunker, embedder, LLM explainer, RAG factory |
| `metrics_utils.py` | 156 | IEEE paper tables, metrics loader, best report selector |

### Template Files (`templates/`)

| File | Lines | Role |
|------|-------|------|
| `index.html` | 57,636 bytes | Thread Detection Studio — full UI with verdict cards, reply tables |
| `com_simulator.html` | 14,558 bytes | CoM Simulator — role sliders, transition visualization |
| `benchmarks.html` | 22,171 bytes | Benchmark hub — IEEE paper tables, confusion matrix |

### Artifact Files (`artifacts/cyby24/`)

| File | Description |
|------|-------------|
| `*.joblib` | Serialized sklearn models and vectorizers |
| `model_meta.json` | MSP threshold, permissible error, threshold stats |
| `metrics.json` | Training evaluation results (generated after training) |
| `vector_db.joblib` | RAG semantic vector database |
| `predictions.csv` | Per-thread predictions with CoM flags |

---

## Entry Points

| Use Case | Command |
|----------|---------|
| Web app (recommended) | `run_web.bat` or `python src/app.py` |
| Desktop app | `run_desktop.bat` or `python src/tk_app.py` |
| Train model | `python src/cyby24_enhanced_engine.py` |
| Build RAG index | `python src/rag_engine.py` |
| Install dependencies | `scripts/install.bat` |
