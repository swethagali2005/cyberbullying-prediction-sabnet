# Software & Hardware Requirements
## SAB-Net: Cyberbullying Prediction Using Machine Learning
### (Step-Wise Attentive Bystander Network — IEEE Access 2026)

---

## 1. SOFTWARE REQUIREMENTS

### 1.1 Operating System

| Requirement | Specification |
|-------------|---------------|
| **Primary (Recommended)** | Windows 10 / Windows 11 (64-bit) |
| **Alternative** | macOS 12+ (Monterey or later) |
| **Alternative** | Ubuntu 20.04 LTS / 22.04 LTS |
| **Architecture** | x86_64 (64-bit only) |

> [!NOTE]
> The project has been fully verified and tested on **Windows 11 (64-bit)**. Batch launchers (`.bat` files) are Windows-specific; on Linux/macOS, equivalent shell commands must be used.

---

### 1.2 Programming Language

| Component | Specification |
|-----------|---------------|
| **Language** | Python |
| **Minimum Version** | Python 3.11 |
| **Verified/Recommended Version** | **Python 3.14.7** |
| **Installation** | https://www.python.org/downloads/ |
| **PATH Requirement** | Python must be added to system PATH during installation |
| **Bundled Modules** | `tkinter` (built-in — no pip install needed) |

---

### 1.3 Core Python Libraries (STRICTLY REQUIRED)

These packages are **mandatory** to run any part of the project (Web App, Desktop App, ML Engine):

| Library | Version (Verified) | Minimum Version | Purpose |
|---------|-------------------|-----------------|---------|
| **scikit-learn** | 1.9.1 | ≥ 1.5.0 | Core ML models, TF-IDF Vectorizer, Logistic Regression, GroupShuffleSplit, MSP filter |
| **pandas** | 3.0.5 | ≥ 2.0.0 | Dataset manipulation, thread grouping, Excel loading |
| **scipy** | 1.18.1 | ≥ 1.10.0 | Sparse feature matrix stacking (`scipy.sparse.hstack`) |
| **joblib** | 1.6.0 | ≥ 1.3.0 | Fast serialization & loading of pre-trained model artifacts (`.joblib` files) |
| **Flask** | 3.1.3 | ≥ 3.0.0 | Full-stack web server, HTML routing, and REST API backend |
| **openpyxl** | 3.1.5 | ≥ 3.1.0 | Reading the raw CYBY24 benchmark Excel dataset (`.xlsx`) |
| **nltk** | 3.10.3 | ≥ 3.9.0 | VADER sentiment analysis features; regex fallback if unavailable |

Install all core libraries with:
```bash
pip install -r requirements.txt
```

Or individually:
```bash
pip install scikit-learn==1.9.1 pandas>=2.0.0 scipy>=1.10.0 joblib>=1.3.0 flask>=3.0.0 openpyxl>=3.1.0 nltk>=3.9.0
```

---

### 1.4 Optional Python Libraries (Deep Learning / Development)

These packages are **NOT required** for normal operation. Only needed for BERT/BiLSTM baseline experiments:

| Library | Min Version | Purpose |
|---------|-------------|---------|
| `torch` | ≥ 2.2.0 | PyTorch — for running deep learning baselines |
| `transformers` | ≥ 4.40.0 | HuggingFace BERT/RoBERTa models |
| `sentencepiece` | ≥ 0.2.0 | Tokenization for transformer models |
| `safetensors` | ≥ 0.4.0 | Safe model weight serialization |
| `tqdm` | ≥ 4.66.0 | Progress bars for long training loops |
| `jupyter` | ≥ 1.0.0 | Interactive notebook environment for experiments |

Install optional libraries:
```bash
pip install torch>=2.2.0 transformers>=4.40.0 sentencepiece>=0.2.0 safetensors>=0.4.0
```

---

### 1.5 Web Technologies (Frontend)

| Technology | Details |
|------------|---------|
| **HTML5** | Structure of all web UI pages |
| **CSS3** | Styling of the Detection Studio, CoM Simulator, and Benchmarks UI |
| **JavaScript (Vanilla)** | Client-side interactivity, REST API calls (fetch/XHR) |
| **Web Browser** | Any modern browser (Chrome, Edge, Firefox, Safari) |
| **Minimum Browser Version** | Chrome 90+, Firefox 88+, Edge 90+, Safari 14+ |

---

### 1.6 Web Framework & API

| Component | Details |
|-----------|---------|
| **Framework** | Flask 3.1.3 (Python micro-framework) |
| **Server** | Flask built-in development server (Werkzeug) |
| **Default Port** | `5000` (configurable via `PORT` environment variable) |
| **API Style** | RESTful JSON API |
| **API Endpoints** | `POST /api/classify_thread`, `POST /api/rag_explain`, `GET /api/benchmark_presets` |

---

### 1.7 Development & IDE Tools

| Tool | Version | Purpose |
|------|---------|---------|
| **Visual Studio Code** | Latest | Primary code editor |
| **Antigravity IDE (agy)** | Latest | AI-assisted development |
| **Python Extension** (VSCode) | Latest | IntelliSense, linting, debugging |
| **Pylance / Pyright** | Latest | Static type checking (`pyrightconfig.json` included) |
| **Git** | ≥ 2.40 | Version control |
| **PowerShell** | ≥ 5.1 (built-in on Windows) | Script execution (`.ps1`) and venv activation |

---

### 1.8 Virtual Environment

| Aspect | Details |
|--------|---------|
| **Tool** | Python `venv` (built-in, no extra install) |
| **Location** | `.venv/` in project root |
| **Activation (Windows)** | `.venv\Scripts\Activate.ps1` (PowerShell) |
| **Activation (Linux/macOS)** | `source .venv/bin/activate` |
| **Setup Script** | `scripts\install.bat` (one-time setup) |

---

### 1.9 Pre-trained Model Artifacts

All model files must be present in `artifacts/cyby24/`:

| Artifact File | Size | Purpose |
|---------------|------|---------|
| `role_vectorizer.joblib` | ~2.0 MB | TF-IDF vectorizer for bystander role classification |
| `role_classifier.joblib` | ~1.7 MB | Logistic Regression model for bystander role prediction |
| `main_vectorizer.joblib` | ~2.0 MB | TF-IDF vectorizer for main post severity scoring |
| `replies_vectorizer.joblib` | ~1.6 MB | TF-IDF vectorizer for reply thread analysis |
| `dyn_scaler.joblib` | < 1 KB | Feature scaler for dynamic contextual features |
| `severity_classifier.joblib` | ~3.1 MB | Core severity classification model (Stage 2) |
| `standalone_vectorizer.joblib` | ~2.0 MB | TF-IDF vectorizer for standalone text input mode |
| `standalone_classifier.joblib` | ~1.7 MB | Classifier for standalone text (without thread context) |
| `model_meta.json` | < 1 KB | Metadata: class labels, version, training info |
| `vector_db.joblib` | ~0.7 MB | RAG vector database for similarity search & explanation |
| **Total** | **~16 MB** | All artifacts combined |

---

### 1.10 Dataset

| Aspect | Details |
|--------|---------|
| **Dataset Name** | CYBY24 (Cyberbullying Benchmark 2024) |
| **Format** | Microsoft Excel (`.xlsx`) |
| **Reader** | `openpyxl` library |
| **Location** | `data/` folder |
| **Purpose** | Ground-truth benchmark threads for evaluation and testing |

---

## 2. HARDWARE REQUIREMENTS

### 2.1 Minimum Hardware Requirements

> [!IMPORTANT]
> These are the **absolute minimum** specs needed to run the project with acceptable performance.

| Component | Minimum Specification |
|-----------|-----------------------|
| **Processor (CPU)** | Intel Core i3 (8th gen) / AMD Ryzen 3 — dual-core, 2.0 GHz |
| **RAM** | 4 GB DDR4 |
| **Storage** | 5 GB free disk space (HDD or SSD) |
| **GPU** | Not required (CPU-only inference) |
| **Display** | 1280 × 720 resolution |
| **Internet** | Required for initial setup (pip install, NLTK data download) |
| **Network** | Standard LAN/WiFi (for web app on localhost) |

---

### 2.2 Recommended Hardware Requirements

> [!TIP]
> These specs provide smooth, lag-free performance for running the ML pipeline, web interface, and desktop GUI simultaneously.

| Component | Recommended Specification |
|-----------|--------------------------|
| **Processor (CPU)** | Intel Core i5/i7 (10th gen+) / AMD Ryzen 5/7 — quad-core, 2.5 GHz+ |
| **RAM** | **8 GB DDR4** (16 GB for parallel workloads) |
| **Storage** | **20 GB free SSD space** (faster model loading) |
| **GPU** | Not required for SAB-Net (optional: NVIDIA GPU for deep learning baselines) |
| **Display** | **1920 × 1080 (Full HD)** or higher |
| **Internet** | Broadband (for initial dependencies & NLTK corpus download) |
| **Network** | Localhost (127.0.0.1:5000) — no external network needed after setup |

---

### 2.3 Hardware for Optional Deep Learning (BERT / BiLSTM Baselines)

> [!WARNING]
> These requirements apply ONLY if running deep learning models (`--model paper`). Not needed for SAB-Net.

| Component | Specification |
|-----------|---------------|
| **GPU** | NVIDIA GPU with CUDA support (GTX 1060 / RTX 3060 or better) |
| **GPU VRAM** | Minimum 6 GB VRAM (8–12 GB recommended for BERT fine-tuning) |
| **RAM** | 16 GB+ DDR4 |
| **Storage** | 30 GB+ SSD (BERT model weights are ~400 MB–1.5 GB each) |
| **CUDA Version** | CUDA 11.8 or CUDA 12.x (matching your PyTorch build) |
| **cuDNN** | Matching cuDNN for your CUDA version |

---

### 2.4 Storage Breakdown

| Item | Size |
|------|------|
| Python 3.14.7 installation | ~100 MB |
| `.venv` virtual environment (core packages) | ~500 MB |
| `.venv` with deep learning packages (PyTorch, etc.) | ~3–5 GB |
| Project source code (`src/`) | ~130 KB |
| Model artifacts (`artifacts/cyby24/`) | ~16 MB |
| Templates and static files | ~50 KB |
| Dataset files (`data/`) | Varies |
| **Total (core setup)** | **~700 MB–1 GB** |
| **Total (with DL packages)** | **~4–6 GB** |

---

## 3. NETWORK REQUIREMENTS

| Aspect | Details |
|--------|---------|
| **During Setup** | Internet required to download pip packages & NLTK corpora |
| **During Runtime** | No internet needed — fully offline after setup |
| **Web App Access** | Localhost only: `http://127.0.0.1:5000` |
| **Firewall** | Allow incoming connections on port `5000` (local only) |
| **Multi-user Access** | Not designed for production deployment; single-user local server |

---

## 4. SOFTWARE ARCHITECTURE SUMMARY

```
┌──────────────────────────────────────────────────────────┐
│                  SAB-Net System Stack                    │
├──────────────────────────────────────────────────────────┤
│  FRONTEND         │ HTML5 + CSS3 + Vanilla JS            │
│                   │ Browser: Chrome / Edge / Firefox     │
├──────────────────────────────────────────────────────────┤
│  WEB FRAMEWORK    │ Flask 3.1.3 (Python)                 │
│                   │ REST API + Jinja2 Templates           │
├──────────────────────────────────────────────────────────┤
│  ML ENGINE        │ scikit-learn (TF-IDF + LogReg)       │
│                   │ SABNetPipeline (3-stage inference)   │
├──────────────────────────────────────────────────────────┤
│  DATA LAYER       │ pandas + openpyxl (CYBY24 dataset)   │
│                   │ joblib (pre-trained model artifacts) │
├──────────────────────────────────────────────────────────┤
│  RAG ENGINE       │ scipy + joblib (vector DB search)    │
│                   │ nltk (VADER sentiment features)      │
├──────────────────────────────────────────────────────────┤
│  DESKTOP UI       │ Tkinter (Python built-in)            │
├──────────────────────────────────────────────────────────┤
│  RUNTIME          │ Python 3.14.7 (.venv isolated env)  │
├──────────────────────────────────────────────────────────┤
│  OS               │ Windows 10/11 (64-bit) — Verified   │
└──────────────────────────────────────────────────────────┘
```

---

## 5. QUICK REFERENCE — VERIFIED WORKING ENVIRONMENT

| Component | Version | Status |
|-----------|---------|--------|
| OS | Windows 11 (64-bit) | ✅ Verified |
| Python | 3.14.7 | ✅ Verified |
| Flask | 3.1.3 | ✅ Verified |
| scikit-learn | 1.9.1 | ✅ Verified |
| pandas | 3.0.5 | ✅ Verified |
| scipy | 1.18.1 | ✅ Verified |
| joblib | 1.6.0 | ✅ Verified |
| openpyxl | 3.1.5 | ✅ Verified |
| nltk | 3.10.3 | ✅ Verified |
| All model artifacts | ~16 MB total | ✅ Verified |

**Last verified: 2026-09-27 | All systems passing**

---

*Document generated for: SAB-Net v1.0.0 — IEEE Access 2026 (DOI: 10.1109/ACCESS.2026.3652469)*
