# 02 — Setup and Installation Guide
## Cyberbullying Prediction Using Machine Learning — SAB-Net

---

## 1. System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Operating System | Windows 10 | Windows 11 |
| Python Version | 3.11 | 3.14.7 |
| RAM | 4 GB | 8 GB |
| Disk Space | 500 MB | 1 GB |
| Internet | Required (first setup) | Not required after setup |

---

## 2. Prerequisites

### 2.1 Install Python

1. Download Python 3.11+ from https://www.python.org/downloads/
2. During installation, **check "Add Python to PATH"**
3. Verify installation:
   ```powershell
   python --version
   # Expected: Python 3.11.x or higher
   ```

---

## 3. Quick Start (Recommended)

### Step 1 — Install Dependencies

Double-click `scripts\install.bat` or run in the Project root:

```bat
scripts\install.bat
```

This script:
1. Creates a `.venv` virtual environment in the project root
2. Installs all packages from `requirements.txt`
3. Only needs to run **ONCE**

### Step 2 — Run the Web Application

```bat
run_web.bat
```

Then open your browser to: **http://127.0.0.1:5000**

### Step 3 — Run the Desktop Application

```bat
run_desktop.bat
```

A Tkinter native GUI window opens — no browser required.

---

## 4. Manual Setup (Alternative)

If the batch scripts don't work, follow these manual steps:

```powershell
# From the Project root directory

# Create virtual environment
python -m venv .venv

# Activate it
.venv\Scripts\Activate.ps1

# If activation is blocked by execution policy:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run web app
python src\app.py

# Run desktop app
python src\tk_app.py
```

---

## 5. Dependencies (requirements.txt)

### Core (Required)

| Package | Version | Purpose |
|---------|---------|---------|
| `scikit-learn` | ==1.9.1 | TF-IDF vectorizer, LogisticRegression, GroupShuffleSplit, MSP filter |
| `pandas` | >=2.0.0 | Dataset manipulation and thread grouping |
| `scipy` | >=1.10.0 | Sparse feature matrix stacking (`sp.hstack`) |
| `joblib` | >=1.3.0 | Loading/saving pre-trained models (.joblib files) |
| `flask` | >=3.0.0 | Web server and REST API |
| `openpyxl` | >=3.1.0 | Reading the CYBY24 benchmark Excel dataset |
| `nltk` | >=3.9.0 | Optional VADER sentiment features with regex fallback |

> **Note:** `tkinter` is Python built-in — no pip installation needed.

### Optional (Not Required for Normal Use)

| Package | Purpose |
|---------|---------|
| `torch>=2.2.0` | Deep learning baseline (BERT / BiLSTM) |
| `transformers>=4.40.0` | Hugging Face BERT models |
| `sentencepiece>=0.2.0` | Tokenizer for transformers |

---

## 6. Running in VSCode

### Step 1 — Open the Project Folder

```
File → Open Folder → select the Project folder
```

### Step 2 — Select the Python Interpreter

1. Press `Ctrl+Shift+P`
2. Type: `Python: Select Interpreter`
3. Choose `.venv\Scripts\python.exe`

> The `.vscode/settings.json` already has:
> `"python.defaultInterpreterPath": "${workspaceFolder}\\.venv\\Scripts\\python.exe"`

### Step 3 — Activate venv in VSCode Terminal

```powershell
.venv\Scripts\Activate.ps1
```

Your terminal prompt will show `(.venv)`.

### Step 4 — Use F5 Launch Configs

Press `F5` or go to **Run → Start Debugging** and select:
- **"Run Web App (Flask)"** → starts Flask on port 5000
- **"Run Desktop App (Tkinter)"** → opens the GUI window

---

## 7. Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `5000` | Flask server port |
| `FLASK_SECRET_KEY` | (auto-generated) | Session encryption key |

Set a custom port:
```bat
set PORT=5001
.venv\Scripts\python.exe src\app.py
```

---

## 8. Model Artifacts

Before running the app, the following artifacts must exist in `artifacts/cyby24/`:

| Artifact | Size | Description |
|----------|------|-------------|
| `role_vectorizer.joblib` | ~2.0 MB | Stage 1 TF-IDF vectorizer |
| `role_classifier.joblib` | ~1.7 MB | Stage 1 LogisticRegression |
| `main_vectorizer.joblib` | ~2.0 MB | Stage 2 main tweet vectorizer |
| `replies_vectorizer.joblib` | ~1.6 MB | Stage 2 replies vectorizer |
| `dyn_scaler.joblib` | <1 KB | Stage 2 StandardScaler |
| `severity_classifier.joblib` | ~3.1 MB | Stage 2 severity classifier |
| `standalone_vectorizer.joblib` | ~2.0 MB | Standalone baseline vectorizer |
| `standalone_classifier.joblib` | ~1.7 MB | Standalone baseline classifier |
| `model_meta.json` | <1 KB | Threshold and config metadata |
| `vector_db.joblib` | ~0.7 MB | RAG vector database |

> **If artifacts are missing:** Run training via `python src/cyby24_enhanced_engine.py`
> (requires `data/CYBY24.xlsx` to be present).

---

## 9. Common Errors and Fixes

### Error: "Virtual environment not found"
```
Solution: Run scripts\install.bat first
```

### Error: "Model artifacts incomplete"
```
Solution: Do NOT delete or move files from artifacts/cyby24/
          Re-run: python src/cyby24_enhanced_engine.py
```

### Error: "Port 5000 already in use"
```powershell
set PORT=5001
.venv\Scripts\python.exe src\app.py
```

### Error: "Module not found (flask, sklearn, etc.)"
```
Solution: Re-run scripts\install.bat to reinstall all dependencies
```

### Error: PowerShell script execution blocked
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
# Then try again
```

### Error: "NLTK data not found"
```python
import nltk
nltk.download('vader_lexicon')
```
> The app has a graceful fallback if NLTK is unavailable — regex patterns are used instead.

---

## 10. Verified Working Environment

| Component | Version |
|-----------|---------|
| OS | Windows 11 |
| Python | 3.14.7 |
| Flask | 3.1.3 |
| scikit-learn | 1.9.1 |
| pandas | 3.0.5 |
| scipy | 1.18.1 |
| joblib | 1.6.0 |
| openpyxl | 3.1.5 |
| nltk | 3.10.3 |

**Status:** All components verified error-free on 2026-09-27.
