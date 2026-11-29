# Cyberbullying Prediction Using Machine Learning
### SAB-Net: Step-Wise Attentive Bystander Network

> IEEE Access 2026 — Thread-Based Fine-Grained Cyberbullying Detection
> DOI: 10.1109/ACCESS.2026.3652469

---

## Verified Working Environment

| Component    | Version |
|--------------|---------|
| Python       | 3.13.15 |
| Flask        | 3.1.0   |
| scikit-learn | 1.5.2   |
| pandas       | 2.2.3   |
| scipy        | 1.14.1  |
| numpy        | 2.1.3   |
| joblib       | 1.4.2   |
| openpyxl     | 3.1.5   |
| nltk         | 3.9.1   |

**Status:** All components verified error-free on 2026-11-29. See [HOW_TO_RUN.md](HOW_TO_RUN.md) for the simplified launch guide.

---

## Project Structure

```
Project/
├── src/
│   ├── app.py                     # Flask web application (main entry)
│   ├── tk_app.py                  # Tkinter desktop application
│   ├── cyby24_enhanced_engine.py  # SAB-Net ML pipeline
│   ├── cyby24_dataset.py          # CYBY24 benchmark dataset loader
│   ├── rag_engine.py              # RAG vector DB + explanation engine
│   └── metrics_utils.py           # Evaluation metrics utilities
├── templates/
│   ├── index.html                 # Main detection UI
│   ├── com_simulator.html         # Change of Mind simulator UI
│   └── benchmarks.html            # Research benchmarks UI
├── artifacts/
│   └── cyby24/                    # Pre-trained model artifacts (*.joblib)
├── scripts/
│   ├── install.bat                # One-time dependency installer
│   ├── run_web.bat                # Web app launcher (scripts folder)
│   └── run_desktop.bat            # Desktop app launcher (scripts folder)
├── run_web.bat                    # Web app launcher (ROOT - use this)
├── run_desktop.bat                # Desktop app launcher (ROOT - use this)
├── requirements.txt               # Python dependencies
├── VERSION                        # Current version info
└── README.md                      # This file
```

---

## How to Run - Step by Step

### Step 1 - Prerequisites

- Install Python 3.11 or newer from https://www.python.org/downloads/
- During installation, check "Add Python to PATH"
- Verify in a terminal: `python --version`

---

### Step 2 - Install Dependencies (First Time Only)

Double-click or run from the Project root:

```bat
scripts\install.bat
```

This will:
1. Create a `.venv` virtual environment in the project root
2. Install all packages from `requirements.txt` into it

Only needs to be run ONCE. Skip this on subsequent runs.

---

### Step 3A - Run the Web Application

Double-click `run_web.bat` from the Project root folder, OR run manually:

```bat
.venv\Scripts\python.exe src\app.py
```

Then open your browser at: http://127.0.0.1:5000

The web app provides:
- Thread Detection Studio   ->  /
- Change of Mind Simulator  ->  /com-simulator
- Research Benchmarks Hub   ->  /benchmarks
- REST API                  ->  /api/classify_thread, /api/rag_explain

---

### Step 3B - Run the Desktop Application

Double-click `run_desktop.bat` from the Project root folder, OR run manually:

```bat
.venv\Scripts\python.exe src\tk_app.py
```

A native Tkinter GUI window will open - no browser required.

---

## Running in VSCode

### Step 1 - Open the Project

Open VSCode and go to:
  File -> Open Folder -> select the `Project` folder

---

### Step 2 - Select the Python Interpreter (.venv)

1. Press `Ctrl+Shift+P` to open the Command Palette
2. Type: `Python: Select Interpreter`
3. Choose the entry that shows:
   `.venv\Scripts\python.exe` (the one inside your Project folder)

> VSCode will remember this automatically on next open.
> The `.vscode/settings.json` already sets this as the default:
> `"python.defaultInterpreterPath": "${workspaceFolder}\\.venv\\Scripts\\python.exe"`

---

### Step 3 - Activate venv in the VSCode Terminal

Open the integrated terminal with `` Ctrl+` `` then run:

```powershell
.venv\Scripts\Activate.ps1
```

Your terminal prompt will change to show `(.venv)` — meaning the environment is active.

If you get a script execution error, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then try activating again.

---

### Step 4 - Run the App from VSCode Terminal

Web App:
```powershell
python src\app.py
```

Desktop App:
```powershell
python src\tk_app.py
```

---

### Step 5 - Run with F5 (Launch Configs)

The `.vscode/launch.json` has two ready-to-use launch configurations:

1. Press `F5` or go to `Run -> Start Debugging`
2. Select from the dropdown:
   - **"Run Web App (Flask)"** — starts Flask on http://127.0.0.1:5000
   - **"Run Desktop App (Tkinter)"** — opens the GUI window

No terminal commands needed when using F5.

---

## Running in Antigravity IDE

### Step 1 - Open the Project

Open Antigravity IDE (agy) and open the `Project` folder as your workspace.

---

### Step 2 - Activate venv in the Terminal

Open the built-in terminal inside Antigravity and run:

```powershell
.venv\Scripts\Activate.ps1
```

Your prompt will show `(.venv)` confirming activation.

If PowerShell blocks the script, run once:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

### Step 3 - Run the App

Web App (browser-based):
```powershell
python src\app.py
```
Then open http://127.0.0.1:5000 in any browser.

Desktop App (Tkinter GUI):
```powershell
python src\tk_app.py
```

---

### Step 4 - Ask Antigravity to Run It

You can also just tell Antigravity in chat:
- "run the project" — it will start the web app for you
- "local app" — it will launch the desktop Tkinter app

Antigravity automatically uses `.venv\Scripts\python.exe` from the project root.

---

## Common Errors and Fixes

### Error: "Virtual environment not found"
Run scripts\install.bat first.

### Error: "Model artifacts incomplete"
All .joblib files must exist in artifacts/cyby24/. Do NOT delete or move any file from that folder.

Required artifacts:
- role_vectorizer.joblib
- role_classifier.joblib
- main_vectorizer.joblib
- replies_vectorizer.joblib
- dyn_scaler.joblib
- severity_classifier.joblib
- standalone_vectorizer.joblib
- standalone_classifier.joblib
- model_meta.json
- vector_db.joblib

### Error: Port 5000 already in use
Either stop any other process using port 5000, or set a custom port:
```bat
set PORT=5001
.venv\Scripts\python.exe src\app.py
```

### Error: Module not found (e.g. flask, sklearn)
Re-run scripts\install.bat to reinstall dependencies.

---

## REST API Quick Reference

Classify a thread:
```
POST http://127.0.0.1:5000/api/classify_thread
Content-Type: application/json

{
  "main_text": "You are worthless and everyone hates you.",
  "replies": [
    {"text": "Stop being mean!", "role": "defender"},
    {"text": "Yeah you are pathetic!", "role": "instigator"}
  ]
}
```

RAG explanation:
```
POST http://127.0.0.1:5000/api/rag_explain
Content-Type: application/json

{"text": "You are so stupid.", "temperature": 0.1}
```

Get benchmark presets:
```
GET http://127.0.0.1:5000/api/benchmark_presets
```

---

## Model Architecture - SAB-Net

| Stage   | Component                  | Description                                     |
|---------|----------------------------|-------------------------------------------------|
| Stage 1 | Bystander Role Classifier  | TF-IDF + LogisticRegression with MSP filter     |
| Stage 2 | Thread Severity Model      | Dynamic contextual + TF-IDF N-gram features     |
| Stage 3 | RAG Explanation            | Vector DB similarity search + grounded explain  |

Performance (CYBY24 benchmark):
- Weighted F1: 0.92
- High-Aggression Minority Class Error: < 12%

---

Last verified: 2026-11-29 | Python 3.13.15 | All tests passing
