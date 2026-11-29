# How to Run the Project Locally

**Project:** Cyberbullying Prediction Using Machine Learning (SAB-Net — IEEE Access 2026)  
**Verified Environment:** Windows 11 | Python 3.13.15 (`.venv`)

---

## Quickest Way (Recommended — 1 Click)

Double-click the **`Cyberbullying Prediction App`** icon on your **Desktop**, or double-click **`launch_app.bat`** in `c:\Project` to open **both** the Web App (`http://127.0.0.1:5000`) and the Desktop GUI at once.

Or launch them individually from `c:\Project`:

| What you want to run | File to double-click | Result |
|---|---|---|
| **Both Web + Desktop App** | `launch_app.bat` (or Desktop icon) | Starts Flask Web App, opens browser at `http://127.0.0.1:5000`, and opens Desktop GUI |
| **Web Application only** | `run_web.bat` | Starts Flask server & opens `http://127.0.0.1:5000` in your browser |
| **Desktop App (GUI) only** | `run_desktop.bat` | Opens the native Tkinter desktop window (no browser needed) |
| **Quick Web Start** | `start_app.bat` | Starts the Web App and opens `http://127.0.0.1:5000` |

> **Note:** When using the Desktop shortcut or `launch_app.bat`, the Web Server runs silently in the background (`logs\web_server.log`) and automatically reuses port `5000` if already running—so re-opening the shortcut never causes a port conflict. A Windows Startup shortcut (`SAB-Net Web Server.lnk` in `shell:startup`) also starts the background Web Server automatically when you sign in to Windows (`--web-only` mode).

---

## Option 1 — Run from Terminal (PowerShell or Command Prompt)

### Step 1: Open a terminal in `c:\Project`
```powershell
cd c:\Project
```

### Step 2: Run the Web App
```powershell
.venv\Scripts\python.exe src\app.py
```
Your browser will open automatically at **`http://127.0.0.1:5000`**.

Available pages in the Web App:
- **Detection Studio:** `http://127.0.0.1:5000/`
- **Change of Mind (CoM) Simulator:** `http://127.0.0.1:5000/com-simulator`
- **Research Benchmarks:** `http://127.0.0.1:5000/benchmarks`

### Step 3: Run the Desktop App (Optional)
```powershell
.venv\Scripts\python.exe src\tk_app.py
```

### Alternative: Activate `.venv` first
```powershell
.venv\Scripts\Activate.ps1
python src\app.py      # Web App
python src\tk_app.py   # Desktop App
```
*(If PowerShell blocks `Activate.ps1`, run once: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)*

---

## Option 2 — Run Inside VS Code / Antigravity IDE

1. Open the `c:\Project` folder in the IDE.
2. Confirm the interpreter is set to **`.venv\Scripts\python.exe`** (Python 3.13.15):
   - Press `Ctrl + Shift + P` → **Python: Select Interpreter** → choose `.venv\Scripts\python.exe`.
3. Press **`F5`** (or open **Run and Debug**) and pick:
   - **`Run Web App (Flask)`**
   - **`Run Desktop App (Tkinter)`**

---

## Option 3 — Test the REST API Locally

Start the Web App first (`run_web.bat`), then call the endpoints from PowerShell:

### Classify a Thread (`POST /api/classify_thread`)
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5000/api/classify_thread" `
  -ContentType "application/json" `
  -Body '{"main_text":"You are worthless and everyone hates you.","replies":[{"text":"Stop being mean!","role":"defender"},{"text":"Yeah you are pathetic!","role":"instigator"}]}'
```

### Get Grounded RAG Explanation (`POST /api/rag_explain`)
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5000/api/rag_explain" `
  -ContentType "application/json" `
  -Body '{"text":"I will kill you","temperature":0.1}'
```

### Get Curated Benchmark Presets (`GET /api/benchmark_presets`)
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/benchmark_presets"
```

---

## Optional Commands

### Custom Port or No Auto-Browser
```powershell
$env:PORT = "5001"
$env:NO_BROWSER = "1"
.venv\Scripts\python.exe src\app.py
```

### Re-train Models from `data\CYBY24.xlsx` (Only if artifacts are missing)
Pre-trained models are already included in `artifacts\cyby24\`, so training is **not** required to run the app. If you ever want to re-train:
```powershell
.venv\Scripts\python.exe src\cyby24_enhanced_engine.py
```

### First-Time Setup on a Clean Machine
If `.venv` is missing, run:
```bat
scripts\install.bat
```
> **Important for Windows 11:** Use **Python 3.13** (not Python 3.14) when Windows Smart App Control is enabled, as Python 3.13 scientific packages are verified and allowed by Windows.

---

## Quick Troubleshooting

| Problem | Fix |
|---|---|
| **Port `5000` is already in use** | Run with a different port: `$env:PORT="5001"; .venv\Scripts\python.exe src\app.py` |
| **`.venv` not found** | Run `scripts\install.bat` (uses Python 3.13) |
| **Application Control / DLL error** | Ensure you are running `.venv\Scripts\python.exe` (Python 3.13.15), not Python 3.14 |
| **Model artifacts missing** | Check `artifacts\cyby24\` or run `.venv\Scripts\python.exe src\cyby24_enhanced_engine.py` |
