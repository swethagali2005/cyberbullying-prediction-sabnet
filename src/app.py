"""Flask Application — Cyberbullying Prediction Using Machine Learning.

Serves:
  1. Thread-Aware Cyberbullying Detection (SAB-Net Engine)
  2. Change of Mind (CoM) Simulator
  3. IEEE Access 2026 Research Benchmark Hub
  4. REST API for programmatic evaluation
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

# Ensure local src directory is on sys.path
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from flask import Flask, jsonify, render_template, request, send_from_directory, session

from cyby24_dataset import get_curated_benchmark_threads
from metrics_utils import best_report, get_paper_benchmark_tables, load_cyby24_metrics, load_metric_reports
from rag_engine import get_rag_engine

if TYPE_CHECKING:
    from cyby24_enhanced_engine import SABNetPipeline

PROJECT_ROOT     = Path(__file__).resolve().parent.parent
CYBY24_ARTIFACTS = PROJECT_ROOT / "artifacts" / "cyby24"

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "templates"),
    static_folder=str(PROJECT_ROOT / "static"),
)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)

_pipeline: "SABNetPipeline | None" = None


# ─── Model Loading ─────────────────────────────────────────────────────────────

def get_pipeline() -> "SABNetPipeline":
    global _pipeline
    if _pipeline is None:
        from cyby24_enhanced_engine import SABNetPipeline

        required = [
            "role_vectorizer.joblib",
            "role_classifier.joblib",
            "main_vectorizer.joblib",
            "replies_vectorizer.joblib",
            "dyn_scaler.joblib",
            "severity_classifier.joblib",
            "standalone_vectorizer.joblib",
            "standalone_classifier.joblib",
            "model_meta.json",
        ]
        missing = [f for f in required if not (CYBY24_ARTIFACTS / f).exists()]
        if missing:
            raise RuntimeError(
                "Model artifacts incomplete. Train the pipeline first.\n"
                f"Missing: {', '.join(missing)}"
            )
        _pipeline = SABNetPipeline.load(CYBY24_ARTIFACTS)
    return _pipeline


# ─── Main Detection Route ──────────────────────────────────────────────────────

@app.route("/", methods=["GET", "POST"])
def home():
    """Thread-Aware Cyberbullying Detection Studio."""
    result = None
    main_text = ""
    replies_input: List[Dict[str, str]] = []
    benchmark_presets = get_curated_benchmark_threads()

    if request.method == "POST":
        main_text = (request.form.get("main_text") or "").strip()
        reply_texts = request.form.getlist("reply_text")
        reply_roles = request.form.getlist("reply_role")

        for idx, text in enumerate(reply_texts):
            clean = text.strip()
            if clean:
                role = reply_roles[idx].strip() if idx < len(reply_roles) else ""
                replies_input.append({"text": clean, "role": role})

        if main_text:
            pipeline = get_pipeline()
            result = pipeline.predict_thread(main_text, replies_input)

            # RAG Grounded Explanation
            try:
                vdb, explainer = get_rag_engine(CYBY24_ARTIFACTS)
                retrieved = vdb.similarity_search(main_text, top_k=2)
                rag_result = explainer.generate_grounded_explanation(
                    main_text=main_text,
                    severity=result["final_severity"],
                    confidence=result["confidence"],
                    bystander_summary=result["bystander_summary"],
                    retrieved_chunks=retrieved,
                    temperature=0.1,
                )
                result["rag"] = rag_result
            except Exception:
                result["rag"] = None

            # Session history
            history = session.get("thread_history", [])
            history.insert(0, {
                "main_text":    main_text[:80] + ("..." if len(main_text) > 80 else ""),
                "severity":     result["final_severity"],
                "confidence":   result["confidence"],
                "replies_count":len(replies_input),
                "action":       result["moderation"]["action"],
            })
            session["thread_history"] = history[:8]

    return render_template(
        "index.html",
        result=result,
        main_text=main_text,
        replies_input=replies_input,
        benchmark_presets=benchmark_presets,
        history=session.get("thread_history", []),
    )


# ─── CoM Simulator ────────────────────────────────────────────────────────────

@app.route("/com-simulator", methods=["GET", "POST"])
def com_simulator():
    """Interactive Change of Mind (CoM) Simulator."""
    benchmark_presets = get_curated_benchmark_threads()
    simulation_result = None
    selected_preset_id = request.args.get("preset", "thread_aggression")
    preset_data = next(
        (p for p in benchmark_presets if p["id"] == selected_preset_id),
        benchmark_presets[1],
    )
    main_text = preset_data["main_tweet"]
    n_def, n_inst, n_impl = 2, 2, 1

    if request.method == "POST":
        main_text = (request.form.get("main_text") or preset_data["main_tweet"]).strip()

        def _count(name: str, default: int, upper: int = 50) -> int:
            try:
                return max(0, min(int(request.form.get(name) or default), upper))
            except (ValueError, TypeError):
                return default

        n_def  = _count("num_defenders",   2, 50)
        n_inst = _count("num_instigators", 2, 50)
        n_impl = _count("num_impartials",  1, 50)

        simulated_replies = (
            [{"text": f"Defending statement #{i+1}: Stop attacking, be respectful.",  "role": "defender"}    for i in range(n_def)]
            + [{"text": f"Instigating comment #{i+1}: Yeah you're pathetic, everyone agrees!", "role": "instigator"} for i in range(n_inst)]
            + [{"text": f"Neutral observation #{i+1}: This thread is quite heated.",          "role": "impartial"} for i in range(n_impl)]
        )

        pipeline = get_pipeline()
        simulation_result = pipeline.predict_thread(main_text, simulated_replies)

    return render_template(
        "com_simulator.html",
        benchmark_presets=benchmark_presets,
        current_preset=preset_data,
        simulation_result=simulation_result,
        main_text=main_text,
        num_defenders=n_def,
        num_instigators=n_inst,
        num_impartials=n_impl,
    )


# ─── Benchmarks Page ──────────────────────────────────────────────────────────

@app.route("/benchmarks")
def benchmarks():
    """Research Benchmark & Evaluation Hub — IEEE Access 2026 paper results."""
    paper_tables   = get_paper_benchmark_tables()
    cyby24_metrics = load_cyby24_metrics(PROJECT_ROOT)
    all_reports    = load_metric_reports(PROJECT_ROOT)

    return render_template(
        "benchmarks.html",
        paper_tables=paper_tables,
        cyby24_metrics=cyby24_metrics,
        all_reports=all_reports,
        best_metric=best_report(all_reports),
    )


# ─── REST API ──────────────────────────────────────────────────────────────────

@app.route("/api/classify_thread", methods=["POST"])
def api_classify_thread():
    """POST /api/classify_thread — Thread classification (JSON)."""
    data       = request.get_json(force=True, silent=True) or {}
    main_text  = data.get("main_text", "")
    replies    = data.get("replies", [])

    if not isinstance(main_text, str) or not main_text.strip():
        return jsonify({"error": "Missing or empty main_text"}), 400
    if not isinstance(replies, list):
        return jsonify({"error": "replies must be a list of objects"}), 400

    pipeline = get_pipeline()
    result   = pipeline.predict_thread(main_text, replies)
    return jsonify(result)


@app.route("/api/rag_explain", methods=["POST"])
def api_rag_explain():
    """POST /api/rag_explain — RAG Vector DB search + grounded explanation (JSON)."""
    data = request.get_json(force=True, silent=True) or {}
    text = str(data.get("text", "")).strip()
    try:
        temp = float(data.get("temperature", 0.1))
    except (ValueError, TypeError):
        temp = 0.1

    if not text:
        return jsonify({"error": "Missing text parameter"}), 400

    vdb, explainer = get_rag_engine(CYBY24_ARTIFACTS)
    pipeline = get_pipeline()
    eval_res = pipeline.predict_thread(text, [])

    retrieved   = vdb.similarity_search(text, top_k=3)
    explanation = explainer.generate_grounded_explanation(
        main_text=text,
        severity=eval_res["final_severity"],
        confidence=eval_res["confidence"],
        bystander_summary=eval_res["bystander_summary"],
        retrieved_chunks=retrieved,
        temperature=temp,
    )
    return jsonify({
        "query":            text,
        "eval_severity":    eval_res["final_severity"],
        "confidence":       eval_res["confidence"],
        "rag_explanation":  explanation,
        "retrieved_chunks": retrieved,
    })


@app.route("/api/benchmark_presets", methods=["GET"])
def api_benchmark_presets():
    """GET /api/benchmark_presets — Returns all 4 curated benchmark threads."""
    return jsonify(get_curated_benchmark_threads())


@app.route("/health", methods=["GET"])
def health():
    """GET /health — Lightweight readiness probe."""
    return jsonify({"status": "ok"})


# ─── Favicon ─────────────────────────────────────────────────────────────────

@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        str(PROJECT_ROOT / "static"),
        "favicon.ico",
        mimetype="image/vnd.microsoft.icon",
    )


# ─── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import threading
    import webbrowser

    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    port = int(os.environ.get("PORT", 5000))
    url = f"http://127.0.0.1:{port}"
    print("=" * 68)
    print("  Cyberbullying Prediction Using Machine Learning")
    print(f"  Running at {url}")
    print("=" * 68)

    def _open():
        try:
            webbrowser.open_new(url)
        except Exception:
            pass

    if os.environ.get("NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
        threading.Timer(1.2, _open).start()
    app.run(host="127.0.0.1", port=port, debug=False)
