"""
VERIFIC — Orchid Fact-Check Frontend.

Gradio-based UI for the Stage 11 Context-Aware Fact Verification pipeline.
Includes a refresh button for re-running analysis.
"""

from __future__ import annotations

import json
import logging
import time
import traceback
from typing import Any

import gradio as gr

from orchid.verific.stage_11_context_verification import ContextAwareFactVerifier
from orchid.verific.models import VerificResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("verific.app")

# ── Global verifier instance ────────────────────────────────────────
_verifier = ContextAwareFactVerifier(enable_deep_fetch=True)

# ── Cache for refresh ───────────────────────────────────────────────
_last_inputs: dict[str, Any] = {}


# ════════════════════════════════════════════════════════════════════
#  Core Analysis Function
# ════════════════════════════════════════════════════════════════════


def run_verification(
    user_input: str,
    model_output: str,
    auto_decompose: bool,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, str, str, str]:
    """Run VERIFIC Stage 11 on the given input/output pair.

    Returns:
        (summary_html, claims_json, sources_text, raw_json)
    """
    if not user_input.strip() or not model_output.strip():
        return (
            '<div class="error-box">⚠️ Both User Input and Model Output are required.</div>',
            "", "", "",
        )

    # Cache inputs for refresh
    _last_inputs["user_input"] = user_input
    _last_inputs["model_output"] = model_output
    _last_inputs["auto_decompose"] = auto_decompose

    progress(0.05, desc="Anchoring context…")

    try:
        start = time.time()

        progress(0.15, desc="Decomposing claims…")
        result = _verifier.verify(
            user_input=user_input,
            model_output=model_output,
            claims=[model_output],  # single claim — decomposer will split
            auto_decompose=auto_decompose,
        )
        elapsed = time.time() - start

        progress(0.90, desc="Rendering results…")

        summary_html = _render_summary(result, elapsed)
        claims_detail = _render_claims(result)
        sources_text = _render_sources(result)
        raw_json = result.to_detailed_json(indent=2)

        progress(1.0, desc="Done!")
        return summary_html, claims_detail, sources_text, raw_json

    except Exception as exc:
        logger.error("Verification failed: %s", exc, exc_info=True)
        tb = traceback.format_exc()
        return (
            f'<div class="error-box">❌ Error: {exc}</div>',
            f"```\n{tb}\n```",
            "", "",
        )


def refresh_analysis(progress: gr.Progress = gr.Progress()) -> tuple[str, str, str, str]:
    """Re-run the last analysis (refresh button)."""
    if not _last_inputs:
        return (
            '<div class="error-box">⚠️ Nothing to refresh — run an analysis first.</div>',
            "", "", "",
        )
    return run_verification(
        _last_inputs["user_input"],
        _last_inputs["model_output"],
        _last_inputs.get("auto_decompose", True),
        progress,
    )


# ════════════════════════════════════════════════════════════════════
#  Rendering Helpers
# ════════════════════════════════════════════════════════════════════


def _render_summary(result: VerificResult, elapsed: float) -> str:
    """Render the summary dashboard as HTML."""
    total = result.total_claims or 1
    s_pct = round(result.supported_count / total * 100)
    c_pct = round(result.contradicted_count / total * 100)
    nf_pct = round(result.not_found_count / total * 100)
    a_pct = round(result.ambiguous_count / total * 100)
    corrected = round(result.corrected_hallucination_percentage, 1)
    original = round(result.original_hallucination_percentage, 1)
    rescued = result.false_positives_removed

    ctx = result.input_context
    topic = ctx.topic if ctx else "—"
    domain = ctx.domain if ctx else "—"
    timeframe = ctx.timeframe if ctx else "—"

    return f"""
<div class="summary-grid">
  <div class="stat-card supported">
    <div class="stat-number">{result.supported_count}</div>
    <div class="stat-label">Supported</div>
    <div class="stat-bar"><div class="stat-fill" style="width:{s_pct}%"></div></div>
  </div>
  <div class="stat-card contradicted">
    <div class="stat-number">{result.contradicted_count}</div>
    <div class="stat-label">Contradicted</div>
    <div class="stat-bar"><div class="stat-fill" style="width:{c_pct}%"></div></div>
  </div>
  <div class="stat-card not-found">
    <div class="stat-number">{result.not_found_count}</div>
    <div class="stat-label">Not Found</div>
    <div class="stat-bar"><div class="stat-fill" style="width:{nf_pct}%"></div></div>
  </div>
  <div class="stat-card ambiguous">
    <div class="stat-number">{result.ambiguous_count}</div>
    <div class="stat-label">Ambiguous</div>
    <div class="stat-bar"><div class="stat-fill" style="width:{a_pct}%"></div></div>
  </div>
</div>

<div class="hallucination-banner">
  <div class="hallucination-score">{corrected}%</div>
  <div class="hallucination-label">Corrected Hallucination Score</div>
  <div class="hallucination-detail">
    {f'<span class="rescued">🛡️ {rescued} false positive(s) rescued by VERIFIC</span>' if rescued > 0 else ''}
    {f'<span class="original">Original: {original}%</span>' if original > 0 else ''}
  </div>
</div>

<div class="context-bar">
  <span class="ctx-chip">📌 {topic}</span>
  <span class="ctx-chip">🏷️ {domain}</span>
  <span class="ctx-chip">🕐 {timeframe}</span>
  <span class="ctx-chip">📊 {result.total_claims} claims</span>
  <span class="ctx-chip">⏱️ {elapsed:.1f}s</span>
</div>
"""


def _render_claims(result: VerificResult) -> str:
    """Render per-claim details as formatted markdown."""
    if not result.claim_assessments:
        return "No claims to display."

    parts: list[str] = []
    for i, ca in enumerate(result.claim_assessments, 1):
        status_emoji = {
            "supported": "✅",
            "contradicted": "❌",
            "not_found": "🔍",
            "ambiguous": "⚠️",
        }.get(ca.evidence_status, "❓")

        compat_emoji = {
            "required": "🎯",
            "allowed": "✓",
            "out_of_scope": "🚫",
        }.get(ca.input_compatibility, "—")

        override_tag = ""
        if getattr(ca, "verification_overrides_flag", False):
            override_tag = "  \n> 🛡️ **FALSE POSITIVE RESCUED** — Previously flagged as hallucination, but VERIFIC found supporting evidence."

        evidence_lines = []
        for ev in ca.supporting_evidence[:3]:
            evidence_lines.append(f"  - ✅ [{ev.source_name}]({ev.source_url}): {ev.text[:120]}…")
        for ev in ca.contradicting_evidence[:3]:
            evidence_lines.append(f"  - ❌ [{ev.source_name}]({ev.source_url}): {ev.text[:120]}…")
        for ev in ca.ambiguous_evidence[:2]:
            evidence_lines.append(f"  - ⚠️ [{ev.source_name}]({ev.source_url}): {ev.text[:120]}…")
        evidence_block = "\n".join(evidence_lines) if evidence_lines else "  - No relevant evidence found."

        not_found_note = ""
        if ca.evidence_status == "not_found":
            not_found_note = "\n> ℹ️ **Evidence not found** — This does NOT mean the claim is false. Evidence may be unavailable or outside indexed sources."

        hedging_note = ""
        if "hedging" in ca.fact_check_notes.lower():
            hedging_note = "\n> 💡 **Hedging detected** — The claim uses uncertainty language, which is epistemic honesty, not hallucination."

        parts.append(f"""### Claim {i} {status_emoji}

**"{ca.claim}"**

| Field | Value |
|-------|-------|
| Evidence Status | {status_emoji} `{ca.evidence_status}` |
| Input Compatibility | {compat_emoji} `{ca.input_compatibility}` |
| Context Violation | {'⚠️ Yes' if ca.context_violation else '✓ No'} |
| External Contradiction | {'❌ Yes' if ca.external_contradiction else '✓ No'} |
| Justification Level | `{ca.justification_level:.2f}` |

**Notes:** {ca.fact_check_notes}
{not_found_note}{hedging_note}{override_tag}

**Evidence:**
{evidence_block}

---
""")

    return "\n".join(parts)


def _render_sources(result: VerificResult) -> str:
    """Render consulted sources."""
    if not result.sources_consulted:
        return "No external sources were consulted."

    lines = [f"### 📚 {len(result.sources_consulted)} Sources Consulted\n"]
    for i, url in enumerate(result.sources_consulted, 1):
        lines.append(f"{i}. {url}")
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════
#  Gradio UI
# ════════════════════════════════════════════════════════════════════

_CSS = """
/* ── Root Variables ─────────────────────────────────────── */
:root {
    --bg-primary: #0a0e1a;
    --bg-card: #111827;
    --bg-card-hover: #1a2237;
    --border: #1e293b;
    --text-primary: #e2e8f0;
    --text-secondary: #94a3b8;
    --accent-green: #10b981;
    --accent-red: #ef4444;
    --accent-yellow: #f59e0b;
    --accent-blue: #3b82f6;
    --accent-purple: #8b5cf6;
    --gradient-start: #6366f1;
    --gradient-end: #8b5cf6;
}

/* ── Base ───────────────────────────────────────────────── */
.gradio-container {
    max-width: 1100px !important;
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}

/* ── Summary Grid ──────────────────────────────────────── */
.summary-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 16px;
}
.stat-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.stat-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
}
.stat-number {
    font-size: 2rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 4px;
}
.stat-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 8px;
}
.stat-bar {
    height: 4px;
    background: rgba(255,255,255,0.06);
    border-radius: 2px;
    overflow: hidden;
}
.stat-fill { height: 100%; border-radius: 2px; transition: width 0.6s ease; }
.supported .stat-number { color: var(--accent-green); }
.supported .stat-fill { background: var(--accent-green); }
.contradicted .stat-number { color: var(--accent-red); }
.contradicted .stat-fill { background: var(--accent-red); }
.not-found .stat-number { color: var(--accent-blue); }
.not-found .stat-fill { background: var(--accent-blue); }
.ambiguous .stat-number { color: var(--accent-yellow); }
.ambiguous .stat-fill { background: var(--accent-yellow); }

/* ── Hallucination Banner ──────────────────────────────── */
.hallucination-banner {
    background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(139,92,246,0.12));
    border: 1px solid rgba(139,92,246,0.25);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    margin-bottom: 16px;
}
.hallucination-score {
    font-size: 2.8rem;
    font-weight: 900;
    background: linear-gradient(135deg, var(--gradient-start), var(--gradient-end));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}
.hallucination-label {
    font-size: 0.85rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 2px;
}
.hallucination-detail {
    margin-top: 10px;
    display: flex;
    justify-content: center;
    gap: 16px;
    flex-wrap: wrap;
}
.rescued {
    color: var(--accent-green);
    font-weight: 600;
    font-size: 0.85rem;
}
.original {
    color: var(--text-secondary);
    font-size: 0.8rem;
}

/* ── Context Bar ───────────────────────────────────────── */
.context-bar {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 8px;
}
.ctx-chip {
    background: rgba(255,255,255,0.05);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.78rem;
    color: var(--text-secondary);
}

/* ── Error Box ─────────────────────────────────────────── */
.error-box {
    background: rgba(239,68,68,0.1);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 10px;
    padding: 16px;
    color: #fca5a5;
    font-weight: 500;
}

/* ── Buttons ───────────────────────────────────────────── */
.verify-btn {
    background: linear-gradient(135deg, var(--gradient-start), var(--gradient-end)) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 12px 32px !important;
    border-radius: 10px !important;
    transition: opacity 0.2s, transform 0.15s !important;
}
.verify-btn:hover {
    opacity: 0.92 !important;
    transform: translateY(-1px) !important;
}
.refresh-btn {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    transition: background 0.2s !important;
}
.refresh-btn:hover {
    background: rgba(255,255,255,0.1) !important;
}

/* ── Responsive ────────────────────────────────────────── */
@media (max-width: 640px) {
    .summary-grid { grid-template-columns: repeat(2, 1fr); }
    .hallucination-score { font-size: 2rem; }
}
"""

_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.purple,
    neutral_hue=gr.themes.colors.slate,
    font=gr.themes.GoogleFont("Inter"),
).set(
    body_background_fill="#0a0e1a",
    body_background_fill_dark="#0a0e1a",
    block_background_fill="#111827",
    block_background_fill_dark="#111827",
    block_border_color="#1e293b",
    block_border_color_dark="#1e293b",
    input_background_fill="#1a2237",
    input_background_fill_dark="#1a2237",
    button_primary_background_fill="linear-gradient(135deg, #6366f1, #8b5cf6)",
    button_primary_background_fill_dark="linear-gradient(135deg, #6366f1, #8b5cf6)",
)


def build_ui() -> gr.Blocks:
    """Build the Gradio Blocks UI."""

    with gr.Blocks(
        title="VERIFIC — Context-Aware Fact Verification",
    ) as demo:

        # ── Header ──────────────────────────────────────────────
        gr.HTML("""
        <div style="text-align:center; padding: 24px 0 8px;">
            <h1 style="margin:0; font-size:2.2rem; font-weight:900;
                background: linear-gradient(135deg, #6366f1, #a78bfa, #8b5cf6);
                -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                VERIFIC
            </h1>
            <p style="margin:4px 0 0; color:#94a3b8; font-size:0.9rem;">
                Context-Aware Fact Verification — Stage 11 Pipeline
            </p>
        </div>
        """)

        # ── Input Section ───────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=1):
                user_input = gr.Textbox(
                    label="User Input (Prompt)",
                    placeholder="e.g. Who is the current PM of India?",
                    lines=3,
                    elem_id="user-input",
                )
            with gr.Column(scale=1):
                model_output = gr.Textbox(
                    label="Model Output (Response)",
                    placeholder="e.g. The current Prime Minister of India is ...",
                    lines=3,
                    elem_id="model-output",
                )

        with gr.Row():
            auto_decompose = gr.Checkbox(
                label="🧠 Context-Aware Decomposition",
                value=True,
                info="Decompose model output into meaning-preserving claims instead of mechanical splitting.",
            )

        with gr.Row():
            verify_btn = gr.Button(
                "⚡ Verify", variant="primary", elem_classes=["verify-btn"], scale=3,
            )
            refresh_btn = gr.Button(
                "🔄 Refresh", variant="secondary", elem_classes=["refresh-btn"], scale=1,
            )

        # ── Output Section ──────────────────────────────────────
        summary_html = gr.HTML(
            label="Summary",
            elem_id="summary-dashboard",
        )

        with gr.Tabs():
            with gr.Tab("📋 Claim Details"):
                claims_md = gr.Markdown(
                    label="Per-Claim Assessments",
                    elem_id="claims-detail",
                )
            with gr.Tab("📚 Sources"):
                sources_md = gr.Markdown(
                    label="Sources Consulted",
                    elem_id="sources-list",
                )
            with gr.Tab("📦 Raw JSON"):
                raw_json = gr.Code(
                    label="Machine-Readable Output",
                    language="json",
                    elem_id="raw-json",
                )

        # ── Wiring ──────────────────────────────────────────────
        outputs = [summary_html, claims_md, sources_md, raw_json]

        verify_btn.click(
            fn=run_verification,
            inputs=[user_input, model_output, auto_decompose],
            outputs=outputs,
            show_progress="minimal",
        )

        refresh_btn.click(
            fn=refresh_analysis,
            inputs=[],
            outputs=outputs,
            show_progress="minimal",
        )

        # ── Footer ──────────────────────────────────────────────
        gr.HTML("""
        <div style="text-align:center; padding:16px 0 8px; color:#475569; font-size:0.75rem;">
            VERIFIC operates as an evidence compatibility checker, not a judge.
            NOT_FOUND ≠ false. Hedging ≠ hallucination.
        </div>
        """)

    return demo


# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        theme=_THEME,
        css=_CSS,
    )
