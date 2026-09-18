"""
PDF report export.

Turns one AnalysisResponse into a shareable PDF a stakeholder can read without
opening the app: site summary, diagnosis, recommendations, causal pathways,
evidence sources, eligibility analysis and confidence assessment.

Built with fpdf2 (pure Python, no system dependencies) so it runs unmodified
on Render's free tier. Generated entirely in memory — nothing is written to
disk, which keeps this safe to call from a web request.
"""
from __future__ import annotations

from datetime import datetime, timezone

from fpdf import FPDF, XPos, YPos

# fpdf2's default core fonts (Helvetica) have no Unicode arrows/emoji, so all
# text going into the PDF is passed through this cleanup first.
_REPLACEMENTS = {
    "↑": "+", "↓": "-", "→": "->", "▶": ">", "▷": ">", "⇒": "=>",
    "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"',
    "🌿": "", "🦋": "", "💧": "", "🌱": "", "🌡": "", "🧑‍🌾": "", "🌾": "",
    "✅": "[OK]", "❌": "[X]", "⚠": "[!]", "⚠️": "[!]", "📌": "*", "🔍": "-",
}


def _clean(text: str) -> str:
    text = text or ""
    for old, new in _REPLACEMENTS.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "ignore").decode("latin-1")


# Every text-emitting call in this module passes these two kwargs explicitly,
# because fpdf2 2.8's implicit cursor positioning after multi_cell/cell is not
# reliable enough to leave on defaults.
_NEXT = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT}


class _Report(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(22, 101, 52)
        self.cell(0, 10, "BioSage - Environmental Intelligence Report", **_NEXT)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 5, datetime.now(timezone.utc).strftime("Generated %Y-%m-%d %H:%M UTC"), **_NEXT)
        self.set_draw_color(200, 200, 200)
        self.line(10, self.get_y() + 2, 200, self.get_y() + 2)
        self.ln(6)
        self.set_text_color(0, 0, 0)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def section_title(self, text: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(22, 101, 52)
        self.cell(0, 8, _clean(text), **_NEXT)
        self.set_text_color(0, 0, 0)
        self.set_font("Helvetica", "", 10)

    def body(self, text: str) -> None:
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 5.5, _clean(text), **_NEXT)
        self.ln(1)

    def bullet(self, text: str) -> None:
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 5.5, "- " + _clean(text), **_NEXT)

    def heading_line(self, text: str, size: float = 10.5, style: str = "B") -> None:
        self.set_font("Helvetica", style, size)
        self.multi_cell(0, 6, _clean(text), **_NEXT)

    def text_line(self, text: str, size: float = 10, style: str = "") -> None:
        self.set_font("Helvetica", style, size)
        self.multi_cell(0, 5.5, _clean(text), **_NEXT)


def build_pdf_report(payload: dict) -> bytes:
    """Render an AnalysisResponse (as a dict, e.g. `response.model_dump()`) to PDF bytes."""
    pdf = _Report()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # --- 1. Site summary -----------------------------------------------
    pdf.section_title("1. Site Summary")
    pdf.body(payload.get("site_summary") or "Not enough site information was provided.")

    health = payload.get("site_health") or {}
    if health:
        pdf.heading_line(f"Site Health Score: {health.get('score', '-')}/100", size=11)
        if health.get("major_risks"):
            pdf.text_line("Major Risks:")
            for risk in health["major_risks"]:
                pdf.bullet(risk)

    # --- 2. Diagnosis ----------------------------------------------------
    pdf.section_title("2. Diagnosis")
    pdf.body(payload.get("diagnosis") or "No diagnosis was produced.")

    # --- 3. Recommendations ----------------------------------------------
    pdf.section_title("3. Recommendations")
    recommendations = payload.get("recommendations") or []
    if not recommendations:
        pdf.body("No recommendation passed the evidence and eligibility checks for this site.")
    for index, rec in enumerate(recommendations, 1):
        pdf.heading_line(f"{index}. {rec['title']}")
        pdf.text_line(
            f"Confidence: {rec['confidence_label']} ({rec['confidence']:.0%})  |  "
            f"Time horizon: {rec['time_horizon']}",
            size=9, style="I",
        )
        pdf.text_line("What to do: " + rec["what_to_do"])
        pdf.text_line("Why it works: " + rec["why_it_works"])
        if rec.get("non_obvious_because"):
            pdf.text_line("Why this isn't the obvious answer: " + rec["non_obvious_because"])
        if rec.get("impacted_metrics"):
            metrics_line = ", ".join(
                f"{m['display_name'] or m['metric']} "
                f"({'+' if m['direction'] == 'increase' else '-'}"
                f"{m['magnitude_low']:g}-{m['magnitude_high']:g} {m['unit']})"
                for m in rec["impacted_metrics"]
            )
            pdf.text_line("Metrics affected: " + metrics_line)
        pdf.ln(2)

    # --- 4. Causal pathways ----------------------------------------------
    pdf.section_title("4. Causal Pathways")
    pathways = payload.get("causal_pathways") or []
    if not pathways:
        pdf.body("No pathway met the strength threshold for this site.")
    for pathway in pathways[:6]:
        pdf.bullet(f"{pathway['explanation']}  (strength {pathway['strength']:.3f})")

    # --- 5. Evidence sources -----------------------------------------------
    pdf.section_title("5. Evidence Sources")
    chunks = (payload.get("retrieval_trace") or {}).get("chunks") or []
    seen_docs: set[str] = set()
    for chunk in chunks:
        label = f"{chunk['publisher']} ({chunk['year']}) - {chunk['document_title']}"
        if label in seen_docs:
            continue
        seen_docs.add(label)
        pdf.bullet(label)
    if not seen_docs:
        pdf.body("No evidence sources were retrieved.")

    # --- 6. Eligibility analysis --------------------------------------------
    pdf.section_title("6. Eligibility Analysis")
    trace = payload.get("eligibility_trace") or []
    for report in trace[:15]:
        status = "ELIGIBLE" if report["eligible"] else "REJECTED"
        pdf.heading_line(f"[{status}] {report['name']}", size=9.5)
        pdf.text_line(report["summary"], size=9.5)
        pdf.ln(1)
    if not trace:
        pdf.body("Eligibility analysis was not computed for this run.")

    # --- 7. Confidence assessment --------------------------------------------
    pdf.section_title("7. Confidence Assessment")
    if recommendations:
        for rec in recommendations:
            pdf.bullet(
                f"{rec['title']}: {rec['confidence_label']} ({rec['confidence']:.0%}) - "
                f"based on evidence tier, effect confidence, context match and input certainty."
            )
    else:
        pdf.body("No recommendations to assess.")

    if payload.get("warnings"):
        pdf.section_title("Notes")
        for warning in payload["warnings"]:
            pdf.bullet(warning)

    return bytes(pdf.output())
