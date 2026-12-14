import io
import os
import re
import hashlib
import json
from datetime import datetime

import fitz
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

from analysis import extract_features, improve_sentences


st.set_page_config(
    page_title="TextQual AI",
    page_icon=":material/auto_stories:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');
        :root { --navy:#0b1f3a; --blue:#2f80ed; --cyan:#21c8b7; --ink:#172033; --muted:#6b7280; --surface:#ffffff; --line:#e8edf4; }
        html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
        .stApp { background:linear-gradient(135deg,#f7f9fc 0%,#eef4fb 100%); }
        [data-testid="stSidebar"] { background:#0d2039; border-right:1px solid rgba(255,255,255,.08); }
        [data-testid="stSidebar"] * { color:#eef4ff; }
        [data-testid="stSidebar"] .stButton button { color:#fff; border:1px solid rgba(255,255,255,.14); background:rgba(255,255,255,.06); }
        [data-testid="stSidebar"] .stButton button:hover { background:rgba(47,128,237,.28); border-color:#4d91f1; }
        [data-testid="stSidebar"] {
            min-width: 272px;
            max-width: 272px;
            background: linear-gradient(180deg,#102744 0%,#0b1f38 100%);
            border-right: 1px solid rgba(255,255,255,.08);
        }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.65rem;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(255,255,255,.09);
            margin: 18px 0;
        }
        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 7px;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            min-height: 48px;
            border-radius: 12px;
            margin: 0;
            padding: 10px 12px;
            border: 1px solid transparent;
            background: transparent;
            transition: all .18s ease;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(255,255,255,.055);
            border-color: rgba(255,255,255,.07);
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(90deg,rgba(47,128,237,.34),rgba(47,128,237,.12));
            border-color: rgba(91,155,246,.28);
            box-shadow: inset 3px 0 0 #5e9cf3;
        }
        [data-testid="stSidebar"] [data-baseweb="radio"] {
            margin-right: 10px;
        }
        .hero { padding:34px 38px 28px; border-radius:22px; background:linear-gradient(120deg,#10294e 0%,#164a82 62%,#1b8aa6 100%); color:white; margin-bottom:18px; position:relative; overflow:hidden; box-shadow:0 16px 40px rgba(17,48,87,.16); }
        .hero:after { content:""; position:absolute; width:280px; height:280px; border-radius:50%; right:-100px; top:-145px; background:rgba(255,255,255,.07); }
        .hero h1 { font-family:'Manrope',sans-serif; font-size:38px; margin:0 0 6px; letter-spacing:-1.2px; }
        .hero p { margin:0; color:#dbeaff; font-size:15px; }
        .section-title { font-family:'Manrope',sans-serif; font-size:20px; font-weight:800; color:#10294e; margin:4px 0 14px; }
        .metric-card { background:white; border:1px solid var(--line); border-radius:16px; padding:18px; min-height:116px; box-shadow:0 6px 22px rgba(22,48,82,.05); }
        .metric-card .label { color:var(--muted); font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.7px; }
        .metric-card .value { color:#10294e; font-family:'Manrope',sans-serif; font-size:29px; font-weight:800; margin-top:6px; }
        .metric-card .sub { color:#7a8495; font-size:12px; margin-top:2px; }
        .score-ring { background:white; border:1px solid var(--line); border-radius:18px; padding:16px; }
        .issue-card { background:white; border:1px solid var(--line); border-left:4px solid #f6a33a; border-radius:12px; padding:14px 16px; margin-bottom:10px; }
        .issue-card strong { color:#10294e; }
        .success-card { background:#ecfbf7; border:1px solid #bdebdc; border-radius:12px; padding:14px 16px; }
        .stTabs [data-baseweb="tab-list"] { gap:8px; }
        .stTabs [data-baseweb="tab"] { background:white; border:1px solid var(--line); border-radius:10px 10px 0 0; padding:9px 16px; }
        .stTabs [aria-selected="true"] { background:#10294e; color:white; border-color:#10294e; }
        textarea { border-radius:12px !important; }
        [data-testid="stFileUploader"] section { background:white; border-radius:14px; border:1px dashed #b8c4d4; }
        div[data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:14px; padding:14px; }
        .engine-chip { display:inline-block; margin:4px 5px 0 0; padding:7px 10px; border-radius:999px; background:#eef4fb; color:#315a84; font-size:12px; font-weight:700; }
        .insight-panel { background:white; border:1px solid var(--line); border-radius:16px; padding:18px; height:100%; }
        .brand-mark {
            width:44px;height:44px;border-radius:13px;
            display:flex;align-items:center;justify-content:center;
            background:linear-gradient(135deg,#6aa6ff,#3f7ed8);
            color:white;font-family:'Manrope',sans-serif;font-size:20px;font-weight:800;
            box-shadow:0 9px 24px rgba(47,128,237,.28);
        }
        .brand-row { display:flex;align-items:center;gap:12px;margin:4px 0 2px; }
        .brand-name { font-family:'Manrope',sans-serif;font-size:20px;font-weight:800;color:#fff;line-height:1.05; }
        .brand-sub { color:#91a5bf;font-size:11px;margin-top:5px;letter-spacing:.2px; }
        .sidebar-caption { color:#91a5bf!important;font-size:11px;letter-spacing:.4px;text-transform:uppercase;font-weight:700;margin:10px 0 6px; }
        .workspace-status {
            position:absolute;bottom:18px;left:18px;right:18px;
            border:1px solid rgba(255,255,255,.07);border-radius:12px;
            padding:10px 12px;background:rgba(255,255,255,.035);
        }
        .workspace-status strong { color:#dce8f7!important;font-size:12px; }
        .workspace-status span { color:#91a5bf!important;font-size:11px;display:block;margin-top:3px; }
        [data-testid="stHeader"] { background:transparent; }
        [data-testid="stToolbar"] { right:16px; }
        [data-testid="stMainBlockContainer"] { max-width: 1180px;padding-top:1.8rem;padding-bottom:3rem; }
        /* Keep the writing workspace readable in every browser/theme */
        [data-testid="stAppViewContainer"] { color:#172033; }
        [data-testid="stMainBlockContainer"] { color:#172033; }
        [data-testid="stTextArea"] textarea,
        [data-testid="stTextInput"] input {
            background:#ffffff!important;
            color:#172033!important;
            -webkit-text-fill-color:#172033!important;
            caret-color:#2f80ed!important;
            border:1px solid #dce5f0!important;
        }
        [data-testid="stTextArea"] textarea::placeholder,
        [data-testid="stTextInput"] input::placeholder {
            color:#8a97a8!important;
            -webkit-text-fill-color:#8a97a8!important;
            opacity:1!important;
        }
        [data-testid="stTextArea"] textarea:focus,
        [data-testid="stTextInput"] input:focus {
            border-color:#8aaddd!important;
            box-shadow:0 0 0 3px rgba(47,128,237,.10)!important;
        }
        [data-testid="stMetric"] {
            background:#f8fafc!important;
            border:1px solid #e3eaf2!important;
            border-radius:13px!important;
            min-height:112px;
            box-shadow:none;
        }
        [data-testid="stMetricLabel"] {
            color:#667085!important;
            font-size:13px!important;
            font-weight:700!important;
        }
        [data-testid="stMetricValue"] {
            color:#10294e!important;
            font-family:'Manrope',sans-serif!important;
            font-size:31px!important;
            font-weight:800!important;
            -webkit-text-fill-color:#10294e!important;
        }
        [data-testid="stMetricDelta"] { color:#667085!important; }
        [data-testid="stFileUploader"] section {
            background:#ffffff!important;
            border:1.5px dashed #bac8da!important;
            color:#172033!important;
        }
        [data-testid="stFileUploader"] section * {
            color:#172033!important;
        }
        [data-testid="stFileUploader"] button {
            background:#ffffff!important;
            color:#234c7a!important;
            border:1px solid #dce5f0!important;
        }
        [data-testid="stAlert"] { color:#172033!important; }
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
            color:#172033!important;
        }
        [data-testid="stFileUploaderFile"] {
            background:#10294e!important;
            border:1px solid #234b78!important;
            border-radius:10px!important;
        }
        [data-testid="stFileUploaderFile"] * {
            color:#f3f7fc!important;
            -webkit-text-fill-color:#f3f7fc!important;
        }
        [data-testid="stFileUploaderDeleteBtn"] {
            color:#cbd8e8!important;
            -webkit-text-fill-color:#cbd8e8!important;
        }
        [data-testid="stNotification"] {
            background:#eaf7f2!important;
            color:#176b52!important;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] span {
            color:inherit;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


load_css()


def extract_document(upload) -> str:
    name = upload.name.lower()
    data = upload.getvalue()
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="replace")
    if name.endswith(".docx"):
        document = Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)
    if name.endswith(".pdf"):
        document = fitz.open(stream=data, filetype="pdf")
        return "\n".join(page.get_text() for page in document)
    return ""


def readability_label(score: float) -> str:
    if score >= 90:
        return "Very easy"
    if score >= 80:
        return "Easy"
    if score >= 70:
        return "Fairly easy"
    if score >= 60:
        return "Standard"
    if score >= 50:
        return "Fairly difficult"
    if score >= 30:
        return "Difficult"
    return "Very difficult"


def gauge(title: str, value: float, color: str = "#2f80ed"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "", "font": {"size": 34, "color": "#10294e"}},
        title={"text": title, "font": {"size": 14, "color": "#617086"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#ccd6e3"},
            "bar": {"color": color},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "#f1f5f9"},
                {"range": [50, 75], "color": "#e8f1ff"},
                {"range": [75, 100], "color": "#e2f7f2"},
            ],
        },
    ))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=55, b=20), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def make_recommendations(result: dict) -> list[str]:
    recommendations = []
    scores = result["scores"]
    if scores["Semantic Relevance"] < 65:
        recommendations.append("Clarify the central topic and remove sentences that do not support it.")
    if scores["Readability"] < 60:
        recommendations.append("Shorten complex sentences and replace difficult words with clearer alternatives.")
    if scores["Grammar"] < 85:
        recommendations.append("Resolve grammar and punctuation findings in the detailed issue table.")
    if scores["Coherence"] < 65:
        recommendations.append("Use transition words and arrange ideas from general context to specific details.")
    if scores["Vocabulary"] < 65:
        recommendations.append("Increase precise vocabulary variety while avoiding unnecessary repetition.")
    if not recommendations:
        recommendations.append("Your writing is strong across the measured dimensions. Use targeted proofreading for final polish.")
    return recommendations


def build_pdf(result: dict, text: str) -> bytes:
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    document = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=42, leftMargin=42, topMargin=42, bottomMargin=42)
    story = [
        Paragraph("TextQual AI - Evaluation Report", styles["Title"]),
        Paragraph(f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph(f"<b>Overall quality score:</b> {result['overall_score']} / 100", styles["Heading2"]),
        Paragraph(f"<b>GMM quality profile:</b> {result['quality_level']}", styles["Heading2"]),
        Spacer(1, 8),
    ]
    rows = [["Dimension", "Score"]]
    rows += [[name, f"{score:.1f}"] for name, score in result["scores"].items()]
    story.append(Table(rows, colWidths=[3.5 * inch, 1.2 * inch]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Recommendations", styles["Heading2"]))
    for item in make_recommendations(result):
        story.append(Paragraph("• " + item, styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Source Preview", styles["Heading2"]))
    story.append(Paragraph(re.sub(r"<[^>]+>", "", text[:3500]).replace("\n", "<br/>"), styles["Normal"]))
    document.build(story)
    return buffer.getvalue()


with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">TQ</div>
          <div>
            <div class="brand-name">TextQual AI</div>
            <div class="brand-sub">Writing Intelligence</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown('<div class="sidebar-caption">Workspace</div>', unsafe_allow_html=True)
    page = st.radio(
        "Workspace",
        ["Text Assessment", "Submission History", "Model Status"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown('<div class="sidebar-caption">Analysis engines</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style="color:#aebed2;font-size:12px;line-height:1.9">
          <div>● SBERT semantics</div>
          <div>● TextStat readability</div>
          <div>● LanguageTool grammar</div>
          <div>● Gaussian clustering</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if "history" not in st.session_state:
    st.session_state.history = []
if "result" not in st.session_state:
    st.session_state.result = None
if "source_text" not in st.session_state:
    st.session_state.source_text = ""


if page == "Text Assessment":
    st.markdown(
        """
        <div class="hero">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:20px">
            <div>
              <div style="font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:1.2px;color:#9bd3ff;margin-bottom:8px">Research workspace</div>
              <h1>Text Quality Intelligence</h1>
              <p>Assess meaning, readability, grammar, coherence and vocabulary in real time.</p>
            </div>
            <div style="border:1px solid rgba(255,255,255,.13);background:rgba(255,255,255,.08);border-radius:999px;padding:8px 12px;font-size:12px;color:#dfeeff;white-space:nowrap">
              ● Engine ready
            </div>
          </div>
        </div>
        <div style="margin:-8px 0 18px">
          <span class="engine-chip">SBERT semantic analysis</span>
          <span class="engine-chip">LanguageTool grammar</span>
          <span class="engine-chip">Gaussian Mixture grouping</span>
          <span class="engine-chip">FLAN-T5 revisions</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Writing input</div>', unsafe_allow_html=True)
            source = st.text_area(
                "Source text",
                value=st.session_state.source_text,
                height=280,
                placeholder="Paste or type the text you want to evaluate...",
                label_visibility="collapsed",
            )
            uploaded = st.file_uploader(
                "Upload document",
                type=["txt", "docx", "pdf"],
                help="Supported: TXT, DOCX and PDF",
            )
            if uploaded:
                extracted = extract_document(uploaded)
                if extracted:
                    source = extracted
                    st.session_state.source_text = extracted
                    st.success(f"Loaded {uploaded.name}")
            c1, c2, c3, c4 = st.columns(4)
            words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", source)
            c1.metric("Words", len(words))
            c2.metric("Characters", len(source))
            c3.metric("Sentences", len(re.split(r"[.!?]+(?:\s|$)", source.strip())) if source.strip() else 0)
            c4.metric("Read time", f"{max(1, round(len(words) / 200))} min")

    with right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Evaluation setup</div>', unsafe_allow_html=True)
            reference = st.text_area(
                "Reference text (optional)",
                height=155,
                placeholder="Add reference/assignment content for semantic relevance...",
            )
            assignment = st.text_input("Assignment title", placeholder="e.g. Literature review")
            instructions = st.text_input("Custom evaluation note", placeholder="Optional focus or rubric")
            use_flan = st.toggle("Generate revisions with FLAN-T5", value=False)
            live_preview = st.toggle("Live preview", value=False, help="Recalculate as text changes")
            st.caption("T5 is downloaded only when enabled and available.")
            analyze, clear = st.columns([1.25, 0.75])
            run = analyze.button("Analyze text", type="primary", width="stretch")
            reset = clear.button("Reset", width="stretch")
            if reset:
                st.session_state.source_text = ""
                st.session_state.result = None
                st.rerun()

    auto_signature = f"{hashlib.sha256((source + (reference.strip() if 'reference' in locals() else '')).encode()).hexdigest()}" if live_preview else ""
    should_auto_run = live_preview and len(source.strip()) >= 40 and st.session_state.get("last_auto_signature") != auto_signature

    if run or should_auto_run:
        if len(source.strip()) < 40:
            st.warning("Please enter at least 40 characters for a meaningful evaluation.")
        else:
            with st.spinner("Extracting features and running quality analysis..."):
                result = extract_features(source, reference.strip() or None)
                weak_text = [item["sentence"] for item in result["issue_sentences"]]
                revisions = improve_sentences(source, weak_text, use_model=use_flan)
                result["revisions"] = revisions
                improved_text = source
                for revision in revisions:
                    improved_text = improved_text.replace(
                        revision["original"],
                        revision["improved"],
                        1,
                    )
                result["improved_text"] = improved_text
                st.session_state.result = result
                st.session_state.source_text = source
                if live_preview:
                    st.session_state.last_auto_signature = auto_signature
                st.session_state.history.append({
                    "title": assignment or "Untitled submission",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "score": result["overall_score"],
                    "level": result["quality_level"],
                    "text": source,
                    "result": result,
                })
            st.success("Analysis complete.")
            st.rerun()

    result = st.session_state.result
    if result:
        st.divider()
        st.markdown('<div class="section-title">Evaluation overview</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        cards = [
            ("Overall quality", f"{result['overall_score']:.1f}", "/ 100", m1),
            (
                "GMM quality profile",
                result["quality_level"],
                f"Cluster assignment · {result['gmm']['assignment_probability']:.0%}",
                m2,
            ),
            ("Grammar findings", str(result["grammar"]["error_count"]), result["grammar"]["engine"], m3),
            ("Difficult words", str(len(result["difficult_words"])), "Review recommended", m4),
        ]
        for label, value, sub, col in cards:
            with col:
                st.markdown(
                    f'<div class="metric-card"><div class="label">{label}</div>'
                    f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                    unsafe_allow_html=True,
                )

        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
            ["Quality profile", "Semantic", "Readability", "Grammar", "Revisions", "Research insights"]
        )

        with tab1:
            c1, c2 = st.columns([1.25, 1], gap="large")
            with c1:
                names = list(result["scores"].keys())
                values = list(result["scores"].values())
                fig = go.Figure(go.Bar(
                    x=values,
                    y=names,
                    orientation="h",
                    text=[f"{v:.1f}" for v in values],
                    textposition="outside",
                    marker=dict(color=["#2f80ed", "#21c8b7", "#7164e8", "#f59e42", "#ef6577"]),
                ))
                fig.update_layout(
                    height=360,
                    xaxis=dict(range=[0, 100], title="Score"),
                    margin=dict(l=10, r=30, t=20, b=35),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="white",
                )
                st.plotly_chart(fig, width="stretch", alt="Quality profile scores across semantic relevance, readability, grammar, coherence, and vocabulary")
            with c2:
                st.markdown("**Personalized recommendations**")
                for recommendation in make_recommendations(result):
                    st.markdown(
                        f'<div class="issue-card"><strong>Recommendation</strong><br>{recommendation}</div>',
                        unsafe_allow_html=True,
                    )

        with tab2:
            c1, c2 = st.columns([1, 1.25])
            with c1:
                st.plotly_chart(gauge("Semantic / coherence", result["semantic_score"] * 100, "#7164e8"), width="stretch", alt="Semantic coherence score")
                st.caption(f"Method: {result['semantic_method']}")
                if reference.strip() == "":
                    st.info("No reference text was supplied. The system evaluated sentence-to-sentence coherence rather than reference relevance.")
            with c2:
                if result["sentence_similarity"]:
                    df = pd.DataFrame(result["sentence_similarity"])
                    df["Similarity"] = (df["score"] * 100).round(1)
                    fig = go.Figure(go.Scatter(
                        x=list(range(1, len(df) + 1)),
                        y=df["Similarity"],
                        mode="lines+markers",
                        line=dict(color="#7164e8", width=3),
                        marker=dict(size=9),
                        text=df["sentence"],
                        hovertemplate="Sentence %{x}<br>Similarity %{y:.1f}<extra></extra>",
                    ))
                    fig.update_layout(height=330, yaxis=dict(range=[0, 100], title="Similarity (%)"), xaxis=dict(title="Sentence position"), margin=dict(l=20, r=20, t=20, b=40))
                    st.plotly_chart(fig, width="stretch", alt="Sentence-level similarity across the submitted text")
                st.caption("Low sentence-level scores indicate possible drift or unrelated content.")

        with tab3:
            c1, c2 = st.columns([1, 1.4])
            with c1:
                st.plotly_chart(gauge("Readability", result["readability_score"] * 100, "#21c8b7"), width="stretch", alt="Overall readability score")
            with c2:
                metrics = {
                    "Flesch Reading Ease": result["readability"],
                    "Flesch-Kincaid Grade": result["grade_level"],
                    "Average sentence length": result["average_sentence_length"],
                    "Average word length": result["average_word_length"],
                    "Vocabulary TTR": result["ttr"],
                }
                for name, value in metrics.items():
                    st.metric(name, value)
                st.caption(f"Reading ease interpretation: {readability_label(result['readability'])}")
            if result["difficult_words"]:
                st.markdown("**Difficult words identified**")
                st.write(", ".join(result["difficult_words"]))

        with tab4:
            c1, c2 = st.columns([1, 2])
            with c1:
                st.plotly_chart(gauge("Grammar accuracy", result["grammar_score"] * 100, "#ef6577"), width="stretch", alt="Grammar accuracy score")
            with c2:
                matches = result["grammar"]["matches"]
                if matches:
                    rows = [{
                        "Issue": m["message"],
                        "Category": m["category"],
                        "Suggestions": ", ".join(m["replacements"]) if m["replacements"] else "—",
                    } for m in matches[:50]]
                    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Grammar findings and replacement suggestions")
                    if len(st.session_state.history) >= 2:
                        recent = st.session_state.history[-5:]
                        fig = go.Figure(go.Scatter(
                            x=[item["timestamp"] for item in recent],
                            y=[item["score"] for item in recent],
                            mode="lines+markers",
                            line=dict(color="#2f80ed", width=3),
                            marker=dict(size=9),
                        ))
                        fig.update_layout(
                            height=300,
                            yaxis=dict(range=[0, 100], title="Overall score"),
                            margin=dict(l=20, r=20, t=20, b=40),
                        )
                        st.plotly_chart(fig, width="stretch", alt="Recent submission quality scores")
                else:
                    st.markdown(
                        '<div class="success-card"><strong>No grammar findings detected</strong><br>This run found no issues using the configured engine.</div>',
                        unsafe_allow_html=True,
                    )

            if result["issue_sentences"]:
                st.markdown("**Sentence-level review**")
                for issue in result["issue_sentences"][:20]:
                    st.markdown(
                        f'<div class="issue-card"><strong>Sentence {issue["index"] + 1}</strong>'
                        f'<br>{issue["sentence"]}<br><span style="color:#d9841f">'
                        f'{" • ".join(issue["issues"])}</span></div>',
                        unsafe_allow_html=True,
                    )

        with tab5:
            revisions = result.get("revisions", [])
            st.markdown("**Improved text**")
            improved_text = result.get("improved_text", st.session_state.source_text)
            st.text_area(
                "Copy improved text",
                value=improved_text,
                height=220,
                key="improved_text_copy",
                label_visibility="collapsed",
            )
            st.download_button(
                "Download improved text",
                data=improved_text.encode("utf-8"),
                file_name="textqual_improved_text.txt",
                mime="text/plain",
                use_container_width=True,
            )
            if revisions:
                for revision in revisions:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Original**")
                        st.markdown(
                            f'<div class="issue-card">{revision["original"]}</div>',
                            unsafe_allow_html=True,
                        )
                    with c2:
                        st.markdown(f"**Improved · {revision['engine']}**")
                        st.markdown(
                            f'<div class="success-card">{revision["improved"]}</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.info("No weak sentences were identified by the current analysis thresholds.")
            if st.button("Download evaluation report", type="primary"):
                pdf = build_pdf(result, st.session_state.source_text)
                st.download_button(
                    "Save PDF report",
                    data=pdf,
                    file_name="textqual_evaluation_report.pdf",
                    mime="application/pdf",
                )

            export_json = json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8")
            export_csv = pd.DataFrame([result["scores"]]).to_csv(index=False).encode("utf-8")
            c1, c2 = st.columns(2)
            c1.download_button(
                "Export JSON",
                data=export_json,
                file_name="textqual_result.json",
                mime="application/json",
                width="stretch",
            )
            c2.download_button(
                "Export CSV",
                data=export_csv,
                file_name="textqual_scores.csv",
                mime="text/csv",
                width="stretch",
            )

        with tab6:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="insight-panel"><strong>Key terms</strong>', unsafe_allow_html=True)
                for term in result.get("key_terms", []):
                    st.markdown(f"<span class='engine-chip'>{term}</span>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="insight-panel"><strong>Missing concepts</strong>', unsafe_allow_html=True)
                missing = result.get("missing_concepts", [])
                st.write(", ".join(missing) if missing else "No reference concepts identified.")
                st.markdown("</div>", unsafe_allow_html=True)
            with c3:
                st.markdown('<div class="insight-panel"><strong>Repeated phrases</strong>', unsafe_allow_html=True)
                repeated = result.get("repeated_phrases", [])
                st.write(", ".join(repeated) if repeated else "No repeated phrases detected.")
                st.markdown("</div>", unsafe_allow_html=True)
            st.divider()
            profile = result.get("content_profile", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Meaningfulness", f"{profile.get('meaningfulness', 0) * 100:.1f}%")
            c2.metric("Nonsense probability", f"{profile.get('nonsense_probability', 0) * 100:.1f}%")
            c3.metric("GMM quality profile", result["quality_level"])


elif page == "Submission History":
    st.markdown('<div class="section-title">Submission history</div>', unsafe_allow_html=True)
    if not st.session_state.history:
        st.info("No submissions yet. Analyze text to begin a local session history.")
    else:
        rows = [{
            "Title": item["title"],
            "Timestamp": item["timestamp"],
            "Score": item["score"],
            "GMM Profile": item["level"],
        } for item in st.session_state.history]
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Submission history with scores and quality profiles")
        titles = [item["title"] for item in st.session_state.history]
        selected = st.selectbox("Open submission", titles)
        item = next((x for x in st.session_state.history if x["title"] == selected), None)
        if item:
            if st.button("Load selected submission"):
                st.session_state.result = item["result"]
                st.session_state.source_text = item["text"]
                st.rerun()


else:
    st.markdown('<div class="section-title">Model and system status</div>', unsafe_allow_html=True)
    status = [
        ("Sentence Transformers", "all-MiniLM-L6-v2 (lazy-loaded)", "Semantic embeddings"),
        ("TextStat", "Installed", "Readability formulas"),
        ("LanguageTool", "Python engine / local fallback", "Grammar analysis"),
        ("Scikit-learn GMM", "3 Gaussian components", "Prototype-calibrated quality profile grouping"),
        ("FLAN-T5", "flan-t5-small (optional)", "Sentence revision"),
    ]
    st.dataframe(
        pd.DataFrame(status, columns=["Component", "Configuration", "Purpose"]),
        hide_index=True,
        alt="Configured analysis components and their purposes",
    )
    st.caption("GMM clusters use transparent calibration prototypes, not a labeled research dataset. Validate/retrain on an annotated writing-quality corpus before presenting results as research findings.")
    st.warning("First use of SBERT or FLAN-T5 may download model files. All analysis results are derived from the current input; no fabricated accuracy statistics are displayed.")
