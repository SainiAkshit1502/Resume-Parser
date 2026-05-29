import streamlit as st
import os
import tempfile
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from utils import (
    extract_resume_text,
    clean_text,
    score_resume,
    score_against_centroid,
    get_top_domains,
    get_category,
    load_model
)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Parser",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .main-header h1 { font-size: 2.5rem; font-weight: 700; margin: 0; }
    .main-header p  { font-size: 1rem; opacity: 0.8; margin-top: 0.5rem; }

    .score-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        color: white;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .score-card .score-num {
        font-size: 4rem;
        font-weight: 700;
        line-height: 1;
    }
    .score-card .score-label { font-size: 1rem; opacity: 0.9; margin-top: 0.5rem; }

    .verdict-high   { background: linear-gradient(135deg, #11998e, #38ef7d); }
    .verdict-mid    { background: linear-gradient(135deg, #f7971e, #ffd200); }
    .verdict-low    { background: linear-gradient(135deg, #cb2d3e, #ef473a); }

    .cluster-badge {
        display: inline-block;
        background: linear-gradient(135deg, #4776e6, #8e54e9);
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 500;
    }
    .info-box {
        background: rgba(71, 118, 230, 0.08);
        border-left: 4px solid #4776e6;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .step-num {
        background: #4776e6;
        color: white;
        border-radius: 50%;
        width: 28px;
        height: 28px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        font-size: 0.85rem;
        margin-right: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Models (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        tfidf          = load_model('tfidf_model.pkl')
        kmeans         = load_model('kmeans_model.pkl')
        cluster_labels = load_model('cluster_labels.pkl')
        return tfidf, kmeans, cluster_labels, None
    except FileNotFoundError as e:
        return None, None, None, str(e)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📄 AI Resume Parser & Scorer</h1>
    <p>Upload your resume · Paste a job description · Get an instant AI-powered match score</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ How It Works")
    st.markdown("""
    <div class="info-box">
        <span class="step-num">1</span> Upload your resume (PDF, DOCX, TXT)<br><br>
        <span class="step-num">2</span> Paste the job description<br><br>
        <span class="step-num">3</span> Click Analyse to get your score
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 📊 Score Guide")
    st.markdown("🟢 **7–10** → Strong / Highly Recommended")
    st.markdown("🟡 **4–6.9** → Average / Review Manually")
    st.markdown("🔴 **0–3.9** → Weak / Not Recommended")

    st.markdown("---")
    st.markdown("## 🔀 Two Modes")
    st.markdown("**With JD** → Match Score vs job description")
    st.markdown("**No JD** → Domain Strength vs domain average")

    st.markdown("---")
    st.markdown("## 🤖 Model Info")
    tfidf_loaded, kmeans_loaded, cl_loaded, err = load_models()
    if err:
        st.error(f"Models not loaded.\n\nRun `train.py` first!\n\n`{err}`")
    else:
        st.success("✅ Models loaded")
        st.markdown(f"- **TF-IDF** features: `{tfidf_loaded.max_features}`")
        st.markdown(f"- **KMeans** clusters: `{kmeans_loaded.n_clusters}`")

# ── Main Layout ───────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("### 📋 Your Resume")
    uploaded_file = st.file_uploader(
        "Upload resume file",
        type=['pdf', 'docx', 'txt'],
        help="Supported formats: PDF, DOCX, TXT"
    )

    resume_text_input = st.text_area(
        "Or paste resume text directly",
        height=180,
        placeholder="Paste your resume content here if you don't have a file...",
        key="resume_text"
    )

with col_right:
    st.markdown("### 💼 Job Description")

    jd_file = st.file_uploader(
        "Upload JD file (optional)",
        type=['pdf', 'docx', 'txt'],
        help="Upload a job description file, or paste text below",
        key="jd_file"
    )

    job_input = st.text_area(
        "Or paste the job description / required skills",
        height=200,
        placeholder="""Example:
We are looking for a Data Analyst with:
- Strong Python and SQL skills
- Experience with data visualization (Tableau / Power BI)
- Machine Learning knowledge
- Statistical analysis background""",
        key="job_desc"
    )

# ── Analyse Button ────────────────────────────────────────────────────────────
st.markdown("---")
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    analyse_clicked = st.button("🔍 Analyse & Score Resume", use_container_width=True, type="primary")

# ── Results ───────────────────────────────────────────────────────────────────
if analyse_clicked:
    tfidf, kmeans, cluster_labels, err = load_models()

    if err:
        st.error(f"⚠️ Models not found. Please run `train.py` first to train and save the models.")
        st.stop()

    # Get resume text
    resume_raw = ""
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(uploaded_file.name)[-1]
        ) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        try:
            resume_raw = extract_resume_text(tmp_path)
            st.success(f"✅ Extracted `{len(resume_raw):,}` characters from **{uploaded_file.name}**")
        except Exception as e:
            st.error(f"Could not read resume file: {e}")
            st.stop()
        finally:
            os.unlink(tmp_path)
    elif resume_text_input.strip():
        resume_raw = resume_text_input
    else:
        st.warning("⚠️ Please upload a resume file or paste resume text.")
        st.stop()

    # Get job description text — from file OR pasted text
    jd_raw = ""
    if jd_file is not None:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(jd_file.name)[-1]
        ) as tmp:
            tmp.write(jd_file.read())
            tmp_path = tmp.name
        try:
            jd_raw = extract_resume_text(tmp_path)
            st.success(f"✅ Extracted JD from **{jd_file.name}** — `{len(jd_raw):,}` characters")
        except Exception as e:
            st.error(f"Could not read JD file: {e}")
            st.stop()
        finally:
            os.unlink(tmp_path)
    elif job_input.strip():
        jd_raw = job_input
    # else: jd_raw stays "" -> Domain Strength mode will be used

    # ── Compute Score (two modes) ──────────────────────────────────────────────
    with st.spinner("Analysing your resume..."):
        cleaned_resume = clean_text(resume_raw)
        vec = tfidf.transform([cleaned_resume])
        cluster_id   = int(kmeans.predict(vec)[0])
        cluster_name = cluster_labels.get(cluster_id, f"Cluster {cluster_id}")

        if jd_raw.strip():
            # JD Match mode
            score    = score_resume(resume_raw, jd_raw, tfidf)
            category = get_category(score, mode='jd')
            mode     = 'jd'
            score_label    = "Match Score"
            score_sublabel = "vs Job Description"
            top_domains    = []
        else:
            # Domain Strength mode
            score    = score_against_centroid(resume_raw, cluster_id, tfidf, kmeans)
            category = get_category(score, mode='domain')
            mode     = 'domain'
            score_label    = "Domain Strength"
            score_sublabel = "vs Domain Average"
            # Rank across ALL clusters
            top_domains = get_top_domains(
                resume_raw, tfidf, kmeans, cluster_labels, top_n=5
            )

    # ── Display Results ────────────────────────────────────────────────────────
    st.markdown("---")

    # Mode banner
    if mode == 'jd':
        st.info("**Mode: JD Match** — Your resume is scored against the job description you provided.")
    else:
        st.info("**Mode: Domain Strength** — No JD provided. Your resume is scored against the average profile of your detected domain.")

    st.markdown("## 📊 Analysis Results")

    verdict_class = (
        "verdict-high" if score >= 7 else
        "verdict-mid"  if score >= 4 else
        "verdict-low"
    )

    r1, r2, r3 = st.columns(3)

    with r1:
        st.markdown(f"""
        <div class="score-card {verdict_class}">
            <div class="score-num">{score:.1f}</div>
            <div class="score-label">{score_label} / 10<br><small>{score_sublabel}</small></div>
        </div>
        """, unsafe_allow_html=True)

    with r2:
        st.metric("Verdict", category)
        st.metric("Detected Domain", cluster_name[:30])

    with r3:
        # Score bar chart
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        fig.patch.set_alpha(0)
        bar_color = '#38ef7d' if score >= 7 else '#ffd200' if score >= 4 else '#ef473a'
        ax.barh([score_label], [score], color=bar_color, height=0.4)
        ax.barh([score_label], [10 - score], left=[score], color='#2d2d2d', height=0.4)
        ax.set_xlim(0, 10)
        ax.set_xlabel('Score (0-10)', fontsize=9, color='white')
        ax.tick_params(colors='white')
        ax.axvline(x=7, color='green',  linestyle='--', alpha=0.5, linewidth=1)
        ax.axvline(x=4, color='orange', linestyle='--', alpha=0.5, linewidth=1)
        ax.set_facecolor('none')
        ax.spines['left'].set_color('white')
        ax.spines['bottom'].set_color('white')
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    if mode == 'domain' and top_domains:
        st.markdown("---")
        st.markdown("### 🗺️ Top Matching Career Domains")
        st.markdown(
            "Your resume contains skills and keywords that match multiple potential domains. "
            "Here is how your profile matches up across the top 5 possibilities:"
        )
        d_col1, d_col2 = st.columns([1.3, 1.7], gap="large")
        with d_col1:
            st.markdown("<br>", unsafe_allow_html=True)
            for d in top_domains:
                is_primary = " 🌟 **(Primary)**" if d['cluster_id'] == cluster_id else ""
                st.markdown(f"**{d['domain']}**{is_primary}")
                st.progress(min(float(d['score']) / 10.0, 1.0))
                st.write(f"Strength Score: **{d['score']:.1f} / 10**")
                st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)
        with d_col2:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            fig.patch.set_alpha(0)
            
            domains_list = [d['domain'] for d in top_domains][::-1]
            scores_list = [d['score'] for d in top_domains][::-1]
            
            # Highlight primary domain with deep blue, others with royal purple
            bar_colors = ['#1f77b4' if d['cluster_id'] == cluster_id else '#9b5de5' for d in top_domains][::-1]
            
            bars = ax.barh(domains_list, scores_list, color=bar_colors, height=0.5)
            ax.set_xlim(0, 10)
            ax.set_xlabel('Domain Fit Strength (0-10)', fontsize=10, fontweight='semibold', color='white')
            ax.set_facecolor('none')
            ax.spines[['top', 'right', 'bottom', 'left']].set_visible(False)
            ax.tick_params(axis='y', labelsize=10, length=0, colors='white')
            ax.tick_params(axis='x', labelsize=9, colors='white')
            
            for bar in bars:
                width = bar.get_width()
                ax.text(width + 0.15, bar.get_y() + bar.get_height()/2, f'{width:.1f}/10', 
                        va='center', ha='left', fontsize=9, fontweight='bold', color='white')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    # ── Tips ──────────────────────────────────────────────────────────────────
    st.markdown("---")
    if mode == 'domain':
        if score >= 7.0:
            st.success(
                "**Strong Domain Profile!** Your resume is well-aligned with your field. "
                "Add a job description above to get a specific match score for a role."
            )
        elif score >= 4.0:
            st.warning(
                "**Average Domain Profile.** Strengthen domain-specific skills and keywords "
                "to stand out in your field. Try adding a JD for a targeted score."
            )
        else:
            st.error(
                "**Weak Domain Profile.** Your resume may need more relevant skills "
                "and experience for this domain. Consider upskilling or reorienting your resume."
            )
    else:
        if score >= 7.0:
            st.success(
                "**Strong match!** Your resume aligns well with this role. "
                "Tailor your objective statement to mirror exact keywords from the job description."
            )
        elif score >= 4.0:
            st.warning(
                "**Moderate match.** Consider adding more domain-specific skills and keywords "
                "from the job description to strengthen your application."
            )
        else:
            st.error(
                "**Low match.** Your current skill set may not align well with this role. "
                "Consider upskilling in the key areas mentioned, or apply for roles that better match your background."
            )

    with st.expander("🔍 View Extracted Resume Text (first 500 chars)"):
        st.text(resume_raw[:500] + ("..." if len(resume_raw) > 500 else ""))

    if jd_raw.strip():
        with st.expander("📋 View Job Description Used (first 500 chars)"):
            st.text(jd_raw[:500] + ("..." if len(jd_raw) > 500 else ""))

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; opacity:0.5; font-size:0.8rem;'>"
    "AI Resume Parser · Built with Python, NLTK, scikit-learn & Streamlit"
    "</div>",
    unsafe_allow_html=True
)
