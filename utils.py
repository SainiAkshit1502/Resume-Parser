import re
import ast
import os
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ── NLTK Setup ────────────────────────────────────────────────────────────────
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Initialize NLTK components safely (may be empty if data unavailable)
try:
    STOP_WORDS = set(stopwords.words('english'))
except:
    STOP_WORDS = set()  # Fallback to empty set if NLTK data unavailable
    
LEMMATIZER = WordNetLemmatizer()

# ── Text Cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)   # keep only letters + spaces
    text = re.sub(r'\s+', ' ', text).strip()

    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()

    tokens = [
        LEMMATIZER.lemmatize(t)
        for t in tokens
        if t not in STOP_WORDS and len(t) > 2
    ]
    return ' '.join(tokens)


def parse_list_col(val) -> list:
    if isinstance(val, list):
        return val
    try:
        result = ast.literal_eval(str(val))
        return result if isinstance(result, list) else []
    except Exception:
        return []


def build_combined_text(row) -> str:
    parts = []

    # Career objective
    parts.append(clean_text(str(row.get('career_objective', '') or '')))

    # Skills list → join to string
    skills = parse_list_col(row.get('skills', []))
    flat_skills = []
    for s in skills:
        if isinstance(s, list):
            flat_skills.extend([str(x) for x in s if x and str(x) != 'None'])
        elif s and str(s) != 'None':
            flat_skills.append(str(s))
    parts.append(clean_text(' '.join(flat_skills)))

    # Responsibilities
    resps = parse_list_col(row.get('responsibilities', []))
    resp_text = ' '.join([
        ' '.join([str(r) for r in sublist]) if isinstance(sublist, list) else str(sublist)
        for sublist in resps if sublist
    ])
    parts.append(clean_text(resp_text))

    # Related skills in job
    rel = parse_list_col(row.get('related_skils_in_job', []))
    rel_text = ' '.join([
        ' '.join([str(r) for r in sublist]) if isinstance(sublist, list) else str(sublist)
        for sublist in rel if sublist
    ])
    parts.append(clean_text(rel_text))

    return ' '.join(p for p in parts if p).strip()


# ── PDF / DOCX Extraction ─────────────────────────────────────────────────────

def extract_text_from_pdf(path: str) -> str:
    """Extract text from a PDF file using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    except ImportError:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")


def extract_text_from_docx(path: str) -> str:
    """Extract text from a DOCX file using python-docx."""
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join(para.text for para in doc.paragraphs)
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")


def extract_resume_text(path: str) -> str:
    ext = os.path.splitext(path)[-1].lower()
    if ext == '.pdf':
        return extract_text_from_pdf(path)
    elif ext == '.docx':
        return extract_text_from_docx(path)
    elif ext == '.txt':
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, DOCX, or TXT.")


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_resume(resume_text: str, job_text: str, tfidf_model) -> float:
    clean_resume = clean_text(resume_text)
    clean_job    = clean_text(job_text)

    if not clean_resume or not clean_job:
        return 0.0

    vectors = tfidf_model.transform([clean_resume, clean_job])
    sim = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(float(sim) * 10, 2)


def score_against_centroid(resume_text: str, cluster_id: int,
                           tfidf_model, kmeans_model) -> float:
    clean_resume = clean_text(resume_text)
    if not clean_resume:
        return 0.0

    # Resume as a sparse TF-IDF vector
    resume_vec = tfidf_model.transform([clean_resume])

    # Cluster centroid as a dense array reshaped to (1, n_features)
    centroid = kmeans_model.cluster_centers_[cluster_id].reshape(1, -1)

    sim = cosine_similarity(resume_vec, centroid)[0][0]
    return round(float(sim) * 10, 2)


def get_top_domains(resume_text: str, tfidf_model, kmeans_model,
                    cluster_labels: dict, top_n: int = 5) -> list:
    clean_resume = clean_text(resume_text)
    if not clean_resume:
        return []

    # Resume vector (sparse) — shape (1, n_features)
    resume_vec = tfidf_model.transform([clean_resume])

    # All centroids at once — shape (n_clusters, n_features)
    all_centroids = kmeans_model.cluster_centers_  # dense numpy array

    # Cosine similarity of resume vs every centroid — shape (1, n_clusters)
    sims = cosine_similarity(resume_vec, all_centroids)[0]  # 1D array

    # Build ranked list
    ranked = []
    for cluster_id, sim in enumerate(sims):
        score = round(float(sim) * 10, 2)
        bar_filled = int(score)
        ranked.append({
            'rank'       : 0,           # filled in after sorting
            'cluster_id' : cluster_id,
            'domain'     : cluster_labels.get(cluster_id, f"Cluster {cluster_id}"),
            'score'      : score,
            'bar'        : 'X' * bar_filled + '-' * (10 - bar_filled)
        })

    # Sort descending by score
    ranked.sort(key=lambda x: x['score'], reverse=True)

    # Deduplicate by domain name, keeping the highest score (first occurrence)
    deduplicated = []
    seen_domains = set()
    for item in ranked:
        domain = item['domain']
        if domain not in seen_domains:
            seen_domains.add(domain)
            deduplicated.append(item)

    # Assign ranks
    for i, item in enumerate(deduplicated):
        item['rank'] = i + 1

    return deduplicated[:top_n]


def get_category(score: float, mode: str = 'jd') -> str:
    if mode == 'domain':
        if score >= 7.0:
            return "Strong Domain Profile"
        elif score >= 4.0:
            return "Average Domain Profile"
        else:
            return "Weak Domain Profile"
    else:
        if score >= 7.0:
            return "Highly Recommended"
        elif score >= 4.0:
            return "Review Manually"
        else:
            return "Not Recommended"

# ── Model I/O ─────────────────────────────────────────────────────────────────

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

def save_model(obj, filename: str):
    path = os.path.join(MODEL_DIR, filename)
    joblib.dump(obj, path)
    print(f"  Saved → {path}")

def load_model(filename: str):
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Run train.py first to generate the model files."
        )
    return joblib.load(path)
