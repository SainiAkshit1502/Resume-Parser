# 📄 AI Resume Parser & Scorer

A mini ML project that analyzes resumes, clusters them by domain, and scores them against job descriptions using TF-IDF + KMeans.

---

## 🎯 Features

- **Parse** resume text from PDF, DOCX, or TXT files
- **Score** resumes against job descriptions (0-10 scale)
- **Cluster** resumes into 10 domains (ML/AI, Web Dev, Finance, etc.)
- **Classify** resume domain automatically using pre-trained models

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Web App

```bash
streamlit run app.py
```

Open your browser → `http://localhost:8501`

Upload your resume, paste a job description, and get your score instantly!

---

## 💻 Command Line (Alternative)

If you prefer terminal:

```bash
# Parse your resume
python parse_resume.py your_resume.pdf

# Score it against a job description
python predict.py your_resume.pdf "We are looking for a Python developer with ML skills..."

# Or interactive mode
python predict.py
```

Supports: `.pdf`, `.docx`, `.txt`

---

## 📊 How It Works

1. **Extract** text from resume file
2. **Clean** text using NLTK (tokenization, stopwords, lemmatization)
3. **Vectorize** using pre-trained TF-IDF model (500 features)
4. **Cluster** resume domain using pre-trained KMeans model
5. **Score** resume vs job description using cosine similarity

**Score Scale:**
- 🟢 **7–10** → Strong match
- 🟡 **4–7** → Partial match  
- 🔴 **0–4** → Low match

---

## 🛠️ Tech Stack

- **Vectorization:** TF-IDF (scikit-learn)
- **Clustering:** KMeans (scikit-learn)
- **Text Processing:** NLTK
- **Web UI:** Streamlit
- **Data:** Pandas, NumPy

---

## 📁 Project Files

```
├── app.py                 # Web UI (Streamlit)
├── parse_resume.py        # Extract resume text
├── predict.py             # Score resume vs JD
├── preprocess.py          # (Training script)
├── train.py               # (Training script)
├── evaluate.py            # Evaluate clusters
│
├── tfidf_model.pkl        # Saved vectorizer ✅
├── kmeans_model.pkl       # Saved clustering model ✅
├── cluster_labels.pkl     # Domain labels ✅
│
└── requirements.txt       # Dependencies
```

---

## 🚀 Next Steps

- Deploy web app on Streamlit Cloud
- Use BERT embeddings for better semantic matching
- Add resume section detection (Skills, Experience, Education)
