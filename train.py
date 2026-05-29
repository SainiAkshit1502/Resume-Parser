
import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder

from utils import save_model

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_FILE   = 'processed_resumes.csv'
OUTPUT_FILE  = 'clustered_resumes.csv'
N_CLUSTERS   = 10       # number of domain clusters
MAX_FEATURES = 500      # TF-IDF vocabulary size
RANDOM_STATE = 42


def main():
    print("=" * 60)
    print("  STEP 2 — Training TF-IDF + KMeans Model")
    print("=" * 60)

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\n[1/5] Loading {INPUT_FILE} ...")
    df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig')
    df = df.dropna(subset=['combined_text'])
    df = df[df['combined_text'].str.strip() != ''].reset_index(drop=True)
    print(f"      Loaded : {len(df):,} clean rows")

    # ── TF-IDF ───────────────────────────────────────────────────────────────
    print(f"\n[2/5] Fitting TF-IDF Vectorizer ...")
    print(f"      max_features={MAX_FEATURES}, ngram_range=(1,2), min_df=2")
    tfidf = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True      # apply log normalization to term frequencies
    )
    X = tfidf.fit_transform(df['combined_text'])
    print(f"      Matrix shape : {X.shape}")

    # Save TF-IDF model
    save_model(tfidf, 'tfidf_model.pkl')

    # ── KMeans ───────────────────────────────────────────────────────────────
    print(f"\n[3/5] Fitting KMeans (K={N_CLUSTERS}) ...")
    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=15,
        max_iter=300
    )
    df['cluster'] = kmeans.fit_predict(X)
    print(f"      Cluster distribution:")
    for c, cnt in sorted(df['cluster'].value_counts().items()):
        print(f"        Cluster {c:2d} → {cnt:4d} resumes")

    # Save KMeans model
    save_model(kmeans, 'kmeans_model.pkl')

    # ── Cluster Label Interpretation ──────────────────────────────────────────
    print(f"\n[4/5] Interpreting clusters ...")
    terms = tfidf.get_feature_names_out()
    cluster_labels = {}
    
    # Domain keyword mappings for better labeling
    domain_keywords = {
        'AI/ML': ['machine learning', 'deep learning', 'neural network', 'tensorflow', 'pytorch', 'nlp', 'cv', 'ai engineer'],
        'Data Science': ['data science', 'analytics', 'statistical', 'pandas', 'numpy', 'data analyst'],
        'Backend': ['backend', 'server', 'api', 'database', 'sql', 'node', 'django', 'spring'],
        'Frontend': ['frontend', 'react', 'angular', 'vue', 'javascript', 'web dev', 'ui', 'ux'],
        'DevOps': ['devops', 'kubernetes', 'docker', 'cloud', 'aws', 'azure', 'deployment'],
        'Mobile': ['mobile', 'ios', 'android', 'react native', 'flutter'],
        'QA/Testing': ['qa', 'testing', 'automation', 'selenium', 'test engineer'],
        'Sales/Business': ['sales', 'business', 'account', 'marketing', 'revenue'],
        'Finance': ['finance', 'accounting', 'finance', 'accounting', 'cfa'],
        'HR/Admin': ['hr', 'human resource', 'admin', 'recruiter', 'compensation']
    }

    for i, center in enumerate(kmeans.cluster_centers_):
        top_terms = [terms[j] for j in center.argsort()[-15:][::-1]]
        
        # Match cluster to domain based on top terms
        domain_match = 'General'
        highest_match = 0
        for domain, keywords in domain_keywords.items():
            match_count = sum(1 for kw in keywords if any(kw in term for term in top_terms))
            if match_count > highest_match:
                highest_match = match_count
                domain_match = domain
        
        cluster_labels[i] = domain_match
        print(f"  Cluster {i:2d} | {domain_match:<20} | Terms: {top_terms[:4]}")

    save_model(cluster_labels, 'cluster_labels.pkl')

    # ── PCA Visualization ────────────────────────────────────────────────────
    print(f"\n[5/5] Generating cluster visualization ...")
    pca = PCA(n_components=2, random_state=RANDOM_STATE)

    # Use a sample for speed if dataset is large
    sample_size = min(3000, len(df))
    idx = np.random.choice(len(df), sample_size, replace=False)
    X_sample = X[idx].toarray()
    labels_sample = df['cluster'].values[idx]
    scores_sample = df['score_10'].values[idx] if 'score_10' in df.columns else np.zeros(sample_size)

    X_2d = pca.fit_transform(X_sample)

    colors = cm.get_cmap('tab10', N_CLUSTERS)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Resume Clustering Analysis', fontsize=16, fontweight='bold')

    # Plot 1 — Clusters
    ax1 = axes[0]
    for c in range(N_CLUSTERS):
        mask = labels_sample == c
        ax1.scatter(X_2d[mask, 0], X_2d[mask, 1],
                    c=[colors(c)], label=f"C{c}: {cluster_labels[c][:15]}",
                    alpha=0.5, s=15)
    ax1.set_title('Resume Clusters (PCA 2D)')
    ax1.set_xlabel('PCA Component 1')
    ax1.set_ylabel('PCA Component 2')
    ax1.legend(fontsize=7, markerscale=2, loc='best')

    # Plot 2 — Score heatmap overlay
    ax2 = axes[1]
    sc = ax2.scatter(X_2d[:, 0], X_2d[:, 1],
                     c=scores_sample, cmap='RdYlGn',
                     alpha=0.5, s=15, vmin=0, vmax=10)
    plt.colorbar(sc, ax=ax2, label='Match Score (0–10)')
    ax2.set_title('Match Score Distribution (PCA 2D)')
    ax2.set_xlabel('PCA Component 1')
    ax2.set_ylabel('PCA Component 2')

    plt.tight_layout()
    plt.savefig('cluster_plot.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("      Saved → cluster_plot.png")

    # ── Save output ───────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f"      Saved → {OUTPUT_FILE}")

    print("\n✅  Training complete!")
    print("    Models saved: tfidf_model.pkl, kmeans_model.pkl, cluster_labels.pkl")
    print("    Run evaluate.py to see cluster quality metrics.")
    print("=" * 60)


if __name__ == '__main__':
    main()
