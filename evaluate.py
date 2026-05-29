import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import load_model

INPUT_FILE   = 'clustered_resumes.csv'
SUMMARY_FILE = 'cluster_summary.txt'
SAMPLE_SIZE  = 2000   


def main():
    print("=" * 60)
    print("  STEP 5 — Cluster Evaluation & Summary Report")
    print("=" * 60)

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\n[1/4] Loading {INPUT_FILE} ...")
    df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig')
    df = df.dropna(subset=['combined_text', 'cluster'])
    df['cluster'] = df['cluster'].astype(int)
    print(f"      Rows loaded : {len(df):,}")

    tfidf  = load_model('tfidf_model.pkl')
    kmeans = load_model('kmeans_model.pkl')
    cluster_labels = load_model('cluster_labels.pkl')

    X = tfidf.transform(df['combined_text'].fillna(''))

    # ── Silhouette Score ──────────────────────────────────────────────────────
    print(f"\n[2/4] Computing Silhouette Score (sample={SAMPLE_SIZE}) ...")
    idx = np.random.choice(len(df), min(SAMPLE_SIZE, len(df)), replace=False)
    X_sample      = X[idx]
    labels_sample = df['cluster'].values[idx]
    sil_score = silhouette_score(X_sample, labels_sample, metric='cosine')
    print(f"      Silhouette Score : {sil_score:.4f}")
    print(f"      (Range: -1 to 1 | >0.2 is acceptable | >0.5 is good)")

    # ── Inertia ───────────────────────────────────────────────────────────────
    inertia = kmeans.inertia_
    print(f"      KMeans Inertia   : {inertia:,.0f}")

    # ── Per-Cluster Stats ─────────────────────────────────────────────────────
    print(f"\n[3/4] Per-cluster statistics ...")
    terms      = tfidf.get_feature_names_out()
    job_col    = [c for c in df.columns if 'job_position' in c.lower()]
    report_lines = []

    header = f"\n{'─'*60}\n  CLUSTER ANALYSIS REPORT\n{'─'*60}\n"
    report_lines.append(header)
    report_lines.append(f"  Total Resumes    : {len(df):,}")
    report_lines.append(f"  Number of Clusters: {kmeans.n_clusters}")
    report_lines.append(f"  Silhouette Score : {sil_score:.4f}")
    report_lines.append(f"  KMeans Inertia   : {inertia:,.0f}\n")
    report_lines.append(f"{'─'*60}")

    cluster_stats = []
    for i in range(kmeans.n_clusters):
        cluster_df  = df[df['cluster'] == i]
        size        = len(cluster_df)
        avg_score   = cluster_df['score_10'].mean() if 'score_10' in cluster_df.columns else 0.0
        med_score   = cluster_df['score_10'].median() if 'score_10' in cluster_df.columns else 0.0

        # Top TF-IDF terms
        center    = kmeans.cluster_centers_[i]
        top_terms = [terms[j] for j in center.argsort()[-10:][::-1]]

        # Most common job position
        top_job = cluster_labels.get(i, f"Cluster {i}")

        cluster_stats.append({
            'cluster'    : i,
            'label'      : top_job,
            'size'       : size,
            'avg_score'  : round(avg_score, 2),
            'med_score'  : round(med_score, 2),
            'top_terms'  : top_terms
        })

        line = (f"\n  Cluster {i:2d} | {top_job[:25]:<25} | "
                f"Size: {size:4d} | Avg Score: {avg_score:.1f}/10")
        print(line)
        report_lines.append(line)
        terms_line = f"    Top Terms : {', '.join(top_terms[:6])}"
        print(terms_line)
        report_lines.append(terms_line)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print(f"\n[4/4] Generating evaluation plots ...")

    colors = cm.get_cmap('tab10', kmeans.n_clusters)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle('Cluster Evaluation', fontsize=14, fontweight='bold')

    # Bar: cluster sizes
    ax1 = axes[0]
    xs   = [s['cluster'] for s in cluster_stats]
    ys   = [s['size'] for s in cluster_stats]
    bars = ax1.bar(xs, ys, color=[colors(c) for c in xs], edgecolor='white')
    ax1.set_xlabel('Cluster ID')
    ax1.set_ylabel('Number of Resumes')
    ax1.set_title('Cluster Size Distribution')
    ax1.bar_label(bars, fmt='%d', padding=2, fontsize=8)
    ax1.set_xticks(xs)

    # Bar: avg score per cluster
    ax2 = axes[1]
    avgs = [s['avg_score'] for s in cluster_stats]
    bars2 = ax2.bar(xs, avgs, color=[colors(c) for c in xs], edgecolor='white')
    ax2.set_xlabel('Cluster ID')
    ax2.set_ylabel('Average Score (0–10)')
    ax2.set_title('Average Match Score per Cluster')
    ax2.set_ylim(0, 10)
    ax2.axhline(y=7, color='green', linestyle='--', alpha=0.5, label='Recommended (7)')
    ax2.axhline(y=4, color='orange', linestyle='--', alpha=0.5, label='Review (4)')
    ax2.bar_label(bars2, fmt='%.1f', padding=2, fontsize=8)
    ax2.legend(fontsize=8)
    ax2.set_xticks(xs)

    plt.tight_layout()
    plt.savefig('evaluation_plot.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("      Saved → evaluation_plot.png")

    # ── Save Report ───────────────────────────────────────────────────────────
    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    print(f"      Saved → {SUMMARY_FILE}")

    print("\n✅  Evaluation complete!")
    print(f"    Silhouette Score : {sil_score:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
