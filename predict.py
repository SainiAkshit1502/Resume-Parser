import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
from utils import (
    extract_resume_text,
    clean_text,
    score_resume,
    score_against_centroid,
    get_top_domains,
    get_category,
    load_model
)


def predict(resume_path: str, job_description: str = None):
    
    # -- Load saved models
    print("\n[1/4] Loading saved models ...")
    tfidf          = load_model('tfidf_model.pkl')
    kmeans         = load_model('kmeans_model.pkl')
    cluster_labels = load_model('cluster_labels.pkl')
    print("      tfidf_model.pkl     OK")
    print("      kmeans_model.pkl    OK")
    print("      cluster_labels.pkl  OK")

    # -- Extract resume text
    print(f"\n[2/4] Extracting text from: {resume_path}")
    raw_text = extract_resume_text(resume_path)
    print(f"      Characters extracted : {len(raw_text):,}")

    # -- Vectorize & Cluster
    print("\n[3/4] Predicting domain cluster ...")
    cleaned_resume = clean_text(raw_text)
    resume_vector  = tfidf.transform([cleaned_resume])
    cluster_id     = int(kmeans.predict(resume_vector)[0])
    cluster_name   = cluster_labels.get(cluster_id, f"Cluster {cluster_id}")
    print(f"      Cluster ID   : {cluster_id}")
    print(f"      Domain Label : {cluster_name}")

    # -- Score (two modes)
    if job_description and job_description.strip():
        print("\n[4/4] MODE: JD Match -- scoring resume vs job description ...")
        score      = score_resume(raw_text, job_description, tfidf)
        category   = get_category(score, mode='jd')
        mode       = 'jd'
        top_domains = []   
    else:
        print("\n[4/4] MODE: Domain Strength -- ranking resume across ALL domains ...")
        print("      (No JD provided -- comparing against all domain averages)")
        # Primary score = similarity to nearest cluster
        score      = score_against_centroid(raw_text, cluster_id, tfidf, kmeans)
        category   = get_category(score, mode='domain')
        mode       = 'domain'
        # Rank across ALL clusters so user sees every possible domain fit
        top_domains = get_top_domains(
            raw_text, tfidf, kmeans, cluster_labels, top_n=5
        )
        print(f"      Top domain matches:")
        for d in top_domains:
            print(f"        #{d['rank']} {d['domain'][:30]:<30} -> {d['score']:.1f}/10")

    return {
        'cluster_id'   : cluster_id,
        'cluster_name' : cluster_name,
        'score'        : score,
        'category'     : category,
        'mode'         : mode,
        'top_domains'  : top_domains,
        'raw_text_len' : len(raw_text)
    }



def print_results(result: dict, job_description: str = None):
    """Pretty print results — adapts labels and content based on mode."""
    score       = result['score']
    mode        = result.get('mode', 'jd')
    top_domains = result.get('top_domains', [])

    # Score bar
    filled = int(score)
    bar = 'X' * filled + '-' * (10 - filled)

    print("\n" + "=" * 60)
    print("  RESUME ANALYSIS RESULTS")
    print("=" * 60)

    if mode == 'domain':
        # ── Domain Strength mode ──────────────────────────────────────────────
        print(f"\n  Primary Domain   :  {result['cluster_name']}")
        print(f"  Domain Strength  :  {score:.1f} / 10   [{bar}]")
        print(f"  Verdict          :  {result['category']}")

        # Top domains ranked table
        if top_domains:
            print(f"\n  {'─'*56}")
            print(f"  ALL POSSIBLE DOMAINS YOUR RESUME FITS (ranked)")
            print(f"  {'─'*56}")
            print(f"  {'Rank':<5}  {'Domain':<32}  {'Score':>6}  Bar")
            print(f"  {'─'*56}")
            for d in top_domains:
                marker = " <-- PRIMARY" if d['cluster_id'] == result['cluster_id'] else ""
                print(f"  #{d['rank']:<4}  {d['domain'][:32]:<32}  "
                      f"{d['score']:>5.1f}  [{d['bar']}]{marker}")
            print(f"  {'─'*56}")
            print(f"\n  Note: Scores show how closely your resume matches")
            print(f"        the average profile of each domain.")

        # Tips
        print("\n" + "=" * 60)
        if score >= 7.0:
            print("\n  Tip: Strong domain profile! Your resume is well-aligned")
            print("       with your field. Provide a JD to get a job-specific score.")
        elif score >= 4.0:
            print("\n  Tip: Average domain profile. Strengthen your top-domain")
            print("       skills and keywords to stand out. Try adding a JD.")
        else:
            print("\n  Tip: Weak domain profile. Your resume may need more")
            print("       relevant skills and experience for any of these domains.")

    else:
        # ── JD Match mode ─────────────────────────────────────────────────────
        print(f"\n  Detected Domain  :  {result['cluster_name']}")
        print(f"  Cluster ID       :  {result['cluster_id']}")
        print(f"\n  Match Score      :  {score:.1f} / 10   [{bar}]")
        print(f"  Score Type       :  JD Match (vs job description)")
        print(f"\n  Verdict          :  {result['category']}")

        if job_description:
            print("\n  Job Description (preview):")
            jd_preview = job_description[:200] + ('...' if len(job_description) > 200 else '')
            for line in jd_preview.split('\n')[:5]:
                print(f"    {line}")

        print("\n" + "=" * 60)
        if score >= 7.0:
            print("\n  Tip: Strong match! Tailor your objective statement to")
            print("       mirror the exact keywords in the job description.")
        elif score >= 4.0:
            print("\n  Tip: Moderate match. Add more domain-specific skills")
            print("       from the job description to improve your score.")
        else:
            print("\n  Tip: Low match. Consider applying for roles that better")
            print("       align with your current skill set.")

    print("=" * 60)


def get_jd_text(jd_input: str) -> str:
    """
    Smart JD loader:
    - If jd_input is a path to an existing file  -> extract text from it
    - Otherwise treat jd_input as raw pasted text
    """
    jd_stripped = jd_input.strip().strip('"')
    if os.path.exists(jd_stripped):
        ext = os.path.splitext(jd_stripped)[-1].lower()
        print(f"      Detected JD as file ({ext}) -> extracting text ...")
        return extract_resume_text(jd_stripped)
    return jd_input   # treat as raw text


def interactive_mode():
    """Run in interactive mode if no CLI args provided."""
    print("\n  No arguments provided -- entering interactive mode.")
    print("  (You can also run: python predict.py resume.pdf jd.pdf)\n")

    resume_path = input("  Enter path to your resume (PDF/DOCX/TXT): ").strip().strip('"')

    print("\n  Job Description -- choose one:")
    print("  [1] Type / paste text")
    print("  [2] Provide a file path (PDF/DOCX/TXT)")
    print("  [3] Skip / None (Analyze Domain Profile only)")
    choice = input("\n  Your choice (1, 2, or 3): ").strip()

    if choice == '2':
        jd_path = input("  Enter path to JD file: ").strip().strip('"')
        job_description = get_jd_text(jd_path)
    elif choice == '3':
        job_description = ""
    else:
        print("\n  Paste the job description below.")
        print("  (Press Enter twice when done)\n")
        lines = []
        while True:
            line = input()
            if line == '':
                if lines and lines[-1] == '':
                    break
                lines.append(line)
            else:
                lines.append(line)
        job_description = '\n'.join(lines).strip()

    return resume_path, job_description


def main():
    print("=" * 60)
    print("  STEP 4 -- Resume Predictor & Scorer")
    print("=" * 60)

    # ── Parse arguments ───────────────────────────────────────────────────────
    if len(sys.argv) >= 3:
        resume_path = sys.argv[1]
        # sys.argv[2] can be a file path OR raw text
        print(f"\n  Resume      : {resume_path}")
        print(f"  JD input    : {sys.argv[2][:60]}..." if len(sys.argv[2]) > 60 else f"  JD input    : {sys.argv[2]}")
        job_description = get_jd_text(sys.argv[2])

    elif len(sys.argv) == 2:
        resume_path = sys.argv[1]
        print(f"\n  Resume path : {resume_path}")
        print("\n  Job Description -- choose one:")
        print("  [1] Type / paste text")
        print("  [2] Provide a file path (PDF/DOCX/TXT)")
        print("  [3] Skip / None (Analyze Domain Profile only)")
        choice = input("\n  Your choice (1, 2, or 3): ").strip()

        if choice == '2':
            jd_path = input("  Enter path to JD file: ").strip().strip('"')
            job_description = get_jd_text(jd_path)
        elif choice == '3':
            job_description = ""
        else:
            print("\n  Paste the job description below.")
            print("  (Press Enter twice when done)\n")
            lines = []
            while True:
                line = input()
                if line == '':
                    if lines and lines[-1] == '':
                        break
                    lines.append(line)
                else:
                    lines.append(line)
            job_description = '\n'.join(lines).strip()

    else:
        resume_path, job_description = interactive_mode()

    # Validate
    if not os.path.exists(resume_path):
        print(f"\n  [ERROR] Resume file not found: {resume_path}")
        sys.exit(1)

    # ── Predict ───────────────────────────────────────────────────────────────
    result = predict(resume_path, job_description)
    print_results(result, job_description)


if __name__ == '__main__':
    main()
