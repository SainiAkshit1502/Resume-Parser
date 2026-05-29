import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
from utils import build_combined_text, clean_text, parse_list_col

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_FILE  = 'resume_data.csv'
OUTPUT_FILE = 'processed_resumes.csv'

def main():
    print("=" * 60)
    print("  STEP 1 — Preprocessing Resume Dataset")
    print("=" * 60)

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\n[1/5] Loading {INPUT_FILE} ...")
    df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig')
    print(f"      Loaded  : {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Fix BOM in column names if present
    df.columns = [c.lstrip('\ufeff').strip() for c in df.columns]

    # ── Clean matched_score ───────────────────────────────────────────────────
    print("\n[2/5] Cleaning matched_score column ...")
    df['matched_score'] = pd.to_numeric(df['matched_score'], errors='coerce')
    df['score_10'] = (df['matched_score'] * 10).round(2)
    print(f"      Score range : {df['matched_score'].min():.2f} – {df['matched_score'].max():.2f}")
    print(f"      Null scores : {df['matched_score'].isna().sum()}")

    # ── Build combined text ───────────────────────────────────────────────────
    print("\n[3/5] Building combined_text for each resume ...")
    print("      (career_objective + skills + responsibilities + related_skills)")
    df['combined_text'] = df.apply(build_combined_text, axis=1)

    # ── Clean skills_required ─────────────────────────────────────────────────
    print("\n[4/5] Cleaning skills_required column ...")
    df['skills_required_clean'] = df['skills_required'].apply(
        lambda x: clean_text(str(x)) if pd.notna(x) else ""
    )

    # ── Drop empty rows ───────────────────────────────────────────────────────
    before = len(df)
    df = df[df['combined_text'].str.strip() != '']
    after  = len(df)
    print(f"\n[5/5] Removing rows with empty combined_text ...")
    print(f"      Removed : {before - after} rows")
    print(f"      Remaining : {after:,} rows")

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f"\n[DONE] Saved -> {OUTPUT_FILE}")
    print(f"    Columns in output: combined_text, skills_required_clean, score_10, matched_score")
    print("=" * 60)


if __name__ == '__main__':
    main()
