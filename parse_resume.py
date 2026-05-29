import sys
import os
from utils import extract_resume_text, clean_text


def main():
    print("=" * 60)
    print("  STEP 3 — Resume Text Extractor")
    print("=" * 60)

    # ── Get file path ─────────────────────────────────────────────────────────
    if len(sys.argv) < 2:
        print("\n❌  No file provided.")
        print("    Usage: python parse_resume.py your_resume.pdf\n")
        sys.exit(1)

    resume_path = sys.argv[1]

    if not os.path.exists(resume_path):
        print(f"\n❌  File not found: {resume_path}\n")
        sys.exit(1)

    print(f"\n[1/2] Reading file : {resume_path}")

    # ── Extract text ─────────────────────────────────────────────────────────
    try:
        raw_text = extract_resume_text(resume_path)
    except Exception as e:
        print(f"\n❌  Error reading file: {e}")
        sys.exit(1)

    print(f"      Extracted : {len(raw_text):,} characters")

    # ── Clean text ────────────────────────────────────────────────────────────
    print(f"\n[2/2] Cleaning extracted text ...")
    cleaned = clean_text(raw_text)
    word_count = len(cleaned.split())
    print(f"      Words after cleaning : {word_count}")

    # ── Display ───────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("RAW EXTRACTED TEXT (first 800 chars):")
    print("─" * 60)
    print(raw_text[:800])
    print("\n" + "─" * 60)
    print("CLEANED TEXT (first 500 chars):")
    print("─" * 60)
    print(cleaned[:500])
    print("\n" + "─" * 60)

    print("\n✅  Done! You can now run:")
    print(f'    python predict.py "{resume_path}" "paste your job description here"')
    print("=" * 60)


if __name__ == '__main__':
    main()
