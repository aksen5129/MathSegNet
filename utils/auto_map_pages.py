"""Fill missing PDF page IDs in the STEP 3 manifest. Verification stays manual."""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/splits/density_pairs.csv"
PDF_DIR = ROOT / "data/raw/pdfs"
PAGE_NAME = re.compile(
    r"^(\d{4})[-_](\d{2})(?:-pdf)?_page_(\d+)(?:_|\.|$)", re.IGNORECASE
)


def main():
    df = pd.read_csv(CSV, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    mapped = 0
    for idx, row in df.iterrows():
        # 기존 매핑과 검수 결과는 보존합니다.
        if row["page_id"].strip():
            continue
        match = PAGE_NAME.match(row["image"].strip())
        if not match or int(match[3]) < 1:
            print("Unmatched:", row["image"])
            continue

        exam = f"{match[1]}_{match[2]}"
        page = int(match[3])
        pdf_path = PDF_DIR / f"{exam}.pdf"
        if not pdf_path.is_file():
            print("Missing PDF:", pdf_path.name)
            continue

        page_id = f"{exam}_p{page:03d}"
        df.at[idx, "page_id"] = page_id
        df.at[idx, "verified"] = ""
        mapped += 1
        print(row["image"], "->", page_id)

    if mapped:
        df.to_csv(CSV, index=False, encoding="utf-8-sig")
    print("\nNew mappings:", mapped)
    print("Total mapped:", df["page_id"].str.strip().ne("").sum())


if __name__ == "__main__":
    main()
