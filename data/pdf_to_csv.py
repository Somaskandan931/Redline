import pdfplumber
import pandas as pd
import re

KEYWORDS = [
    "BCG", "OPV", "Pentavalent", "Measles", "MR", "TT",
    "IPV", "JE", "Vitamin", "Hepatitis", "DPT", "Rotavirus"
]

def extract_immunization_lines(filename):
    rows = []

    try:
        with pdfplumber.open(filename) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if not text:
                    continue

                for line in text.split("\n"):
                    # Heuristic: keep only meaningful vaccine rows
                    if any(k.lower() in line.lower() for k in KEYWORDS):
                        clean = re.sub(r"\s+", " ", line).strip()
                        rows.append(clean)

        return rows

    except Exception as e:
        print(f"Error opening PDF file: {e}")
        return []

def save_lines_as_csv(lines, filename):
    base_filename = filename.split('.')[0]
    df = pd.DataFrame(lines, columns=["raw_text"])
    csv_filename = f"{base_filename}_raw_lines.csv"
    df.to_csv(csv_filename, index=False, encoding="utf-8-sig")
    print(f"Saved extracted lines to {csv_filename}")

if __name__ == "__main__":
    filename = r"245453521061489663873.pdf"

    lines = extract_immunization_lines(filename)

    if lines:
        save_lines_as_csv(lines, filename)
    else:
        print("No immunization lines found in the PDF.")
