import os
from pdf_parser import extract_text_from_pdf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH = os.path.join(BASE_DIR, "data", "resumes", "Resume2.pdf")

with open(PDF_PATH, "rb") as f:
    text = extract_text_from_pdf(f)

print("Extracted text length:", len(text))
print("\n--- Preview ---\n")
print(text[:500])
