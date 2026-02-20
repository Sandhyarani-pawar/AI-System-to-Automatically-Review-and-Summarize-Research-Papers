import fitz  # PyMuPDF

def extract_raw_text(pdf_path):
    document = fitz.open(pdf_path)
    extracted_pages = []

    for page in document:
        page_text = page.get_text("text")
        extracted_pages.append(page_text)

    document.close()
    return "\n".join(extracted_pages)# utils.py

from PyPDF2 import PdfReader


def extract_raw_text_node(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text


def normalize_text_node(text):
    clean_text = text.replace("\n", " ")
    clean_text = " ".join(clean_text.split())
    return clean_text


def section_paper_with_llm(text):
    # Simple demo logic (you can improve later)
    length = len(text)

    return {
        "Introduction": text[: length // 4],
        "Methodology": text[length // 4 : length // 2],
        "Results": text[length // 2 : 3 * length // 4],
        "Conclusion": text[3 * length // 4 :],
    }