import fitz  # PyMuPDF

def extract_raw_text(pdf_path):
    document = fitz.open(pdf_path)
    extracted_pages = []

    for page in document:
        page_text = page.get_text("text")
        extracted_pages.append(page_text)

    return "\n".join(extracted_pages)