import json
import fitz
import re
from transformers import pipeline

# -------- PDF Extraction --------
def extract_raw_text(pdf_path):
    document = fitz.open(pdf_path)
    text = ""
    for page in document:
        text += page.get_text("text")
    return text

# -------- Preprocessing --------
def normalize_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# -------- Sectioning Model --------
classifier = pipeline(
    "zero-shot-classification",
    model="valhalla/distilbart-mnli-12-1"
)

SECTION_LABELS = [
    "Abstract",
    "Introduction",
    "Methodology",
    "Results",
    "Conclusion"
]

def section_paper(text):
    paragraphs = text.split(". ")
    structured = {label: "" for label in SECTION_LABELS}

    for para in paragraphs:
        if len(para) < 50:
            continue
        result = classifier(para, SECTION_LABELS)
        best_label = result["labels"][0]
        structured[best_label] += para + ". "

    return structured

# -------- Summarizer --------
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

def summarize_text(text):
    if len(text) < 120:
        return text
    summary = summarizer(
        text[:1024],
        max_length=150,
        min_length=40,
        do_sample=False
    )
    return summary[0]["summary_text"]

# -------- MAIN --------
pdf_path = "paper1.pdf"

print("Extracting text...")
raw_text = extract_raw_text(pdf_path)

print("Normalizing text...")
clean_text = normalize_text(raw_text)

print("Performing Section Classification...")
sections = section_paper(clean_text)

final_output = {}

print("Generating Section-wise Summaries...")
for section, content in sections.items():
    if content.strip() == "":
        continue
    summary = summarize_text(content)
    final_output[section] = {
        "content": content,
        "summary": summary
    }

with open("structured_output.json", "w", encoding="utf-8") as f:
    json.dump(final_output, f, indent=4)

print("✅ Section + Summary Processing Completed!")