from transformers import pipeline

# Load smaller summarization model (faster download)
print("Loading summarization model... Please wait.")
generator = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6"
)

print("Model loaded successfully!\n")

# Read input text file
try:
    with open("input.txt", "r", encoding="utf-8") as f:
        full_text = f.read()
except FileNotFoundError:
    print("Error: input.txt file not found.")
    exit()

# If text is too long, cut safely
max_input_length = 2000
text_to_summarize = full_text[:max_input_length]

print("Generating summary...\n")

# Generate summary
result = generator(
    text_to_summarize,
    max_length=150,
    min_length=50,
    do_sample=False
)

summary = result[0]['summary_text']

print("----- AI SUMMARY -----\n")
print(summary)

# Save summary to file
with open("summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)

print("\nSummary saved to summary.txt")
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
    model="facebook/bart-large-mnli"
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
    summary = summarizer(text[:1024], max_length=150, min_length=40, do_sample=False)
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