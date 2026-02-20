from transformers import pipeline
import json

# Load offline zero-shot classification model
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

SECTION_LABELS = [
    "Abstract",
    "Introduction",
    "Background Work",
    "Methodology",
    "Proposed Solution",
    "Results",
    "Conclusion"
]

def section_paper_offline(text):
    paragraphs = text.split("\n")

    structured_sections = {label: "" for label in SECTION_LABELS}

    for para in paragraphs:
        if len(para.strip()) < 50:
            continue

        result = classifier(para, SECTION_LABELS)
        best_label = result["labels"][0]

        structured_sections[best_label] += para + "\n"

    return structured_sections