import streamlit as st
import fitz  # PyMuPDF
import re
import json
import tempfile
import os

from transformers import pipeline
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# ==============================
# 🔑 SET YOUR GEMINI API KEY
# ==============================
GEMINI_API_KEY =("AIzaSyBC_teYyMhizHbp4z_ptkfWH0_1kN9PK4k")  # safer method

# ==============================
# -------- PDF Extraction -------
# ==============================
def extract_raw_text(pdf_path):
    document = fitz.open(pdf_path)
    text = ""
    for page in document:
        text += page.get_text("text")
    return text


# ==============================
# -------- Preprocessing --------
# ==============================
def normalize_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# ==============================
# -------- Section Classifier ---
# ==============================
@st.cache_resource
def load_classifier():
    return pipeline(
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
    classifier = load_classifier()
    paragraphs = text.split(". ")
    structured = {label: "" for label in SECTION_LABELS}

    for para in paragraphs:
        if len(para) < 50:
            continue
        result = classifier(para, SECTION_LABELS)
        best_label = result["labels"][0]
        structured[best_label] += para + ". "

    return structured


# ==============================
# -------- Gemini Summarizer ----
# ==============================
summary_llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)

def summarize_sections(sections):
    prompt = """
You are a research assistant.

Summarize each section in 3-4 concise sentences.

Return output in JSON format with same keys.

Sections:
{sections}
"""

    response = summary_llm.invoke(
        [HumanMessage(content=prompt.format(sections=json.dumps(sections)))]
    )

    return json.loads(response.content)


# ==============================
# -------- Streamlit UI ---------
# ==============================
st.set_page_config(page_title="Research Paper Summary System", layout="wide")

st.title("📄 Research Paper Section + Summary System")

uploaded_file = st.file_uploader("Upload Research Paper (PDF)", type=["pdf"])

if uploaded_file is not None:
    try:
        st.success("✅ PDF uploaded successfully")

        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            temp_path = tmp.name

        with st.spinner("⏳ Processing paper..."):

            # Step 1: Extract
            raw_text = extract_raw_text(temp_path)

            # Step 2: Clean
            clean_text = normalize_text(raw_text)

            # Step 3: Sectioning
            sections = section_paper(clean_text)

            # Step 4: Summary
            summary = summarize_sections(sections)

        st.header("📊 Section-wise Summary")

        for sec, summ in summary.items():
            st.subheader(f"📄 {sec}")
            st.write(summ)

        st.download_button(
            label="📥 Download Summary JSON",
            data=json.dumps(summary, indent=4),
            file_name="paper_summary.json",
            mime="application/json"
        )

    except Exception as e:
        st.error(f"❌ Error occurred: {e}")