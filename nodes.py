# nodes.py

import json
import os
from typing import TypedDict
from utils import extract_raw_text, normalize_text_node, section_paper_with_llm


class PaperState(TypedDict):
    pdf_path: str
    raw_text: str | None
    clean_text: str | None
    sections: dict | None


# Node 1
def load_paper_node(state: PaperState):
    return state


# Node 2
def extract_text_node(state: PaperState):
    raw_text = extract_raw_text(state["pdf_path"])
    state["raw_text"] = raw_text
    return state


# Node 3
def normalize_text_node(state: PaperState):
    clean_text = normalize_text(state["raw_text"])
    state["clean_text"] = clean_text
    return state


# Node 4
def semantic_sectioning_node(state: PaperState):
    sections = section_paper_with_llm(state["clean_text"])
    state["sections"] = sections
    return state


# Node 5
def validate_sections_node(state: PaperState):
    if not isinstance(state["sections"], dict):
        raise ValueError("Invalid section output")
    return state


# Node 6
def store_sections_node(state: PaperState):
    os.makedirs("output", exist_ok=True)

    with open("output/summary.json", "w") as f:
        json.dump(state["sections"], f, indent=4)

    print("✅ Saved to output/summary.json")

    return state
def normalize_text(text):
    text = text.replace("-\n", "")
    text = text.replace("\n\n", "\n")
    return text
