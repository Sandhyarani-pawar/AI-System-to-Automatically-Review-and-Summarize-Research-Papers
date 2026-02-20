# llm_sectioning.py
import os
from openai import OpenAI

# Load API key from environment variable
client = OpenAI(api_key=os.getenv("Pws8S9WaanDbFFBuxpVXsTWZCjujbRKn5OQoneGBg8feSZrr_36yxAWQhSxITDCQu6w9eQAnU7T3BlbkFJgjWU1G1B0WI5wivCA5valc2FDJ8vA8iaRHl7JXpyThC2Jkyi_de0KYMjebXazv5r5xd82aWKUA"))

def section_paper_with_llm(clean_text, PROMPT):
    """
    Summarizes or sections the paper text using OpenAI GPT
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",   # latest small model
        messages=[
            {"role": "user", "content": PROMPT.format(text=clean_text)}
        ],
        temperature=0.2,
        max_tokens=500
    )

    return response.choices[0].message.content