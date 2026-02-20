from transformers import pipeline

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