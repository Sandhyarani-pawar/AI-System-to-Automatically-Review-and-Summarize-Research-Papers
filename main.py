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