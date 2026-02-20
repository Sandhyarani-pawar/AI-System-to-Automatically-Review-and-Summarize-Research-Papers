PROMPT = """
You are given a research paper text.

Divide the text into the following sections:\n\n{text}"

- abstract
- introduction
- background
- methodology
- results
- conclusion

Return the output strictly in JSON format like:

{{
  "abstract": "",
  "introduction": "",
  "background": "",
  "methodology": "",
  "results": "",
  "conclusion": ""
}}

If a section is missing, return empty string.
Do not summarize. Do not rephrase.

TEXT:
{text}
"""