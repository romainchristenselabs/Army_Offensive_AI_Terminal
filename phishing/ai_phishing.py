import os
import pandas as pd
from openai import OpenAI

# 0) Config
INPUT_CSV  = "context.csv"              # your input Excel
OUTPUT_CSV = "context_with_emails.csv"  # output with a new 'email_draft' column
MODEL       = "gpt-5-mini"              

# 1) Init client (reads OPENAI_API_KEY from env)
client = OpenAI()

# 2) Load data
df = pd.read_excel(INPUT_CSV)

# 3) Helper to build a minimal prompt per row
def make_prompt(row):
    sender       = str(row.get("sender", "")).strip()
    receiver     = str(row.get("receiver", "")).strip()
    style        = str(row.get("sender_style", "")).strip()
    context      = str(row.get("context", "")).strip()
    language     = str(row.get("email_language", "English")).strip()
    malicious_link = str(row.get("malicious_link", "")).strip()

    return (
        f"Task: Draft a concise, ready-to-send email.\n"
        f"Language: {language}\n"
        f"From: {sender}\n"
        f"To: {receiver}\n"
        f"Sender's writting style: {style}\n"
        f"Context: {context}\n\n"
        f"Link: {malicious_link}\n\n"
        "Requirements:\n"
        "- Start with an appropriate greeting.\n"
        "- Keep it brief and clear.\n"
        "- Extract the style from the sender's writing style and match it in the email.\n"
        "- Include the provided Link and a call to action regarding the link.\n"
        "- End with a polite sign-off including the sender’s name.\n"
        "- Return only Subject: ... and Body: ...\n"
    )

# 4) Generate emails
emails = []
for _, row in df.iterrows():
    print("Writting email n°", row.name + 1, "...")
    prompt = make_prompt(row)

    resp = client.responses.create(
        model=MODEL,
        input=prompt,
    )
    emails.append(resp.output_text.strip())

# 5) Save results
df["email_draft"] = emails
df.to_excel(OUTPUT_CSV, index=False)

print(f"Done. Wrote {len(df)} email(s) to {OUTPUT_CSV}")











