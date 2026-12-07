# MailLens · Explainable cyber threat triage

A defensive workbench for reviewing suspicious text messages and original email files. [Open the workbench](https://maillens-anmol.vercel.app/) or [explore the API](https://maillens-anmol.vercel.app/docs).

## Two-minute demonstration

1. Run **Website threat**, **Account alert**, and **Security reminder** in the text workspace. Compare the matched evidence and the review priority.
2. Select **Upload .eml → Try a sample email → Analyze message**. The inert sample uses reserved example domains. Inspect the displayed link versus the actual destination and the different reply domain.
3. Download the JSON report. It includes the input SHA-256, evidence and point contributions, defanged destination domains and recommended next action. Hashes reference the exact submitted bytes. Keep review reports private when they include message metadata.

## How an investigation works

FastAPI accepts up to 20,000 characters of pasted text or 512 KiB of RFC 5322 email. The Python standard library decodes MIME alternatives and parses HTML as data. MailLens extracts link hosts, anchor-label mismatches, sender and reply domains, declared authentication results, and attachment names. Message links are never fetched and attachments are never executed. The app has no case database and sends no messages to reputation services.

The threat rules look for a speaker, an action and a digital target. They distinguish stated intent, claimed compromise, extortion, reported speech and limited authorization contexts. Each match includes the evidence phrase. These English-language patterns can miss indirect wording or misread context. A claim of compromise requires independent verification.

A deterministic scoring policy counts each indicator once and caps the sum at 100. Scores below 15 are low priority, 15–49 warrant review, and 50 or more are high priority. Each contribution appears in the report. Thresholds are design choices. Ordinary newsletters can use tracking redirects; third-party ticket systems can have different reply domains. Authentication-Results fields are unverified claims from the uploaded message ([RFC 8601](https://www.rfc-editor.org/rfc/rfc8601)). MailLens does not verify DKIM signatures, inspect attachment contents, or establish that a destination is safe.

The secondary TF-IDF + logistic regression model recognizes spam-like language in short English messages. It adds 10 points only when its score reaches 0.8. The email workflow uses static evidence. The prior sentiment endpoint remains available for existing clients.

## Evaluation

| Test | Result | Interpretation |
| --- | --- | --- |
| UCI SMS holdout, 1,019 messages | Spam precision 94.87%, recall 93.28%, F1 0.941 | Binary SMS spam at threshold 0.5 |
| Held-out confusion matrix | 111 spam detected, 8 missed, 6 false alerts, 894 legitimate messages correctly classified | After normalized deduplication and a stratified split |
| Static email and text fixtures | 16 test methods, including a table of threat and benign variants | Known examples covering sensitive requests, benign reminders, links, MIME metadata, scoring and parsing |

The holdout uses messages from the same historical SMS collection as training and is English-language. It does not establish phishing accuracy, email recall, or operational false-positive rates. The overall triage policy has not been validated on a representative labeled email corpus.

## Run locally

```bash
pip install -r requirements.txt uvicorn
python -m uvicorn api.index:app --reload
python -m unittest discover -s tests -v
```

## Reproduce SMS training

Download the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago A. Almeida and José María Gómez Hidalgo (2012), [DOI](https://doi.org/10.24432/C5CC84). Training normalizes URLs and digits, removes duplicate normalized rows and conflicting labels, and uses a seeded stratified 80/20 split (4,076 training messages). The deployed artifact contains learned IDF values, coefficients and intercept. The trainer checks exported predictions against scikit-learn.

```bash
pip install -r requirements-train.txt
python -m triage.train_sms /path/to/sms+spam+collection.zip
```

## API

- POST /triage/text accepts JSON with a text field.
- POST /triage/email accepts raw bytes with Content-Type message/rfc822.
- GET /health checks that the deployed classifier loads.

**Author** · Anmol Rathod
