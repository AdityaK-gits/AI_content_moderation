# AI Content Moderation System

A portfolio-ready AI content moderation app for classifying text and images as safe or unsafe across multiple categories:

- Hate speech
- Harassment
- Explicit content
- Misinformation
- Spam

The project demonstrates multi-label classification, confidence calibration, LLM-assisted review for borderline cases, a human review queue, and fairness analysis across demographic groups.

## Features

- Multi-label text classifier using TF-IDF and one-vs-rest logistic regression.
- Lightweight local image moderation signals for suspicious visual content and filename cues.
- Confidence-calibrated decisions: `allow`, `review`, or `block`.
- Optional OpenAI LLM judgment for borderline text when `OPENAI_API_KEY` is configured.
- Human review queue for low-confidence decisions.
- Batch screening for CSV files with a `text` column.
- Bias audit that reports false-positive and false-negative rates by demographic group.

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\streamlit run ai_content_moderation_system/app.py
```

## Run Tests

```powershell
.\.venv\Scripts\python -m pytest
```

## Optional LLM Review

Set `OPENAI_API_KEY` before running the app, then enable **Use LLM for borderline text** in the sidebar.

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

The app still works without an API key; LLM review is simply skipped.

## Project Structure

```text
ai_content_moderation_system/
  app.py              Streamlit interface
  text_model.py       Multi-label text classifier and calibration
  image_model.py      Local image moderation signals
  llm_judge.py        Optional OpenAI review for borderline cases
  review_queue.py     Human review queue records
  fairness.py         Disaggregated fairness audit
  sample_data.py      Synthetic training and audit examples
tests/
  test_ai_content_moderation.py
```

## Ethics Note

This is a demonstration system. A production moderation system should use larger, consented datasets, policy-specific evaluation, privacy-preserving identity labels, reviewer quality controls, and continuous monitoring for disparate error rates.

