# AI Content Moderation System

Portfolio-ready Streamlit app for text and image moderation across hate speech, harassment, explicit content, misinformation, and spam.

## Features

- Multi-label text classifier using TF-IDF and one-vs-rest logistic regression.
- Local image moderation signals for explicit, spam, harassment, misinformation, and hate-symbol risk.
- Confidence calibration with allow, review, and block decisions.
- Optional OpenAI LLM judgment for borderline text when `OPENAI_API_KEY` is available.
- Human review queue for low-confidence cases.
- Bias audit with error rates disaggregated by demographic group.

## Run

```powershell
streamlit run ai_content_moderation_system/app.py
```

## Test

```powershell
pytest tests/test_ai_content_moderation.py
```

