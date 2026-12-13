# TextQual AI

Professional text quality assessment application using Sentence-BERT, TF-IDF fallback,
Flesch readability formulas, LanguageTool, Gaussian Mixture Modeling, and optional FLAN-T5 revisions.

## Run locally

```powershell
cd "C:\Users\Lal Basha\Desktop\SUSHIL"
.\\.venv\\Scripts\\streamlit.exe run app.py
```

Open `http://localhost:8501`.

## Deploy to Render

1. Push this project to GitHub.
2. In Render, choose **New > Blueprint**.
3. Select the GitHub repository.
4. Render will detect `render.yaml` and create the `textqual-ai` free Python web service.
5. Wait for the build and open the generated `*.onrender.com` URL.

The first SBERT or LanguageTool analysis may initialize external model/runtime files.

## Features

- TXT, DOCX, and PDF document extraction
- Word, character, sentence, paragraph, and reading-time counts
- Optional reference-text semantic relevance
- Sentence-level coherence and similarity visualization
- Flesch Reading Ease and Flesch-Kincaid grade level
- LanguageTool grammar, spelling, punctuation, and style findings
- Three-profile Gaussian Mixture Model classification
- Weak-sentence identification
- Optional FLAN-T5 revision generation
- PDF evaluation report download
- Session-based submission history

## Main files

- `app.py` - Streamlit interface and report presentation
- `analysis.py` - NLP, readability, grammar, GMM, and revision logic
- `requirements.txt` - Python dependencies
