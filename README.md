# SmartResume Ranker

🎯 **SmartResume Ranker** is an ML & NLP-powered tool that ranks resumes against a job description and generates AI-based recruiter summaries.

## Features

- 📄 Upload multiple **PDF resumes** and rank them automatically
- 🔍 **Dynamic skill extraction** from job description using TF-IDF (no hardcoded lists)
- 📊 **Multi-dimensional scoring**: semantic similarity, keyword match, experience fit, education
- 🤖 **AI-powered summaries** via Google Gemini 1.5 Flash (free) or OpenAI GPT-3.5
- ✅ **Rule-based fallback** — AI summaries always work, even without an API key
- 🏷️ Handles **junior, mid, and senior** job levels with adjusted scoring
- 💎 Premium dark glassmorphism UI built with Streamlit
- ⬇️ **Export results** as CSV

## Tech Stack

- **UI**: Streamlit
- **NLP**: Sentence-BERT (`all-MiniLM-L6-v2`), TF-IDF, scikit-learn
- **GenAI**: Google Gemini 1.5 Flash (primary) / OpenAI GPT-3.5 (secondary)
- **PDF**: pdfplumber
- **Config**: python-dotenv

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/smartresume-ranker.git
cd smartresume-ranker
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up environment variables

Copy the example env file and fill in your keys:

```bash
cp .env.example .env
```

Then edit `.env`:

```
GEMINI_API_KEY=your_gemini_key_here
OPENAI_API_KEY=your_openai_key_here   # optional
```

> **Get a free Gemini API key** at [aistudio.google.com](https://aistudio.google.com) — no billing required.
> If no key is provided, the app will still work using rule-based AI summaries.

### 4. Run the app

```bash
streamlit run src/app.py
```

## Usage

1. Upload one or more **PDF resumes** in the left panel
2. Paste the **job description** in the right panel
3. Select the **job level** (junior / mid / senior) in the sidebar
4. Click **🚀 Rank Resumes**
5. View ranked results with score breakdowns, skill match pills, and AI summaries
6. Export results to CSV

## Scoring Formula

| Dimension | Weight | Description |
|---|---|---|
| Semantic Similarity | 50% | SBERT cosine similarity between resume and JD |
| Keyword Match | 25% | Dynamic TF-IDF keywords extracted from the JD |
| Experience Fit | 15% | Detected years of experience vs. job level |
| Education | 10% | Degree level + resume section completeness |

## Project Structure

```
smartresume-ranker/
├── data/
│   └── resumes/          # Sample PDFs
├── src/
│   ├── app.py            # Streamlit UI
│   ├── config.py         # Centralised config & weights
│   ├── embeddings.py     # Scoring engine
│   ├── resume_parser.py  # PDF extraction & section detection
│   └── ai_summary.py     # Gemini / OpenAI / rule-based summaries
├── .env.example
├── requirements.txt
└── README.md
```