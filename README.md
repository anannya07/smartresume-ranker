# SmartResume Ranker

📄 **SmartResume Ranker** is an ML & NLP-powered tool that ranks resumes against a job description and generates AI-based summaries for quick recruiter evaluation.

## Features

- Upload multiple **PDF resumes** and rank them automatically.
- **Weighted scoring** using relevant skills, experience, and job level.
- **AI-powered summaries** using OpenAI GPT-3.5.
- Handles both **junior and senior** resumes, adjusts scoring accordingly.
- Web-based interactive interface built with **Streamlit**.

## Technologies Used

- Python, Streamlit
- NLP: TF-IDF, Sentence-BERT embeddings
- Generative AI: OpenAI GPT-3.5
- PDF parsing: pdfplumber

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/smartresume-ranker.git
cd smartresume-ranker
Install dependencies:

pip install -r requirements.txt


Create a .env file in the project root:

OPENAI_API_KEY=sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXX


Run the app:

streamlit run src/app.py

Usage

Upload resume PDFs.

Paste the job description.

Select job level.

Click Rank Resumes to view scores and AI summaries.

Notes

Ensure your OpenAI API key has access to GPT-3.5 (gpt-3.5-turbo).

Long resumes are truncated to avoid token limits.