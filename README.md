# AI-Powered Agriculture Advisory Chatbot

Agritech knowledge assistant for crop selection, cultivation practices, seasonal suitability, and farming best practices.

## Stack
Python, LangChain, Ollama, FAISS, Hugging Face Sentence Transformers, PyPDF, Streamlit.

## Run locally
1. Install Ollama and pull a model: `ollama pull llama3.2`
2. Create and activate a Python virtual environment.
3. Install dependencies: `pip install -r requirements.txt`
4. Add your authorized PDF, TXT, or Markdown files to `data/`.
5. Build the index: `python ingest.py`
6. Start the UI: `streamlit run app.py`

The included `data/sample_knowledge.txt` is demonstration content only. Add authoritative documents for a real deployment. Answers are not guaranteed; verify important advice against official sources.
