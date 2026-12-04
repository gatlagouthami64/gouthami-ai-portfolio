# Agentic AI Healthcare Insurance Claims & Patient Support

An Azure-ready demonstration of an agentic RAG assistant for questions about insurance policy coverage, claims steps, benefits, and billing terminology.

## Architecture
User → Streamlit UI → FastAPI → LangGraph workflow → Azure OpenAI response generation
                                      ↘ Azure AI Search retrieval

The included local mode uses a small in-memory knowledge base so the workflow can be tested without cloud credentials. Azure AI Search and Azure OpenAI settings are provided as configuration points.

## Setup
1. Python 3.10 or 3.11 recommended.
2. `python -m venv .venv`
3. Activate the environment.
4. `pip install -r requirements.txt`
5. Copy `.env.example` to `.env` and configure Azure values if using cloud mode.
6. Run API: `uvicorn app.api:app --reload`
7. In another terminal: `streamlit run app/streamlit_app.py`

## Environment
Set `USE_AZURE=false` for local demo mode. For Azure mode, fill in the Azure OpenAI and Azure AI Search settings in `.env`.

## Safety
This is a portfolio prototype, not a medical or insurance adjudication system. It must not make coverage guarantees, diagnose, or replace an insurer's official claims process. Use synthetic or de-identified data only.
