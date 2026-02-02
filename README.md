# TalentScout — Hiring Assistant Chatbot

A **Python + Streamlit** prototype of an intelligent hiring assistant chatbot that runs **locally** and uses **Ollama (phi3:mini)** for all conversational responses. No databases, no authentication, no cloud; all data is kept in memory.

---

## Project structure

| File | Responsibility |
|------|----------------|
| **`app.py`** | Streamlit UI and app entry point; session state and chat display |
| **`llm_client.py`** | Ollama phi3:mini integration and response generation (including technical question generation) |
| **`conversation_flow.py`** | Interview logic, question sequencing, validation, and fallback handling |
| **`sentiment.py`** | Emotion/sentiment analysis via Hugging Face `transformers` pipeline |
| **`utils.py`** | Constants (stages, tech stack options), validation helpers |

---

## How the files connect

- **`app.py`** imports `conversation_flow` (greeting + `process_user_input`) and `sentiment` (analyze at end); it also uses `utils` indirectly via `conversation_flow`.
- **`conversation_flow.py`** imports `utils` (stages, validation, tech stack), and **`llm_client`** (for generating technical questions).
- **`llm_client.py`** imports **`utils`** for `OLLAMA_MODEL` (`phi3:mini`).
- **`sentiment.py`** uses only **`transformers`** (`pipeline`); no project modules.

Data flows in memory: `app.py` keeps `messages`, `stage`, `candidate_data`, etc. in `st.session_state` and passes a state dict into `process_user_input()`; the returned reply and new state are written back to session state.

---

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running locally, with **phi3:mini** pulled:
   ```bash
   ollama pull phi3:mini
   ollama serve   # if not already running
   ```
3. **pip** (or venv) for dependencies.

---

## Setup and run

```bash
# From project root
pip install -r requirements.txt
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## Flow

1. **Start** — TalentScout greets the candidate and asks for their **full name**.
2. **Details** — Collects **email**, **phone**, **years of experience**, **desired role**, **current location**, and **tech stack** (CSE domains only: e.g. Full Stack, Data Science, Python, SQL, ML, Web Frameworks, etc.).
3. **Technical questions** — After tech stack, the app generates **5–6** technical questions tailored to the chosen domain and asks them one by one.
4. **Closing** — Thanks the candidate and mentions next steps.
5. **Bonus** — At the end, **emotion/sentiment** is run on the full conversation (Hugging Face pipeline) and the **overall detected emotion** is shown.

Fallbacks: invalid or unclear input is met with a polite request to answer clearly, without leaving the hiring-assistant role.

---

## Constraints (as required)

- Prototype only: no DB, no auth, no cloud.
- All data in memory.
- No paid APIs; Ollama and Hugging Face models are used locally (or standard HF download).
- Single LLM: **phi3:mini** via Ollama for all chatbot responses.
