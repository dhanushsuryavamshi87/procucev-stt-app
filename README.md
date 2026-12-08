# Procucev AI Tech Hiring Assignment — Real-Time Multilingual Speech-to-Text (Hindi + English)

A full-stack **Real-Time Speech-to-Text (STT)** & **Text-to-Speech (TTS)** web application supporting **multilingual Hindi & English (Hinglish)** transcription in real time using the **Gemini Live API**, backed by **FastAPI** and **PostgreSQL / SQLite** with full **CRUD** history management.

---

## Features
- **Real-Time Multilingual Audio Streaming:** Streams 16kHz PCM microphone audio over WebSockets directly to **Gemini Live API** for low-latency Hindi + English (Hinglish) transcription.
- **Full CRUD Transcription Dashboard:**
  - **Create:** Save live or manually edited transcripts with custom titles and language tags.
  - **Read & Search:** View all saved transcriptions ordered chronologically with instant keyword search across titles and transcript text.
  - **Update:** Edit titles, language tags, or transcript content directly in the dashboard.
  - **Delete:** Remove individual records with confirmation.
- **Text-to-Speech (TTS) Playback:** Built-in open-standard Web Speech Synthesis (`hi-IN` / `en-IN`) to read back live or saved transcriptions aloud.
- **Cloud-Ready:** Supports SQLite out of the box locally and PostgreSQL (Neon / Supabase / Render) in production via `DATABASE_URL`.

---

## Tech Stack
- **Backend:** Python 3.11+, FastAPI, Uvicorn, WebSockets, Google GenAI SDK (`google-genai`)
- **Database:** SQLAlchemy ORM + PostgreSQL (production) / SQLite (local)
- **Frontend:** HTML5, Tailwind CSS, Web Audio API (`AudioContext` PCM 16kHz downsampler), Web Speech Synthesis API

---

## Local Setup & Run

1. **Clone & enter the project:**
   ```bash
   git clone <your-repo-url>
   cd procucev-stt-app
   ```

2. **Create virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and paste your free API key from [Google AI Studio](https://aistudio.google.com/).

4. **Start the server:**
   ```bash
   uvicorn main:app --app-dir backend --reload --port 8000
   ```

5. **Open in browser:**
   Visit `http://localhost:8000`

---

## Cloud Deployment (Render + Neon PostgreSQL)
1. Create a free PostgreSQL database on [Neon.tech](https://neon.tech) and copy the connection string (`postgresql://...`).
2. Push this repository to GitHub.
3. On [Render.com](https://render.com), click **New + -> Web Service**, connect your GitHub repo, and set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --app-dir backend --host 0.0.0.0 --port $PORT`
   - **Environment Variables:**
     - `GEMINI_API_KEY`: `<your_api_key>`
     - `DATABASE_URL`: `<your_neon_postgresql_url>`
