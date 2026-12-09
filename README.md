# Real-Time Multilingual Speech-to-Text & CRUD Studio

A full-stack real-time **Hindi + English (Hinglish)** Speech-to-Text web application built with **FastAPI**, **SQLAlchemy (SQLite/PostgreSQL)**, **WebSockets**, **Gemini AI / Multilingual STT**, and **Tailwind CSS**.

## Key Features
- **Real-Time Voice Capture & Transcription:** Streams live 16kHz PCM/WAV microphone audio with real-time volume telemetry and automatic multilingual transcription (Hindi, English, and Hinglish).
- **Audio File Upload Support:** Upload `.wav`, `.mp3`, or `.webm` files directly for instant transcription.
- **Full CRUD History Dashboard:** Create, read, search, edit, play back (Text-to-Speech), and delete numbered transcription records persisted in a relational database.
- **Zero-Config Reliability:** Supports Gemini Live/Multimodal STT when `GEMINI_API_KEY` is configured and includes built-in server-side multilingual STT fallback.

## Tech Stack
- **Backend:** Python, FastAPI, Uvicorn, WebSockets, SQLAlchemy, Pydantic
- **Frontend:** HTML5, Vanilla JavaScript (Web Audio API, SpeechSynthesis), Tailwind CSS
- **Database:** SQLite (local/default) / PostgreSQL-ready via `DATABASE_URL`

## Quick Start (Local)
1. Install dependencies: `pip install -r requirements.txt`
2. Run the server: `uvicorn main:app --app-dir backend --reload --port 8000`
3. Open `[http://127.0.0.1:8000](http://127.0.0.1:8000)` in your browser.




## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `WS` | `/ws/transcribe` | Real-time 16kHz PCM/WAV multilingual audio streaming & transcription |
| `POST` | `/api/transcribe-file` | Upload `.wav`, `.mp3`, or `.webm` audio for transcription |
| `GET` | `/api/transcriptions` | Retrieve all saved transcription sessions |
| `POST` | `/api/transcriptions` | Save a new transcription session to the database |
| `PUT` | `/api/transcriptions/{id}` | Update title or transcript text for an existing session |
| `DELETE` | `/api/transcriptions/{id}` | Delete a transcription record by ID |




## Local Setup & Verification

1. **Install dependencies:** `pip install -r requirements.txt`
2. **Configure environment (optional):** `cp .env.example .env`
3. **Start the server:** `uvicorn main:app --app-dir backend --reload --port 8000`
4. **Verify API docs:** Open `http://localhost:8000/docs`
