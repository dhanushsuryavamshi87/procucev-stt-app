import os
import io
import wave
import json
import asyncio
import tempfile
import subprocess
import imageio_ffmpeg
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from dotenv import load_dotenv
import speech_recognition as sr

from google import genai
from google.genai import types

from database import engine, get_db, Base
from models import Transcription

load_dotenv()

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Procucev Multilingual Speech-to-Text API")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
HAS_VALID_GEMINI_KEY = GEMINI_API_KEY.startswith("AIza")
GEMINI_LIVE_MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"
GEMINI_STT_MODEL = "gemini-2.5-flash"


class TranscriptionCreate(BaseModel):
    title: Optional[str] = "Untitled Session"
    language_mix: Optional[str] = "Hindi + English (Hinglish)"
    content: str


class TranscriptionUpdate(BaseModel):
    title: Optional[str] = None
    language_mix: Optional[str] = None
    content: Optional[str] = None


class TranscriptionOut(BaseModel):
    id: int
    title: str
    language_mix: str
    content: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "gemini_configured": HAS_VALID_GEMINI_KEY,
        "engine": "Gemini + Multilingual Fallback STT",
        "database": "connected",
    }


def transcribe_with_sr(audio_bytes: bytes, language_mix: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as src_f:
        src_f.write(audio_bytes)
        src_path = src_f.name
    wav_path = src_path + ".wav"
    try:
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", src_path, "-ar", "16000", "-ac", "1", wav_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
        lang_code = "en-IN" if "English (en" in language_mix else "hi-IN"
        return recognizer.recognize_google(audio_data, language=lang_code)
    except sr.UnknownValueError:
        return ""
    finally:
        for p in (src_path, wav_path):
            if os.path.exists(p):
                os.remove(p)


@app.post("/api/transcribe-audio")
async def transcribe_audio_chunk(
    audio: UploadFile = File(...),
    language_mix: str = Form("Hindi + English (Hinglish)"),
):
    audio_bytes = await audio.read()
    if not audio_bytes or len(audio_bytes) < 500:
        return {"text": ""}

    if HAS_VALID_GEMINI_KEY:
        mime_type = (audio.content_type or "audio/webm").split(";")[0].strip()
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            f"Transcribe this spoken audio accurately in real time ({language_mix}). "
            "Output ONLY the exact spoken words. If silent, return empty string."
        )
        try:
            response = await asyncio.to_thread(
                client.models.generate_content,
                model=GEMINI_STT_MODEL,
                contents=[prompt, types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)],
            )
            return {"text": (response.text or "").strip()}
        except Exception:
            pass

    try:
        text = await asyncio.to_thread(transcribe_with_sr, audio_bytes, language_mix)
        return {"text": text.strip()}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Transcription error: {str(exc)}")


@app.get("/api/transcriptions", response_model=List[TranscriptionOut])
def list_transcriptions(q: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(Transcription)
    if q:
        search = f"%{q}%"
        query = query.filter(
            (Transcription.title.ilike(search)) | (Transcription.content.ilike(search))
        )
    return query.order_by(Transcription.created_at.desc()).all()


@app.post("/api/transcriptions", response_model=TranscriptionOut, status_code=201)
def create_transcription(item: TranscriptionCreate, db: Session = Depends(get_db)):
    if not item.content or not item.content.strip():
        raise HTTPException(status_code=400, detail="Transcription content cannot be empty.")
    record = Transcription(
        title=(item.title or "Untitled Session").strip(),
        language_mix=(item.language_mix or "Hindi + English (Hinglish)").strip(),
        content=item.content.strip(),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@app.put("/api/transcriptions/{item_id}", response_model=TranscriptionOut)
def update_transcription(item_id: int, item: TranscriptionUpdate, db: Session = Depends(get_db)):
    record = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found")
    if item.title is not None:
        record.title = item.title.strip() or record.title
    if item.language_mix is not None:
        record.language_mix = item.language_mix.strip() or record.language_mix
    if item.content is not None and item.content.strip():
        record.content = item.content.strip()
    db.commit()
    db.refresh(record)
    return record


@app.delete("/api/transcriptions/{item_id}")
def delete_transcription(item_id: int, db: Session = Depends(get_db)):
    record = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found")
    db.delete(record)
    db.commit()
    return {"deleted": True, "id": item_id}


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    if not HAS_VALID_GEMINI_KEY:
        await websocket.send_json({"type": "chunk_mode", "message": "Using server multilingual STT."})
        await websocket.close()
        return

    client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1alpha"})
    config = types.LiveConnectConfig(
        response_modalities=[types.LiveModality.TEXT],
        system_instruction=types.Content(
            parts=[types.Part.from_text(text="Transcribe spoken Hindi and English accurately. Output ONLY the exact words.")]
        ),
    )
    try:
        async with client.aio.live.connect(model=GEMINI_LIVE_MODEL, config=config) as session:
            await websocket.send_json({"type": "ready", "message": "Connected to Gemini Live"})
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if "bytes" in msg and msg["bytes"]:
                    await session.send_realtime_input(
                        audio=types.Blob(data=msg["bytes"], mime_type="audio/pcm;rate=16000")
                    )
    except Exception:
        pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


app.mount("/static", StaticFiles(directory="backend/static"), name="static")


@app.get("/")
def serve_index():
    return FileResponse("backend/static/index.html")
