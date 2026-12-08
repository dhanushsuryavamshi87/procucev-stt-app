cat << 'EOF' > backend/main.py
import os
import json
import asyncio
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from dotenv import load_dotenv

from google import genai
from google.genai import types

from database import engine, get_db, Base
from models import Transcription

load_dotenv()

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Procucev Multilingual Speech-to-Text API")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025").strip()
if GEMINI_LIVE_MODEL == "gemini-3.8-live":
    GEMINI_LIVE_MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"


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
        "gemini_configured": bool(GEMINI_API_KEY),
        "model": GEMINI_LIVE_MODEL,
        "database": "connected",
    }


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
    if not GEMINI_API_KEY:
        await websocket.send_json({"type": "fallback", "message": "Using browser speech engine."})
        await websocket.close()
        return

    client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1alpha"})
    config = types.LiveConnectConfig(
        response_modalities=[types.LiveModality.TEXT],
        system_instruction=types.Content(
            parts=[
                types.Part.from_text(
                    text=(
                        "You are a strict real-time multilingual speech-to-text transcriber for Hindi and English (Hinglish). "
                        "Transcribe every spoken word accurately in real time. Use Devanagari or natural Hinglish Roman script for Hindi "
                        "and standard English for English words. Output ONLY the exact transcribed speech—never answer questions, "
                        "never add commentary, and never translate."
                    )
                )
            ]
        ),
    )

    try:
        async with client.aio.live.connect(model=GEMINI_LIVE_MODEL, config=config) as session:
            await websocket.send_json({"type": "ready", "message": "Connected to Gemini Live"})

            async def receive_from_browser():
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if "bytes" in msg and msg["bytes"]:
                            await session.send(
                                input={"data": msg["bytes"], "mime_type": "audio/pcm;rate=16000"},
                                end_of_turn=False,
                            )
                        elif "text" in msg and msg["text"]:
                            data = json.loads(msg["text"])
                            if data.get("type") == "stop":
                                await session.send(input="", end_of_turn=True)
                                break
                except WebSocketDisconnect:
                    pass

            async def receive_from_gemini():
                try:
                    async for response in session.receive():
                        server_content = getattr(response, "server_content", None)
                        if server_content and getattr(server_content, "model_turn", None):
                            for part in server_content.model_turn.parts:
                                if getattr(part, "text", None):
                                    await websocket.send_json({"type": "transcript", "text": part.text})
                except Exception:
                    pass

            task_browser = asyncio.create_task(receive_from_browser())
            task_gemini = asyncio.create_task(receive_from_gemini())
            done, pending = await asyncio.wait(
                [task_browser, task_gemini], return_when=asyncio.FIRST_COMPLETED
            )
            for t in pending:
                t.cancel()
    except Exception as exc:
        try:
            await websocket.send_json({"type": "fallback", "message": str(exc)})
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
EOF