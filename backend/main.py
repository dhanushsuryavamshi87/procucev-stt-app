import os
import sys
import json
import asyncio
from pathlib import Path
from typing import List

# Ensure backend directory is on sys.path regardless of working directory
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from dotenv import load_dotenv
from google import genai
from google.genai import types

from database import engine, Base, get_db
from models import (
    Transcription,
    TranscriptionCreate,
    TranscriptionUpdate,
    TranscriptionResponse,
)

load_dotenv()
Base.metadata.create_all(bind=engine)

app = FastAPI(title="Procucev Real-Time Multilingual STT", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = BACKEND_DIR / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
    }


# ==================== CRUD ENDPOINTS ====================


@app.post("/api/transcriptions", response_model=TranscriptionResponse)
def create_transcription(item: TranscriptionCreate, db: Session = Depends(get_db)):
    db_item = Transcription(
        title=(item.title or "Untitled Recording").strip(),
        content=item.content.strip(),
        language_tag=(item.language_tag or "Hindi + English").strip(),
    )
    db.add(db_item)
    db.commit()
    db.refresh(db_item)
    return db_item


@app.get("/api/transcriptions", response_model=List[TranscriptionResponse])
def list_transcriptions(search: str = "", db: Session = Depends(get_db)):
    query = db.query(Transcription).order_by(Transcription.created_at.desc())
    if search.strip():
        term = f"%{search.strip()}%"
        query = query.filter(
            (Transcription.content.ilike(term)) | (Transcription.title.ilike(term))
        )
    return query.all()


@app.get("/api/transcriptions/{item_id}", response_model=TranscriptionResponse)
def get_transcription(item_id: int, db: Session = Depends(get_db)):
    db_item = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not db_item:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return db_item


@app.put("/api/transcriptions/{item_id}", response_model=TranscriptionResponse)
def update_transcription(
    item_id: int, payload: TranscriptionUpdate, db: Session = Depends(get_db)
):
    db_item = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not db_item:
        raise HTTPException(status_code=404, detail="Transcription not found")
    if payload.title is not None:
        db_item.title = payload.title.strip()
    if payload.content is not None:
        db_item.content = payload.content.strip()
    if payload.language_tag is not None:
        db_item.language_tag = payload.language_tag.strip()
    db.commit()
    db.refresh(db_item)
    return db_item


@app.delete("/api/transcriptions/{item_id}")
def delete_transcription(item_id: int, db: Session = Depends(get_db)):
    db_item = db.query(Transcription).filter(Transcription.id == item_id).first()
    if not db_item:
        raise HTTPException(status_code=404, detail="Transcription not found")
    db.delete(db_item)
    db.commit()
    return {"status": "deleted", "id": item_id}


# ==================== REAL-TIME GEMINI LIVE WEBSOCKET ====================


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        await websocket.send_json(
            {
                "type": "error",
                "message": "GEMINI_API_KEY is not set in .env on the server.",
            }
        )
        await websocket.close()
        return

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    model_id = os.getenv(
        "GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025"
    )

    config = types.LiveConnectConfig(
        response_modalities=[types.LiveModality.TEXT],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=types.Content(
            parts=[
                types.Part.from_text(
                    text=(
                        "You are a verbatim real-time speech-to-text transcriber specializing in "
                        "multilingual Hindi and English (Hinglish). Output ONLY the exact words "
                        "spoken by the user as they speak. Preserve Hindi words naturally (in Devanagari "
                        "or Romanized Hinglish as spoken) alongside English words. Never answer questions, "
                        "never summarize, and never add commentary."
                    )
                )
            ]
        ),
    )

    try:
        async with client.aio.live.connect(model=model_id, config=config) as session:
            await websocket.send_json(
                {"type": "status", "message": "Connected to Gemini Live API"}
            )

            async def receive_from_browser():
                try:
                    while True:
                        message = await websocket.receive()
                        if "bytes" in message and message["bytes"]:
                            await session.send(
                                input=types.LiveClientRealtimeInput(
                                    media_chunks=[
                                        types.Blob(
                                            data=message["bytes"],
                                            mime_type="audio/pcm;rate=16000",
                                        )
                                    ]
                                )
                            )
                        elif "text" in message and message["text"]:
                            data = json.loads(message["text"])
                            if data.get("type") == "stop":
                                break
                except WebSocketDisconnect:
                    pass

            async def receive_from_gemini():
                try:
                    async for response in session.receive():
                        server_content = response.server_content
                        if not server_content:
                            continue

                        # Native input audio transcription stream
                        input_tx = getattr(server_content, "input_transcription", None)
                        if input_tx and getattr(input_tx, "text", None):
                            await websocket.send_json(
                                {
                                    "type": "transcript",
                                    "text": input_tx.text,
                                    "source": "input_transcription",
                                }
                            )
                        # Fallback model text output if input_transcription is omitted
                        elif server_content.model_turn:
                            for part in server_content.model_turn.parts:
                                if part.text:
                                    await websocket.send_json(
                                        {
                                            "type": "transcript",
                                            "text": part.text,
                                            "source": "model_turn",
                                        }
                                    )
                except Exception as e:
                    await websocket.send_json({"type": "error", "message": str(e)})

            done, pending = await asyncio.wait(
                [
                    asyncio.create_task(receive_from_browser()),
                    asyncio.create_task(receive_from_gemini()),
                ],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()

    except Exception as e:
        await websocket.send_json(
            {"type": "error", "message": f"Gemini Live API error: {str(e)}"}
        )
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
