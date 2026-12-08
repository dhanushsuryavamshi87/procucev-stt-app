from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import Column, Integer, String, Text, DateTime
from pydantic import BaseModel, Field
from database import Base


class Transcription(Base):
    __tablename__ = "transcriptions"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200), default="Untitled Recording", nullable=False)
    content = Column(Text, nullable=False)
    language_tag = Column(String(50), default="Hindi + English", nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class TranscriptionCreate(BaseModel):
    title: Optional[str] = Field(default="Untitled Recording", max_length=200)
    content: str = Field(..., min_length=1)
    language_tag: Optional[str] = Field(default="Hindi + English", max_length=50)


class TranscriptionUpdate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    content: Optional[str] = Field(default=None, min_length=1)
    language_tag: Optional[str] = Field(default=None, max_length=50)


class TranscriptionResponse(BaseModel):
    id: int
    title: str
    content: str
    language_tag: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
