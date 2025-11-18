# backend/main.py
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Generator

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy import JSON as SA_JSON
from sqlalchemy import DateTime, Integer, Text, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

# -----------------------------------------------------------------------------
# 1) Environment config (.env)
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DB_URL = os.getenv("DATABASE_URL") or "sqlite:///./local.db"

if not DB_URL:
    raise SystemExit("ERROR: DATABASE_URL missing in .env file")

if not OPENAI_API_KEY:
    print("⚠️ WARNING: OPENAI_API_KEY missing — AI will be disabled.")

# -----------------------------------------------------------------------------
# 2) Database setup (SQLite) with title + user
# -----------------------------------------------------------------------------
class Base(DeclarativeBase):
    """Base class for SQLAlchemy models."""
    pass


class Reflection(Base):
    __tablename__ = "reflections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    # New fields
    title: Mapped[str] = mapped_column(Text, nullable=False)
    user: Mapped[str] = mapped_column(Text, nullable=False)

    content: Mapped[str] = mapped_column(Text, nullable=False)
    tags: Mapped[list] = mapped_column(SA_JSON, default=list)   # list[str]
    topics: Mapped[list] = mapped_column(SA_JSON, default=list) # list[str]
    ai_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


connect_args = {"check_same_thread": False} if DB_URL.startswith("sqlite") else {}
engine = create_engine(DB_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# -----------------------------------------------------------------------------
# 3) Pydantic schemas (include title + user)
# -----------------------------------------------------------------------------
class ReflectionCreate(BaseModel):
    title: str
    user: str
    content: str
    tags: List[str] = Field(default_factory=list)


class ReflectionOut(BaseModel):
    id: int
    title: str
    user: str
    content: str
    tags: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    ai_response: str | None = None
    created_at: datetime

    class Config:
        from_attributes = True


class ClassifyReflectionOutput(BaseModel):
    topics: List[str] = Field(default_factory=list)


# -----------------------------------------------------------------------------
# 4) AI setup (pydantic_ai + OpenAI, optional)
# -----------------------------------------------------------------------------
_use_ai = False
_topic_agent = None
_reply_agent = None

if OPENAI_API_KEY:
    try:
        from pydantic_ai import Agent
        from pydantic_ai.models.openai import OpenAIModel

        # New OpenAI SDK: key comes from env; no api_key= parameter here
        _model = OpenAIModel("gpt-4o-mini")

        _topic_agent = Agent(
            model=_model,
            system_prompt=(
                "You extract 1–5 short categories/topics from a reflection. "
                "Return ONLY a JSON array of short strings, e.g.:\n"
                "[\"gratitude\", \"work\", \"family\"]."
            ),
        )

        _reply_agent = Agent(
            model=_model,
            system_prompt=(
                "You are a warm, supportive journaling companion. "
                "Given a user's reflection, title, user, and tags, respond in 3–5 "
                "sentences with empathy, encouragement, and gentle insight. "
                "Do not mention being an AI."
            ),
        )

        _use_ai = True
        print("✅ AI (pydantic_ai + OpenAI) enabled.")
    except Exception as e:
        print("⚠️ Could not enable AI:", e)
        _use_ai = False
else:
    _use_ai = False


async def ai_topics(text: str) -> list[str]:
    """Use LLM to extract topics; always return list[str]."""
    if not _use_ai or not _topic_agent:
        return []

    result = await _topic_agent.run(text)
    raw = getattr(result, "output", None) or getattr(result, "data", None) or ""

    if isinstance(raw, dict) and "topics" in raw:
        raw = raw["topics"]

    topics: list[str] = []

    if isinstance(raw, str):
        s = raw.strip()
        if s:
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    topics = [str(x) for x in parsed]
                elif isinstance(parsed, dict) and "topics" in parsed and isinstance(parsed["topics"], list):
                    topics = [str(x) for x in parsed["topics"]]
                else:
                    topics = [p.strip() for p in s.split(",") if p.strip()]
            except Exception:
                topics = [p.strip() for p in s.split(",") if p.strip()]
    elif isinstance(raw, list):
        topics = [str(x) for x in raw]

    # Clean + dedupe
    seen, cleaned = set(), []
    for t in topics:
        t2 = t.strip()
        if t2 and t2 not in seen:
            seen.add(t2)
            cleaned.append(t2)
    return cleaned


async def ai_reply(title: str, user: str, text: str, tags: list[str], topics: list[str]) -> str:
    """LLM-generated supportive reply."""
    if not _use_ai or not _reply_agent:
        return (
            "Thank you for taking the time to reflect. Writing things down is already "
            "a powerful step. Keep being kind to yourself as you move through this."
        )

    prompt = (
        f"Title: {title}\n"
        f"User: {user}\n\n"
        "Reflection:\n"
        f"{text}\n\n"
        f"User-provided tags: {', '.join(tags) if tags else 'none'}\n"
        f"Detected topics: {', '.join(topics) if topics else 'none'}\n\n"
        "Respond warmly and supportively in 3–5 sentences."
    )

    result = await _reply_agent.run(prompt)
    raw = getattr(result, "output", None) or getattr(result, "data", None) or ""
    return str(raw).strip()


def fallback_topics(text: str) -> list[str]:
    """Very simple non-AI topic classifier."""
    text_l = text.lower()
    keyword_map = {
        "gratitude": ["grateful", "gratitude", "thankful"],
        "work": ["work", "project", "job", "deadline"],
        "family": ["family", "kids", "mom", "dad", "parent"],
        "health": ["health", "exercise", "gym", "diet", "sleep"],
        "stress": ["stress", "anxious", "worry", "overwhelmed"],
    }

    found: list[str] = []
    for topic, kws in keyword_map.items():
        if any(k in text_l for k in kws):
            found.append(topic)
    return found[:5]


def parse_tags(raw: str) -> list[str]:
    """Parse comma-separated tags from form into clean list[str]."""
    return [t.strip() for t in (raw or "").split(",") if t.strip()]


# -----------------------------------------------------------------------------
# 5) FastAPI app, templates, static (frontend folder)
# -----------------------------------------------------------------------------
app = FastAPI(title="Reflection App", version="2.0.0")

FRONTEND_DIR = PROJECT_ROOT / "frontend"
templates = Jinja2Templates(directory=str(FRONTEND_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")


@app.on_event("startup")
def on_startup():
    try:
        Base.metadata.create_all(bind=engine)
        print("✅ DB tables ready at:", DB_URL)
    except SQLAlchemyError as e:
        print("⚠️ Could not create DB tables:", e)


# -----------------------------------------------------------------------------
# 6) UI routes (create + list)
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def get_form(request: Request, db: Session = Depends(get_db)):
    latest = db.query(Reflection).order_by(Reflection.created_at.desc()).limit(20).all()

    # Build reusable tag list
    all_rows = db.query(Reflection).all()
    tag_set = set()
    for r in all_rows:
        for t in (r.tags or []):
            tag_set.add(t)
    available_tags = sorted(tag_set)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "reflections": latest,
            "result": None,
            "edit_reflection": None,
            "edit_tags_raw": "",
            "available_tags": available_tags,
        },
    )


@app.post("/submit", response_class=HTMLResponse)
async def submit_reflection(
    request: Request,
    title: str = Form(...),
    user: str = Form(...),
    content: str = Form(...),
    tags_raw: str = Form(""),
    db: Session = Depends(get_db),
):
    title_clean = title.strip()
    user_clean = user.strip()
    text = content.strip()
    tags = parse_tags(tags_raw)

    # Get topics
    if _use_ai:
        topics = await ai_topics(text)
    else:
        topics = fallback_topics(text)

    # Get response from LLM (or fallback)
    response_text = await ai_reply(title_clean, user_clean, text, tags, topics)

    reflection = Reflection(
        title=title_clean,
        user=user_clean,
        content=text,
        tags=tags,
        topics=topics,
        ai_response=response_text,
    )
    db.add(reflection)
    db.commit()
    db.refresh(reflection)

    latest = db.query(Reflection).order_by(Reflection.created_at.desc()).limit(20).all()

    # Rebuild tag suggestions
    all_rows = db.query(Reflection).all()
    tag_set = set()
    for r in all_rows:
        for t in (r.tags or []):
            tag_set.add(t)
    available_tags = sorted(tag_set)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "reflections": latest,
            "result": reflection,
            "edit_reflection": None,
            "edit_tags_raw": "",
            "available_tags": available_tags,
        },
    )


# -----------------------------------------------------------------------------
# 7) Edit / Delete routes
# -----------------------------------------------------------------------------
@app.get("/edit/{reflection_id}", response_class=HTMLResponse)
def edit_reflection_form(
    reflection_id: int,
    request: Request,
    db: Session = Depends(get_db),
):
    reflection = db.query(Reflection).filter(Reflection.id == reflection_id).first()
    if not reflection:
        raise HTTPException(status_code=404, detail="Reflection not found")

    latest = db.query(Reflection).order_by(Reflection.created_at.desc()).limit(20).all()

    # Rebuild tag list
    all_rows = db.query(Reflection).all()
    tag_set = set()
    for r in all_rows:
        for t in (r.tags or []):
            tag_set.add(t)
    available_tags = sorted(tag_set)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "reflections": latest,
            "result": None,
            "edit_reflection": reflection,
            "edit_tags_raw": ", ".join(reflection.tags or []),
            "available_tags": available_tags,
        },
    )


@app.post("/edit/{reflection_id}")
async def edit_reflection(
    reflection_id: int,
    request: Request,
    title: str = Form(...),
    user: str = Form(...),
    content: str = Form(...),
    tags_raw: str = Form(""),
    db: Session = Depends(get_db),
):
    reflection = db.query(Reflection).filter(Reflection.id == reflection_id).first()
    if not reflection:
        raise HTTPException(status_code=404, detail="Reflection not found")

    title_clean = title.strip()
    user_clean = user.strip()
    text = content.strip()
    tags = parse_tags(tags_raw)

    if _use_ai:
        topics = await ai_topics(text)
    else:
        topics = fallback_topics(text)

    response_text = await ai_reply(title_clean, user_clean, text, tags, topics)

    reflection.title = title_clean
    reflection.user = user_clean
    reflection.content = text
    reflection.tags = tags
    reflection.topics = topics
    reflection.ai_response = response_text
    db.commit()
    db.refresh(reflection)

    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


@app.post("/delete/{reflection_id}")
def delete_reflection(
    reflection_id: int,
    db: Session = Depends(get_db),
):
    reflection = db.query(Reflection).filter(Reflection.id == reflection_id).first()
    if not reflection:
        raise HTTPException(status_code=404, detail="Reflection not found")

    db.delete(reflection)
    db.commit()
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


# -----------------------------------------------------------------------------
# 8) JSON API routes
# -----------------------------------------------------------------------------
@app.get("/api/ping")
def ping():
    return {
        "status": "ok",
        "db_url": DB_URL,
        "ai_enabled": _use_ai,
    }


@app.get("/api/reflections", response_model=List[ReflectionOut])
def list_reflections_api(db: Session = Depends(get_db)):
    rows = db.query(Reflection).order_by(Reflection.created_at.desc()).all()
    return rows