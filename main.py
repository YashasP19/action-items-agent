"""
action-items-agent

Turns messy meeting notes into a clean list of action items
(task, owner, deadline). A rule-based pass finds the obvious items;
a small model (gemma3:1b) then adds any the rules missed. If the model
is unavailable or returns bad output, the rule-based result is returned.

Required endpoints:
  POST /invoke - Main agent logic
  GET  /health - Container health check
"""

import json
import logging
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional

from fastapi import FastAPI, Request
from pydantic import BaseModel

log = logging.getLogger("action-items-agent")
MODEL_ID = "gemma3:1b"

try:  # the toolkit only exists inside the AgentSystems container
    from agentsystems_toolkit import get_model

    _model = get_model(MODEL_ID, "langchain", temperature=0)
except Exception as exc:  # pragma: no cover
    log.warning("model unavailable, using rules only: %s", exc)
    _model = None

app = FastAPI(
    title="action-items-agent",
    description="Extracts action items (task, owner, deadline) from meeting notes",
    version="0.1.0",
)

MAX_CHARS = 20000


class InvokeRequest(BaseModel):
    notes: str


class ActionItem(BaseModel):
    task: str
    owner: Optional[str] = None
    deadline: Optional[str] = None


class InvokeResponse(BaseModel):
    thread_id: str
    items: List[ActionItem]
    count: int
    timestamp: datetime


_DAYS = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?"
_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
DEADLINE_RE = re.compile(
    r"\b(?:by|before|due|until|on)\s+("
    r"(?:end of (?:the )?(?:day|week|month|quarter))|eod|eow|tomorrow|today|tonight|"
    r"(?:next|this)\s+(?:week|month|quarter|" + _DAYS + r")|"
    + _DAYS + r"|"
    + _MONTHS + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?|"
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
# "Alice will ...", "Bob to ...", "Carol: ...", "@dave please ..."
OWNER_RE = re.compile(
    r"^(?:@)?([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)\s*"
    r"(?::|will\b|to\b|should\b|needs? to\b|must\b|can you\b|please\b|is going to\b|-\s)\s*",
)
MARKER_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\[\s?\]\s*)?(?:action(?: item)?s?|todo|to-do|task|ai)\s*[:\-]\s*",
    re.IGNORECASE,
)
CUE_RE = re.compile(
    r"\b(will|to do|todo|needs? to|must|should|please|action|follow[- ]up|"
    r"i'll|we'll|going to|assigned to|take ownership|responsible for)\b",
    re.IGNORECASE,
)
CHECKBOX_RE = re.compile(r"^\s*(?:[-*•]\s*)?\[\s?\]\s*")
PRONOUNS = {"We", "I", "They", "He", "She", "It", "You", "The", "This", "That", "There"}


def split_lines(notes: str) -> List[str]:
    parts: List[str] = []
    for raw in notes.splitlines():
        # split long prose lines into sentences
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z@])", raw.strip()):
            if sent.strip():
                parts.append(sent.strip())
    return parts


def parse_line(line: str) -> Optional[ActionItem]:
    marked = bool(MARKER_RE.match(line) or CHECKBOX_RE.match(line))
    text = MARKER_RE.sub("", line, count=1)
    text = CHECKBOX_RE.sub("", text, count=1)
    text = re.sub(r"^\s*[-*•]\s*", "", text).strip()
    if not text or not (marked or CUE_RE.search(text)):
        return None

    owner = None
    m = OWNER_RE.match(text)
    if m and m.group(1).split()[0] not in PRONOUNS:
        owner = m.group(1)
        text = text[m.end():].strip()
    else:
        m2 = re.search(r"\((?:owner|assigned to|@)\s*:?\s*([A-Za-z][\w' -]+)\)", text, re.I)
        if m2:
            owner = m2.group(1).strip()
            text = (text[: m2.start()] + text[m2.end():]).strip()

    deadline = None
    d = DEADLINE_RE.search(text)
    if d:
        deadline = d.group(1).strip()
        text = (text[: d.start()] + text[d.end():]).strip()

    task = re.sub(r"\s{2,}", " ", text).strip(" ,;.-")
    if len(task) < 3:
        return None
    task = task[0].upper() + task[1:]
    return ActionItem(task=task, owner=owner, deadline=deadline)


def extract(notes: str) -> List[ActionItem]:
    items = []
    for line in split_lines(notes[:MAX_CHARS]):
        item = parse_line(line)
        if item:
            items.append(item)
    return items


PROMPT = """You extract action items from meeting notes.
Return VALID JSON ONLY, no markdown: {{"items": [{{"task": "...", "owner": "name or null", "deadline": "text or null"}}]}}
Only include real commitments. Do not repeat items already found.

Already found:
{found}

Notes:
{notes}
"""


def refine(notes: str, found: List[ActionItem], model=None) -> List[ActionItem]:
    """Ask the model for items the rules missed. Never raises."""
    model = model or _model
    if model is None:
        return found
    try:
        prompt = PROMPT.format(
            found=json.dumps([i.model_dump() for i in found]), notes=notes[:MAX_CHARS]
        )
        out = model.invoke(prompt)
        text = out.content if hasattr(out, "content") else str(out)
        data = json.loads(text[text.index("{") : text.rindex("}") + 1])
        seen = {i.task.lower() for i in found}
        merged = list(found)
        for raw in data.get("items", []):
            item = ActionItem(**raw)
            if item.task.lower() not in seen:
                seen.add(item.task.lower())
                merged.append(item)
        return merged
    except Exception as exc:
        log.warning("model refinement failed, using rules only: %s", exc)
        return found


@app.post("/invoke", response_model=InvokeResponse)
async def invoke(request: Request, req: InvokeRequest) -> InvokeResponse:
    thread_id = request.headers.get("X-Thread-Id", "")
    items = refine(req.notes, extract(req.notes))
    return InvokeResponse(
        thread_id=thread_id,
        items=items,
        count=len(items),
        timestamp=datetime.now(timezone.utc),
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}
