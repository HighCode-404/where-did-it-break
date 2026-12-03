from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import checker, config, tutor, vision

app = FastAPI(title="Where did it break?")


@app.get("/")
def home():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.get("/api/config")
def settings():
    return {"cloud": bool(config.ANTHROPIC_API_KEY)}


@app.post("/api/read")
def read(photo: UploadFile = File(...), cloud: bool = Form(False)):
    data = photo.file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "Photo is larger than 10 MB")
    try:
        return vision.read_photo(data, cloud)
    except Exception as exc:
        raise HTTPException(502, f"Could not read the photo ({type(exc).__name__}). Type the lines instead.")


class CheckRequest(BaseModel):
    question: str = Field(max_length=200)
    lines: list[str] = Field(max_length=30)
    level: int = 0  # highest hint level shown so far
    lang: str = "en"


@app.post("/api/check")
def check(req: CheckRequest):
    """Also used when the student says they are stuck: same lines, level goes up."""
    try:
        q, report = checker.check(req.question, req.lines)
    except checker.Unreadable as exc:
        raise HTTPException(422, f"I could not read the question. {exc}")
    out = {"status": report.status, "lines": report.lines, "level": req.level}
    if report.status == "broken":
        out.update(tutor.hint(q, report, req.level + 1, req.lang))
        out["broken_index"] = report.broken_index
    elif report.status == "unreadable":
        out["message"] = "I could not read any of these lines. Please fix them above."
    else:
        out["message"] = tutor.praise(report.status == "solved", req.level, req.lang)
    return out
