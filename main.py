import json
import uuid
from pathlib import Path

import aiofiles
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import llm

ROOT = Path(__file__).parent
PROJECTS_DIR = ROOT / "projects"
STATIC_DIR = ROOT / "static"

PROJECTS_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title="WebBilder", description="AI website builder & learning assistant")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/preview", StaticFiles(directory=PROJECTS_DIR), name="preview")


def _wrap_page(html: str, css: str, js: str) -> str:
    if "<!DOCTYPE" in html.upper() or "<html" in html.lower():
        if "<link" not in html.lower() and css.strip():
            html = html.replace("</head>", '  <link rel="stylesheet" href="style.css">\n</head>', 1)
        if "<script" not in html.lower() and js.strip():
            html = html.replace("</body>", '  <script src="script.js"></script>\n</body>', 1)
        return html

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>My Site</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
{html}
  <script src="script.js"></script>
</body>
</html>"""


async def _save_project(project_id: str, html: str, css: str, js: str) -> Path:
    folder = PROJECTS_DIR / project_id
    folder.mkdir(parents=True, exist_ok=True)

    page = _wrap_page(html, css, js)
    async with aiofiles.open(folder / "index.html", "w", encoding="utf-8") as f:
        await f.write(page)
    async with aiofiles.open(folder / "style.css", "w", encoding="utf-8") as f:
        await f.write(css)
    async with aiofiles.open(folder / "script.js", "w", encoding="utf-8") as f:
        await f.write(js)

    meta = {"id": project_id, "preview_url": f"/preview/{project_id}/index.html"}
    async with aiofiles.open(folder / "meta.json", "w", encoding="utf-8") as f:
        await f.write(json.dumps(meta, indent=2))

    return folder


async def _load_project(project_id: str) -> dict[str, str]:
    folder = PROJECTS_DIR / project_id
    if not folder.is_dir():
        raise HTTPException(404, "Project not found")

    async def read(name: str) -> str:
        path = folder / name
        if not path.exists():
            return ""
        async with aiofiles.open(path, encoding="utf-8") as f:
            return await f.read()

    index_html = await read("index.html")
    return {
        "html": index_html,
        "css": await read("style.css"),
        "js": await read("script.js"),
    }


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def status():
    return llm.get_status()


@app.get("/api/projects")
async def list_projects():
    items = []
    for path in sorted(PROJECTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.is_dir() and (path / "index.html").exists():
            items.append(
                {
                    "id": path.name,
                    "preview_url": f"/preview/{path.name}/index.html",
                }
            )
    return {"projects": items[:50]}


@app.post("/api/generate")
async def generate(
    prompt: str = Form(...),
    project_id: str = Form(""),
    design: UploadFile | None = File(None),
):
    if not prompt.strip():
        raise HTTPException(400, "Prompt is required")

    image_bytes = None
    mime = "image/png"
    if design and design.filename:
        image_bytes = await design.read()
        mime = design.content_type or "image/png"

    try:
        if llm._configured():
            files = llm.generate_website(prompt.strip(), image_bytes, mime)
        else:
            files = llm.demo_site()
    except Exception as e:
        raise HTTPException(502, f"AI error: {e}") from e

    if not files.get("html", "").strip():
        raise HTTPException(502, "AI did not return valid HTML. Try again or rephrase your request.")

    pid = project_id.strip() or str(uuid.uuid4())[:8]
    await _save_project(pid, files["html"], files.get("css", ""), files.get("js", ""))

    return {
        "project_id": pid,
        "preview_url": f"/preview/{pid}/index.html",
        "demo_mode": not llm._configured(),
        "files": files,
    }


class ChatRequest(BaseModel):
    message: str
    history: list[dict[str, str]] = []


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(400, "Message is required")
    if not llm._configured():
        return {
            "reply": (
                "AI is not configured yet. Copy `.env.example` to `.env`, add your OpenAI API key, "
                "or set AI_PROVIDER=ollama and run Ollama locally. Then restart the server."
            ),
        }
    try:
        reply = llm.learn_chat(req.message.strip(), req.history)
    except Exception as e:
        raise HTTPException(502, f"AI error: {e}") from e
    return {"reply": reply}


class ExplainRequest(BaseModel):
    project_id: str
    question: str = ""


@app.post("/api/explain")
async def explain(req: ExplainRequest):
    if not req.project_id.strip():
        raise HTTPException(400, "project_id is required")

    files = await _load_project(req.project_id.strip())

    if not llm._configured():
        return {
            "explanation": (
                "## Demo explanation\n\n"
                "This is a sample site. Once AI is configured, you'll get a detailed walkthrough "
                "of your HTML, CSS, and JavaScript here.\n\n"
                f"**HTML length:** {len(files['html'])} characters\n"
                f"**CSS length:** {len(files['css'])} characters\n"
                f"**JS length:** {len(files['js'])} characters"
            ),
        }

    try:
        explanation = llm.explain_website(
            files["html"],
            files["css"],
            files["js"],
            req.question.strip(),
        )
    except Exception as e:
        raise HTTPException(502, f"AI error: {e}") from e

    return {"explanation": explanation}


@app.get("/api/projects/{project_id}/files")
async def project_files(project_id: str):
    return await _load_project(project_id)
