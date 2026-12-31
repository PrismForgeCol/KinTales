"""Serve just the local UI. Feedback, learned rules and backend files stay private."""
from pathlib import Path

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_FILES = {
    "index.html",
    "test.html",
    "config.js",
    "book_editions.json",
    "story_prompts/character_turnaround_template.txt",
}


async def frontend(request):
    name = request.path_params["name"] or "index.html"
    if name not in PUBLIC_FILES or not (ROOT / name).is_file():
        raise HTTPException(404)
    return FileResponse(ROOT / name)


app = Starlette(routes=[Route("/{name:path}", frontend, methods=["GET"])])
