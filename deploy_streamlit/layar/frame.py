import json
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"


def build(mode, data):
    template = (ASSETS / "frame.html").read_text(encoding="utf-8")
    css = (ASSETS / "wall.css").read_text(encoding="utf-8")
    js = (ASSETS / "wall.js").read_text(encoding="utf-8")
    payload = json.dumps({**data, "mode": mode}, ensure_ascii=False).replace("</", "<\\/")
    return template.replace("%%MODE%%", mode).replace("%%CSS%%", css).replace("%%DATA%%", payload).replace("%%JS%%", js)
