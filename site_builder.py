import json
import re
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

TEMPLATES_DIR = Path(__file__).parent / "templates"
_env = Environment(loader=FileSystemLoader(TEMPLATES_DIR), autoescape=True)

DEFAULTS = {
    "brand_name": "Your Brand",
    "badge_text": "Welcome",
    "hero_title": "Build something remarkable",
    "hero_subtitle": "A modern website tailored to your vision.",
    "cta_text": "Get started",
    "features_title": "What we offer",
    "features_subtitle": "Everything you need in one place.",
    "feature_1_title": "Fast",
    "feature_1_text": "Launch quickly with a polished design.",
    "feature_2_title": "Beautiful",
    "feature_2_text": "Professional layout and typography.",
    "feature_3_title": "Responsive",
    "feature_3_text": "Looks great on every device.",
    "about_title": "About us",
    "about_text": "We help you bring your ideas online with clarity and style.",
    "stat_1_value": "10+",
    "stat_1_label": "Years",
    "stat_2_value": "500+",
    "stat_2_label": "Clients",
    "stat_3_value": "99%",
    "stat_3_label": "Satisfaction",
    "contact_title": "Get in touch",
    "contact_text": "We would love to hear from you.",
    "footer_text": "All rights reserved.",
    "year": str(datetime.now().year),
    "bg": "#0a0a0f",
    "bg_alt": "#12121a",
    "surface": "#1a1a24",
    "text": "#f4f4f8",
    "muted": "#9898a8",
    "accent": "#6366f1",
    "accent_hover": "#4f46e5",
}


def _extract_customization_json(text: str) -> dict:
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {}


def render_from_customization(data: dict) -> dict[str, str]:
    ctx = {**DEFAULTS, **data}
    ctx["year"] = str(datetime.now().year)

    html = _env.get_template("landing.html").render(**ctx)
    css = _env.get_template("landing.css").render(**ctx)
    js = (TEMPLATES_DIR / "landing.js").read_text(encoding="utf-8")
    return {"html": html, "css": css, "js": js}
