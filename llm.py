import base64
import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from site_builder import _extract_customization_json, render_from_customization

load_dotenv()

# Providers: groq (fast+free), openai (best), ollama (local, slow/weaker)
PROVIDER = os.getenv("AI_PROVIDER", "groq").lower()
BUILD_MODE = os.getenv("BUILD_MODE", "template").lower()  # template | full

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
CHAT_MODEL = os.getenv("CHAT_MODEL", "")  # optional override for learn/explain
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

BUILD_REFINE = os.getenv("BUILD_REFINE", "false").lower() in ("1", "true", "yes")

PROVIDER_ENDPOINTS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", GROQ_API_KEY, GROQ_MODEL),
    "openai": (None, "OPENAI_API_KEY", OPENAI_API_KEY, OPENAI_MODEL),
    "ollama": (OLLAMA_BASE_URL, None, "ollama", OLLAMA_MODEL),
}

CUSTOMIZE_SYSTEM = """You customize a professional website template for the user's request.
Return ONLY valid JSON (no markdown) with these keys — fill ALL with real, specific content for their business:

{
  "brand_name": "",
  "badge_text": "",
  "hero_title": "",
  "hero_subtitle": "",
  "cta_text": "",
  "features_title": "",
  "features_subtitle": "",
  "feature_1_title": "", "feature_1_text": "",
  "feature_2_title": "", "feature_2_text": "",
  "feature_3_title": "", "feature_3_text": "",
  "about_title": "", "about_text": "",
  "stat_1_value": "", "stat_1_label": "",
  "stat_2_value": "", "stat_2_label": "",
  "stat_3_value": "", "stat_3_label": "",
  "contact_title": "", "contact_text": "",
  "footer_text": "",
  "bg": "#hex", "bg_alt": "#hex", "surface": "#hex",
  "text": "#hex", "muted": "#hex", "accent": "#hex", "accent_hover": "#hex"
}

Pick a cohesive color palette that matches the industry. Write compelling marketing copy, not placeholder text."""


LEARN_SYSTEM = """You are a friendly programming tutor for HTML, CSS, and JavaScript.
Explain clearly with short examples. Answer in the user's language if they write in another language."""


EXPLAIN_SYSTEM = """You explain websites to beginners: HTML structure, CSS design choices, and JavaScript behavior.
Reference the actual code. Answer in the user's language if they write in another language."""


def _is_cloud() -> bool:
    return PROVIDER in ("groq", "openai")


def _client() -> OpenAI | None:
    if PROVIDER not in PROVIDER_ENDPOINTS:
        return None
    base_url, _key_name, default_key, _ = PROVIDER_ENDPOINTS[PROVIDER]
    if PROVIDER == "ollama":
        return OpenAI(base_url=base_url, api_key="ollama")
    api_key = GROQ_API_KEY if PROVIDER == "groq" else OPENAI_API_KEY
    if not api_key:
        return None
    kwargs: dict[str, str] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _build_model() -> str:
    _, _, _, model = PROVIDER_ENDPOINTS.get(PROVIDER, (None, None, None, OPENAI_MODEL))
    return model


def _chat_model() -> str:
    if CHAT_MODEL:
        return CHAT_MODEL
    return _build_model()


def _configured() -> bool:
    if PROVIDER == "ollama":
        return True
    if PROVIDER == "groq":
        return bool(GROQ_API_KEY)
    if PROVIDER == "openai":
        return bool(OPENAI_API_KEY)
    return False


def get_status() -> dict[str, Any]:
    tier = "pro" if _is_cloud() and _configured() else "local"
    quality = "high" if tier == "pro" else "basic"
    return {
        "ai_configured": _configured() or PROVIDER == "ollama",
        "provider": PROVIDER,
        "model": _build_model(),
        "build_mode": BUILD_MODE,
        "quality_tier": quality,
        "is_cloud": _is_cloud() and _configured(),
        "message": _status_message(),
    }


def _status_message() -> str:
    if PROVIDER == "groq" and not GROQ_API_KEY:
        return "Add GROQ_API_KEY for fast, high-quality builds (free at console.groq.com)"
    if PROVIDER == "openai" and not OPENAI_API_KEY:
        return "Add OPENAI_API_KEY for best quality (platform.openai.com)"
    if PROVIDER == "ollama":
        return "Local AI — slower and lower quality than cloud. Use Groq or OpenAI for Base44-level results."
    if _is_cloud():
        return "Cloud AI — fast, high-quality website generation"
    return "Configure AI in .env"


def _chat(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    client = _client()
    if not client:
        raise RuntimeError(_status_message())

    kwargs: dict[str, Any] = {
        "model": model or _chat_model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if PROVIDER == "ollama":
        kwargs["extra_body"] = {"options": {"num_predict": 4096, "num_ctx": 8192}}

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def _generate_via_template(prompt: str) -> dict[str, str]:
    """Fast path: AI fills JSON → pro template renders HTML/CSS. Works great on cloud."""
    raw = _chat(
        [
            {"role": "system", "content": CUSTOMIZE_SYSTEM},
            {"role": "user", "content": f"Customize the website for:\n\n{prompt.strip()}"},
        ],
        model=_build_model(),
        temperature=0.6,
        max_tokens=2048,
    )
    data = _extract_customization_json(raw)
    if not data.get("hero_title") and not data.get("brand_name"):
        raise ValueError("AI returned invalid customization. Check your API key and try again.")
    return render_from_customization(data)


def generate_website(prompt: str, design_image: bytes | None = None, mime: str = "image/png") -> dict[str, str]:
    if design_image and not _is_cloud():
        raise ValueError("Image-to-design needs OpenAI or Groq with a vision model. Use text prompts with Ollama.")

    if design_image and PROVIDER == "openai":
        return _generate_vision_openai(prompt, design_image, mime)

    return _generate_via_template(prompt)


def _generate_vision_openai(prompt: str, image: bytes, mime: str) -> dict[str, str]:
    client = _client()
    if not client:
        raise RuntimeError("OpenAI required for image input")
    b64 = base64.standard_b64encode(image).decode("ascii")
    raw = _chat(
        [
            {"role": "system", "content": CUSTOMIZE_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Match this design:\n\n{prompt}"},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            },
        ],
        model=os.getenv("OPENAI_VISION_MODEL", "gpt-4o"),
        temperature=0.5,
    )
    return render_from_customization(_extract_customization_json(raw))


def learn_chat(message: str, history: list[dict[str, str]]) -> str:
    messages: list[dict[str, Any]] = [{"role": "system", "content": LEARN_SYSTEM}]
    for turn in history[-20:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": message})
    return _chat(messages, temperature=0.7)


def explain_website(html: str, css: str, js: str, question: str = "") -> str:
    user = f"HTML:\n{html[:10000]}\n\nCSS:\n{css[:10000]}\n\nJS:\n{js[:6000]}"
    if question.strip():
        user += f"\n\nQuestion: {question}"
    return _chat(
        [{"role": "system", "content": EXPLAIN_SYSTEM}, {"role": "user", "content": user}],
        temperature=0.4,
    )


def demo_site() -> dict[str, str]:
    return render_from_customization(
        {
            "brand_name": "WebBilder",
            "badge_text": "Demo",
            "hero_title": "Professional sites need cloud AI",
            "hero_subtitle": "Add a free Groq API key in .env for fast, high-quality results like Base44.",
            "cta_text": "Set up Groq",
            "features_title": "Why cloud?",
            "features_subtitle": "Base44 uses powerful cloud models — not small local ones.",
            "feature_1_title": "10–30 sec",
            "feature_1_text": "Groq generates your site in seconds, not minutes.",
            "feature_2_title": "Pro design",
            "feature_2_text": "Template + smart AI = polished layouts every time.",
            "feature_3_title": "Free tier",
            "feature_3_text": "Groq offers a generous free API at console.groq.com",
            "about_title": "How to upgrade",
            "about_text": "Copy .env.example to .env, add GROQ_API_KEY, set AI_PROVIDER=groq, restart.",
            "accent": "#6366f1",
            "accent_hover": "#4f46e5",
        }
    )
