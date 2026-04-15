"""
GIF Suggester – Architecture B (generative intent + zero-shot re-ranking)
=========================================================================
Pipeline per request:
  1. LLM intent extraction → Qwen2.5-0.5B-Instruct reads the full chat and
                             generates a GIF search query, emotion, alternatives,
                             and a vivid description of the ideal reaction GIF.
  2. Klipy API             → search with generated queries, fetch candidates
  3. CLIP (zero-shot)      → re-rank candidates using the LLM description as
                             the text embedding (richer than a raw emotion label)
  4. Return top-9 GIFs with scores

No training, no FAISS index, no GPU required (runs on CPU).
"""

import os
import json
import time
import io
import logging
from typing import Optional

import requests
import numpy as np
import torch
import open_clip
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForCausalLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

KLIPY_API_KEY   = os.environ.get("KLIPY_API_KEY", "")
KLIPY_BASE      = "https://api.klipy.com/api/v1"
KLIPY_CUSTOMER  = "gifsuggester-app"
CLIP_MODEL      = "ViT-B-32"
CLIP_PRETRAINED = "openai"
LM_MODEL_ID     = "Qwen/Qwen2.5-0.5B-Instruct"
TOP_FETCH       = 15   # how many GIFs to fetch from Klipy
TOP_RETURN      = 9    # how many to return after CLIP re-ranking

# ── Load models once at startup ───────────────────────────────────────────────

_device = "cuda" if torch.cuda.is_available() else "cpu"

log.info("Loading CLIP model %s (%s)…", CLIP_MODEL, CLIP_PRETRAINED)
_model, _, _preprocess = open_clip.create_model_and_transforms(
    CLIP_MODEL, pretrained=CLIP_PRETRAINED, device=_device
)
_tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
_model.eval()
log.info("CLIP loaded on %s", _device)

log.info("Loading LLM for intent extraction (%s)…", LM_MODEL_ID)
_lm_tokenizer = AutoTokenizer.from_pretrained(LM_MODEL_ID)
_lm_model = AutoModelForCausalLM.from_pretrained(
    LM_MODEL_ID,
    dtype=torch.float16 if _device == "cuda" else torch.float32,
).to(_device)
_lm_model.eval()
log.info("LLM loaded on %s", _device)

# ── Flask app ─────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────────────────────────────────────
# Intent extraction — Qwen2.5-0.5B-Instruct reads the full conversation and
# generates a structured JSON with search queries and a vivid GIF description.
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a GIF recommendation assistant. Given a chat conversation, respond with \
a JSON object with exactly these keys:
  "query"       – a specific 5-8 word GIF search query that captures the moment
  "emotion"     – one precise emotion word (be specific: e.g. "mortified", \
"triumphant", "exasperated", not just "sad")
  "alt_queries" – array of exactly 2 alternative search queries (different angles)
  "description" – one vivid sentence describing the perfect reaction GIF

Output only valid JSON. No explanation, no markdown, no code blocks."""


def extract_intent(messages: list[str]) -> dict:
    """Use Qwen2.5-0.5B-Instruct to generate GIF search queries from the conversation."""
    conv = "\n".join(f"{i + 1}. {m}" for i, m in enumerate(messages))
    user_msg = f"Conversation:\n{conv}"

    chat = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]
    text = _lm_tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    inputs = _lm_tokenizer(text, return_tensors="pt").to(_device)

    with torch.no_grad():
        out = _lm_model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,                          # greedy — more reliable for JSON
            pad_token_id=_lm_tokenizer.eos_token_id,
        )

    generated = _lm_tokenizer.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    log.info("LLM raw output: %s", generated)

    # Parse JSON — strip markdown fences if the model added them anyway
    raw = generated
    if "```" in raw:
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else parts[0]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        data = json.loads(raw.strip())
    except Exception:
        log.warning("LLM output not valid JSON, using text fallbacks. Output was: %s", generated)
        data = {}

    query       = str(data.get("query") or " ".join(messages[-1].split()[:6]))
    emotion     = str(data.get("emotion") or "neutral").lower()
    alt_queries = data.get("alt_queries") or []
    description = str(data.get("description") or query)

    queries = [query] + [str(q) for q in alt_queries if q]

    return {
        "emotion":     emotion,
        "intent":      emotion,
        "queries":     queries[:3],
        "mood":        emotion,
        "description": description,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Klipy API helpers
# ─────────────────────────────────────────────────────────────────────────────

def search_klipy(query: str, limit: int = TOP_FETCH) -> list[dict]:
    """Search Klipy and return raw GIF objects."""
    if not KLIPY_API_KEY:
        return []
    try:
        r = requests.get(
            f"{KLIPY_BASE}/{KLIPY_API_KEY}/gifs/search",
            params={"q": query, "per_page": limit, "customer_id": KLIPY_CUSTOMER},
            timeout=6,
        )
        r.raise_for_status()
        payload = r.json()
        outer = payload.get("data") if isinstance(payload, dict) else None
        items = outer.get("data") if isinstance(outer, dict) else outer
        log.info("search '%s' → %d GIFs", query, len(items) if isinstance(items, list) else 0)
        return items if isinstance(items, list) else []
    except Exception as e:
        log.warning("Klipy search failed for '%s': %s", query, e)
        return []


def klipy_trending(limit: int = TOP_FETCH) -> list[dict]:
    """Fallback: return Klipy trending GIFs."""
    if not KLIPY_API_KEY:
        return []
    try:
        r = requests.get(
            f"{KLIPY_BASE}/{KLIPY_API_KEY}/gifs/trending",
            params={"per_page": limit, "customer_id": KLIPY_CUSTOMER},
            timeout=6,
        )
        r.raise_for_status()
        payload = r.json()
        outer = payload.get("data") if isinstance(payload, dict) else None
        items = outer.get("data") if isinstance(outer, dict) else outer
        log.info("trending → %d GIFs", len(items) if isinstance(items, list) else 0)
        return items if isinstance(items, list) else []
    except Exception as e:
        log.warning("Klipy trending failed: %s", e)
        return []


def extract_gif_meta(g: dict) -> dict:
    """Pull out the fields we care about from a raw Klipy object."""
    ff = g.get("file", {})  # Klipy uses "file" not "file_formats"

    # Pick URLs by quality tier: hd > md > sm > xs
    def pick_url(fmt: str) -> str:
        for size in ("hd", "md", "sm", "xs"):
            url = ff.get(size, {}).get(fmt, {})
            if isinstance(url, dict):
                url = url.get("url", "")
            if url:
                return url
        return ""

    full    = pick_url("gif") or pick_url("webp")
    preview = ff.get("md", {}).get("gif", {}).get("url", "") or pick_url("gif")
    still   = ff.get("sm", {}).get("jpg", {}).get("url", "") or ff.get("xs", {}).get("jpg", {}).get("url", "") or preview
    small   = ff.get("sm", {}).get("gif", {}).get("url", "") or ff.get("xs", {}).get("gif", {}).get("url", "") or preview

    return {
        "id":      str(g.get("id", "")),
        "title":   g.get("title", "") or g.get("slug", ""),
        "url":     full,
        "preview": preview,
        "still":   still,
        "small":   small,
        "source":  f"https://klipy.com/gif/{g.get('slug', g.get('id', ''))}",
        "tags":    g.get("tags", []),
    }


def deduplicate(gifs: list[dict]) -> list[dict]:
    seen, out = set(), []
    for g in gifs:
        if not isinstance(g, dict):
            continue
        gid = str(g.get("id", ""))
        if gid and gid not in seen:
            seen.add(gid)
            out.append(g)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# CLIP helpers
# ─────────────────────────────────────────────────────────────────────────────

def gif_to_pil(url: str) -> Optional[Image.Image]:
    """Download a GIF/image URL and return the first frame as PIL Image."""
    try:
        r = requests.get(url, timeout=6)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content))
        try:
            img.seek(0)  # first frame of animated GIF
        except EOFError:
            pass
        return img.convert("RGB")
    except Exception:
        return None


def clip_encode_text(text: str) -> np.ndarray:
    tokens = _tokenizer([text]).to(_device)
    with torch.no_grad():
        feat = _model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()[0]


def clip_encode_image(img: Image.Image) -> Optional[np.ndarray]:
    try:
        tensor = _preprocess(img).unsqueeze(0).to(_device)
        with torch.no_grad():
            feat = _model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy()[0]
    except Exception:
        return None


def clip_rerank(gifs: list[dict], query_vec: np.ndarray) -> list[dict]:
    """Download the first frame of each GIF, score with CLIP, return sorted."""
    results = []
    for meta in gifs:
        url = meta["small"] or meta["preview"]
        if not url:
            results.append({**meta, "score": 0.0})
            continue
        img = gif_to_pil(url)
        if img is None:
            results.append({**meta, "score": 0.0})
            continue
        img_vec = clip_encode_image(img)
        if img_vec is None:
            results.append({**meta, "score": 0.0})
            continue
        score = float(np.dot(query_vec, img_vec))
        results.append({**meta, "score": round(score, 4)})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# API routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":           "ok",
        "clip_device":      _device,
        "lm_model":         LM_MODEL_ID,
        "klipy_configured": bool(KLIPY_API_KEY),
    })


@app.route("/suggest", methods=["POST"])
def suggest():
    """
    POST /suggest
    Body: { "messages": ["msg1", "msg2", ...] }
    Returns: { "gifs": [...], "intent": {...}, "timing": {...} }
    """
    t0 = time.time()
    body = request.get_json(force=True) or {}
    messages = body.get("messages", [])
    extra_prompt = str(body.get("extra_prompt") or "").strip()

    if not messages:
        return jsonify({"error": "messages array required"}), 400

    # Step 1 – intent extraction (local)
    log.info("Extracting intent from %d messages", len(messages))
    intent = extract_intent(messages)
    intent["extra_prompt"] = extra_prompt
    t1 = time.time()
    log.info("Intent: %s (%.2fs)", intent, t1 - t0)

    # Step 2 – Klipy search with multiple queries
    queries = intent.get("queries", [" ".join(messages[-1].split()[:5])])
    all_gifs_raw = []
    for q in queries[:3]:
        all_gifs_raw.extend(search_klipy(q, limit=8))

    all_gifs_raw = deduplicate(all_gifs_raw)

    if not all_gifs_raw:
        log.warning("No GIFs found, falling back to trending")
        all_gifs_raw = klipy_trending(limit=TOP_FETCH)

    log.info("all_gifs_raw count before meta extraction: %d", len(all_gifs_raw))
    metas = [extract_gif_meta(g) for g in all_gifs_raw[:TOP_FETCH]]
    t2 = time.time()
    if metas:
        log.info("Sample GIF meta: %s", {k: v for k, v in metas[0].items() if k != "tags"})
    log.info("Fetched %d GIFs from Klipy (%.2fs)", len(metas), t2 - t1)

    # Step 3 – CLIP query embedding
    # Use the LLM's description — it's a full sentence, much richer than
    # a raw emotion label, and CLIP handles natural language well.
    base_description = intent.get("description") or f"{intent.get('emotion', '')} {queries[0]}"
    clip_query = f"{base_description}, {extra_prompt} style" if extra_prompt else base_description
    if extra_prompt:
        log.info("Style modifier: %s", extra_prompt)
    query_vec = clip_encode_text(clip_query)

    # Step 4 – CLIP re-rank
    log.info("Re-ranking %d GIFs with CLIP…", len(metas))
    ranked = clip_rerank(metas, query_vec)
    t3 = time.time()
    log.info("Re-ranking done (%.2fs)", t3 - t2)

    top = ranked[:TOP_RETURN]

    return jsonify({
        "gifs":   top,
        "intent": intent,
        "query":  clip_query,
        "timing": {
            "intent_ms": round((t1 - t0) * 1000),
            "giphy_ms":  round((t2 - t1) * 1000),
            "clip_ms":   round((t3 - t2) * 1000),
            "total_ms":  round((t3 - t0) * 1000),
        }
    })


@app.route("/trending", methods=["GET"])
def trending():
    """GET /trending – returns current Klipy trending GIFs."""
    gifs = klipy_trending(limit=12)
    return jsonify({"gifs": [extract_gif_meta(g) for g in gifs]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting GIF Suggester on port %d | Klipy: %s | Device: %s",
             port, "configured" if KLIPY_API_KEY else "NOT SET", _device)
    app.run(host="0.0.0.0", port=port, debug=False)
