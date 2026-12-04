import os
import json
import re
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse, Response
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, Request, HTTPException, Depends, Form
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from supabase import create_client, Client
from google import genai
from google.genai import types
import httpx
from dotenv import load_dotenv
# Every URL fetched on a caller's behalf goes through net_safety: public
# https hosts only, no redirects, size-capped.
from net_safety import UnsafeURL, fetch_public_bytes
from pydantic import BaseModel
from typing import List

from pydantic import create_model, Field
from typing import List, Optional, Any

def create_dynamic_model(schema: List[dict], model_name: str = "DynamicContent") -> Any:
    """Create a Pydantic model from a schema definition."""
    fields = {}
    for field_def in schema:
        field_name = field_def["name"]
        field_type = field_def.get("type", "str")
        required = field_def.get("required", False)
        
        # Map type string to Python type
        type_map = {
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "List[str]": List[str],
            "List[int]": List[int],
            "List[float]": List[float],
        }
        py_type = type_map.get(field_type, str)
        
        # If not required, make it Optional with default None
        if not required:
            py_type = Optional[py_type]
            fields[field_name] = (py_type, Field(None))
        else:
            fields[field_name] = (py_type, ...)
    
    return create_model(model_name, **fields)

class BrochureContent(BaseModel):
    headline: str
    tagline: str
    intro_paragraph: str
    features: List[str]   # 3-4 bullet points
    cta_text: str

load_dotenv()

# ==================== Google Cloud Infrastructure (Firestore + Storage) ====================
from gcp_client import (
    SupabaseGCPAdapter,
    get_firestore_client,
    get_storage_client,
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
    ODA_BRAIN_BUCKET,
    BROCHURES_BUCKET
)

# Use GCP Native Adapter (Firestore + Cloud Storage)
supabase = SupabaseGCPAdapter()
db = get_firestore_client()

# ==================== Generation Backend ====================
ADMIN_USER_ID = os.getenv("ADMIN_USER_ID", "fc6f2b43-739c-4e8e-9e67-bd2389288922")
MAIN_BACKEND_URL = os.getenv("MAIN_BACKEND_URL", "https://musa-ai-backend-1045664496839.us-central1.run.app")

# ==================== Gemini & OpenRouter ====================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# ==================== FastAPI ====================
app = FastAPI(title="Odaflux Internal Portal", description="Admin & agent portal (Powered by Google Cloud)")

@app.get("/health")
async def health():
    try:
        res = supabase.table("authorized_users").select("id").limit(1).execute()
        db_status = "connected" if res.data else "connected (empty)"
    except Exception as e:
        db_status = f"error: {str(e)}"

    return {
        "status": "ok",
        "database": "Google Cloud Firestore",
        "storage": "Google Cloud Storage",
        "buckets": [ODA_BRAIN_BUCKET, BROCHURES_BUCKET],
        "firestore_status": db_status,
        "service": "my-portal"
    }

@app.get("/debug/env")
async def debug_env():
    import os
    return {
        "DATABASE": "Google Cloud Firestore (betcare)",
        "STORAGE": "Google Cloud Storage",
        "ODA_BRAIN_BUCKET": ODA_BRAIN_BUCKET,
        "BROCHURES_BUCKET": BROCHURES_BUCKET,
        "MAIN_BACKEND_URL": MAIN_BACKEND_URL,
        "GEMINI_API_KEY_CONFIGURED": bool(GEMINI_API_KEY),
        "ALL_ENV_KEYS": list(os.environ.keys())
    }

templates = Jinja2Templates(directory="templates")

# ==================== Auth Dependency & Login ====================
import login_limiter
import secrets as _secrets
# Never matches anything; only used to spend the same PBKDF2 time on
# unknown emails as on real ones.
_DUMMY_PASSWORD_HASH = hash_password(_secrets.token_hex(16))


@app.post("/api/auth/login")
async def auth_login(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "Email and password required")
    email = str(body.get("email") or "").strip().lower()
    password = str(body.get("password") or "")
    if not email or not password:
        raise HTTPException(400, "Email and password required")
    if len(email) > 254 or len(password) > 1024:
        raise HTTPException(400, "Email or password too long")

    # Throttle before touching the password, counted per email in Firestore
    # so it holds across instances and parallel requests (see login_limiter).
    allowed, retry_after = login_limiter.reserve_attempt(db, email)
    if not allowed:
        minutes = max(1, (retry_after + 59) // 60)
        raise HTTPException(
            429,
            f"Too many login attempts. Try again in {minutes} minute{'s' if minutes != 1 else ''}.",
            headers={"Retry-After": str(retry_after)},
        )

    res = supabase.table("authorized_users").select("*").eq("email", email).execute()
    user_data = res.data[0] if res.data else None
    # An account with no password hash must not be usable: previously this
    # skipped the check entirely, so any password logged into such an account.
    pwd_hash = (user_data or {}).get("password_hash")
    # Always run one PBKDF2 check, against a throwaway hash when there is no
    # real one, so response time does not reveal which emails exist.
    password_ok = verify_password(password, pwd_hash or _DUMMY_PASSWORD_HASH)
    if not user_data or not pwd_hash or not password_ok:
        raise HTTPException(401, "Invalid email or password")
    login_limiter.clear(db, email)

    try:
        token = create_access_token({
            "sub": email,
            "id": user_data.get("id"),
            "role": user_data.get("role", "worker")
        })
    except RuntimeError as e:
        # JWT_SECRET unset: refuse clearly rather than sign with a known key.
        raise HTTPException(503, str(e))
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user_data.get("id"),
            "email": email,
            "role": user_data.get("role", "worker")
        }
    }

async def get_current_user(request: Request):
    auth_header = request.headers.get("Authorization", "")
    token = auth_header.replace("Bearer ", "").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    
    payload = decode_access_token(token)
    if not payload or not payload.get("sub"):
        raise HTTPException(status_code=401, detail="Invalid token")
    
    email = payload["sub"].strip().lower()
    res = supabase.table("authorized_users").select("id, role").eq("email", email).execute()
    if not res.data:
        raise HTTPException(status_code=403, detail="Access denied")
    
    return {"id": res.data[0]["id"], "email": email, "role": res.data[0].get("role", "worker")}

async def admin_required(current_user=Depends(get_current_user)):
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin rights required")
    return current_user

# ==================== Helper: Call LLM (Gemini or OpenRouter) ====================
def _gemini_api_version(model_name: str) -> str:
    return "v1beta"

async def call_llm(model_name: str, system_prompt: str, user_prompt: str, image_url: Optional[str] = None, image_base64: Optional[str] = None, temperature: float = 0.7) -> str:
    # Direct Gemini
    if model_name.startswith("gemini-"):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY missing")
        client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": _gemini_api_version(model_name)})
        parts = [system_prompt + "\n\n" + user_prompt]
        if image_url:
            # download image (public https only, size-capped, image/* only)
            img_bytes, mime = await fetch_public_bytes(image_url, content_type_prefix="image/")
            parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))
        elif image_base64:
            # decode base64
            import base64
            img_data = base64.b64decode(image_base64)
            parts.append(types.Part.from_bytes(data=img_data, mime_type="image/jpeg"))
        response = await client.aio.models.generate_content(
            model=model_name,
            contents=parts,
            config=types.GenerateContentConfig(temperature=temperature)
        )
        return response.text
    else:
        # OpenRouter
        if not OPENROUTER_API_KEY:
            raise ValueError("OPENROUTER_API_KEY missing")
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        }
        messages = [{"role": "user", "content": system_prompt + "\n\n" + user_prompt}]
        if image_url:
            messages[0]["content"] = [
                {"type": "text", "text": system_prompt + "\n\n" + user_prompt},
                {"type": "image_url", "image_url": {"url": image_url}}
            ]
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

# ==================== API Routes ====================
@app.get("/api/agents")
async def list_agents(user=Depends(get_current_user)):
    res = supabase.table("agent_prompts").select("*").execute()
    return {"agents": res.data}

@app.post("/api/run-agent")
async def run_agent(request: Request, user=Depends(get_current_user)):
    body = await request.json()
    image_url = body.get("image_url")
    agent_slug = body.get("agent_slug")
    human_context = body.get("human_context", "")
    if not image_url or not agent_slug:
        raise HTTPException(400, "Missing image_url or agent_slug")
    # fetch agent
    agent_res = supabase.table("agent_prompts").select("*").eq("slug", agent_slug).execute()
    if not agent_res.data:
        raise HTTPException(404, "Agent not found")
    agent = agent_res.data[0]
    model = agent["model_name"]
    system_prompt = agent["system_prompt"]
    user_prompt_template = agent.get("user_prompt_template", "")
    if user_prompt_template:
        user_prompt = user_prompt_template.replace("{human_context}", human_context)
    else:
        user_prompt = human_context
    try:
        analysis = await call_llm(model, system_prompt, user_prompt, image_url=image_url, temperature=agent.get("temperature", 0.7))
        return {"analysis": analysis}
    except UnsafeURL as e:
        raise HTTPException(400, f"Image URL refused: {e}")
    except Exception as e:
        raise HTTPException(500, f"LLM error: {str(e)}")

@app.post("/api/save-annotation")
async def save_annotation(request: Request, user=Depends(get_current_user)):
    body = await request.json()
    image_url = body.get("image_url")
    human_context = body.get("human_context", "")
    ai_analysis = body.get("ai_analysis", "")
    agent_slug = body.get("agent_slug")
    if not image_url:
        raise HTTPException(400, "image_url required")
    # Insert into human_labels or user_annotations (choose table)
    # Using user_annotations (ensure table exists)
    data = {
        "image_url": image_url,
        "user_id": user["id"],
        "agent_slug": agent_slug,
        "human_context": human_context,
        "ai_analysis": ai_analysis,
        "created_at": "now()"
    }
    res = supabase.table("user_annotations").insert(data).execute()
    return {"status": "ok"}

@app.get("/api/image/next")
async def next_image(user=Depends(get_current_user)):
    # Get an image from oda-brain that hasn't been annotated yet by this user
    # Complex: we need to exclude already annotated images. Simplified: get a random unannotated.
    # We'll query user_annotations and exclude those image_urls.
    annotated = supabase.table("user_annotations").select("image_url").eq("user_id", user["id"]).execute()
    annotated_urls = [row["image_url"] for row in annotated.data] if annotated.data else []
    # We need a list of all image URLs in oda-brain. For simplicity, we can scan the bucket dynamically.
    # But that's heavy. Instead, assume we have a table `context_images` with all known image URLs.
    # Let's use context_images as source.
    query = supabase.table("context_images").select("image_url").limit(100)
    if annotated_urls:
        # Not in annotated_urls
        query = query.not_("image_url", "in", f"({','.join(annotated_urls)})")
    res = query.execute()
    if not res.data:
        return {"image": None}
    import random
    img = random.choice(res.data)
    return {"image": img}

# ==================== Template Factory Endpoints ====================
MEDIA_TYPES = ("Image", "Video", "Audio")


def _parse_idea_list(ai_text: str, max_ideas: int = 20) -> List[Dict[str, str]]:
    """Extract a JSON array of template ideas from LLM output, never executing it.

    Tolerates markdown code fences around the JSON. Drops entries that are not
    objects or have no title, and clamps field lengths.
    """
    text = re.sub(r'```(?:json)?\s*', '', ai_text or '').replace('```', '')
    match = re.search(r'\[[\s\S]*\]', text)
    if not match:
        raise ValueError("No JSON array found in AI response")
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError as e:
        raise ValueError(f"AI response was not valid JSON: {e.msg}")
    if not isinstance(parsed, list):
        raise ValueError("AI response was not a JSON array")
    ideas = []
    for item in parsed[:max_ideas]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()[:200]
        if not title:
            continue
        media = str(item.get("media_type") or "Image").strip().capitalize()
        ideas.append({
            "title": title,
            "description": str(item.get("description") or "").strip()[:2000],
            "media_type": media if media in MEDIA_TYPES else "Image",
        })
    if not ideas:
        raise ValueError("AI response contained no usable ideas")
    return ideas


@app.post("/api/template/stage1")
async def stage1_generate_ideas(request: Request, user=Depends(get_current_user)):
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    system = "You are an expert product manager. Generate 5 fresh template ideas for an AI image/video generation platform, focusing on Ethiopian and African cultural themes. Return ONLY a valid JSON array with fields: title, description, media_type (Image/Video/Audio)."
    user_prompt = "Generate creative template ideas for the Ethiopian market."
    model = body.get("model") or "gemini-3.1-flash-lite-preview"
    try:
        ai_text = await call_llm(model, system, user_prompt, temperature=0.8)
        # Parse as JSON only. This used eval(), which executed whatever the
        # model returned as Python on the server; any worker picks the model.
        ideas = _parse_idea_list(ai_text)
        for idea in ideas:
            supabase.table("template_idea").insert({
                "stage": "raw",
                "title": idea["title"],
                "description": idea["description"],
                "prompt_template": idea["description"],
                "media_type": idea["media_type"],
                "raw_input_analysis": {"source": "ai_generation"}
            }).execute()
        return {"count": len(ideas)}
    except Exception as e:
        raise HTTPException(500, str(e))

# Stage 2 generation paths:
#
# SINGLE-PASS (Image/Video + no brief_agent_id):
#   Skip the creative brief. Call the JSON agent (or hardcoded p2 prompt)
#   directly with the raw idea title + description.
#
# TWO-PASS (brief_agent_id provided, or non-Image/Video media_type):
#   Pass 1 — brief agent (or hardcoded) writes a creative brief.
#   Pass 2 — JSON agent (or hardcoded) converts that brief to structured JSON.
#
# Model priority: agent row model_name (if non-empty) → stage2_model fallback.
@app.post("/api/template/stage2")
async def stage2_convert_ideas(request: Request, user=Depends(get_current_user)):
    body = await request.json()
    idea_ids = body.get("idea_ids", [])
    stage2_model = body.get("model") or "gemini-3.1-flash-lite-preview"
    brief_agent_id = body.get("brief_agent_id")
    if not idea_ids:
        raise HTTPException(400, "No idea IDs")
    import json as _json

    # Load brief agent (and its linked JSON agent) if provided
    brief_agent = None
    json_agent = None
    if brief_agent_id:
        agent_res = supabase.table("agent_prompts").select("*").eq("id", brief_agent_id).execute()
        if agent_res.data:
            brief_agent = agent_res.data[0]
            json_agent_id = brief_agent.get("json_agent_id")
            if json_agent_id:
                ja_res = supabase.table("agent_prompts").select("*").eq("id", json_agent_id).execute()
                if ja_res.data:
                    json_agent = ja_res.data[0]

    def extract_json_obj(text: str) -> dict:
        text = re.sub(r'```(?:json)?\s*', '', text).replace('```', '')
        match = re.search(r'\{[\s\S]*\}', text)
        if not match:
            raise ValueError("No JSON object found in AI response")
        return _json.loads(match.group())

    def pick_model(agent_row, fallback: str) -> str:
        """Use agent model_name when non-empty, otherwise use the dropdown fallback."""
        if agent_row:
            m = (agent_row.get("model_name") or "").strip()
            if m:
                return m
        return fallback

    _hardcoded_p2 = (
        "You are an AI prompt engineer. Return ONLY a valid JSON object (no markdown, no explanation) with these keys: "
        "title (string), description (string), prompt_template (string with {{placeholders}}), "
        "intent_type (string, e.g. 'marketing', 'educational', 'artistic'), "
        "target_user (string, e.g. 'photographer', 'marketer'), "
        "fields (array of objects with: field_name, field_label, field_type, placeholder, is_required, options, "
        "variable_key (snake_case string matching the {{placeholder}}), variable_values (array of 2-3 example strings)). "
        "For fields with field_type 'select', include an 'options' array (list of strings) with 4-6 plausible choices. "
        "For all other field types, set options to []."
    )

    res = supabase.table("template_idea").select("*").in_("id", idea_ids).execute()
    ideas = res.data
    created = 0
    errors = []

    for idea in ideas:
        try:
            media_type = idea.get("media_type", "Image")
            single_pass = (media_type in ("Image", "Video")) and not brief_agent_id

            if single_pass:
                # ── Single-pass: skip brief, call JSON agent directly ─────
                p2_system = json_agent.get("system_prompt", _hardcoded_p2) if json_agent else _hardcoded_p2
                p2_model  = pick_model(json_agent, stage2_model)
                p2_temp   = float(json_agent.get("temperature") or 0.5) if json_agent else 0.5
                usr2 = (
                    f"Generate a template for this use case:\n"
                    f"{idea.get('title','')}\n{idea.get('description','')}\n"
                    f"Media type: {media_type}"
                )
                raw_json = await call_llm(p2_model, p2_system, usr2, temperature=p2_temp)
            else:
                # ── Two-pass: brief → JSON ────────────────────────────────
                p1_system = brief_agent.get("system_prompt", "You are a senior creative director. Write a creative brief for this template idea.") if brief_agent else "You are a senior creative director. Write a creative brief for this template idea."
                p1_model  = pick_model(brief_agent, stage2_model)
                p1_temp   = float(brief_agent.get("temperature") or 0.7) if brief_agent else 0.7
                usr1 = f"Idea: {idea.get('title','')}\n{idea.get('description','')}\nMedia: {media_type}"
                brief = await call_llm(p1_model, p1_system, usr1, temperature=p1_temp)

                p2_system = json_agent.get("system_prompt", _hardcoded_p2) if json_agent else _hardcoded_p2
                p2_model  = pick_model(json_agent, stage2_model)
                p2_temp   = float(json_agent.get("temperature") or 0.5) if json_agent else 0.5
                usr2 = f"Brief:\n{brief}\nMedia type: {media_type}"
                raw_json = await call_llm(p2_model, p2_system, usr2, temperature=p2_temp)

            enriched = extract_json_obj(raw_json)

            # ── Placeholder validation ────────────────────────────────────
            # Only hard-fail on missing_fields: a {{placeholder}} with no
            # matching field means the prompt can never be filled correctly.
            # Orphan fields (UI-only inputs like headline_text, color_palette)
            # are valid — they may be used client-side and not in the prompt.
            prompt_template = enriched.get("prompt_template") or idea.get("description", "")
            placeholders_in_template = set(re.findall(r'\{\{(\w+)\}\}', prompt_template))
            field_names = {f.get("field_name", "") for f in enriched.get("fields", [])}
            missing_fields = placeholders_in_template - field_names
            orphan_fields  = field_names - placeholders_in_template
            if missing_fields:
                errors.append({"idea_id": idea.get("id"), "error": f"Placeholder mismatch — placeholders without fields: {sorted(missing_fields)}"})
                continue
            if orphan_fields:
                print(f"[stage2] idea {idea.get('id')}: UI-only fields (no placeholder): {sorted(orphan_fields)}")

            tpl_data = {
                "title":             enriched.get("title") or idea.get("title", ""),
                "description":       enriched.get("description") or idea.get("description", ""),
                "prompt_template":   prompt_template,
                "media_type":        media_type,
                "is_published":      False,
                "creator_id":        "cf47617f-a205-46ab-9268-d8b816a54758",
                "base_price_tokens": 10,
            }

            tpl_res = supabase.table("creator_templates").insert(tpl_data).execute()
            if tpl_res.data:
                template_id = tpl_res.data[0]["id"]
                for idx, field in enumerate(enriched.get("fields", [])):
                    supabase.table("template_fields").insert({
                        "template_id":    template_id,
                        "field_name":     field.get("field_name", f"field_{idx}"),
                        "field_label":    field.get("field_label") or field.get("field_name", f"Field {idx}"),
                        "field_type":     field.get("field_type", "text"),
                        "placeholder":    field.get("placeholder", ""),
                        "is_required":    bool(field.get("is_required", True)),
                        "options":        field.get("options", []),
                        "variable_key":   field.get("variable_key", ""),
                        "variable_values": field.get("variable_values", []),
                        "display_order":  idx,
                    }).execute()
                supabase.table("template_idea").update({"stage": "processed"}).eq("id", idea["id"]).execute()
                created += 1
        except Exception as e:
            errors.append({"idea_id": idea.get("id"), "error": str(e)})

    return {"created": created, "errors": errors}

# ==================== Template CRUD & Test Endpoints ====================
@app.get("/api/templates")
async def list_templates(published: Optional[bool] = None, user=Depends(get_current_user)):
    query = supabase.table("creator_templates").select(
        "id, title, description, media_type, is_published, before_image_url, after_image_url, prompt_template, created_at"
    ).order("created_at", desc=True)
    if published is not None:
        query = query.eq("is_published", published)
    res = query.execute()
    return {"templates": res.data}

@app.get("/api/templates/{template_id}")
async def get_template(template_id: str, user=Depends(get_current_user)):
    tpl_res = supabase.table("creator_templates").select("*").eq("id", template_id).execute()
    if not tpl_res.data:
        raise HTTPException(404, "Template not found")
    fields_res = supabase.table("template_fields").select("*").eq("template_id", template_id).order("display_order").execute()
    return {"template": tpl_res.data[0], "fields": fields_res.data}

@app.patch("/api/templates/{template_id}")
async def update_template(template_id: str, request: Request, user=Depends(get_current_user)):
    data = await request.json()
    allowed = ["before_image_url", "after_image_url", "is_published", "title", "description"]
    update_data = {k: v for k, v in data.items() if k in allowed}
    if not update_data:
        raise HTTPException(400, "No valid fields to update")
    res = supabase.table("creator_templates").update(update_data).eq("id", template_id).execute()
    return {"template": res.data[0] if res.data else {}}

@app.post("/api/template/test")
async def test_template_generation(request: Request, user=Depends(get_current_user)):
    body = await request.json()
    template_id = body.get("template_id")
    field_values = body.get("field_values", {})
    model = body.get("model", "gemini-3.1-flash-lite-preview")
    if not template_id:
        raise HTTPException(400, "template_id required")
    tpl_res = supabase.table("creator_templates").select("*").eq("id", template_id).execute()
    if not tpl_res.data:
        raise HTTPException(404, "Template not found")
    template = tpl_res.data[0]
    # Build final prompt by replacing {{placeholders}}
    prompt = template.get("prompt_template", "")
    for key, value in field_values.items():
        prompt = prompt.replace(f"{{{{{key}}}}}", value)
    # Refine the prompt with LLM
    sys_prompt = "You are an expert AI image prompt engineer. Enhance this prompt for high-quality AI image generation. Return ONLY the enhanced prompt text, no labels or explanation."
    try:
        refined = await call_llm(model, sys_prompt, prompt, temperature=0.7)
    except Exception as e:
        refined = prompt  # fallback: return raw prompt
    return {"final_prompt": prompt, "refined_prompt": refined}

@app.post("/api/template/generate")
async def generate_template_asset(request: Request, user=Depends(get_current_user)):
    """Generate an actual asset from a template using the main AI generation API."""
    body = await request.json()
    template_id = body.get("template_id")
    field_values = body.get("field_values", {})
    if not template_id:
        raise HTTPException(400, "Missing template_id")

    tpl_res = supabase.table("creator_templates").select("*").eq("id", template_id).execute()
    if not tpl_res.data:
        raise HTTPException(404, "Template not found")
    template = tpl_res.data[0]

    prompt_template = template.get("prompt_template", "")
    final_prompt = prompt_template
    for key, value in field_values.items():
        final_prompt = final_prompt.replace(f"{{{{{key}}}}}", value)

    # Priority: user-selected model > template's saved model > media-type default
    model_id = body.get("model_id") or template.get("model_id")
    if not model_id:
        media_type = template.get("media_type", "Image")
        if media_type == "Video":
            model_id = "veo-3.1-fast"
        elif media_type == "Audio":
            model_id = "gemini-3.1-flash-lite-preview"
        else:
            model_id = "black-forest-labs/flux.2-pro"

    generation_payload = {
        "user_id": ADMIN_USER_ID,
        "prompt": final_prompt,
        "model_id": model_id,
        "aspect_ratio": "1:1",
        "quality": "1K",
        "is_public": False,
        "skip_enhancement": False,
        "context_enabled": False,
    }
    if template.get("before_image_url"):
        generation_payload["image_url"] = template["before_image_url"]

    async with httpx.AsyncClient(timeout=120.0) as http_client:
        try:
            gen_resp = await http_client.post(
                f"{MAIN_BACKEND_URL}/api/v1/generate",
                json=generation_payload,
                headers={"Content-Type": "application/json"}
            )
            gen_resp.raise_for_status()
            gen_data = gen_resp.json()
        except Exception as e:
            raise HTTPException(502, f"Generation API error: {str(e)}")

    output_url = gen_data.get("url") or gen_data.get("image_url")
    if not output_url:
        raise HTTPException(500, "Generation API did not return a valid URL")

    supabase.table("creator_templates").update({"after_image_url": output_url}).eq("id", template_id).execute()

    return {
        "output_url": output_url,
        "remaining_balance": gen_data.get("remaining_balance", 0),
        "full_response": gen_data
    }

@app.get("/api/template/ideas")
async def list_ideas(stage: Optional[str] = None, user=Depends(get_current_user)):
    query = supabase.table("template_idea").select("*").order("created_at", desc=True)
    if stage:
        query = query.eq("stage", stage)
    res = query.execute()
    return {"ideas": res.data}

# ==================== Admin Endpoints ====================
@app.get("/api/admin/agents")
async def admin_list_agents(admin=Depends(admin_required)):
    res = supabase.table("agent_prompts").select("*").execute()
    return {"agents": res.data}

@app.get("/api/admin/ai-models")
async def admin_list_ai_models(admin=Depends(admin_required)):
    res = (supabase.table("ai_models")
           .select("model_id, display_name, media_type, provider, service_type")
           .eq("is_active", True)
           .eq("show_in_creator", True)
           .neq("media_type", "Text")
           .order("media_type")
           .order("display_name")
           .execute())
    return {"models": res.data}

@app.post("/api/admin/agents")
async def admin_create_agent(request: Request, admin=Depends(admin_required)):
    data = await request.json()
    required = ["slug", "display_name", "system_prompt"]
    for f in required:
        if f not in data:
            raise HTTPException(400, f"Missing {f}")
    res = supabase.table("agent_prompts").insert(data).execute()
    return {"agent": res.data[0]}

@app.put("/api/admin/agents/{agent_id}")
async def admin_update_agent(agent_id: str, request: Request, admin=Depends(admin_required)):
    data = await request.json()
    res = supabase.table("agent_prompts").update(data).eq("id", agent_id).execute()
    return {"agent": res.data[0]}

@app.delete("/api/admin/agents/{agent_id}")
async def admin_delete_agent(agent_id: str, admin=Depends(admin_required)):
    supabase.table("agent_prompts").delete().eq("id", agent_id).execute()
    return {"status": "ok"}

@app.get("/api/admin/users")
async def admin_list_users(admin=Depends(admin_required)):
    res = supabase.table("authorized_users").select("*").execute()
    return {"users": res.data}

@app.post("/api/admin/users")
async def admin_create_user(request: Request, admin=Depends(admin_required)):
    data = await request.json()
    if "email" not in data:
        raise HTTPException(400, "Missing email")
    data["email"] = data["email"].strip().lower()
    if "role" not in data:
        data["role"] = "worker"
    # Never store a plaintext password, even an empty one. A user created
    # without a password cannot log in until one is set.
    password = data.pop("password", None)
    if password:
        data["password_hash"] = hash_password(password)
    res = supabase.table("authorized_users").insert(data).execute()
    return {"user": res.data[0]}

@app.delete("/api/admin/users/{user_id}")
async def admin_delete_user(user_id: str, admin=Depends(admin_required)):
    supabase.table("authorized_users").delete().eq("id", user_id).execute()
    return {"status": "ok"}

# ==================== Page Routes ====================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "login.html")

@app.get("/context-builder")
async def context_builder_page(request: Request):
    return templates.TemplateResponse(request, "context_builder.html")

@app.get("/ocr")
async def ocr_page(request: Request):
    return templates.TemplateResponse(request, "ocr.html")

@app.get("/ugc-analysis")
async def ugc_page(request: Request):
    return templates.TemplateResponse(request, "ugc_analysis.html")

@app.get("/template-factory")
async def template_factory_page(request: Request):
    return templates.TemplateResponse(request, "template_factory.html")

@app.get("/admin/agents")
async def admin_agents_page(request: Request):
    return templates.TemplateResponse(request, "admin_agents.html")

@app.get("/admin/users")
async def admin_users_page(request: Request):
    return templates.TemplateResponse(request, "admin_users.html")

@app.get("/gallery")
async def gallery_page(request: Request):
    return templates.TemplateResponse(request, "gallery.html")

@app.get("/payments")
async def payments_dashboard_page(request: Request):
    return templates.TemplateResponse(request, "payments_dashboard.html")

# ==================== Central Chapa Payment Gateway ====================
import datetime
import payment_gateway
from payment_gateway import GatewayError
from fastapi import Query
# Was used below (FieldFilter) but never imported, so filtering transactions
# by app_id raised NameError.
from google.cloud import firestore

# Keyless calls to the legacy /api/v1/chapa/initiate route used to be accepted
# and attributed to whatever `meta.platform` said. They are now refused. Set
# this to "true" only as a short bridge while a platform is updated to send its
# X-App-Key; even then the platform must be a registered, active app.
LEGACY_INITIATE_ALLOW_KEYLESS = os.getenv("LEGACY_INITIATE_ALLOW_KEYLESS", "").lower() == "true"


def _gateway_http_error(e: Exception) -> HTTPException:
    if isinstance(e, GatewayError):
        return HTTPException(e.status_code, e.message)
    return HTTPException(500, str(e))


def _require_amount(body: dict) -> float:
    raw = body.get("amount_etb") or body.get("amount")
    try:
        amount = float(raw)
    except (TypeError, ValueError):
        raise HTTPException(400, "Valid amount_etb required")
    if amount <= 0:
        raise HTTPException(400, "Valid amount_etb required")
    return amount


@app.post("/api/v1/payments/initiate")
async def gateway_initiate_payment(request: Request):
    """
    Central Payment Initiation endpoint for all registered webapps.
    Authenticates via header: X-App-Key
    """
    api_key = request.headers.get("X-App-Key", "").strip()
    app_info = payment_gateway.get_app_by_key(api_key)
    if not app_info:
        raise HTTPException(401, "Invalid or missing X-App-Key header")
    if not app_info.get("is_active", True):
        raise HTTPException(403, "Client application is disabled")

    body = await request.json()
    amount_etb = _require_amount(body)

    try:
        return await payment_gateway.initiate_payment(
            app_id=app_info["app_id"],
            amount_etb=amount_etb,
            currency=body.get("currency", "ETB"),
            tx_ref=body.get("tx_ref"),
            user_id=body.get("user_id"),
            email=body.get("email"),
            phone_number=body.get("phone_number"),
            first_name=body.get("first_name"),
            last_name=body.get("last_name"),
            callback_url=body.get("callback_url") or app_info.get("webhook_url"),
            return_url=body.get("return_url"),
            metadata=body.get("metadata") or body.get("meta")
        )
    except Exception as e:
        raise _gateway_http_error(e)

@app.api_route("/api/v1/payments/verify/{tx_ref}", methods=["GET", "POST"])
async def gateway_verify_payment(tx_ref: str):
    """Verify transaction with Chapa and update database."""
    try:
        return await payment_gateway.verify_payment(tx_ref)
    except Exception as e:
        raise _gateway_http_error(e)

# Backwards compatibility routes for existing callers (Musa AI, Ethiogram, etc.)
@app.post("/api/v1/chapa/initiate")
async def chapa_initiate_legacy(request: Request):
    """Drop-in compatible initiate route for existing webapps. Requires X-App-Key."""
    api_key = request.headers.get("X-App-Key", "").strip()
    app_info = payment_gateway.get_app_by_key(api_key) if api_key else None
    body = await request.json()

    if api_key and not app_info:
        raise HTTPException(401, "Invalid X-App-Key header")

    if not app_info:
        if not LEGACY_INITIATE_ALLOW_KEYLESS:
            raise HTTPException(401, "Missing X-App-Key header")
        meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}
        app_info = payment_gateway.get_app(meta.get("platform") or "")
        if not app_info:
            raise HTTPException(400, "meta.platform must name a registered app")

    if not app_info.get("is_active", True):
        raise HTTPException(403, "Client application is disabled")

    amount_etb = _require_amount(body)

    try:
        return await payment_gateway.initiate_payment(
            app_id=app_info["app_id"],
            amount_etb=amount_etb,
            currency="ETB",
            tx_ref=body.get("tx_ref"),
            user_id=body.get("user_id"),
            email=body.get("email"),
            phone_number=body.get("phone_number"),
            first_name=body.get("first_name"),
            last_name=body.get("last_name"),
            callback_url=body.get("callback_url"),
            return_url=body.get("return_url"),
            metadata=body.get("meta")
        )
    except Exception as e:
        raise _gateway_http_error(e)

@app.api_route("/api/v1/chapa/verify/{tx_ref}", methods=["GET", "POST"])
async def chapa_verify_legacy(tx_ref: str):
    """Drop-in compatible verify route."""
    try:
        return await payment_gateway.verify_payment(tx_ref)
    except Exception as e:
        raise _gateway_http_error(e)

@app.post("/api/v1/payments/webhook")
@app.post("/api/v1/chapa/webhook")
async def gateway_webhook(request: Request):
    """Chapa webhook receiver.

    The signature is checked over the raw body, and the payment's status is
    re-read from Chapa's verify API, so the request body is never trusted to
    mark a payment completed.
    """
    raw_body = await request.body()
    try:
        return await payment_gateway.handle_chapa_webhook(raw_body, request.headers)
    except GatewayError as e:
        raise HTTPException(e.status_code, e.message)

# ==================== Admin Payments API ====================
@app.get("/api/admin/payments/stats")
async def admin_payment_stats(
    days: Optional[int] = Query(None, ge=1, le=3650),
    admin=Depends(admin_required),
):
    """Overall and per-platform payment totals.

    `days` limits the window to the last N days by created_at; omit it for all
    time (the original behaviour).
    """
    query = db.collection("payment_transactions")
    if days:
        cutoff = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)).isoformat()
        query = query.where(filter=firestore.FieldFilter("created_at", ">=", cutoff))
    # Only the fields the totals need, not whole documents.
    docs = query.select(["app_id", "status", "amount_etb"]).stream()
    stats = payment_gateway.compute_payment_stats(
        (d.to_dict() or {} for d in docs),
        payment_gateway.list_client_apps(),
    )
    stats["window_days"] = days
    return stats

@app.get("/api/admin/payments/transactions")
async def admin_list_transactions(app_id: Optional[str] = None, limit: int = 50, admin=Depends(admin_required)):
    query = db.collection("payment_transactions")
    if app_id:
        query = query.where(filter=firestore.FieldFilter("app_id", "==", app_id))
    docs = list(query.limit(limit).stream())
    results = [{"id": d.id, **d.to_dict()} for d in docs]
    results.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return {"transactions": results}

@app.get("/api/admin/payments/apps")
async def admin_get_apps(admin=Depends(admin_required)):
    payment_gateway.ensure_default_apps()
    return {"apps": payment_gateway.list_client_apps()}

@app.post("/api/admin/payments/apps")
async def admin_register_app(request: Request, admin=Depends(admin_required)):
    """Register a new business. Returns its generated X-App-Key and webhook secret."""
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "JSON object required")
    try:
        app_data = payment_gateway.register_client_app(
            name=str(body.get("name") or ""),
            app_id=str(body.get("app_id") or ""),
            webhook_url=str(body.get("webhook_url") or ""),
            description=str(body.get("description") or ""),
        )
    except Exception as e:
        raise _gateway_http_error(e)
    return {"app": app_data}

@app.post("/api/admin/payments/apps/{app_id}/rotate")
async def admin_rotate_app_credentials(app_id: str, admin=Depends(admin_required)):
    """Issue a new X-App-Key and webhook secret. The old ones stop working immediately."""
    try:
        return payment_gateway.rotate_app_credentials(app_id)
    except Exception as e:
        raise _gateway_http_error(e)

@app.post("/api/admin/payments/test-checkout")
async def admin_test_checkout(request: Request, admin=Depends(admin_required)):
    body = await request.json()
    app_id = body.get("app_id", "musa-ai")
    if not payment_gateway.get_app(app_id):
        raise HTTPException(400, f"Unknown app_id: {app_id}")
    try:
        return await payment_gateway.initiate_payment(
            app_id=app_id,
            amount_etb=_require_amount(body) if (body.get("amount_etb") or body.get("amount")) else 100.0,
            user_id=body.get("user_id", "admin-test"),
            email=body.get("email", "customer@odaflux.com")
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _gateway_http_error(e)


# ==================== static files (optional) ====================
from fastapi.staticfiles import StaticFiles
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ==================== OCR / Context Images Endpoints ====================
import random
from fastapi import UploadFile, File, Form

@app.get("/api/ocr/images")
async def list_ocr_images(user=Depends(get_current_user)):
    """List all images from oda-brain bucket (EG, ET, KE, NG, VN) with processed status."""
    if not supabase:
        raise HTTPException(500, "Supabase not configured")
    # Get already processed image URLs from context_images
    processed_res = supabase.table("context_images").select("image_url").execute()
    processed_urls = {row["image_url"] for row in processed_res.data} if processed_res.data else set()
    
    bucket = supabase.storage.from_("oda-brain")
    all_images = []
    countries = ["EG", "ET", "KE", "NG", "VN"]
    
    for country in countries:
        try:
            # List all files recursively (simple approach – list top level and then subfolders)
            # We'll just list with prefix country and empty delimiter to get all files
            items = bucket.list(country, {"limit": 1000})
            # items are folders? Actually we need to recurse. Simpler: list with empty prefix and filter.
            # But for simplicity, we'll assume flat structure? No, your bucket has subfolders.
            # We'll implement a recursive helper.
            async def list_recursive(prefix):
                result = []
                files = bucket.list(prefix)
                for f in files:
                    if f["metadata"] is None:  # folder
                        result.extend(await list_recursive(f"{prefix}/{f['name']}"))
                    elif f["name"].lower().endswith(('.jpg','.jpeg','.png','.webp')):
                        public_url = bucket.get_public_url(f"{prefix}/{f['name']}")
                        # Extract folder: if prefix contains /, last part is folder; else default 'general'
                        parts = prefix.split('/')
                        folder = parts[-1] if len(parts) > 1 else 'general'
                        result.append({
                            "name": f["name"],
                            "url": public_url,
                            "country_code": country,
                            "folder": folder,
                            "processed": public_url in processed_urls
                        })
                return result
            all_images.extend(await list_recursive(country))
        except Exception as e:
            print(f"Error listing {country}: {e}")
    return {"images": all_images}

@app.post("/api/ocr/upload")
async def upload_image(
    user=Depends(get_current_user),
    file: UploadFile = File(...),
    country: str = Form(...),
    folder: str = Form(...),
    quality: float = Form(0.7),
    max_width: int = Form(1200)
):
    """Upload an image to oda-brain bucket (compressed) and return public URL."""
    if not supabase:
        raise HTTPException(500, "Supabase not configured")
    # country/folder become the storage path and are shown to every user of
    # the OCR page, so only allow plain names (this is how markup got into
    # folder names). Bounds on the numbers stop crashes such as max_width=0.
    if not re.fullmatch(r"[A-Z]{2}", country or ""):
        raise HTTPException(400, "country must be a two-letter code such as ET")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,49}", folder or ""):
        raise HTTPException(400, "folder may contain letters, digits, spaces, '-' and '_' (max 50)")
    if not 100 <= max_width <= 4000:
        raise HTTPException(400, "max_width must be between 100 and 4000")
    if not 0.1 <= quality <= 1.0:
        raise HTTPException(400, "quality must be between 0.1 and 1.0")
    # Validate file type
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "Only image files allowed")
    # Read and compress image
    from PIL import Image, UnidentifiedImageError
    import io
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File is not a readable image")
    # Refuse huge dimensions before decoding: a small file can declare
    # enormous dimensions and exhaust the instance's memory.
    if img.width * img.height > 40_000_000:
        raise HTTPException(400, "Image is too large (max 40 megapixels)")
    # Resize if needed
    if img.width > max_width:
        ratio = max_width / img.width
        new_size = (max_width, int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)
    # Convert to RGB if needed (for JPEG)
    if img.mode in ('RGBA', 'P'):
        img = img.convert('RGB')
    # Save compressed JPEG
    output = io.BytesIO()
    img.save(output, format="JPEG", quality=int(quality * 100))
    output.seek(0)
    # Generate unique name
    import uuid
    ext = "jpg"
    filename = f"{uuid.uuid4()}.{ext}"
    path = f"{country}/{folder}/{filename}"
    # Upload
    bucket = supabase.storage.from_("oda-brain")
    bucket.upload(path, output.getvalue(), {"content-type": "image/jpeg"})
    public_url = bucket.get_public_url(path)
    return {"url": public_url, "path": path}

@app.post("/api/ocr/analyze")
async def analyze_images(request: Request, user=Depends(get_current_user)):
    """
    Analyze a list of image URLs with a chosen model and prompt.
    Body: { "image_urls": ["url1", ...], "model": "gemini-3.1-flash-lite-preview", "prompt": "...", "save_to_db": true }
    """
    body = await request.json()
    image_urls = body.get("image_urls", [])
    model = body.get("model", "gemini-3.1-flash-lite-preview")
    prompt = body.get("prompt", "Describe this image in detail for cultural context.")
    save_to_db = body.get("save_to_db", True)
    
    if not supabase:
        raise HTTPException(500, "Supabase not configured")
    if not GEMINI_API_KEY:
        raise HTTPException(500, "Gemini API key missing")
    
    results = []
    for url in image_urls:
        # Find metadata for this URL (country, folder) – we need to fetch from the list endpoint or from URL path
        # For simplicity, we can extract from URL path: /storage/v1/object/public/oda-brain/ET/street-scenes/xxx.jpg
        import re
        match = re.search(r'/oda-brain/([^/]+)/([^/]+)/', url)
        country = match.group(1) if match else "unknown"
        folder = match.group(2) if match else "unknown"
        
        try:
            # Call Gemini vision
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": _gemini_api_version(model)})
            # Download image (public https only, size-capped, image/* only)
            img_bytes, mime = await fetch_public_bytes(url, content_type_prefix="image/")
            parts = [types.Part.from_bytes(data=img_bytes, mime_type=mime)]
            response = await client.aio.models.generate_content(
                model=model,
                contents=parts + [prompt],
                config=types.GenerateContentConfig(temperature=0.4)
            )
            description = response.text.strip()
            # Generate embedding
            embed_response = await client.aio.models.embed_content(
                model="models/gemini-embedding-2",
                contents=description,
                config=types.EmbedContentConfig(output_dimensionality=3072)
            )
            embedding = embed_response.embeddings[0].values
            
            # Save to context_images if requested
            saved = False
            if save_to_db:
                # Check if exists
                existing = supabase.table("context_images").select("id").eq("image_url", url).execute()
                if not existing.data:
                    supabase.table("context_images").insert({
                        "image_url": url,
                        "country_code": country,
                        "folder": folder,
                        "description": description,
                        "embedding": embedding
                    }).execute()
                    saved = True
                else:
                    # Update
                    supabase.table("context_images").update({
                        "description": description,
                        "embedding": embedding
                    }).eq("image_url", url).execute()
                    saved = True
            results.append({
                "url": url,
                "description": description,
                "saved": saved
            })
        except Exception as e:
            results.append({
                "url": url,
                "error": str(e)
            })
    return {"results": results}

@app.post("/api/ocr/analyze-single")
async def analyze_single_image(request: Request, user=Depends(get_current_user)):
    """Analyze a single image with optional human annotation context."""
    body = await request.json()
    image_url = body.get("image_url")
    model = body.get("model", "gemini-3.1-flash-lite-preview")
    base_prompt = body.get("prompt", "Describe this image in detail for cultural context.")
    human_context = body.get("human_context", "").strip()
    save_to_db = body.get("save_to_db", True)

    if not image_url:
        raise HTTPException(400, "image_url required")
    if not supabase or not GEMINI_API_KEY:
        raise HTTPException(500, "Missing configuration")

    # Country/folder: use explicit body values first, fall back to URL extraction
    url_match = re.search(r'/oda-brain/([^/]+)/([^/]+)/', image_url)
    country = body.get("country_code") or (url_match.group(1) if url_match else "unknown")
    folder  = body.get("folder")       or (url_match.group(2) if url_match else "general")

    # Build final prompt — append human annotation when provided
    if human_context:
        prompt = (
            f"{base_prompt}\n\n"
            f"The annotator has provided this additional context about the image:\n"
            f"\"{human_context}\"\n\n"
            f"Use this human knowledge to enrich your description."
        )
    else:
        prompt = base_prompt

    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": _gemini_api_version(model)})
        img_bytes, mime = await fetch_public_bytes(image_url, content_type_prefix="image/")
        parts = [types.Part.from_bytes(data=img_bytes, mime_type=mime)]
        response = await client.aio.models.generate_content(
            model=model,
            contents=parts + [prompt],
            config=types.GenerateContentConfig(temperature=0.4)
        )
        description = response.text.strip()

        # Generate embedding
        embed_response = await client.aio.models.embed_content(
            model="models/gemini-embedding-2",
            contents=description,
            config=types.EmbedContentConfig(output_dimensionality=3072)
        )
        embedding = embed_response.embeddings[0].values

        saved = False
        if save_to_db:
            existing = supabase.table("context_images").select("id").eq("image_url", image_url).execute()
            if not existing.data:
                supabase.table("context_images").insert({
                    "image_url": image_url,
                    "country_code": country,
                    "folder": folder,
                    "description": description,
                    "embedding": embedding
                }).execute()
            else:
                supabase.table("context_images").update({
                    "description": description,
                    "embedding": embedding,
                    "country_code": country,
                    "folder": folder
                }).eq("image_url", image_url).execute()
            saved = True

        return {
            "description": description,
            "saved": saved,
            "country_code": country,
            "folder": folder,
            "image_url": image_url
        }
    except UnsafeURL as e:
        raise HTTPException(400, f"Image URL refused: {e}")
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/annotation/recent")
async def recent_annotations(limit: int = 10, user=Depends(get_current_user)):
    """Return the most recently saved context_images rows."""
    res = supabase.table("context_images") \
        .select("id, image_url, country_code, folder, description, created_at") \
        .order("created_at", desc=True) \
        .limit(limit) \
        .execute()
    return {"items": res.data}

# ==================== Gallery Endpoint ====================
@app.get("/api/gallery/images")
async def get_gallery_images(
    page: int = 1,
    per_page: int = 12,
    search: str = "",
    country: str = "",
    folder: str = "",
    user=Depends(get_current_user)
):
    if not supabase:
        raise HTTPException(500, "Supabase not configured")

    offset = (page - 1) * per_page
    query = supabase.table("context_images").select("image_url, country_code, folder, description")
    if country:
        query = query.eq("country_code", country)
    if folder:
        query = query.eq("folder", folder)
    if search:
        query = query.ilike("description", f"%{search}%")
    result = query.order("created_at", desc=True).range(offset, offset + per_page).execute()

    items = result.data
    has_next = len(items) > per_page
    images = items[:per_page]

    return {
        "images": images,
        "page": page,
        "has_next": has_next,
        "has_prev": page > 1
    }

# ==================== Brochure Generation (API Key Protected) ====================
# Rendering goes through brochure_render, which escapes generated copy and
# stops WeasyPrint from reading local files (see that module's docstring).
from brochure_render import brochure_pdf
import hmac
import uuid
import os

BROCHURE_API_KEY = os.getenv("BROCHURE_API_KEY", "")


def _key_matches(presented: Optional[str], expected: str) -> bool:
    """Constant-time key check; an unset expected key never matches."""
    if not presented or not expected:
        return False
    return hmac.compare_digest(presented.encode(), expected.encode())

@app.post("/api/brochure/generate")
async def generate_brochure(request: Request):
    """
    Generate a brochure PDF synchronously.
    Protected by API key (X-API-Key header).
    """
    # Validate API key
    api_key = request.headers.get("X-API-Key")
    if not _key_matches(api_key, BROCHURE_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    
    body = await request.json()
    design_style = body.get("design_style")
    topic = body.get("topic")
    target_audience = body.get("target_audience")
    tone = body.get("tone")
    include_image = body.get("include_image", True)
    image_model = body.get("image_model", "black-forest-labs/flux.2-pro")
    
    if not design_style or not topic:
        raise HTTPException(400, "design_style and topic required")
    
    # 1. Fetch template from Supabase
    tpl_res = supabase.table("design_templates").select("*").eq("style_key", design_style).execute()
    if not tpl_res.data:
        raise HTTPException(404, f"Design style '{design_style}' not found")
    template = tpl_res.data[0]
    layout_hint = template.get("layout_hint", "")
    
    # 2. Generate text using call_llm – allow model selection
    # Inside /api/brochure/generate, after fetching the template
    text_model = body.get("text_model", "gemini-2.5-pro")  # use a capable model
    sys_prompt = "You are a professional copywriter. Write engaging brochure copy in Amharic (or the language of the topic)."
    user_prompt = f"Topic: {topic}\nTarget audience: {target_audience}\nTone: {tone}"

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = await client.aio.models.generate_content(
            model=text_model,
            contents=sys_prompt + "\n\n" + user_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BrochureContent,
                temperature=0.7
            )
        )
        content_data = json.loads(response.text)
    except Exception as e:
        raise HTTPException(500, f"Content generation failed with {text_model}: {str(e)}")
    
    # 3. Generate image (optional)
    image_url = None
    if include_image:
        img_prompt = f"Create a high-quality image for a brochure about {topic}. Style: {design_style}, modern, clean."
        if layout_hint:
            img_prompt += f" Layout requirement: {layout_hint}"
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            gen_payload = {
                "user_id": ADMIN_USER_ID,
                "prompt": img_prompt,
                "model_id": image_model,
                "aspect_ratio": "1:1",
                "quality": "1K",
                "is_public": False,
                "skip_enhancement": False,
                "context_enabled": False,
            }
            try:
                gen_resp = await client.post(
                    f"{MAIN_BACKEND_URL}/api/v1/generate",
                    json=gen_payload,
                    headers={"Content-Type": "application/json"}
                )
                gen_resp.raise_for_status()
                gen_data = gen_resp.json()
                image_url = gen_data.get("url") or gen_data.get("image_url")
            except Exception as e:
                print(f"Image generation failed: {e}")
    
    # 4-5. Render HTML (escaped) and convert to PDF (restricted fetcher)
    try:
        pdf_bytes = brochure_pdf(template["html_template"], template.get("css", ""), {
            "title": topic,
            "image_url": image_url or "",
            "headline": content_data.get("headline"),
            "tagline": content_data.get("tagline"),
            "intro": content_data.get("intro_paragraph"),
            "features": content_data.get("features", []),
            "cta": content_data.get("cta_text"),
        })
    except Exception as e:
        raise HTTPException(500, f"PDF generation failed: {str(e)}")
    
    # 6. Upload to Supabase Storage
    bucket = supabase.storage.from_("brochures")
    filename = f"brochure_{uuid.uuid4()}.pdf"
    try:
        bucket.upload(filename, pdf_bytes, {"content-type": "application/pdf"})
        public_url = bucket.get_public_url(filename)
    except Exception as e:
        # Fallback: return inline PDF
        return Response(content=pdf_bytes, media_type="application/pdf",
                        headers={"Content-Disposition": f"attachment; filename={filename}"})
    
    # 7. Save metadata
    supabase.table("generated_brochures").insert({
        "user_id": None,
        "template_id": template["id"],
        "input_params": body,
        "generated_text": json.dumps(content_data),
        "generated_image_url": image_url,
        "pdf_url": public_url,
        "status": "completed"
    }).execute()
    
    return Response(content=pdf_bytes, media_type="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename={filename}",
                             "X-PDF-URL": public_url})

# ==================== Internal Brochure Endpoint (for lulit) ====================
INTERNAL_BROCHURE_KEY = os.getenv("INTERNAL_BROCHURE_KEY", "")

@app.post("/api/brochure/generate/internal")
async def generate_brochure_internal(request: Request):
    # Validate internal key
    internal_key = request.headers.get("X-Internal-Key")
    if not _key_matches(internal_key, INTERNAL_BROCHURE_KEY):
        raise HTTPException(401, "Invalid internal key")
    
    user_id = request.headers.get("X-User-Id")
    if not user_id:
        raise HTTPException(400, "Missing X-User-Id header")
    
    body = await request.json()
    design_style = body.get("design_style")
    topic = body.get("topic")
    target_audience = body.get("target_audience")
    tone = body.get("tone")
    include_image = body.get("include_image", True)
    image_model = body.get("image_model", "black-forest-labs/flux.2-pro")
    text_model = body.get("text_model", "gemini-2.5-pro")
    
    if not design_style or not topic:
        raise HTTPException(400, "design_style and topic required")
    
    # Fetch template
    tpl_res = supabase.table("design_templates").select("*").eq("style_key", design_style).execute()
    if not tpl_res.data:
        raise HTTPException(404, f"Design style '{design_style}' not found")
    template = tpl_res.data[0]
    layout_hint = template.get("layout_hint", "")
    
    # --- Dynamic schema generation ---
    schema_def = template.get("llm_schema")
    if not schema_def:
        raise HTTPException(400, f"Template '{design_style}' has no llm_schema defined")
    
    # Create dynamic Pydantic model
    DynamicModel = create_dynamic_model(schema_def)
    
    # Build system prompt (generic)
    sys_prompt = "You are a professional copywriter. Write engaging brochure copy. Return a JSON object that exactly matches the requested schema. All required fields must be filled."
    user_prompt = f"Topic: {topic}\nTarget audience: {target_audience}\nTone: {tone}"
    
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = await client.aio.models.generate_content(
        model=text_model,
        contents=sys_prompt + "\n\n" + user_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DynamicModel,
            temperature=0.7
        )
    )
    content_data = json.loads(response.text)
    
    # Generate image (optional)
    image_url = None
    if include_image:
        img_prompt = f"Create a high-quality image for a brochure about {topic}. Style: {design_style}, modern, clean."
        if layout_hint:
            img_prompt += f" Layout requirement: {layout_hint}"
        async with httpx.AsyncClient(timeout=120.0) as client:
            gen_payload = {
                "user_id": ADMIN_USER_ID,
                "prompt": img_prompt,
                "model_id": image_model,
                "aspect_ratio": "1:1",
                "quality": "1K",
                "is_public": False,
                "skip_enhancement": False,
                "context_enabled": False,
            }
            try:
                gen_resp = await client.post(
                    f"{MAIN_BACKEND_URL}/api/v1/generate",
                    json=gen_payload,
                    headers={"Content-Type": "application/json"}
                )
                gen_resp.raise_for_status()
                gen_data = gen_resp.json()
                image_url = gen_data.get("url") or gen_data.get("image_url")
            except Exception as e:
                print(f"Image generation failed: {e}")
    
    # Render HTML (escaped) and convert to PDF (restricted fetcher). Generated
    # fields come first so they cannot override title or image_url.
    render_vars = {
        **content_data,   # all fields from the dynamic model
        "title": topic,
        "image_url": image_url or "",
    }
    try:
        pdf_bytes = brochure_pdf(template["html_template"], template.get("css", ""), render_vars)
    except Exception as e:
        raise HTTPException(500, f"PDF generation failed: {str(e)}")
    
    # Upload to Supabase Storage under user-specific folder
    bucket = supabase.storage.from_("brochures")
    filename = f"{user_id}/{uuid.uuid4()}.pdf"
    bucket.upload(filename, pdf_bytes, {"content-type": "application/pdf"})
    public_url = bucket.get_public_url(filename)
    
    # Save metadata
    supabase.table("generated_brochures").insert({
        "user_id": user_id,
        "template_id": template["id"],
        "input_params": body,
        "generated_text": json.dumps(content_data),
        "generated_image_url": image_url,
        "pdf_url": public_url,
        "status": "completed"
    }).execute()
    
    return {"pdf_url": public_url}

if __name__ == "__main__":
    import os
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)