import os
from typing import Literal, Optional, Dict, Any, List
import itertools
import threading
from fastapi import FastAPI, BackgroundTasks, Depends, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, StrictBool, StrictInt, model_validator
from supabase import create_client, Client
from supabase_auth.errors import AuthApiError, AuthError, AuthInvalidJwtError, AuthSessionMissingError
from dotenv import load_dotenv
import httpx
import uuid
import re
import asyncio
import base64
import google.generativeai as genai
import json

if __package__:
    from .story_profiles import EDITIONS, TEST_LENGTHS, story_directions
    from .hall import Hall
    from .book_forge import draft, paginate
    from .learned_skills import (
        parse_feedback_tags,
        load_all_skills,
        format_writing_skills_prompt,
        format_image_skills_prompt,
        append_feedback_log,
        distill_and_update_skills,
    )
else:
    from story_profiles import EDITIONS, TEST_LENGTHS, story_directions
    from hall import Hall
    from book_forge import draft, paginate
    from learned_skills import (
        parse_feedback_tags,
        load_all_skills,
        format_writing_skills_prompt,
        format_image_skills_prompt,
        append_feedback_log,
        distill_and_update_skills,
    )

# Load environment variables
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY")
RUNPOD_IMAGE_ENDPOINT_ID = os.getenv("RUNPOD_IMAGE_ENDPOINT_ID")
WEBHOOK_BASE_URL = os.getenv("WEBHOOK_BASE_URL")  # e.g., https://your-ngrok-url.ngrok.io
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LOCAL_LLM_URL = os.getenv("LOCAL_LLM_URL", "http://127.0.0.1:8000/v1").rstrip("/")
SPARK_STORY_PRIMARY_URL = os.getenv("SPARK_STORY_PRIMARY_URL", "http://100.108.210.41:8005/v1").rstrip("/")
SPARK_STORY_PRIMARY_MODEL = os.getenv("SPARK_STORY_PRIMARY_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8")
SPARK_STORY_SECONDARY_URL = os.getenv("SPARK_STORY_SECONDARY_URL", "http://100.121.168.32:8005/v1").rstrip("/")
SPARK_STORY_SECONDARY_MODEL = os.getenv("SPARK_STORY_SECONDARY_MODEL", "nvidia/Gemma-4-31B-IT-NVFP4")

SPARK_IMAGE_URL = os.getenv("SPARK_IMAGE_URL", "http://100.108.210.41:8002")
SPARK_VISION_URL = os.getenv("SPARK_VISION_URL", "http://100.121.168.32:8003")
SPARK_DEV_IMAGE_URL = os.getenv("SPARK_DEV_IMAGE_URL", "http://100.121.168.32:8004")
_raw_spark_urls = os.getenv("SPARK_IMAGE_URLS", SPARK_IMAGE_URL)
SPARK_IMAGE_URLS: List[str] = [u.strip().rstrip("/") for u in _raw_spark_urls.split(",") if u.strip()]
_spark_rr_lock = threading.Lock()
_spark_rr_index = 0


def _get_ordered_spark_urls() -> List[str]:
    """Return DGX Spark endpoints rotated round-robin so concurrent requests spread across nodes with automatic failover."""
    global _spark_rr_index
    if not SPARK_IMAGE_URLS:
        return []
    with _spark_rr_lock:
        start = _spark_rr_index % len(SPARK_IMAGE_URLS)
        _spark_rr_index += 1
    return SPARK_IMAGE_URLS[start:] + SPARK_IMAGE_URLS[:start]

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# Initialize Supabase client
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None

app = FastAPI(title="KinTales Backend API")

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = None
    reference_image: Optional[str] = None # Base64 or URL uploaded photo for likeness preservation
    reference_images: Optional[List[str]] = None # Optional multi-reference photos (up to 2) for FLUX.2 Klein
    model: Optional[str] = "flux2-klein-4b" # Default production model; DEV users can select comparison models
    strength: Optional[float] = 0.52 # Diffusion strength (used by img2img models)
    width: Optional[int] = 1024
    height: Optional[int] = 1024
    character_id: Optional[str] = None # If linking to a specific character
    user_id: Optional[str] = None # Linking to the logged-in user

class GenerateResponse(BaseModel):
    status: str
    id: str
    image_url: Optional[str] = None
    node: Optional[str] = None
    engine: Optional[str] = None
    duration_ms: Optional[float] = None

@app.get("/")
def read_root():
    return {"message": "KinTales API is running"}

@app.get("/api/status")
def get_status():
    return {"status": "online", "message": "KinTales API is running", "spark_nodes": SPARK_IMAGE_URLS}


@app.get("/api/sparks/health")
async def get_sparks_health():
    """Check live health of all configured DGX Spark diffusion nodes."""
    statuses = []
    async with httpx.AsyncClient(timeout=4.0) as client:
        for url in SPARK_IMAGE_URLS:
            try:
                res = await client.get(f"{url}/health")
                if res.status_code == 200:
                    statuses.append({"url": url, "online": True, **res.json()})
                else:
                    statuses.append({"url": url, "online": False, "status_code": res.status_code})
            except Exception as err:
                statuses.append({"url": url, "online": False, "error": str(err)})
    return {"nodes": statuses, "online_count": sum(1 for s in statuses if s.get("online"))}

@app.post("/api/generate", response_model=GenerateResponse)
async def generate_image(req: GenerateRequest):
    # Generate a unique ID for this request
    generation_id = str(uuid.uuid4())

    # 1. Log request to database if Supabase configured
    if supabase:
        try:
            valid_user_id = None
            if req.user_id:
                try:
                    uuid.UUID(str(req.user_id))
                    valid_user_id = str(req.user_id)
                except (ValueError, AttributeError):
                    valid_user_id = None

            supabase.table("image_generations").insert({
                "id": generation_id,
                "prompt": req.prompt,
                "character_id": req.character_id,
                "user_id": valid_user_id,
                "status": "processing"
            }).execute()
        except Exception as e:
            print(f"Error inserting into Supabase: {e}")

    # 2. Try NVIDIA DGX Spark Diffusion GPU Cluster
    requested_model = (req.model or "flux2-klein-4b").strip().lower()
    is_dev_alt_model = requested_model not in ("", "flux2-klein-4b", "default")

    spark_candidates = [SPARK_DEV_IMAGE_URL.rstrip("/")] if (is_dev_alt_model and SPARK_DEV_IMAGE_URL) else _get_ordered_spark_urls()
    if spark_candidates:
        spark_payload = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "model": requested_model,
            "width": req.width or 1024,
            "height": req.height or 1024,
        }
        if req.reference_images:
            spark_payload["reference_images"] = req.reference_images[:2]
        elif req.reference_image:
            spark_payload["reference_image"] = req.reference_image
        if req.strength is not None:
            spark_payload["strength"] = req.strength

        req_timeout = 300.0 if is_dev_alt_model else 90.0
        for spark_url in spark_candidates:
            try:
                async with httpx.AsyncClient(timeout=req_timeout) as client:
                    spark_res = await client.post(
                        f"{spark_url}/generate",
                        json=spark_payload
                    )
                    if spark_res.status_code == 200:
                        data = spark_res.json()
                        image_b64 = data.get("image_base64")
                        if image_b64:
                            final_url = image_b64

                            # Upload to Supabase Storage if available
                            if supabase:
                                try:
                                    import base64
                                    header, b64_str = image_b64.split(',', 1) if ',' in image_b64 else ('', image_b64)
                                    img_bytes = base64.b64decode(b64_str)
                                    file_name = f"generated/{generation_id}.png"
                                    supabase.storage.from_("hero_images").upload(
                                        path=file_name,
                                        file=img_bytes,
                                        file_options={"content-type": "image/png"}
                                    )
                                    final_url = supabase.storage.from_("hero_images").get_public_url(file_name)
                                except Exception as storage_err:
                                    print(f"Storage upload fallback: {storage_err}")

                                try:
                                    supabase.table("image_generations").update({
                                        "status": "completed",
                                        "image_url": final_url
                                    }).eq("id", generation_id).execute()
                                except Exception as db_err:
                                    print(f"DB update error: {db_err}")

                            return GenerateResponse(
                                status="completed",
                                id=generation_id,
                                image_url=final_url,
                                node=data.get("node", spark_url),
                                engine=data.get("engine"),
                                duration_ms=data.get("duration_ms"),
                            )
            except Exception as spark_err:
                print(f"DGX Spark node {spark_url} unavailable, trying next node: {spark_err}")

    # 3. Fallback to RunPod AI if configured
    if not supabase:
        raise HTTPException(status_code=500, detail="Supabase not configured")
    if not RUNPOD_API_KEY or not RUNPOD_IMAGE_ENDPOINT_ID or RUNPOD_IMAGE_ENDPOINT_ID == "your_runpod_serverless_endpoint_id":
        raise HTTPException(status_code=500, detail="No active image diffusion provider available (DGX Spark and RunPod unreachable)")

    webhook_url = f"{WEBHOOK_BASE_URL}/api/webhook/{generation_id}"
    runpod_url = f"https://api.runpod.ai/v2/{RUNPOD_IMAGE_ENDPOINT_ID}/run"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {RUNPOD_API_KEY}"
    }

    payload_input = {
        "prompt": req.prompt,
    }
    if req.negative_prompt:
        payload_input["negative_prompt"] = req.negative_prompt

    payload = {
        "input": payload_input,
        "webhook": webhook_url
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(runpod_url, json=payload, headers=headers)
            response.raise_for_status()
            runpod_data = response.json()
            runpod_job_id = runpod_data.get("id")
            
            # Optionally update DB with RunPod Job ID
            supabase.table("image_generations").update({
                "runpod_job_id": runpod_job_id
            }).eq("id", generation_id).execute()

        except Exception as e:
            print(f"Error calling RunPod: {e}")
            # Mark as failed in DB
            supabase.table("image_generations").update({
                "status": "failed"
            }).eq("id", generation_id).execute()
            raise HTTPException(status_code=500, detail="Error triggering image generation")

    return GenerateResponse(status="processing", id=generation_id)

@app.post("/api/webhook/{generation_id}")
async def runpod_webhook(generation_id: str, request: Request):
    if not supabase:
        return {"status": "error", "message": "Supabase not configured"}

    payload = await request.json()
    print(f"Received webhook for {generation_id}: {payload}")

    # RunPod webhook payload typically contains 'status' and 'output'
    status = payload.get("status")
    
    if status == "COMPLETED":
        # Extract the image URL(s) from output. This structure depends on the specific RunPod worker
        output = payload.get("output", {})
        image_url = None
        
        # Example structures: output might be a URL directly, a list, or a dict
        if isinstance(output, dict) and "image_url" in output:
            image_url = output["image_url"]
        elif isinstance(output, list) and len(output) > 0:
            image_url = output[0] # Assuming first item is URL
        elif isinstance(output, str):
            image_url = output
            
        if image_url:
            final_url = image_url
            try:
                image_data = None
                if image_url.startswith('http'):
                    async with httpx.AsyncClient() as dl_client:
                        img_resp = await dl_client.get(image_url)
                        if img_resp.status_code == 200:
                            image_data = img_resp.content
                elif image_url.startswith('data:image'):
                    import base64
                    header, b64 = image_url.split(',', 1)
                    image_data = base64.b64decode(b64)
                
                if image_data:
                    file_name = f"generated/{generation_id}.png"
                    supabase.storage.from_("images").upload(
                        path=file_name,
                        file=image_data,
                        file_options={"content-type": "image/png"}
                    )
                    final_url = supabase.storage.from_("images").get_public_url(file_name)
            except Exception as e:
                print(f"Error uploading image to Supabase Storage: {e}")
                # Fall back to original url if upload fails

            supabase.table("image_generations").update({
                "status": "completed",
                "image_url": final_url
            }).eq("id", generation_id).execute()
        else:
            supabase.table("image_generations").update({
                "status": "failed_no_image"
            }).eq("id", generation_id).execute()
            
    elif status in ["FAILED", "CANCELLED"]:
        supabase.table("image_generations").update({
            "status": "failed"
        }).eq("id", generation_id).execute()

    return {"status": "ok"}

class AnalyzeImageRequest(BaseModel):
    image_base64: str
    mime_type: str

@app.post("/api/analyze-image")
async def analyze_image(req: AnalyzeImageRequest):
    # 1. Try local DGX Spark Vision-Language Model (Qwen2.5-VL-7B-Instruct) first
    if SPARK_VISION_URL:
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                vres = await client.post(
                    f"{SPARK_VISION_URL.rstrip('/')}/analyze",
                    json={"image_base64": req.image_base64, "mime_type": req.mime_type},
                )
                if vres.status_code == 200:
                    return vres.json()
                print(f"Local Spark Vision responded with {vres.status_code}: {vres.text[:200]}")
        except Exception as vision_err:
            print(f"Local Spark Vision unavailable, falling back to Gemini: {vision_err}")

    # 2. Fallback to Gemini API if configured
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="Local Spark Vision unavailable and Gemini API not configured")

    try:
        try:
            model = genai.GenerativeModel('gemini-2.5-flash')
        except Exception:
            model = genai.GenerativeModel('gemini-flash-latest')
        
        system_instruction = "Task: Generate a highly detailed visual description from the pictures. Make sure to capture:\n1) What type of character the picture is mainly about to include: Type: human, animal, if animal what kind of animal is it. If human: try to capture age: child, pre-teen, teen, old. If pictures seem to conflict, ignore this trait. If human: capture skin color. If animal: color, any color pattern, if animal has fur is it fluffy, long hair, etc.\n2) any quirky or unusual trails such as snaggle tooth, eye orientation (crossed, lazy, drifting, etc), different color of eyes, etc.\n3) hair or fur style (do the pictures show the subject to have spike or frosted tips in thier hair/fur/mane/etc)\n4) Capture detailed information about eyes, ears, hair/fur/mane/etc, body type: (slim, overweight, athletic, etc, without negative connotations).\n5) Capture anything else relevant.\n\nAlso create a list of 5 fun, personal, entertaining, age appropriate archetypes based on the visual description.\n\nReturn EXACTLY a JSON object with this schema: { \"visual_description\": \"...\", \"archetypes\": [\"The ...\", \"The ...\"] } without markdown formatting."

        # Convert base64 to parts format required by google-generativeai
        prompt_parts = [
            system_instruction,
            {"mime_type": req.mime_type, "data": req.image_base64}
        ]

        response = model.generate_content(prompt_parts)
        
        # Extract the JSON text from response
        text = response.text
        # Sometimes it returns markdown code blocks, strip them if present
        text = text.replace('```json', '').replace('```', '').strip()
        
        result_json = json.loads(text)
        return result_json
        
    except Exception as e:
        print(f"Error analyzing image: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class LocalGenerateRequest(BaseModel):
    prompt: str
    model: Optional[str] = "Qwen2.5-72B-Instruct-8bit"
    system_prompt: Optional[str] = "You are an imaginative storyteller and creative assistant for KinTales."
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2048


@app.get("/api/local/models")
async def get_local_models():
    """Retrieve available local MLX models served via oMLX."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.get(f"{LOCAL_LLM_URL}/models")
            if res.status_code == 200:
                data = res.json()
                return {"status": "ok", "models": [m.get("id") for m in data.get("data", [])]}
            return {"status": "error", "message": f"oMLX responded with {res.status_code}"}
    except httpx.ConnectError:
        return {"status": "offline", "message": "oMLX local server not running on port 8000"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/local/generate")
async def local_generate(req: LocalGenerateRequest):
    """Generate text/stories using a local MLX model (Qwen 2.5 72B / Llama 3.3 70B)."""
    target_model = req.model.replace("mlx-community/", "") if req.model else "Qwen2.5-72B-Instruct-8bit"

    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    messages.append({"role": "user", "content": req.prompt})

    payload = {
        "model": target_model,
        "messages": messages,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
    }

    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            res = await client.post(f"{LOCAL_LLM_URL}/chat/completions", json=payload)
            if res.status_code == 200:
                data = res.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                return {
                    "status": "ok",
                    "model": target_model,
                    "response": content,
                    "usage": data.get("usage", {})
                }
            raise HTTPException(status_code=res.status_code, detail=res.text)
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Local model server (oMLX) is offline. Start it with: /Users/prismforge/.omlx/bin/omlx serve --port 8000"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class StoryCharacterInput(BaseModel):
    name: str
    role: Optional[str] = ""
    age: Optional[str] = ""
    quirk: Optional[str] = ""
    visual_description: Optional[str] = ""
    avatar: Optional[str] = None
    turnarounds: Optional[List[Dict[str, Any]]] = None


class ForgeStoryRequest(BaseModel):
    main_heroes: List[StoryCharacterInput]
    hall_of_heroes: Optional[List[StoryCharacterInput]] = None
    participants: Optional[List[StoryCharacterInput]] = None
    theme_name: str
    track_name: Optional[str] = None
    story_idea: Optional[str] = None
    book_format: Optional[Literal["storybook", "comic"]] = None
    num_pages: Optional[StrictInt] = None
    test_mode: StrictBool = False
    reader_profile: Literal["board", "picture", "early", "middle", "ya", "toon", "juvenile", "graphic", "ya_comic"] = "picture"
    art_style: Literal["auto", "3d", "watercolor", "ink", "paper"] = "auto"
    llm_model: Optional[str] = None
    image_model: Optional[str] = "flux2-klein-4b"

    @model_validator(mode="after")
    def resolve_edition(self):
        # The same saved profile can arrive twice from older clients. Keep the leading role.
        def unique(profiles):
            result = []
            for character in profiles:
                if character not in seen:
                    seen.append(character)
                    result.append(character)
            return result

        seen = []
        self.main_heroes = unique(self.main_heroes)
        if not self.main_heroes or any(not c.name.strip() for c in self.main_heroes):
            raise ValueError("Select at least one named main hero")
        if self.participants:
            self.participants = unique(self.participants)
        if "reader_profile" not in self.model_fields_set and self.book_format == "comic":
            self.reader_profile = "juvenile"
        edition = EDITIONS[self.reader_profile]
        if self.book_format is None:
            self.book_format = edition["format"]
        if self.book_format != edition["format"]:
            raise ValueError("Reader profile does not match book format")
        if self.num_pages is None and not self.test_mode:
            self.num_pages = edition["recommended"]
        allowed = TEST_LENGTHS if self.test_mode else edition["pages"]
        if self.num_pages not in allowed:
            raise ValueError(f"Choose an allowed length for this edition: {list(allowed)}")
        return self


async def _render_story_page_image(
    prompt: str,
    ref_urls: List[str],
    image_model: str,
    story_uid: str,
    page_num: int,
) -> Dict[str, Any]:
    """Render one landscape storybook illustration (1024x768) on DGX Sparks and upload to Supabase Storage."""
    requested_model = (image_model or "flux2-klein-4b").strip().lower()
    is_dev_alt = requested_model not in ("", "flux2-klein-4b", "default")
    candidates = [SPARK_DEV_IMAGE_URL.rstrip("/")] if (is_dev_alt and SPARK_DEV_IMAGE_URL) else _get_ordered_spark_urls()
    timeout_s = 300.0 if is_dev_alt else 90.0

    payload: Dict[str, Any] = {
        "prompt": prompt,
        "model": requested_model,
        "width": 1024,
        "height": 768,
    }
    clean_refs = [r for r in ref_urls if r and (r.startswith("http") or r.startswith("data:image"))][:2]
    if clean_refs:
        payload["reference_image"] = clean_refs[0]
        payload["reference_images"] = clean_refs

    for spark_url in candidates:
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                res = await client.post(f"{spark_url}/generate", json=payload)
                if res.status_code == 200:
                    data = res.json()
                    img_b64 = data.get("image_base64")
                    if img_b64:
                        final_url = img_b64 if img_b64.startswith("data:") else "data:image/png;base64," + img_b64
                        if supabase:
                            try:
                                b64_str = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
                                img_bytes = base64.b64decode(b64_str)
                                file_name = f"generated/story_{story_uid}_p{page_num}.png"
                                supabase.storage.from_("hero_images").upload(
                                    path=file_name,
                                    file=img_bytes,
                                    file_options={"content-type": "image/png"},
                                )
                                final_url = supabase.storage.from_("hero_images").get_public_url(file_name)
                            except Exception as st_err:
                                print(f"Story page storage fallback (p{page_num}): {st_err}")
                        return {
                            "image_url": final_url,
                            "node": data.get("node", spark_url),
                            "engine": data.get("engine", requested_model),
                            "duration_ms": data.get("duration_ms"),
                        }
        except Exception as err:
            print(f"Story page {page_num} failed on {spark_url}: {err}")
    return {"image_url": None, "node": None, "engine": requested_model, "duration_ms": None}


def _get_story_llm_candidates(requested_model: Optional[str]) -> List[tuple]:
    """Route story generation to DGX Spark 1 (Qwen3-30B-A3B default), DGX Spark 2 (Gemma-4-31B DEV A/B), or Mac oMLX with automatic failover."""
    req = (requested_model or "").strip().replace("mlx-community/", "")
    req_low = req.lower()

    primary = (SPARK_STORY_PRIMARY_URL, SPARK_STORY_PRIMARY_MODEL, "dgx-spark-1")
    secondary = (SPARK_STORY_SECONDARY_URL, SPARK_STORY_SECONDARY_MODEL, "dgx-spark-2")
    local_default = (LOCAL_LLM_URL, "Qwen2.5-72B-Instruct-8bit", "mac-omlx")

    if not req or req == SPARK_STORY_PRIMARY_MODEL or "qwen3-30b" in req_low:
        return [primary, secondary, local_default]
    if req == SPARK_STORY_SECONDARY_MODEL or "gemma-4" in req_low or "gemma4" in req_low:
        return [secondary, primary, local_default]
    # Explicit Mac oMLX model selected in DEV Mode (e.g. Qwen2.5-72B-Instruct-8bit or Llama-3.3-70B-Instruct-8bit)
    return [(LOCAL_LLM_URL, req, "mac-omlx"), primary, secondary]


@app.post("/api/forge-story")
async def forge_story(req: ForgeStoryRequest, request: Request = None):
    """Stream progress for Forge Story while preserving JSON for existing callers."""
    if not req.main_heroes:
        raise HTTPException(status_code=400, detail="At least one main hero is required.")

    if request and "application/x-ndjson" in request.headers.get("accept", ""):
        return StreamingResponse(_stream_book(req), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
    async for event in _forge_events(req):
        if "pages" in event:
            return event


async def _stream_book(req):
    # A single local model call can outlast the browser's idle timeout.
    events = _forge_events(req)
    pending = None
    try:
        while True:
            pending = asyncio.create_task(anext(events))
            while not (await asyncio.wait({pending}, timeout=15))[0]:
                yield b"\n"
            yield (json.dumps(pending.result(), ensure_ascii=False) + "\n").encode()
    except StopAsyncIteration:
        return
    except HTTPException as exc:
        yield (json.dumps({"error": exc.detail}) + "\n").encode()
    except Exception as exc:
        print(f"Book generation failed: {exc}")
        yield b'{"error":"The edition could not be completed. Please try again."}\n'
    finally:
        if pending and not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await events.aclose()


async def _forge_events(req):
    all_chars = [*req.main_heroes, *(req.participants or [])]

    def describe(c, role):
        fields = [f"{c.name} ({role})"]
        for label, value in (("role", c.role), ("age", c.age), ("quirk", c.quirk), ("appearance", c.visual_description)):
            if value:
                fields.append(f"{label}: {value}")
        return " | ".join(fields)

    cast = "\n".join(describe(c, "MAIN HERO" if i < len(req.main_heroes) else "SUPPORTING CREW")
                     for i, c in enumerate(all_chars))
    hall = Hall(all_chars, req.hall_of_heroes)
    writing, art = story_directions(req.reader_profile, req.art_style)
    learned_writing = format_writing_skills_prompt()
    learned_image = format_image_skills_prompt()
    system = (
        "You are the KinTales author. Write warm, imaginative stories about the user's family and pets. "
        "Respect each character's exact species and natural posture. "
        f"{writing} "
        + (f"{learned_writing} " if learned_writing else "")
        + "Return compact single-line JSON without markdown or commentary."
    )
    brief = (
        f"Realm: {req.theme_name}\nAdventure track: {req.track_name or 'Standalone'}\n"
        f"Story idea: {req.story_idea or 'Invent an original adventure'}\nCast:\n{cast}\n"
        "Every main hero must contribute to the outcome. Include supporting characters naturally.\n"
        + hall.guidance(" ".join([cast, req.story_idea or "", req.track_name or ""]))
        + (f"{learned_image}\n" if learned_image else "")
    )
    candidates = _get_story_llm_candidates(req.llm_model)
    used_model = used_node = None

    async def complete(prompt, budget, validate, schema):
        nonlocal used_model, used_node
        errors = []
        for candidate in list(candidates):
            base_url, model_id, node_label = candidate
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(15, read=360)) as client:
                    payload = {
                        "model": model_id,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                        "temperature": 0.7, "max_tokens": budget, "stop": [" \n" * 8, "\n" * 10],
                    }
                    if node_label.startswith("dgx-spark"):
                        payload["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {"name": "kinbook", "schema": schema},
                        }
                    result = await client.post(f"{base_url}/chat/completions", json=payload)
                    if result.status_code in (400, 422) and "response_format" in payload:
                        # Some development models only support plain JSON prompting.
                        del payload["response_format"]
                        result = await client.post(f"{base_url}/chat/completions", json=payload)
                if result.status_code != 200:
                    result.raise_for_status()
                raw = result.json()["choices"][0]["message"]["content"]
                raw = re.sub(r"<think>.*?</think>|<\|channel>thought.*?<channel\|>", "", raw, flags=re.S)
                parsed = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
                validate(parsed)
                used_model, used_node = model_id, node_label
                # Continue on a working model after failover, including subsequent chapters.
                candidates.remove(candidate)
                candidates.insert(0, candidate)
                return parsed
            except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError, AttributeError) as err:
                errors.append(f"{node_label}: {err}")
        raise HTTPException(503, "No story engine returned a complete batch. " + " | ".join(errors))

    async for event in draft(req, brief, art, complete):
        if "progress" in event:
            yield event
        else:
            book = event

    uid = uuid.uuid4().hex[:12]
    suffix = (f" {art}. Preserve species and markings. Single scene, natural animal poses. "
              + (f"{learned_image} " if learned_image else "")
              + "No grids, lettering, speech bubbles or captions in the image.")

    # Render each panel independently, each picture spread once and each novel chapter opener once.
    pages = book["pages"]
    if req.book_format == "comic":
        frames = [panel for page in pages for panel in page["panels"]]
    elif book["chapters"]:
        frames = [pages[i] for i in book["chapters"]]
    elif not req.test_mode and req.reader_profile in ("picture", "board"):
        frames = pages[::2]
    else:
        frames = pages

    async def render(frame, number):
        identity, refs = hall.resolve(frame)
        return await _render_story_page_image(frame["scene_prompt"] + identity + suffix, refs,
                                              req.image_model or "flux2-klein-4b", uid, number)

    # Also resolve characters on text-only chapter pages and the right side of a spread.
    illustrated = {id(f) for f in frames}
    for page in pages:
        for frame in page.get("panels") or [page]:
            if id(frame) not in illustrated:
                hall.resolve(frame)
                frame["reference_characters"] = []

    missing = 0
    for start in range(0, len(frames), 2):
        batch = frames[start:start + 2]
        yield {"progress": f"Illustrating {start + 1} of {len(frames)}…"}
        results = await asyncio.gather(*(render(frame, i) for i, frame in enumerate(batch, start + 1)))
        for frame, image in zip(batch, results):
            frame.update({key: image.get(key) for key in ("image_url", "node", "duration_ms")})
            if not image.get("image_url"):
                missing += 1
    if not req.test_mode and req.reader_profile in ("picture", "board"):
        for left, right in zip(pages[::2], pages[1::2]):
            right["image_url"] = left["image_url"]

    yield {
        "status": "completed" if not missing else "missing_art",
        "missing_images": missing,
        "title": book["title"], "subtitle": book["subtitle"],
        "book_format": req.book_format, "num_pages": req.num_pages, "test_mode": req.test_mode,
        "reader_profile": req.reader_profile, "art_style": req.art_style,
        "llm_model": used_model, "llm_node": used_node,
        "image_model": req.image_model or "flux2-klein-4b",
        "pages": paginate(req, book),
    }


class StoryFeedbackRequest(BaseModel):
    scope: Literal["page", "story"] = "page"
    feedback: str
    story_id: Optional[str] = None
    story_title: Optional[str] = ""
    reader_profile: Optional[str] = "picture"
    book_format: Optional[str] = "storybook"
    art_style: Optional[str] = "auto"
    llm_model: Optional[str] = None
    image_model: Optional[str] = "flux2-klein-4b"
    page_number: Optional[int] = None
    panel_index: Optional[int] = None
    page_heading: Optional[str] = ""
    page_text: Optional[str] = ""
    scene_prompt: Optional[str] = ""
    current_image_url: Optional[str] = None
    featured_characters: Optional[List[str]] = None
    character_refs: Optional[List[str]] = None
    hall_of_heroes: Optional[List[StoryCharacterInput]] = None


async def _call_story_llm_simple(
    system: str,
    user: str,
    max_tokens: int = 1200,
    requested_model: Optional[str] = None,
) -> str:
    """Call the configured DGX Spark / oMLX story LLM with automatic failover."""
    errors: List[str] = []
    for base_url, model_id, node_label in _get_story_llm_candidates(requested_model):
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, read=120.0)) as client:
                res = await client.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "temperature": 0.4,
                        "max_tokens": max_tokens,
                    },
                )
                if res.status_code != 200:
                    errors.append(f"{node_label}: HTTP {res.status_code}")
                    continue
                return res.json()["choices"][0]["message"]["content"]
        except Exception as err:
            errors.append(f"{node_label}: {err}")
    raise HTTPException(status_code=503, detail="No story LLM available for feedback processing: " + " | ".join(errors))


# Same DEV account as the reader. Only Supabase's verified identity is authoritative.
DEV_EMAILS = frozenset({"info@prismforge.studio"})
feedback_bearer = HTTPBearer(auto_error=False)


def require_feedback_dev(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(feedback_bearer),
) -> None:
    """Check the current Supabase user before accessing the shared editorial rules."""
    unauthenticated = HTTPException(
        status_code=401, detail="Sign in again to use DEV feedback.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    unavailable = HTTPException(status_code=503, detail="Cannot verify DEV access right now. Try again later.")
    if not credentials or not credentials.credentials.strip():
        raise unauthenticated
    if supabase is None:
        raise unavailable
    try:
        # Passing a token explicitly avoids using or modifying the shared client's session.
        result = supabase.auth.get_user(jwt=credentials.credentials.strip())
    except (AuthInvalidJwtError, AuthSessionMissingError):
        raise unauthenticated from None
    except AuthApiError as exc:
        if exc.status in (400, 401, 403, 404, 422):
            raise unauthenticated from None
        raise unavailable from None
    except (AuthError, httpx.HTTPError, ValueError):
        raise unavailable from None

    user = result.user if result else None
    if not user or not user.id:
        raise unauthenticated
    if user.is_anonymous or not user.email_confirmed_at or (user.email or "").strip().lower() not in DEV_EMAILS:
        raise HTTPException(status_code=403, detail="A verified KinTales DEV account is required.")


@app.get("/api/learned-skills", dependencies=[Depends(require_feedback_dev)])
async def get_learned_skills():
    """Return active learned writing/image skills and [OTHER] product notes."""
    return {"status": "ok", "skills": load_all_skills()}


@app.post("/api/story-feedback", dependencies=[Depends(require_feedback_dev)])
async def submit_story_feedback(req: StoryFeedbackRequest):
    """Apply page-level [IMAGE]/[WRITING] corrections immediately and distill reusable skills for future stories."""
    parsed = parse_feedback_tags(req.feedback)
    if not any(parsed.values()):
        raise HTTPException(status_code=400, detail="Please enter feedback under [IMAGE], [WRITING], or [OTHER].")

    profile = req.reader_profile if req.reader_profile in EDITIONS else "picture"
    writing_dir, art_dir = story_directions(profile, req.art_style or "auto")

    updated_heading = req.page_heading or ""
    updated_text = req.page_text or ""
    updated_scene_prompt = req.scene_prompt or ""
    updated_image_url = None
    image_node = None
    image_duration_ms = None
    writing_applied = False
    image_applied = False
    hall = Hall([], req.hall_of_heroes)
    context = " ".join([updated_text, updated_scene_prompt, req.feedback, *(req.featured_characters or [])])

    # 1. If page-level [WRITING] feedback is provided, immediately rewrite this page's text (and align scene_prompt)
    if req.scope == "page" and parsed["writing"]:
        rewrite_system = (
            "You are the KinTales children's book editor. Revise ONLY the requested story page according to the user's [WRITING] feedback "
            f"while following these edition rules: {writing_dir} "
            "Respect exact character species and natural poses. "
            "Return ONLY compact JSON: {\"heading\":\"...\",\"text\":\"...\",\"scene_prompt\":\"...\"}."
        )
        rewrite_user = (
            f"Story Title: {req.story_title or 'KinTales Story'}\n"
            f"Page {req.page_number or 1} Current Heading: {updated_heading}\n"
            f"Current Text: {updated_text}\n"
            f"Current Scene Prompt: {updated_scene_prompt}\n"
            f"Featured Characters: {', '.join(req.featured_characters or [])}\n\n"
            f"{hall.guidance(context)}"
            f"USER [WRITING] FEEDBACK TO APPLY:\n{parsed['writing']}\n\n"
            "Rewrite this page cleanly to address the feedback. Keep scene_prompt aligned with any story changes."
        )
        try:
            raw_rw = await _call_story_llm_simple(rewrite_system, rewrite_user, 900, req.llm_model)
            raw_rw = re.sub(r"<think>.*?</think>|<\|channel>thought.*?<channel\|>", "", raw_rw, flags=re.S)
            raw_rw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_rw.strip(), flags=re.I | re.S).strip()
            rw_data = json.loads(raw_rw[raw_rw.index("{") : raw_rw.rindex("}") + 1])
            if isinstance(rw_data.get("text"), str) and rw_data["text"].strip():
                updated_text = rw_data["text"].strip()
                writing_applied = True
            if isinstance(rw_data.get("heading"), str) and rw_data["heading"].strip():
                updated_heading = rw_data["heading"].strip()
            if isinstance(rw_data.get("scene_prompt"), str) and rw_data["scene_prompt"].strip():
                updated_scene_prompt = rw_data["scene_prompt"].strip()
        except Exception as rw_err:
            print(f"Page writing revision failed: {rw_err}")

    frame = {"text": updated_text, "scene_prompt": updated_scene_prompt,
             "featured_characters": req.featured_characters or []}
    identity, portraits = hall.resolve(frame, rewrite=writing_applied, correction=parsed["image"])

    # 2. If page-level [IMAGE] feedback is provided, immediately regenerate this page/panel illustration on FLUX.2-klein-4B
    if req.scope == "page" and parsed["image"]:
        learned_img_rules = format_image_skills_prompt()
        base_scene = (updated_scene_prompt or updated_text or req.story_title or "Illustrated children's storybook scene").strip()
        revised_prompt = (
            f"{base_scene}{identity} IMPORTANT VISUAL CORRECTION: {parsed['image']}. "
            f"{art_dir}. Preserve exact species and markings from the reference images. "
            + (f"{learned_img_rules} " if learned_img_rules else "")
            + "Single scene, natural animal poses, no grids, lettering, speech bubbles or captions in the image."
        )
        refs = list(portraits)
        if (not refs and not (req.hall_of_heroes and (frame["featured_characters"] or writing_applied))
                and req.current_image_url and req.current_image_url.startswith(("http", "data:image"))):
            refs.append(req.current_image_url)
        for r in ([] if req.hall_of_heroes else req.character_refs or []):
            if r and (r.startswith("http") or r.startswith("data:image")) and r not in refs:
                refs.append(r)
        img_res = await _render_story_page_image(
            revised_prompt,
            refs[:2],
            req.image_model or "flux2-klein-4b",
            f"fb_{uuid.uuid4().hex[:8]}",
            req.page_number or 1,
        )
        if img_res.get("image_url"):
            updated_image_url = img_res["image_url"]
            image_node = img_res.get("node")
            image_duration_ms = img_res.get("duration_ms")
            image_applied = True
            updated_scene_prompt = f"{base_scene} ({parsed['image']})".strip()

    # 3. Distill reusable rules into knowledge/learned_skills/*.md for future stories & illustrations
    skill_result = await distill_and_update_skills(
        parsed,
        {
            "scope": req.scope,
            "reader_profile": profile,
            "book_format": req.book_format or EDITIONS[profile]["format"],
            "art_style": req.art_style or "auto",
            "story_title": req.story_title or "",
        },
        lambda sys_p, usr_p, max_tok: _call_story_llm_simple(sys_p, usr_p, max_tok, req.llm_model),
    )

    # 4. Append full structured entry to feedback_log.jsonl for auditing & future fine-tuning
    append_feedback_log({
        "scope": req.scope,
        "story_id": req.story_id,
        "story_title": req.story_title,
        "page_number": req.page_number,
        "panel_index": req.panel_index,
        "reader_profile": profile,
        "book_format": req.book_format,
        "art_style": req.art_style,
        "llm_model": req.llm_model,
        "image_model": req.image_model,
        "raw_feedback": req.feedback,
        "parsed": parsed,
        "writing_applied": writing_applied,
        "image_applied": image_applied,
        "learned_summary": skill_result.get("summary"),
    })

    return {
        "status": "ok",
        "scope": req.scope,
        "parsed": parsed,
        "writing_applied": writing_applied,
        "image_applied": image_applied,
        "updated_heading": updated_heading if writing_applied else None,
        "updated_text": updated_text if writing_applied else None,
        "updated_scene_prompt": updated_scene_prompt if (writing_applied or image_applied) else None,
        "updated_image_url": updated_image_url,
        "updated_featured_characters": frame["featured_characters"] if req.hall_of_heroes else None,
        "hall_matches": frame["hall_matches"],
        "hall_ambiguous": frame["hall_ambiguous"],
        "reference_characters": frame["reference_characters"] if image_applied else None,
        "image_node": image_node,
        "image_duration_ms": image_duration_ms,
        "learned_summary": skill_result.get("summary"),
        "skill_counts": {k: len(v) for k, v in (skill_result.get("skills") or {}).items()},
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8001))
    uvicorn.run("main:app", host="127.0.0.1", port=port, reload=True)


