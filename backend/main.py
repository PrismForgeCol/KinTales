import os
from typing import Literal, Optional, Dict, Any, List
import itertools
import threading
from fastapi import FastAPI, BackgroundTasks, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import create_client, Client
from dotenv import load_dotenv
import httpx
import uuid
import re
import asyncio
import base64
import google.generativeai as genai
import json

if __package__:
    from .story_profiles import story_directions
else:
    from story_profiles import story_directions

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
    participants: Optional[List[StoryCharacterInput]] = None
    theme_name: str
    track_name: Optional[str] = None
    story_idea: Optional[str] = None
    num_pages: Optional[int] = 4
    reader_profile: Literal["board", "picture", "early", "middle", "ya", "toon", "juvenile", "graphic", "ya_comic"] = "picture"
    art_style: Literal["auto", "3d", "watercolor", "ink", "paper"] = "auto"
    llm_model: Optional[str] = "Qwen2.5-72B-Instruct-8bit"
    image_model: Optional[str] = "flux2-klein-4b"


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
                        final_url = img_b64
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
async def forge_story(req: ForgeStoryRequest):
    """End-to-end illustrated storybook generator: DGX Spark vLLM writes pages (with Mac oMLX fallback), dual DGX Sparks illustrate them."""
    if not req.main_heroes:
        raise HTTPException(status_code=400, detail="At least one main hero is required.")

    num_pages = max(2, min(8, int(req.num_pages or 4)))
    requested_llm = (req.llm_model or SPARK_STORY_PRIMARY_MODEL).replace("mlx-community/", "")
    participants = req.participants or []
    all_chars = list(req.main_heroes) + list(participants)

    def _fmt_char(c: StoryCharacterInput, kind: str) -> str:
        bits = [f"{c.name} ({kind})"]
        if c.role:
            bits.append(f"role: {c.role}")
        if c.age:
            bits.append(f"age: {c.age}")
        if c.quirk:
            bits.append(f"personality/quirk: {c.quirk}")
        if c.visual_description:
            bits.append(f"appearance: {c.visual_description}")
        return " | ".join(bits)

    cast_lines = [_fmt_char(c, "MAIN HERO") for c in req.main_heroes] + [_fmt_char(c, "SUPPORTING CREW") for c in participants]
    cast_block = "\n".join(f"- {line}" for line in cast_lines)

    writing, art = story_directions(req.reader_profile, req.art_style)
    system_prompt = (
        "You are a children's author and comics storyteller for KinTales. "
        f"Reader and storytelling rules: {writing} "
        "Write warm, joyful, imaginative, age-appropriate illustrated stories starring the user's real family members and pets. "
        "Always respect each character's exact species (keep animals as animals and humans as humans). "
        "Return ONLY valid JSON with no markdown fences and no extra commentary."
    )
    user_prompt = (
        f"Create a {num_pages}-page illustrated short story in the '{req.theme_name}' realm.\n"
        + (f"Series / Adventure Track: {req.track_name}\n" if req.track_name else "")
        + (f"Special Story Idea / Twist: {req.story_idea}\n" if req.story_idea else "")
        + f"\nCAST:\n{cast_block}\n\n"
        f"Requirements:\n"
        f"1) Every Main Hero must star actively in the story; weave in any Supporting Crew characters naturally.\n"
        f"2) Write exactly {num_pages} pages with a clear beginning, exciting middle, and heartwarming ending.\n"
        f"3) Follow the reader rules for each page's 'text'. Use a brief age-appropriate heading.\n"
        f"4) Start each 'scene_prompt' with the style ({art}) and a camera shot type (e.g., wide cinematic shot, warm close-up). "
        "Explicitly name every featured character with their exact species and markings on EVERY page. "
        "Keep animal/pet characters in natural quadruped animal poses (never human postures like sitting cross-legged or holding hands). No text in the image.\n"
        f"5) 'featured_characters' must list 1-2 character names from the CAST who appear prominently on that page.\n\n"
        f"Return ONLY valid JSON matching this exact schema:\n"
        f'{{"title": "...", "subtitle": "...", "pages": [{{"page_number": 1, "heading": "...", "text": "...", "scene_prompt": "...", "featured_characters": ["..."]}}]}}'
    )

    story_timeout = httpx.Timeout(15.0, read=max(180.0, 60.0 * num_pages))
    story_json = None
    used_llm = requested_llm
    used_node = None
    llm_errors: List[str] = []

    for base_url, model_id, node_label in _get_story_llm_candidates(requested_llm):
        try:
            async with httpx.AsyncClient(timeout=story_timeout) as client:
                llm_res = await client.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.75,
                        "max_tokens": max(2800, 450 * num_pages),
                    },
                )
                if llm_res.status_code != 200:
                    llm_errors.append(f"{node_label} ({model_id}): HTTP {llm_res.status_code} {llm_res.text[:160]}")
                    continue
                raw_content = llm_res.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                raw_content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
                raw_content = re.sub(r"<\|channel>thought.*?<channel\|>", "", raw_content, flags=re.DOTALL).strip()
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content, flags=re.IGNORECASE | re.DOTALL).strip()
                m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
                parsed = json.loads(m.group(0) if m else cleaned)
                if len(parsed.get("pages") or []) != num_pages:
                    llm_errors.append(f"{node_label} ({model_id}): expected {num_pages} pages, got {len(parsed.get('pages') or [])}")
                    continue
                story_json = parsed
                used_llm = model_id
                used_node = node_label
                break
        except Exception as err:
            llm_errors.append(f"{node_label} ({model_id}): {err}")

    if not story_json:
        raise HTTPException(
            status_code=503,
            detail="All story LLM engines failed or are offline: " + " | ".join(llm_errors[:3])
        )

    pages_raw = story_json.get("pages") or []

    # Helper to pick best reference image for a character (prefer 3/4 or Front turnaround, else primary avatar)
    char_ref_map: Dict[str, str] = {}
    for c in all_chars:
        best_ref = None
        if c.turnarounds:
            for pref_key in ("three_quarter", "front"):
                found = next((t.get("url") for t in c.turnarounds if t.get("key") == pref_key and t.get("url")), None)
                if found:
                    best_ref = found
                    break
        if not best_ref and c.avatar:
            best_ref = c.avatar
        if best_ref:
            char_ref_map[c.name.strip().lower()] = best_ref

    default_refs = [char_ref_map[c.name.strip().lower()] for c in req.main_heroes if c.name.strip().lower() in char_ref_map][:2]

    # 2. Render all page illustrations in parallel batches of 2 (active-active across both DGX Sparks!)
    story_uid = str(uuid.uuid4())[:8]
    final_pages: List[Dict[str, Any]] = []
    art_suffix = (
        f" {art}. Preserve exact species and markings from the reference images. "
        "Single scene, no words, lettering, speech bubbles or captions in the image."
    )

    for idx in range(0, len(pages_raw), 2):
        batch = pages_raw[idx : idx + 2]
        tasks = []
        for offset, p in enumerate(batch):
            pnum = p.get("page_number") or (idx + offset + 1)
            featured = p.get("featured_characters") or []
            refs = [char_ref_map[n.strip().lower()] for n in featured if n.strip().lower() in char_ref_map][:2]
            if not refs:
                refs = default_refs
            scene_p = (p.get("scene_prompt") or p.get("text") or "").strip() + art_suffix
            tasks.append(_render_story_page_image(scene_p, refs, req.image_model or "flux2-klein-4b", story_uid, pnum))

        img_results = await asyncio.gather(*tasks)
        for offset, (p, img_res) in enumerate(zip(batch, img_results)):
            pnum = p.get("page_number") or (idx + offset + 1)
            final_pages.append({
                "page_number": pnum,
                "heading": p.get("heading") or f"Page {pnum}",
                "text": p.get("text") or "",
                "scene_prompt": p.get("scene_prompt") or "",
                "featured_characters": p.get("featured_characters") or [],
                "image_url": img_res.get("image_url"),
                "node": img_res.get("node"),
                "duration_ms": img_res.get("duration_ms"),
            })

    return {
        "status": "completed",
        "title": story_json.get("title") or f"{req.main_heroes[0].name}'s {req.theme_name} Adventure",
        "subtitle": story_json.get("subtitle") or f"A KinTales {req.theme_name} Storybook",
        "reader_profile": req.reader_profile,
        "art_style": req.art_style,
        "llm_model": used_llm,
        "llm_node": used_node,
        "image_model": req.image_model or "flux2-klein-4b",
        "pages": final_pages,
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8001))
    uvicorn.run("main:app", host="127.0.0.1", port=port, reload=True)


