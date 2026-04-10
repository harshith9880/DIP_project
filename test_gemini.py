"""
test_gemini.py — standalone diagnostic for the AI label call.
Run: python test_gemini.py
"""
import os, base64, json, time, cv2, numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.environ.get("GEMINI_API_KEY")
print(f"API key present: {bool(api_key)}  starts: {api_key[:8] if api_key else 'NONE'}")

client = genai.Client(api_key=api_key)

# --- Build a tiny 256x256 test image (no file needed) ---
img = np.ones((256, 256, 3), dtype=np.uint8) * 200
cv2.rectangle(img, (20, 20), (236, 100), (255, 255, 255), -1)   # sky region
cv2.rectangle(img, (20, 150), (236, 236), (150, 150, 150), -1)  # ground region

max_dim = 512
h, w = img.shape[:2]
if max(h, w) > max_dim:
    scale = max_dim / max(h, w)
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

_, buf = cv2.imencode('.png', img)
image_part = types.Part.from_bytes(data=buf.tobytes(), mime_type='image/png')

prompt = (
    'This is a black and white sketch with 5 regions. '
    'Below is metadata: [{"index":0,"centroid_x":0.5,"centroid_y":0.1,"relative_area":0.3},'
    '{"index":1,"centroid_x":0.3,"centroid_y":0.6,"relative_area":0.2},'
    '{"index":2,"centroid_x":0.7,"centroid_y":0.6,"relative_area":0.15},'
    '{"index":3,"centroid_x":0.5,"centroid_y":0.9,"relative_area":0.25},'
    '{"index":4,"centroid_x":0.5,"centroid_y":0.5,"relative_area":0.1}]. '
    'Return ONLY valid JSON mapping region index string to label. '
    'No markdown, no code fences. '
    'Allowed: sky, ground, grass, water, face, hair, clothing, tree, building, mountain, road, sun, shadow, background, object. '
    'Example: {"0":"sky","1":"tree","2":"ground","3":"grass","4":"object"}'
)

# --- Try models in order of preference ---
MODELS = ["gemini-2.0-flash-lite", "gemini-2.0-flash", "gemini-flash-latest"]

for model_name in MODELS:
    print(f"\n--- Testing model: {model_name} ---")
    try:
        t = time.time()
        response = client.models.generate_content(
            model=model_name,
            contents=[image_part, prompt],
        )
        elapsed = time.time() - t
        raw = response.text.strip()
        print(f"  Time:         {elapsed:.2f}s")
        print(f"  Raw response: {raw[:200]}")

        # Try parsing
        clean = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean)
        print(f"  Parsed OK:    {parsed}")
        print(f"  ✅ {model_name} WORKS — {elapsed:.2f}s")
        break
    except Exception as e:
        print(f"  ❌ Failed: {e}")
