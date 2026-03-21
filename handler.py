import runpod
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# =========================
# ⚙️ CONFIG
# =========================
MODEL_NAME = "NumbersStation/nsql-llama-2-7B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# HuggingFace cache
os.environ["HF_HOME"] = "/app/hf_cache"

# 🔐 Get token from RunPod Secrets
HF_TOKEN = os.environ.get("HF_TOKEN")

# Global variables (lazy load)
model = None
tokenizer = None


# =========================
# 🚀 LOAD MODEL (ONLY ONCE)
# =========================
def load_model():
    global model, tokenizer

    if model is None or tokenizer is None:
        print("🔄 Loading NSQL model...")

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            token=HF_TOKEN
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            token=HF_TOKEN,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
        ).to(DEVICE)

        model.eval()
        print("✅ Model loaded!")

    return model, tokenizer


# =========================
# 🧠 PROMPT BUILDER (NSQL STYLE)
# =========================
def build_prompt(user_query, schema):
    return f"""{schema}

-- question: {user_query}
SELECT"""


# =========================
# 🔥 HANDLER
# =========================
def handler(event):
    try:
        data = event.get("input", {})

        user_query = data.get("query", "").strip()
        schema = data.get("schema", "").strip()

        if not user_query:
            return {"error": "Empty query"}

        if not schema:
            return {"error": "Schema required"}

        # Load model lazily
        model, tokenizer = load_model()

        prompt = build_prompt(user_query, schema)

        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract SQL safely
        if "SELECT" in generated:
            sql = "SELECT " + generated.split("SELECT", 1)[1].strip()
        else:
            sql = generated.strip()

        return {"sql": sql}

    except Exception as e:
        return {"error": str(e)}


# =========================
# ▶️ START
# =========================
runpod.serverless.start({"handler": handler})