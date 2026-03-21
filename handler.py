import runpod
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# =========================
# ⚙️ CONFIG
# =========================
MODEL_NAME = "defog/sqlcoder-3b"   # ✅ smaller & faster
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Set cache dir
os.environ["HF_HOME"] = "/app/hf_cache"

# Global variables (lazy load)
model = None
tokenizer = None


# =========================
# 🚀 LOAD MODEL (ONLY ONCE)
# =========================
def load_model():
    global model, tokenizer

    if model is None or tokenizer is None:
        print("🔄 Loading model... (first time only)")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
        ).to(DEVICE)

        model.eval()
        print("✅ Model loaded!")

    return model, tokenizer


# =========================
# 🧠 PROMPT BUILDER
# =========================
def build_prompt(user_query, schema):
    return f"""
You are an expert PostgreSQL SQL generator.

### DATABASE SCHEMA:
{schema}

### INSTRUCTIONS:
- ONLY generate SELECT queries
- Use LIMIT 50
- Use proper joins
- Use lowercase

### QUESTION:
{user_query}

### SQL:
"""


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

        # 🔥 Load model lazily
        model, tokenizer = load_model()

        prompt = build_prompt(user_query, schema)

        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract SQL
        sql = generated.split("### SQL:")[-1].strip()
        sql = sql.replace("```sql", "").replace("```", "").strip()

        return {"sql": sql}

    except Exception as e:
        return {"error": str(e)}


# =========================
# ▶️ START
# =========================
runpod.serverless.start({"handler": handler})