import runpod
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# =========================
# CONFIG
# =========================
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.environ["HF_HOME"] = "/app/hf_cache"

model = None
tokenizer = None


# =========================
# LOAD MODEL (LAZY)
# =========================
def load_model():
    global model, tokenizer

    if model is None:
        print("🔄 Loading Mistral model...")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
        ).to(DEVICE)

        model.eval()
        print("✅ Model loaded!")

    return model, tokenizer


# =========================
# PROMPT (IMPORTANT)
# =========================
def build_prompt(query, schema):
    return f"""
You are an expert PostgreSQL SQL generator.

Generate ONLY a valid SQL SELECT query.

Schema:
{schema}

Question:
{query}

Rules:
- Only SELECT queries
- Use LIMIT 50
- Use proper JOINs
- No explanation

SQL:
"""


# =========================
# HANDLER
# =========================
def handler(event):
    try:
        data = event.get("input", {})

        query = data.get("query", "").strip()
        schema = data.get("schema", "").strip()

        if not query or not schema:
            return {"error": "query and schema required"}

        # 🔥 Prevent large schema crash
        if len(schema) > 2000:
            return {"error": "Schema too large. Use filtered schema (RAG)."}

        model, tokenizer = load_model()

        prompt = build_prompt(query, schema)

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(DEVICE)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=120,
                temperature=0,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        result = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract SQL
        if "SQL:" in result:
            sql = result.split("SQL:")[-1].strip()
        else:
            sql = result.strip()

        sql = sql.replace("```sql", "").replace("```", "").strip()

        return {"sql": sql}

    except Exception as e:
        return {"error": str(e)}


# =========================
# START
# =========================
runpod.serverless.start({"handler": handler})