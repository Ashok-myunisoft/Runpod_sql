import runpod
import torch
import os
import re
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
# LOAD MODEL (LAZY LOAD)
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
# PROMPT BUILDER (STRONG SQL PROMPT)
# =========================
def build_prompt(query, schema, relationships=""):
    return f"""
You are an expert PostgreSQL SQL generator.

Generate a COMPLETE and CORRECT SQL SELECT query.

Schema:
{schema}

Relationships:
{relationships}

Rules:
- Only SELECT queries
- Use proper JOIN conditions
- DO NOT guess joins
- Use only given schema
- Always return COMPLETE SQL
- Ensure all JOINs have ON condition
- Use LIMIT 50
- No explanation

Question:
{query}

SQL:
"""


# =========================
# SQL CLEANUP + FIX
# =========================
def clean_sql(text):
    # Extract SQL part
    if "SQL:" in text:
        sql = text.split("SQL:", 1)[-1].strip()
    else:
        sql = text.strip()

    # Remove markdown
    sql = sql.replace("```sql", "").replace("```", "").strip()

    # Remove incomplete JOIN lines
    lines = sql.split("\n")
    valid_lines = []
    for line in lines:
        if "JOIN" in line and " ON " not in line:
            continue
        valid_lines.append(line)

    sql = "\n".join(valid_lines)

    # Ensure semicolon
    if not sql.endswith(";"):
        sql += ";"

    return sql


# =========================
# HANDLER
# =========================
def handler(event):
    try:
        data = event.get("input", {})

        query = data.get("query", "").strip()
        schema = data.get("schema", "").strip()
        relationships = data.get("relationships", "").strip()

        if not query:
            return {"error": "Query is required"}

        if not schema:
            return {"error": "Schema is required"}

        # 🚨 Prevent overload (very important for your DB)
        if len(schema) > 2000:
            return {
                "error": "Schema too large. Use filtered schema (RAG required)."
            }

        model, tokenizer = load_model()

        prompt = build_prompt(query, schema, relationships)

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(DEVICE)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,   # increased for complete SQL
                temperature=0,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

        sql = clean_sql(generated)

        return {"sql": sql}

    except Exception as e:
        print("❌ Error:", str(e))
        return {"error": str(e)}


# =========================
# START
# =========================
runpod.serverless.start({"handler": handler})