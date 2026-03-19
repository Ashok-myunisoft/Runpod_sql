import runpod
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "defog/sqlcoder-7b-2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

model.eval()
print("Model loaded successfully.")


# =========================================================
# 🧠 PROMPT FORMATTER (SQLCODER STYLE)
# =========================================================
def build_prompt(user_query, schema):
    return f"""
You are an expert PostgreSQL SQL generator.

Given the database schema below, generate a SQL query.

### DATABASE SCHEMA:
{schema}

### INSTRUCTIONS:
- ONLY generate SELECT queries
- DO NOT use INSERT, UPDATE, DELETE, DROP
- Use LIMIT 50
- Use proper JOINs if multiple tables are needed
- Use relationships correctly
- Use lowercase table and column names
- Use aliases (a, b, c)

### QUESTION:
{user_query}

### SQL:
"""


# =========================================================
# 🚀 HANDLER
# =========================================================
def handler(event):
    try:
        data = event.get("input", {})

        user_query = data.get("query", "").strip()
        schema = data.get("schema", "").strip()

        if not user_query:
            return {"error": "Empty query"}

        if not schema:
            return {"error": "Schema is required"}

        prompt = build_prompt(user_query, schema)

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id
            )

        generated = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        # Extract SQL safely
        if "### SQL:" in generated:
            sql = generated.split("### SQL:")[-1].strip()
        else:
            sql = generated.strip()

        # Clean unwanted text
        sql = sql.replace("```sql", "").replace("```", "").strip()

        return {"sql": sql}

    except Exception as e:
        return {"error": str(e)}


runpod.serverless.start({"handler": handler})