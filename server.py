from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from pathlib import Path

app = FastAPI()

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "tinyllama-resume-parser"

print("Loading tokenizer and model from", MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH))

gen = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    do_sample=False,
    temperature=0.0,
)

class ResumeRequest(BaseModel):
    resume_text: str

def extract_json(text):
    import re
    match = re.search(r"\{[\s\S]*\}", text)
    return match.group(0) if match else None

@app.post("/parse-resume")
def parse_resume(req: ResumeRequest):
    prompt = f"""
You are a resume parser. Extract structured information from the resume.

Return ONLY a valid JSON object with EXACTLY the following structure:

{{
  "projects": [
    {{
      "Project Name": "",
      "Role": "",
      "Responsibility": "",
      "Description": ""
    }}
  ],

  "education": [
    {{
      "Education Name": "",
      "Year of Passing": "",
      "Board/University": "",
      "Marks Obtained": ""
    }}
  ],

  "experience": [
    {{
      "Company Name": "",
      "Year of Experience": 0,
      "Employment Designation": "",
      "Employment Period": ""
    }}
  ],

  "totalExperience": 0,
  "softwares": [],
  "skills": [],
  "designation": "",
  "summary": []
}}

Rules:
- Fill missing fields with empty strings or empty arrays.
- ALWAYS return valid JSON.
- NO explanation, no markdown, no extra text.

Resume:
{req.resume_text}

JSON:
"""

    output = gen(prompt)[0]["generated_text"]
    json_text = extract_json(output)

    if not json_text:
        return {"raw": output, "error": "No JSON object found"}

    return {"raw": json_text}
