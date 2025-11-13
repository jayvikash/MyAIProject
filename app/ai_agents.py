import os
from transformers import pipeline
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "hf")
HF_MODEL = os.getenv("HF_MODEL", "google/flan-t5-base")

# Load Hugging Face model (for local generation)
if LLM_PROVIDER == "hf":
    generator = pipeline("text2text-generation", model=HF_MODEL, device=-1)
else:
    raise ValueError("Only Hugging Face mode is supported in this build.")

def resolve_incident(incident_text: str) -> str:
    """Agent that resolves incidents."""
    prompt = f"You are an AI Troubleshooter for an e-commerce system. Analyze and suggest a resolution.\n\nIncident: {incident_text}\n\nResolution:"
    result = generator(prompt, max_length=300, do_sample=True)[0]['generated_text']
    return result.strip()

def critique_resolution(incident_text: str, resolution: str) -> str:
    """Agent that critiques the resolution for quality improvement."""
    prompt = f"Critique this resolution for clarity and correctness.\n\nIncident: {incident_text}\n\nResolution: {resolution}\n\nCritique:"
    result = generator(prompt, max_length=200, do_sample=True)[0]['generated_text']
    return result.strip()
