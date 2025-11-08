import os
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from vllm import LLM, SamplingParams

# ---- Configuration ----
MODEL_PATH = os.environ.get("MODEL_PATH", "/home/starnus/gpt-oss-20b-complete")
TENSOR_PARALLEL_SIZE = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.9"))

app = FastAPI(title="GPT-OSS vLLM Server")

# Global model instance
llm: LLM = None

# ---- Request/Response Models ----
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 1.0
    stop: List[str] = ["<|endoftext|>"]

class GenerateResponse(BaseModel):
    text: str
    prompt: str
    finish_reason: str

@app.on_event("startup")
def startup_event():
    """Load the model on startup"""
    global llm
    print(f"Loading model from {MODEL_PATH}...")
    
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=32768,  # Adjust based on available VRAM
    )
    
    print("Model loaded successfully!")

@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    """Generate text completion"""
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    
    # Create sampling parameters
    sampling_params = SamplingParams(
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
        stop=req.stop,
    )
    
    # Use direct generation without chat template transformation
    # This prevents the model from misinterpreting the input
    outputs = llm.generate([req.prompt], sampling_params)
    
    # Extract result
    result = outputs[0]
    generated_text = result.outputs[0].text
    finish_reason = result.outputs[0].finish_reason
    
    return GenerateResponse(
        text=generated_text,
        prompt=req.prompt,
        finish_reason=finish_reason
    )

@app.get("/health")
def health():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": llm is not None}

