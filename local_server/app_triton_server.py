import os
from typing import Optional, List

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from gpt_oss.triton.model import TokenGenerator
from gpt_oss.tokenizer import get_tokenizer

# ---- configuration ----
CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", "/home/starnus/gpt-oss-20b/original")
CONTEXT_LEN = int(os.environ.get("GPT_OSS_CONTEXT", "32768"))
DEVICE_INDEX = int(os.environ.get("CUDA_DEVICE_INDEX", "0"))

if not CHECKPOINT_DIR or not os.path.isdir(CHECKPOINT_DIR):
    raise RuntimeError("Set GPT_OSS_CHECKPOINT to the local HF checkpoint directory.")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required for Triton backend. No CUDA found.")

torch.set_grad_enabled(False)
torch.cuda.set_device(DEVICE_INDEX)
DEVICE = torch.device(f"cuda:{DEVICE_INDEX}")
TOKENIZER = get_tokenizer()

# Special tokens
BOS = TOKENIZER._special_tokens["<|startoftext|>"]
EOS = TOKENIZER._special_tokens["<|endoftext|>"]

app = FastAPI(title="GPT-OSS Triton Server", description="A Triton server for GPT-OSS")

# Lazy-initialized generator
GEN: Optional[TokenGenerator] = None

# ---- Request/Response models ----
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7

class GenerateResponse(BaseModel):
    text: str
    tokens: List[int]

@app.on_event("startup")
def startup_event():
    global GEN
    GEN = TokenGenerator(checkpoint=CHECKPOINT_DIR, context=CONTEXT_LEN, device=DEVICE)

def encode(text: str) -> List[int]:
    # Prepared BOS so the model sees a clean start
    return [BOS] + TOKENIZER.encode(text)

def decode(tokens: List[int]) -> str:
    # Strip BOS/EOS if present
    toks = [t for t in tokens if t not in [BOS, EOS]]
    return TOKENIZER.decode(toks)

@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if GEN is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    prompt_tokens = encode(req.prompt)
    out_tokens: list[int] = []

    # Use EOS as the default stop token
    stop_tokens = [EOS]

    # Generate token ids
    for tok in GEN.generate(
        prompt_tokens=prompt_tokens,
        stop_tokens=stop_tokens,
        temperature=float(req.temperature),
        max_tokens=int(req.max_tokens),
        return_logprobs=False,
    ):
        out_tokens.append(tok)
        if tok in stop_tokens:
            break

    text = decode(out_tokens)
    return GenerateResponse(text=text, tokens=out_tokens)