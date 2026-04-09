import os

# Must be set before importing tensorrt_llm.
# TLLM_WORKER_USE_SINGLE_PROCESS: forces GenerationExecutorWorker (in-process)
#   instead of GenerationExecutorProxy which spawns MpiPoolSession and hangs
#   for TP=1 on Linux.  See ISSUES.md for the full code-path trace.
# TRTLLM_BACKEND: "pytorch" (default, no engine build) or "tensorrt" (builds
#   a TRT engine on first run via _tensorrt_engine.LLM).
os.environ.setdefault("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("SNAC_DEVICE", "cuda:0")

import asyncio
import logging

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pathlib import Path

from engine import OrpheusEngine, build_token_id_map
from model import Model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI()
engine = None
model = None

BASE_DIR = Path(__file__).parent
MODEL_REPO = os.environ.get("MODEL_REPO", "canopylabs/orpheus-3b-0.1-ft")


@app.on_event("startup")
async def startup():
    global engine, model

    tokenizer_path = str(BASE_DIR / "data" / "tokenization")
    data_dir = str(BASE_DIR / "data")

    # Build token_id -> custom_token_N mapping from tokenizer vocabulary
    logger.info("Building token ID mapping...")
    token_id_map = build_token_id_map(tokenizer_path)

    # Init TRT-LLM engine (auto-builds TensorRT engine on first run)
    logger.info("Initializing TRT-LLM engine with model: %s", MODEL_REPO)
    max_batch_size = int(os.environ.get("MAX_BATCH_SIZE", "256"))
    scheduler_policy = os.environ.get("SCHEDULER_POLICY", "MAX_UTILIZATION")
    engine = OrpheusEngine(MODEL_REPO, tokenizer_path, token_id_map,
                           max_batch_size=max_batch_size,
                           scheduler_policy=scheduler_policy)

    # Init Orpheus model (tokenizer, prompt formatting, SNAC is already loaded at module level)
    logger.info("Initializing Orpheus model...")
    model = Model(engine=engine, data_dir=data_dir)
    model.load()

    # H1: Event loop heartbeat — stops printing if the loop is blocked
    # async def _heartbeat():
    #     while True:
    #         await asyncio.sleep(2)
    #         n_tasks = len(asyncio.all_tasks())
    #         logger.info("[DIAG] heartbeat: event_loop alive, asyncio_tasks=%d", n_tasks)
    # asyncio.create_task(_heartbeat())

    logger.info("Server ready.")


@app.post("/predict")
async def predict(request: Request):
    body = await request.json()
    return StreamingResponse(
        model.predict(body),
        media_type="audio/wav",
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    port = int(os.environ.get("SERVER_PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
