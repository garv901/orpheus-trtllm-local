"""End-to-end test: engine init -> token generation -> SNAC decode -> WAV file.

Run:
    TLLM_WORKER_USE_SINGLE_PROCESS=1 CUDA_VISIBLE_DEVICES=0 python3 test_e2e.py
"""
import os
os.environ.setdefault("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import asyncio
import logging
import struct
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("test_e2e")

BASE_DIR = Path(__file__).parent
MODEL_REPO = os.environ.get("MODEL_REPO", "canopylabs/orpheus-3b-0.1-ft")
TOKENIZER_PATH = str(BASE_DIR / "data" / "tokenization")
DATA_DIR = str(BASE_DIR / "data")
OUTPUT_WAV = str(BASE_DIR / "test_output.wav")


def write_wav(pcm_bytes: bytes, path: str, sample_rate: int = 24000,
              num_channels: int = 1, bits_per_sample: int = 16):
    """Write raw PCM bytes to a WAV file."""
    data_size = len(pcm_bytes)
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    with open(path, "wb") as f:
        # RIFF header
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        # fmt chunk
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))
        f.write(struct.pack("<HHIIHH", 1, num_channels, sample_rate,
                            byte_rate, block_align, bits_per_sample))
        # data chunk
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        f.write(pcm_bytes)


async def main():
    from engine import OrpheusEngine, build_token_id_map
    from model import Model

    # 1. Build token map
    logger.info("Building token ID mapping...")
    token_id_map = build_token_id_map(TOKENIZER_PATH)

    # 2. Init engine
    logger.info("Initializing TRT-LLM engine with model: %s", MODEL_REPO)
    t0 = time.time()
    engine = OrpheusEngine(MODEL_REPO, TOKENIZER_PATH, token_id_map)
    logger.info("Engine init took %.1fs", time.time() - t0)

    # 3. Init model
    logger.info("Initializing Orpheus model...")
    model = Model(engine=engine, data_dir=DATA_DIR)
    model.load()
    logger.info("Model ready.")

    # 4. Run inference
    request = {
        "prompt": "The research team spent several months carefully analyzing the comprehensive dataset that had been gathered from numerous monitoring stations positioned across both the northern and southern hemispheres during the truly unprecedented multiyear climate observation effort ,including tropical rainforests and arctic tundra regions that had previously never been properly studied by any scientific team in recorded history",
        "voice": "tara",
        "max_tokens": 1200,
        "temperature": 0.6,
        "top_p": 0.8,
        "repetition_penalty": 1.1,
    }
    logger.info("Starting inference: %s", request["prompt"])
    t0 = time.time()
    audio_chunks = []
    async for chunk in model.predict(request):
        audio_chunks.append(chunk)
    pcm = b"".join(audio_chunks)
    elapsed = time.time() - t0
    logger.info("Inference done: %.2fs, %d bytes PCM (%.2fs audio at 24kHz/16bit/mono)",
                elapsed, len(pcm), len(pcm) / (24000 * 2))

    # 5. Write WAV
    if pcm:
        write_wav(pcm, OUTPUT_WAV)
        logger.info("Wrote %s", OUTPUT_WAV)
    else:
        logger.error("No audio produced!")

    # 6. Cleanup
    engine.llm.shutdown()
    logger.info("Done.")


if __name__ == "__main__":
    asyncio.run(main())
