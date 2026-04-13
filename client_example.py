"""Example HTTP client: stream PCM from the Orpheus server and write a WAV file.

Usage:
    python3 client_example.py --prompt "hello world" --voice tara --output out.wav
    python3 client_example.py --url http://localhost:8080 --prompt "..." -o out.wav
"""
import argparse
import struct
import sys
import time

import requests


SAMPLE_RATE = 24000
NUM_CHANNELS = 1
BITS_PER_SAMPLE = 16


def write_wav(pcm: bytes, path: str) -> None:
    byte_rate = SAMPLE_RATE * NUM_CHANNELS * BITS_PER_SAMPLE // 8
    block_align = NUM_CHANNELS * BITS_PER_SAMPLE // 8
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(pcm)))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))
        f.write(struct.pack("<HHIIHH", 1, NUM_CHANNELS, SAMPLE_RATE,
                            byte_rate, block_align, BITS_PER_SAMPLE))
        f.write(b"data")
        f.write(struct.pack("<I", len(pcm)))
        f.write(pcm)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--prompt", required=True)
    p.add_argument("--voice", default="tara")
    p.add_argument("--max-tokens", type=int, default=1200)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("-o", "--output", default="out.wav")
    args = p.parse_args()

    body = {
        "prompt": args.prompt,
        "voice": args.voice,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
    }

    chunks: list[bytes] = []
    first_byte_at: float | None = None
    total_bytes = 0
    t0 = time.monotonic()

    with requests.post(f"{args.url}/predict", json=body, stream=True, timeout=300) as r:
        r.raise_for_status()
        for chunk in r.iter_content(chunk_size=4096):
            if not chunk:
                continue
            if first_byte_at is None:
                first_byte_at = time.monotonic()
                print(f"ttft: {first_byte_at - t0:.2f}s", file=sys.stderr)
            chunks.append(chunk)
            total_bytes += len(chunk)

    elapsed = time.monotonic() - t0
    pcm = b"".join(chunks)
    if not pcm:
        print("no audio produced", file=sys.stderr)
        return 1

    audio_seconds = len(pcm) / (SAMPLE_RATE * NUM_CHANNELS * BITS_PER_SAMPLE // 8)
    write_wav(pcm, args.output)
    print(
        f"wrote {args.output}: {total_bytes} bytes PCM "
        f"({audio_seconds:.2f}s audio, total {elapsed:.2f}s, rtf={audio_seconds / elapsed:.2f})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
