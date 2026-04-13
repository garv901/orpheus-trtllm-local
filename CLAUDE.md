# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A local, single-GPU port of Baseten's Orpheus TTS service that replaces Baseten's proprietary `briton` inference runtime with a direct TRT-LLM `LLM` API. The server streams raw 24 kHz 16-bit PCM over HTTP; the Orpheus LLM produces audio codec tokens and SNAC decodes them into waveform.

## Run / test

```bash
uv sync                     # one-time: create .venv, install tensorrt-llm 1.2.0 + deps
bash setup.sh               # one-time: download SNAC model + pinned Orpheus tokenizer
bash run.sh                 # launch server (defaults: port 8080, GPU 3, MAX_BATCH_SIZE=256)
bash run.sh --port 8081 --trtllm-gpu 1 --max-batch-size 64 --scheduler-policy GUARANTEED_NO_EVICT
uv run python test_e2e.py   # offline sanity run: engine init -> infer -> writes test_output.wav
```

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. `tensorrt-llm==1.2.0` pins torch 2.9.1, transformers 4.57.3, numpy<2, cuda-python 13.x, tensorrt-cu13 10.14, and mpi4py — don't add those directly, let TRT-LLM own them.

`run.sh` is not optional for server/test runs — it sets `CUDA_VISIBLE_DEVICES`, exports a safety-net `LD_LIBRARY_PATH` pointing at the venv's pip-installed nvidia libs, and exec's `.venv/bin/python`. Invoking `python3 server.py` directly (with the wrong interpreter) will fail with missing imports.

**System prereqs** (not pip-managed): NVIDIA driver ≥575 for CUDA 13 support (TRT-LLM 1.2.0 ships `tensorrt_cu13`), and system OpenMPI (`libopenmpi-dev` on Debian/Ubuntu) so `mpi4py` can link against `libmpi.so`. ISSUES.md §1-§2 documents what happens when either is missing.

One-shot request against a running server:

```bash
curl -N -X POST http://localhost:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"hello world","voice":"tara"}' --output out.pcm
```

Health: `GET /health`. The response body from `/predict` is raw PCM (not WAV) — `test_e2e.py::write_wav` shows how to wrap it.

## Architecture

Three files form a pipeline; reading them in order (`server.py` → `engine.py` → `model.py`) is the fastest way to understand the system.

**`server.py`** — FastAPI app. On startup it builds `token_id_map`, constructs `OrpheusEngine`, then `Model`. Exposes `POST /predict` which returns a `StreamingResponse` wrapping `model.predict(body)`. The `os.environ.setdefault` block at the top **must run before** `import tensorrt_llm` anywhere in the process — in particular `TLLM_WORKER_USE_SINGLE_PROCESS=1`, which forces in-process `GenerationExecutorWorker` instead of the MPI-spawning `GenerationExecutorProxy` that hangs for TP=1 on Linux (ISSUES.md §12).

**`engine.py`** — `OrpheusEngine` wraps `tensorrt_llm.LLM` and exposes a single `async generate(...)` method. Two things to understand here:

1. *Detokenizer bypass.* `build_token_id_map()` reads the Orpheus tokenizer's added vocab, finds tokens matching `<custom_token_(\d+)>`, and builds `raw_token_id -> N`. `generate()` uses `detokenize=False` and looks each yielded raw ID up in this map, producing `custom_n` ints directly. This sidesteps TRT-LLM's detokenizer entirely and is the interface `model.py` expects.
2. *Abort-on-abandonment.* The `finally` block calls `result.abort()` **only if the request is not finished**. Aborting an already-finished request corrupts the executor and stops it scheduling new work. Conversely, failing to abort on client disconnect leaks batch slots + KV cache blocks and eventually stalls the engine under sustained load. Do not change this condition without reading the comments in `generate()` (lines 141-151) and `tokens_decoder` in `model.py`.

**`model.py`** — The audio pipeline. Three layers:

- `SnacModelBatched` (module-level singleton `model_snac`) loads SNAC, `torch.compile`s both `decoder` and `quantizer`, and pre-warms them for every batch size 1..`SNAC_MAX_BATCH-1`. `batch_snac_model` is decorated with `@batched.dynamically` (batch 64, 15 ms timeout) so requests across concurrent HTTP calls are coalesced into a single GPU decode. The `[:, :, 2048:4096]` slice is the center half of each decoded frame — the SNAC model needs context on both sides for a clean output.
- `tokens_decoder` converts a stream of custom_n values into a stream of audio bytes. Every 7 tokens form one SNAC frame; once ≥28 tokens are buffered, a sliding 28-token window is fed to `convert_to_audio` via a **fire-and-forget `asyncio.create_task`**, and the task handle is queued. The main loop `await`s tasks off the queue in order, so audio bytes come out strictly in sequence while SNAC decodes are pipelined behind them. The `finally` block cancels the producer task on client disconnect / timeout; the producer's `CancelledError` handler calls `token_gen.aclose()`, which propagates to `engine.generate()`'s `finally` and aborts the TRT-LLM request. This cancellation chain (tokens_decoder → producer → engine.generate → TRT-LLM abort) is the load-bearing correctness story — do not break it.
- `Model.predict` chunks the incoming prompt on paragraph → sentence → comma → space boundaries (`_chunk_text`, with a guard at `split_at == 0` to prevent an infinite loop on leading non-whitespace punctuation), formats each chunk with the Orpheus start/end token wrapper, and streams chunks sequentially to preserve order. `format_prompt` has a fast path (`_format_prompt_fast`) that assembles pre-decoded token strings and falls back to `_format_prompt_slow` (encode → splice → decode) if the two don't match byte-for-byte for the reference prompt at load time.

## TRT-LLM environment is fragile

This repo exists because getting TRT-LLM to run on the target machine was an ordeal — driver 570 only supports CUDA 12.8, and TRT-LLM 1.x ships `tensorrt_cu13` bindings. **Read `ISSUES.md` before touching installation, imports, or `LD_LIBRARY_PATH`.** The file documents which wheel versions actually work, what each missing `.so` error means, and why a seemingly-trivial fix (e.g. swapping `tensorrt_cu13` for `tensorrt_cu12`) doesn't work.

Version mismatch to be aware of: `engine.py` imports from `tensorrt_llm._tensorrt_engine` (the 1.2.0 path), while the "Working Configuration" section of `ISSUES.md` was written against 0.21.0 where the correct import is `from tensorrt_llm import LLM`. If you hit `ModuleNotFoundError: tensorrt_llm._tensorrt_engine`, that import is what to change — see ISSUES.md §7.

## Default config values

Production tuning sits in `OrpheusEngine.__init__` defaults: `max_batch_size=256`, `max_num_tokens=16384`, `max_seq_len=16384`, `kv_cache_free_fraction=0.90`, `MAX_UTILIZATION` scheduler, chunked prefill on. These match Baseten's H200/H100-80GB production config for the TensorRT backend. The PyTorch backend's unfused MHA OOMs at these settings on a single H100 80 GB — if switching to `TRTLLM_BACKEND=pytorch`, drop to `max_batch_size=8`, `max_num_tokens=2048`, `max_seq_len=4096`, `kv_cache_free_fraction=0.60` (noted inline in `engine.py:65-68`).

Runtime knobs exposed via env / `run.sh` flags: `PORT`, `TRTLLM_GPU` (→ `CUDA_VISIBLE_DEVICES`), `MAX_BATCH_SIZE`, `SCHEDULER_POLICY`, `MODEL_REPO`, `SNAC_MODEL_PATH`, `SNAC_DEVICE`. `SNAC_DEVICE` defaults to `cuda:0` which, after `CUDA_VISIBLE_DEVICES` is applied, means the same physical GPU as TRT-LLM (single-GPU colocated serving).

## Diagnostics

Several H1/H2/H3/H4 `[DIAG]` log blocks are commented out across `server.py`, `engine.py`, and `model.py` — event-loop heartbeat, token-gap timing, audio queue depth, SNAC decode timing. They exist to investigate the stall bug referenced in `stall_test.json` (a known-reproducer prompt). Uncomment the relevant block rather than writing new instrumentation.
