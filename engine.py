import logging
import os
import re
import time

from transformers import AutoTokenizer
from tensorrt_llm.llmapi import KvCacheConfig, SchedulerConfig
from tensorrt_llm.sampling_params import SamplingParams

logger = logging.getLogger(__name__)

# ── Backend selection ────────────────────────────────────────────────────────
# In TRT-LLM 1.2.0 `from tensorrt_llm import LLM` is the PyTorch backend
# by default.  For the TensorRT backend (builds/caches a TRT engine on first
# run), import from tensorrt_llm._tensorrt_engine instead.
#
# Requires TLLM_WORKER_USE_SINGLE_PROCESS=1 (set in server.py) to avoid an
# MPI hang in GenerationExecutorProxy for TP=1 on Linux.  See ISSUES.md.

from tensorrt_llm._tensorrt_engine import LLM

BACKEND = "tensorrt"


def build_token_id_map(tokenizer_path: str) -> dict[int, int]:
    """Build mapping from vocabulary token ID -> custom_token N.

    The Orpheus tokenizer has added tokens like <custom_token_0>, <custom_token_1>, etc.
    This mapping lets us go directly from raw token IDs to the N value,
    bypassing TRT-LLM's detokenizer entirely.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    token_id_map = {}
    pattern = re.compile(r"<custom_token_(\d+)>")
    for tok_str, tok_id in tokenizer.get_added_vocab().items():
        m = pattern.match(tok_str)
        if m:
            token_id_map[tok_id] = int(m.group(1))
    logger.info(
        "Built token_id_map: %d custom tokens mapped (ID range %d-%d)",
        len(token_id_map),
        min(token_id_map) if token_id_map else 0,
        max(token_id_map) if token_id_map else 0,
    )
    return token_id_map


class OrpheusEngine:
    """Wraps TRT-LLM's LLM API to replace briton's proprietary predict() interface.

    briton.truss_model.Model.predict() is proprietary and unavailable locally.
    This class calls TRT-LLM's generate_async() directly and translates the output
    from raw token IDs to custom_token N values that model.py's audio pipeline expects.
    """

    # ── Baseten production values (from truss config.yaml) ─────────────────
    # These target multi-GPU serving with high concurrency:
    #   max_batch_size:  256    # concurrent request slots
    #   max_num_tokens:  16384  # total tokens across all active sequences
    #   max_seq_len:     16384  # longest single sequence (prompt + generation)
    #   kv_cache_free:   0.90   # 90% of remaining GPU memory for KV cache
    #   scheduler:       MAX_UTILIZATION   # pack batches aggressively
    #   chunked_prefill: True              # overlap prefill and decode
    #
    # Local setup now uses production values with the TensorRT backend.
    # The PyTorch backend's unfused MHA OOMs with these values on a single
    # H100 80GB — use reduced values (max_batch_size=8, max_num_tokens=2048,
    # max_seq_len=4096, kv_cache_free=0.60) if switching to TRTLLM_BACKEND=pytorch.
    #
    # use_paged_context_fmha defaults to True in TRT-LLM 1.2.0 BuildConfig,
    # matching the Baseten plugin_configuration.

    def __init__(self, model_path: str, tokenizer_path: str, token_id_map: dict[int, int],
                 max_batch_size: int = 256,
                 max_num_tokens: int = 16384, # 16384,
                 max_seq_len: int = 16384,
                 kv_cache_free_fraction: float = 0.90,
                 scheduler_policy: str = "MAX_UTILIZATION"):
        self.token_id_map = token_id_map
        logger.info("OrpheusEngine config: max_batch_size=%d, max_num_tokens=%d, scheduler=%s",
                     max_batch_size, max_num_tokens, scheduler_policy)
        self.llm = LLM(
            model=model_path,
            tokenizer=tokenizer_path,
            tensor_parallel_size=1,
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_seq_len=max_seq_len,
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=kv_cache_free_fraction),
            scheduler_config=SchedulerConfig(
                capacity_scheduler_policy=scheduler_policy
            ),
            enable_chunked_prefill=True,
        )
        logger.info("TRT-LLM engine initialized (backend=%s)", BACKEND)

    async def generate(self, prompt: str, temperature: float, top_p: float,
                       max_tokens: int, end_id: int, repetition_penalty: float):
        """Async generator yielding lists of custom_token N values per step.

        Replaces briton's Model.predict(model_input, request) interface.
        Uses detokenize=False to get raw token_ids_diff, then maps each
        token ID to its custom_token N value via the prebuilt lookup table.

        IMPORTANT: Callers MUST fully consume or properly aclose() this generator.
        On cleanup, we abort the TRT-LLM request to free its batch slot and
        KV cache blocks.  Without this, abandoned generators leak executor slots
        and the engine stalls after sustained load.
        """
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            end_id=end_id,
            repetition_penalty=repetition_penalty,
            detokenize=False,
            skip_special_tokens=False,
        )
        result = self.llm.generate_async(
            prompt, sampling_params=sampling_params, streaming=True
        )
        try:
            last_yield = time.monotonic()
            step_count = 0
            async for step in result:
                now = time.monotonic()
                gap = now - last_yield
                step_count += 1
                # H3: Log if token delivery stalls (>1s gap between yields)
                # if gap > 1.0:
                #     logger.warning("[DIAG] token_gap=%.3fs after step %d", gap, step_count)
                last_yield = now
                token_ids = step.outputs[0].token_ids_diff
                custom_ns = []
                for tid in token_ids:
                    n = self.token_id_map.get(tid)
                    if n is not None and n != 0:
                        custom_ns.append(n)
                if custom_ns:
                    yield custom_ns
        finally:
            # Only abort if the request was NOT fully consumed (i.e., the
            # consumer abandoned us via client disconnect, timeout, or error).
            # Aborting an already-finished request corrupts the executor's
            # internal state and causes it to stop scheduling new requests.
            if not result.finished:
                try:
                    result.abort()
                    logger.warning("Aborted unfinished TRT-LLM request")
                except Exception:
                    pass
