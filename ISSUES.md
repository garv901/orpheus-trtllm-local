# Orpheus TTS + TRT-LLM Local Setup: Issues & Resolutions

## Environment
- **Machine**: 8x NVIDIA H200 143GB HBM3
- **OS**: Linux 5.14.0-611.27.1.el9_7.x86_64, Python 3.10.20 (conda)
- **Driver**: NVIDIA 570.211.01 (max CUDA support: 12.8)
- **TRT-LLM version**: 0.21.0 (pip pre-built wheel)
- **Torch version**: 2.7.1+cu126
- **CUDA**: 12.x (via pip nvidia packages, no system nvcc)
- **Conda env**: `/m-coriander/coriander/garv901/conda_envs/trtllm`
- **Target GPU**: GPU 3 (`CUDA_VISIBLE_DEVICES=3`)

---

## Resolved Issues

### 1. No MPI library in conda env

**Error**:
```
RuntimeError: cannot load MPI library
libmpi.so: cannot open shared object file: No such file or directory
```

**Cause**: `mpi4py` (installed by TRT-LLM) requires `libmpi.so` at runtime. The conda env had no MPI installation, and no system-level MPI existed on the machine either (`/usr/lib`, `/opt` — nothing).

**Resolution**: Installed OpenMPI via conda:
```bash
conda install --prefix /m-coriander/coriander/garv901/conda_envs/trtllm -c conda-forge openmpi -y
```

### 2. TRT-LLM 1.2.0 bindings compiled against CUDA 13 — driver only supports 12.8

**Error**:
```
[TRT] [E] createInferBuilder: Error Code 6: API Usage Error (CUDA initialization failure with error: 35)
TypeError: pybind11::init(): factory function returned nullptr
```

**Cause**: TRT-LLM 1.2.0 (and 1.1.0, 1.0.0) ship `tensorrt_cu13` packages with bindings (`bindings.cpython-310-x86_64-linux-gnu.so`) hardlinked against `libcublasLt.so.13` and `libcublas.so.13`. These CUDA 13 libraries call into CUDA 13 runtime, which requires a driver that advertises CUDA 13+ support. The system driver (570.211.01) only supports up to CUDA 12.8. Error code 35 = `cudaErrorInsufficientDriver`.

This is **not** fixable by swapping `tensorrt_cu13` for `tensorrt_cu12` — the TRT-LLM `.so` bindings themselves are compiled against CUDA 13. You'd need to either:
- Upgrade the driver to one supporting CUDA 13+ (likely 575+), or
- Use a TRT-LLM version built against CUDA 12.

**Checked versions**:
| TRT-LLM version | TensorRT package | CUDA requirement |
|------------------|-----------------|------------------|
| 1.2.0            | `tensorrt_cu13` | CUDA 13 (driver 575+) |
| 1.1.0            | `tensorrt_cu13` | CUDA 13 (driver 575+) |
| 1.0.0            | `tensorrt_cu13` | CUDA 13 (driver 575+) |
| **0.21.0**       | **`tensorrt_cu12`** | **CUDA 12 (driver 570 OK)** |

**Resolution**: Downgraded to TRT-LLM 0.21.0 — the latest version that uses `tensorrt_cu12`:
```bash
pip uninstall tensorrt-llm tensorrt tensorrt_cu13 tensorrt_cu13_bindings tensorrt_cu13_libs -y
pip install tensorrt-llm==0.21.0
```

### 3. Missing `libcublasLt.so.13` at import time (TRT-LLM 1.2.0 only)

**Error**:
```
from tensorrt_llm.bindings import DataType, GptJsonConfig, LayerType
ImportError: libcublasLt.so.13: cannot open shared object file: No such file or directory
```

**Cause**: TRT-LLM 1.2.0 depends on CUDA 13 cuBLAS, but `nvidia-cublas-cu12` (from torch) only provides `libcublasLt.so.12`. The old `nvidia-cublas-cu13` PyPI package is deprecated.

**Resolution** (for 1.2.0): Installed the renamed unified package:
```bash
pip install nvidia-cublas  # installs 13.x cublas at nvidia/cu13/lib/
```
This resolved the import, but led to issue #2 (CUDA 13 driver incompatibility). Moot after downgrade to 0.21.0.

### 4. `cuda-python` 13.x API incompatible with TRT-LLM 0.21.0

**Error**:
```
from cuda import cuda, cudart
ImportError: cannot import name 'cuda' from 'cuda' (unknown location)
```

**Cause**: `cuda-python==13.2.0` (pulled in as a leftover from TRT-LLM 1.2.0 deps) restructured its API. In 13.x, the submodules moved to `cuda.bindings.driver` and `cuda.bindings.runtime`. TRT-LLM 0.21.0 uses the 12.x API: `from cuda import cuda, cudart`.

**Resolution**:
```bash
pip install "cuda-python<13"  # installs 12.9.6 with the old API
```

### 5. `libpython3.10.so.1.0` not found at runtime

**Error**:
```
from tensorrt_llm.bindings import DataType, GptJsonConfig
ImportError: libpython3.10.so.1.0: cannot open shared object file: No such file or directory
```

**Cause**: TRT-LLM's C++ bindings link against `libpython3.10.so.1.0`. This file exists in the conda env at `${CONDA_PREFIX}/lib/libpython3.10.so.1.0`, but the OS dynamic linker doesn't search conda env paths by default.

**Resolution**: Added `${CONDA_PREFIX}/lib` to `LD_LIBRARY_PATH` in `run.sh`. This also covers `libmpi.so` from the OpenMPI conda install.

### 6. NVIDIA/TensorRT shared libraries not on `LD_LIBRARY_PATH`

**Error**: Various `ImportError: lib*.so: cannot open shared object file` errors for NVIDIA libraries.

**Cause**: pip installs NVIDIA libraries into deeply nested paths like `.../site-packages/nvidia/cublas/lib/libcublasLt.so.12`. The OS linker doesn't know to look there. PyTorch handles this internally for its own imports, but TRT-LLM's bindings `.so` needs them available at `dlopen` time.

**Resolution**: Created `run.sh` that exports `LD_LIBRARY_PATH` with all necessary paths:
```bash
${CONDA_PREFIX}/lib                          # libpython3.10, libmpi
${SITE_PKGS}/nvidia/cublas/lib               # libcublas, libcublasLt
${SITE_PKGS}/nvidia/cudnn/lib                # libcudnn
${SITE_PKGS}/nvidia/nccl/lib                 # libnccl
${SITE_PKGS}/nvidia/cuda_runtime/lib         # libcudart
${SITE_PKGS}/nvidia/cuda_nvrtc/lib           # libnvrtc
${SITE_PKGS}/nvidia/cufft/lib                # libcufft
${SITE_PKGS}/nvidia/cusolver/lib             # libcusolver
${SITE_PKGS}/nvidia/cusparse/lib             # libcusparse
${SITE_PKGS}/nvidia/cusparselt/lib           # libcusparselt
${SITE_PKGS}/nvidia/nvjitlink/lib            # libnvjitlink
${SITE_PKGS}/nvidia/nvtx/lib                 # libnvtx
${SITE_PKGS}/tensorrt_libs                   # libnvinfer
```

Alternative: set these as conda activation hooks in `etc/conda/activate.d/` so `conda activate trtllm` handles it automatically.

### 7. `_tensorrt_engine.LLM` module doesn't exist in TRT-LLM 0.21.0

**Error**:
```
from tensorrt_llm._tensorrt_engine import LLM
ModuleNotFoundError: No module named 'tensorrt_llm._tensorrt_engine'
```

**Cause**: In TRT-LLM 1.2.0, the codebase split the LLM class into `_TorchLLM` (PyTorch backend) and `_TrtLLM` (TensorRT backend), exposed via different import paths. In 0.21.0, `from tensorrt_llm import LLM` is already `_TrtLLM` — there's no separate `_tensorrt_engine` module.

**Resolution**: Changed `engine.py` import:
```python
# Before (1.2.0):
from tensorrt_llm._tensorrt_engine import LLM

# After (0.21.0):
from tensorrt_llm import LLM  # This IS the TRT backend in 0.21.0
```

### 8. `pip install` disk space failure

**Error**:
```
OSError: [Errno 28] No space left on device: '.../tensorrt_cu12_libs-10.11.0.33-...whl'
```

**Cause**: pip cache at `~/.cache/pip` had grown to 20GB from repeated TRT-LLM installs (the wheels are ~2.5GB for TRT-LLM + ~3.4GB for TensorRT libs).

**Resolution**:
```bash
pip cache purge
pip install --no-cache-dir tensorrt-llm==0.21.0
```

---

## Previously Documented Issues (from prior setup attempts)

### 9. flashinfer circular import on startup

**Error**: `AttributeError: partially initialized module 'flashinfer_jit_cache' has no attribute 'get_jit_cache_dir'`

**Cause**: Version mismatch between `flashinfer-python` and a pre-existing `flashinfer_jit_cache` package.

**Resolution**: Uninstall both, clean residuals, reinstall just `flashinfer-python`.

### 10. `pip install -e .` fails for local TRT-LLM clone

**Cause**: Editable install needs C++ bindings built via `scripts/build_wheel.py`, which requires `nvcc`. No system nvcc.

**Resolution**: Use pre-built PyPI wheel instead.

### 11. SNAC path hardcoded to `/app/snac_24khz`

**Cause**: Docker container path in original Baseten code.

**Resolution**: Modified `model.py` to use `SNAC_MODEL_PATH` env var with local fallback.

### 12. TRT-LLM `LLM()` initialization hangs (MPI)

**Symptom**: Hangs at `rank 0 using MpiPoolSession to spawn MPI processes`.

**Resolution**: Set `TLLM_WORKER_USE_SINGLE_PROCESS=1` before importing TRT-LLM (already in `server.py`). This forces in-process execution instead of MPI worker spawning.

---

## Working Configuration (as of 2026-04-06)

**Server starts and serves requests successfully with:**

```
TRT-LLM:        0.21.0
TensorRT:       10.11.0.33 (CUDA 12)
torch:           2.7.1+cu126
transformers:    4.51.3
SNAC:            1.2.1
Python:          3.10.20 (conda)
Driver:          570.211.01 (CUDA 12.8)
GPU:             H200 143GB (GPU 3)
```

**Startup metrics:**
- TRT engine build: ~230s (first run only, cached at `~/.cache/tensorrt_llm/`)
- Engine size: 6,369 MiB
- KV cache: ~117 GiB (90% of GPU memory)
- Total startup: ~234s (first run), much faster on subsequent runs

**Launch command:**
```bash
cd /m-coriander/coriander/garv901/baseten_local/orpheus-local
bash run.sh
```
