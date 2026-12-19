module load miniforge/24.3.0-0
module load cuda/12.9.1
export CUDA_HOME=/orcd/software/core/001/pkg/cuda/12.9.1
export HF_HOME="$HOME/orcd/scratch/.cache/huggingface"
export VLLM_CACHE_ROOT="$HOME/orcd/scratch/.cache/vllm"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"
if [ "$MODEL" = "gemma4" ]; then
    conda activate dynamic-steering-2
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
else
    conda activate dynamic-steering
fi
