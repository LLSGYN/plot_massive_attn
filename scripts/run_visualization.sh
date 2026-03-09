source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate plot_massive

# Single-process example:
python src/visualization.py \
    --input-dir output/prompts/8k \
    --output-dir output/visualizations/8k \
    --model Llama-3.1-8B-Instruct \
    --percentile 99

# Multi-process example (2 processes / typically 2 GPUs):
# torchrun --standalone --nproc_per_node=2 --master_port=11451 src/visualization.py \
#     --input-dir output/prompts/8k \
#     --output-dir output/visualizations/8k \
#     --model Llama-3.1-8B-Instruct \
#     --percentile 99

# Exact full attention (no downsample), useful for short sequences:
# torchrun --standalone --nproc_per_node=2 --master_port=11451 src/visualization.py \
#     --input-dir output/prompts/8k \
#     --output-dir output/visualizations/8k_full \
#     --model Llama-3.1-8B-Instruct \
#     --percentile 99 \
#     --disable-downsample
