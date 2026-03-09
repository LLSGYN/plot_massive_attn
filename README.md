# plot_massive_attn

一个用于可视化 attention 的小工具。

## 1. 安装环境

```bash
bash scripts/build_conda_env.sh
```

## 2. 下载数据

先下载数据：

```bash
bash scripts/download_data.sh
```

该脚本会把 InfiniteBench 的各任务 `jsonl` 文件下载到 `data/` 目录。

## 3. 生成 prompt

```bash
bash scripts/build_prompt.sh
```

生成后的输入默认在 `output/prompts/<长度>/prompt.txt`。

## 4. 运行可视化

单进程：

```bash
python src/visualization.py \
  --input-dir output/prompts/8k \
  --output-dir output/visualizations/8k \
  --model Llama-3.1-8B-Instruct \
  --percentile 99
```

多进程（示例：2 卡）：

```bash
torchrun --standalone --nproc_per_node=2 src/visualization.py \
  --input-dir output/prompts/8k \
  --output-dir output/visualizations/8k \
  --model Llama-3.1-8B-Instruct \
  --percentile 99
```

短序列精确可视化（关闭 downsample）：

```bash
python src/visualization.py \
  --input-dir output/prompts/8k \
  --output-dir output/visualizations/8k_full \
  --model Llama-3.1-8B-Instruct \
  --percentile 99 \
  --disable-downsample
```

## 5. 参数说明

- `downsample`：将 attention 从原始分辨率按 `block_size` 做分块聚合，降低超长序列的计算显存和绘图开销。建议16k以上启用。
- `--disable-downsample`：关闭分块聚合，直接计算完整 attention 矩阵，适合较短序列做精细观察。
- `percentile`：用分位数设置热力图颜色上限（`vmax`）。例如 `--percentile 99` 会抑制极少数异常大值，让图像对比更清晰。
- `--percentile` 有效范围是 `(0, 100]`。

## 6. 模型配置

模型 key 和路径在 `src/config/models.json` 中配置，`--model` 传 key。
