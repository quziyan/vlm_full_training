#!/bin/bash
# -*- coding: utf-8 -*-
# SFT微调训练脚本
# 基于ms-swift框架的LoRA微调

set -e  # 遇到错误立即退出

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# 切换到项目根目录
cd "$PROJECT_ROOT"

echo "=============================="
echo "VLM车辆检测 SFT训练"
echo "=============================="
echo "项目根目录: $PROJECT_ROOT"
echo ""

# ============================================================
# 环境变量配置
# ============================================================
export CUDA_VISIBLE_DEVICES=0
export MAX_PIXELS=401408  # 约630x636，降低分辨率以节省显存
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

# 添加自定义callback路径
export PYTHONPATH="${PYTHONPATH}:${SCRIPT_DIR}"

# 检测评估回调的环境变量配置
export DETECTION_EVAL_VAL_PATH="./data/val_sft.jsonl"
export DETECTION_EVAL_OUTPUT_DIR="./output/sft_vehicle_detection"

echo "环境变量:"
echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "  MAX_PIXELS=$MAX_PIXELS"
echo "  DETECTION_EVAL_VAL_PATH=$DETECTION_EVAL_VAL_PATH"
echo "  DETECTION_EVAL_OUTPUT_DIR=$DETECTION_EVAL_OUTPUT_DIR"
echo ""

# ============================================================
# 检查数据集是否存在
# ============================================================
TRAIN_DATA="./data/train_sft.jsonl"
VAL_DATA="./data/val_sft.jsonl"

if [ ! -f "$TRAIN_DATA" ]; then
    echo "错误: 训练数据集不存在: $TRAIN_DATA"
    echo "请先运行数据转换脚本: python code/scripts/convert_coco_to_swift.py --config code/config/base_config.yaml"
    exit 1
fi

if [ ! -f "$VAL_DATA" ]; then
    echo "错误: 验证数据集不存在: $VAL_DATA"
    echo "请先运行数据转换脚本: python code/scripts/convert_coco_to_swift.py --config code/config/base_config.yaml"
    exit 1
fi

echo "数据集检查通过:"
echo "  训练集: $TRAIN_DATA"
echo "  验证集: $VAL_DATA"
echo ""

# ============================================================
# 执行SFT训练
# ============================================================
echo "开始SFT训练..."
echo ""

swift sft \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --dataset "$TRAIN_DATA" \
    --val_dataset "$VAL_DATA" \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --learning_rate 1e-4 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_checkpointing true \
    --attn_impl flash_attn \
    --max_length 2048 \
    --eval_strategy epoch \
    --save_strategy epoch \
    --save_total_limit 3 \
    --logging_steps 5 \
    --output_dir output/sft_vehicle_detection \
    --external_plugins code/scripts/detection_eval_callback.py \
    --dataloader_num_workers 2 \
    --report_to tensorboard

echo ""
echo "=============================="
echo "SFT训练完成！"
echo "=============================="
echo "输出目录: output/sft_vehicle_detection"
echo ""
echo "查看训练日志:"
echo "  tensorboard --logdir output/sft_vehicle_detection/runs"
