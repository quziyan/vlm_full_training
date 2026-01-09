#!/bin/bash
# -*- coding: utf-8 -*-
# GRPO强化学习训练脚本
# 基于ms-swift框架的GRPO训练

set -e  # 遇到错误立即退出

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# 切换到项目根目录
cd "$PROJECT_ROOT"

echo "=============================="
echo "VLM车辆检测 GRPO训练"
echo "=============================="
echo "项目根目录: $PROJECT_ROOT"
echo ""

# ============================================================
# 检查SFT模型路径
# ============================================================
# 注意：需要替换为实际SFT训练后的checkpoint目录
# 例如：output/sft_vehicle_detection/vx-xxx/checkpoint-xxx
SFT_MODEL_PATH="${SFT_MODEL_PATH:-output/sft_vehicle_detection/checkpoint-best}"

if [ ! -d "$SFT_MODEL_PATH" ]; then
    echo "错误: SFT模型路径不存在: $SFT_MODEL_PATH"
    echo ""
    echo "请先完成SFT训练，然后设置SFT_MODEL_PATH环境变量:"
    echo "  export SFT_MODEL_PATH=output/sft_vehicle_detection/vx-xxx/checkpoint-xxx"
    echo "  bash code/scripts/train_grpo.sh"
    echo ""
    echo "或者直接编辑此脚本中的SFT_MODEL_PATH变量"
    exit 1
fi

echo "SFT模型路径: $SFT_MODEL_PATH"
echo ""

# ============================================================
# 环境变量配置
# ============================================================
export CUDA_VISIBLE_DEVICES=0
export MAX_PIXELS=401408
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

# 添加自定义callback路径
export PYTHONPATH="${PYTHONPATH}:${SCRIPT_DIR}"

# 检测评估回调的环境变量配置
export DETECTION_EVAL_VAL_PATH="./data/val_grpo.jsonl"
export DETECTION_EVAL_OUTPUT_DIR="./output/grpo_vehicle_detection"

echo "环境变量:"
echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "  MAX_PIXELS=$MAX_PIXELS"
echo "  DETECTION_EVAL_VAL_PATH=$DETECTION_EVAL_VAL_PATH"
echo "  DETECTION_EVAL_OUTPUT_DIR=$DETECTION_EVAL_OUTPUT_DIR"
echo ""

# ============================================================
# 检查数据集是否存在
# ============================================================
TRAIN_DATA="./data/train_grpo.jsonl"
VAL_DATA="./data/val_grpo.jsonl"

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
# 执行GRPO训练（Colocate模式）
# ============================================================
echo "开始GRPO训练..."
echo ""

swift rlhf \
    --rlhf_type grpo \
    --model "$SFT_MODEL_PATH" \
    --external_plugins code/scripts/reward_functions.py code/scripts/detection_eval_callback.py \
    --reward_funcs vehicle_format vehicle_iou vehicle_class \
    --reward_weights 0.2 0.5 0.3 \
    --use_vllm true \
    --vllm_mode colocate \
    --sleep_level 1 \
    --offload_optimizer true \
    --offload_model true \
    --train_type lora \
    --torch_dtype bfloat16 \
    --dataset "$TRAIN_DATA" \
    --val_dataset "$VAL_DATA" \
    --max_completion_length 1024 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 5e-7 \
    --gradient_accumulation_steps 4 \
    --eval_strategy epoch \
    --save_strategy epoch \
    --save_total_limit 3 \
    --logging_steps 1 \
    --output_dir output/grpo_vehicle_detection \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 2 \
    --num_generations 4 \
    --temperature 0.9 \
    --num_iterations 2 \
    --beta 0.04 \
    --max_grad_norm 0.5 \
    --log_completions true \
    --report_to tensorboard

echo ""
echo "=============================="
echo "GRPO训练完成！"
echo "=============================="
echo "输出目录: output/grpo_vehicle_detection"
echo ""
echo "查看训练日志:"
echo "  tensorboard --logdir output/grpo_vehicle_detection/runs"
