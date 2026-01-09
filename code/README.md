# VLM车辆目标检测训练代码

基于ms-swift框架的VLM车辆目标检测训练代码，包含数据准备、SFT微调、GRPO强化学习三个阶段。

## 目录结构

```
code/
├── config/                         # 配置文件目录
│   ├── __init__.py                # 配置模块初始化
│   ├── base_config.yaml           # 基础配置（环境、API、数据路径）
│   ├── sft_config.yaml            # SFT训练配置
│   └── grpo_config.yaml           # GRPO训练配置
├── utils/
│   ├── __init__.py
│   └── config_loader.py           # 配置加载工具
├── scripts/
│   ├── convert_coco_to_swift.py   # 数据格式转换（COCO → ms-swift）
│   ├── train_sft.py               # SFT训练脚本（Python）
│   ├── train_sft.sh               # SFT训练脚本（Shell）
│   ├── train_grpo.py              # GRPO训练脚本（Python）
│   ├── train_grpo.sh              # GRPO训练脚本（Shell）
│   ├── reward_functions.py        # GRPO奖励函数
│   ├── detection_eval_callback.py # 检测指标评估回调
│   └── evaluate.py                # 模型评估脚本
└── README.md                      # 本文件
```

## 环境准备

### 1. 创建虚拟环境

```bash
conda create -n vlm python=3.10 -y
conda activate vlm
```

### 2. 安装PyTorch

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 3. 安装ms-swift

```bash
cd ms-swift
pip install -e .
```

### 4. 安装其他依赖

```bash
pip install openai qwen_vl_utils tenacity tqdm pyyaml flash-attn --no-build-isolation
```

## 配置说明

### base_config.yaml

基础配置文件，包含：

| 配置项 | 说明 |
|--------|------|
| `environment` | 环境变量（CUDA_VISIBLE_DEVICES, MAX_PIXELS等） |
| `api` | OpenAI兼容API配置（用于思维链生成） |
| `data` | 数据路径配置 |
| `conversion` | 数据转换配置 |
| `detection_eval` | 检测评估配置 |
| `prompts` | 提示词模板 |

### sft_config.yaml

SFT训练配置，继承base_config.yaml。

### grpo_config.yaml

GRPO训练配置，继承base_config.yaml。

## 执行流程

### Step 1: 数据格式转换

将COCO格式数据转换为ms-swift JSONL格式：

```bash
# 使用配置文件（推荐）
python code/scripts/convert_coco_to_swift.py --config code/config/base_config.yaml

# 跳过思维链生成（无需API Key）
python code/scripts/convert_coco_to_swift.py --config code/config/base_config.yaml --skip_cot_generation
```

输出文件：
- `data/train_sft.jsonl` - SFT训练数据
- `data/val_sft.jsonl` - SFT验证数据
- `data/train_grpo.jsonl` - GRPO训练数据
- `data/val_grpo.jsonl` - GRPO验证数据

### Step 2: SFT微调训练

```bash
# 方式1：使用Python脚本
python code/scripts/train_sft.py --config code/config/sft_config.yaml

# 方式2：使用Shell脚本
bash code/scripts/train_sft.sh

# 仅查看命令不执行
python code/scripts/train_sft.py --config code/config/sft_config.yaml --dry_run
```

输出目录：`output/sft_vehicle_detection/`

### Step 3: GRPO强化学习训练

```bash
# 方式1：使用Python脚本（指定SFT checkpoint）
python code/scripts/train_grpo.py --config code/config/grpo_config.yaml \
    --sft_checkpoint output/sft_vehicle_detection/vx-xxx/checkpoint-xxx

# 方式2：使用Shell脚本（需先设置环境变量）
export SFT_MODEL_PATH=output/sft_vehicle_detection/vx-xxx/checkpoint-xxx
bash code/scripts/train_grpo.sh
```

输出目录：`output/grpo_vehicle_detection/`

### Step 4: 模型评估

```bash
# 评估最终模型
python code/scripts/evaluate.py \
    --model output/grpo_vehicle_detection/checkpoint-best \
    --test_data data/val_sft.jsonl \
    --output eval_results.json
```

## API配置（思维链生成）

思维链生成需要配置OpenAI兼容API：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://yunwu.ai/v1"
```

或在`base_config.yaml`中配置：

```yaml
api:
  api_key: "${OPENAI_API_KEY}"
  base_url: "https://yunwu.ai/v1"
  model: "gemini-3-flash-preview"
```

## 训练监控

### TensorBoard

```bash
# SFT训练日志
tensorboard --logdir output/sft_vehicle_detection/runs

# GRPO训练日志
tensorboard --logdir output/grpo_vehicle_detection/runs
```

### GPU监控

```bash
watch -n 1 nvidia-smi
```

## 常见问题

### 1. 显存不足（OOM）

- 降低`MAX_PIXELS`：在配置文件或环境变量中设置更小的值（如301056）
- 减少`batch_size`
- 启用`gradient_checkpointing`

### 2. 数据集不存在

确保已运行数据转换脚本：

```bash
python code/scripts/convert_coco_to_swift.py --config code/config/base_config.yaml --skip_cot_generation
```

### 3. SFT模型路径错误

GRPO训练需要指定实际的SFT checkpoint路径，格式为：

```
output/sft_vehicle_detection/vx-xxx/checkpoint-xxx
```

### 4. API调用失败

- 检查OPENAI_API_KEY是否正确设置
- 检查网络连接
- 使用`--skip_cot_generation`跳过思维链生成

## 评估指标说明

| 指标 | 说明 |
|------|------|
| mAP@0.5 | IoU阈值为0.5时的平均精度 |
| Precision | 预测准确率 |
| Recall | 召回率 |
| F1 Score | 综合指标 |
| Format Accuracy | 输出格式正确率 |

## 奖励函数说明（GRPO）

| 奖励函数 | 权重 | 说明 |
|----------|------|------|
| vehicle_format | 0.2 | 格式正确性奖励 |
| vehicle_iou | 0.5 | IoU定位准确性奖励 |
| vehicle_class | 0.3 | 分类准确性奖励 |
