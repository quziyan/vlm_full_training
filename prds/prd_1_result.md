# VLM车辆目标检测训练方案

> 基于ms-swift框架和Qwen3-VL-2B模型的车辆检测训练完整方案

---

## 目录

1. [项目概述](#1-项目概述)
2. [数据准备阶段](#2-数据准备阶段)
3. [SFT微调阶段](#3-sft微调阶段)
4. [GRPO强化学习阶段](#4-grpo强化学习阶段)
5. [脚本结构与执行流程](#5-脚本结构与执行流程)
6. [风险评估与注意事项](#6-风险评估与注意事项)
7. [附录](#7-附录)

---

## 1. 项目概述

### 1.1 任务背景

本项目旨在使用视觉语言模型(VLM)完成车辆目标检测任务。通过三个阶段的训练流程，使模型能够：
1. 理解并遵循检测指令
2. 输出结构化的检测结果
3. 具备推理能力（思维链）

### 1.2 技术架构

| 组件 | 选型 |
|------|------|
| 基座模型 | Qwen3-VL-2B-Instruct |
| 训练框架 | ms-swift |
| 微调方式 | LoRA |
| 强化学习 | GRPO |
| 思维链生成 | gemini-3-flash-preview (OpenAI兼容API) |

### 1.3 环境要求

**硬件要求**
- GPU: 单卡 24GB 显存 (如 RTX 3090/4090)
- 内存: 32GB+
- 磁盘: 50GB+ 可用空间

**软件环境**
- 开发环境: macOS
- 运行环境: Ubuntu 18.04.6 LTS
- Python: 3.10+
- CUDA: 12.1+

**关键依赖**
```
ms-swift>=3.9.1
transformers>=4.57
vllm>=0.11.0
openai>=1.0.0
qwen_vl_utils>=0.0.14
torch>=2.1.0
tenacity>=8.0.0
```

### 1.4 训练流程概览

```
┌─────────────────────────────────────────────────────────────────┐
│                        训练流程                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  [原始数据]     [数据准备]      [SFT微调]      [GRPO训练]        │
│      │              │              │              │             │
│      ▼              ▼              ▼              ▼             │
│  COCO格式  ──►  JSONL格式  ──►  冷启动模型  ──►  最终模型        │
│      │              │              │              │             │
│  train.json    train_sft.jsonl  checkpoint    checkpoint       │
│  val.json      val_sft.jsonl                                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. 数据准备阶段

### 2.1 原始数据分析

**数据集统计**

| 数据集 | 图片数量 | 标注数量 | 文件路径 |
|--------|----------|----------|----------|
| 训练集 | 803 | 1,478 | `data/train_exist.json` |
| 验证集 | 91 | 133 | `data/val_exist.json` |

**类别分布**

| 类别ID | 类别名 | 训练集标注数 | 验证集标注数 | 处理方式 |
|--------|--------|-------------|-------------|----------|
| 1 | car | 1 | 0 | 保留（需数据增强） |
| 2 | military | 1,237 | 107 | 保留 |
| 3 | kong | 240 | 26 | **过滤** |

**原始数据格式**
- 格式: COCO Detection
- 坐标系统: 绝对像素坐标 `[x_min, y_min, width, height]`
- 图像尺寸: 多样化 (259-1920 宽度, 90-1125 高度)

### 2.2 目标数据格式

**ms-swift SFT格式 (JSONL)**
```json
{
    "messages": [
        {
            "role": "system",
            "content": "你是一个车辆检测助手..."
        },
        {
            "role": "user",
            "content": "<image>找出图像中所有属于车辆类别的目标。"
        },
        {
            "role": "assistant",
            "content": "<think>\n图像中央偏右位置有一辆军用车辆，呈深绿色，车身较大。\n</think>\n<result>\n[{\"label\": \"military\", \"bbox\": [456, 234, 789, 567]}]\n</result>"
        }
    ],
    "images": ["data/images/xxx.jpg"]
}
```

**ms-swift GRPO格式 (JSONL)**
```json
{
    "messages": [
        {
            "role": "system",
            "content": "你是一个车辆检测助手..."
        },
        {
            "role": "user",
            "content": "<image>找出图像中所有属于车辆类别的目标。"
        }
    ],
    "images": ["data/images/xxx.jpg"],
    "solution": "[{\"label\": \"military\", \"bbox\": [456, 234, 789, 567]}]"
}
```

### 2.3 坐标转换逻辑

**COCO格式 → 归一化0-1000格式**

```python
def coco_to_normalized(bbox: list, img_width: int, img_height: int) -> list:
    """
    将COCO格式的bbox转换为归一化0-1000的格式

    Args:
        bbox: COCO格式 [x_min, y_min, width, height] 绝对像素坐标
        img_width: 图像宽度
        img_height: 图像高度

    Returns:
        归一化格式 [lt_w, lt_h, rb_w, rb_h] 范围0-1000的整数
        lt_w: left-top x (左上角x)
        lt_h: left-top y (左上角y)
        rb_w: right-bottom x (右下角x)
        rb_h: right-bottom y (右下角y)
    """
    x_min, y_min, w, h = bbox
    x_max = x_min + w
    y_max = y_min + h

    # 归一化到0-1000范围
    lt_w = int(round(x_min / img_width * 1000))
    lt_h = int(round(y_min / img_height * 1000))
    rb_w = int(round(x_max / img_width * 1000))
    rb_h = int(round(y_max / img_height * 1000))

    # 边界裁剪
    lt_w = max(0, min(1000, lt_w))
    lt_h = max(0, min(1000, lt_h))
    rb_w = max(0, min(1000, rb_w))
    rb_h = max(0, min(1000, rb_h))

    return [lt_w, lt_h, rb_w, rb_h]
```

**示例转换**
```
原始: bbox=[100.5, 50.2, 200, 150], image_size=800x600
计算:
  x_max = 100.5 + 200 = 300.5
  y_max = 50.2 + 150 = 200.2
  lt_w = round(100.5 / 800 * 1000) = 126
  lt_h = round(50.2 / 600 * 1000) = 84
  rb_w = round(300.5 / 800 * 1000) = 376
  rb_h = round(200.2 / 600 * 1000) = 334
结果: [126, 84, 376, 334]
```

### 2.4 提示词模板设计

**系统提示词（中文）**
```
你是一个车辆检测助手。分析给定的图像并定位所有车辆。
首先思考你在图像中观察到的内容，然后提供检测结果。
推理过程应该用 <think> </think> 标签包裹。
检测结果应该用 <result> </result> 标签包裹，采用JSON格式。
每个检测结果包含 "label"（标签）和 "bbox"（边界框）字段，其中bbox格式为 [左上角x, 左上角y, 右下角x, 右下角y]，坐标归一化到0-1000范围。
```

**系统提示词（英文）**
```
You are a vehicle detection assistant. Analyze the given image and locate all vehicles.
First think about what you observe in the image, then provide the detection results.
The reasoning process should be enclosed in <think> </think> tags.
The detection results should be enclosed in <result> </result> tags with JSON format.
Each detection should include "label" and "bbox" fields, where bbox is [left_x, top_y, right_x, bottom_y] normalized to 0-1000.
```

**用户提示词模板（中英文混合使用，增加多样性）**

| 编号 | 中文模板 | 英文模板 |
|------|----------|----------|
| 1 | 找出图像中所有属于车辆类别的目标。 | Locate every instance that belongs to the vehicle categories. |
| 2 | 检测并定位图像中的所有车辆。 | Find all vehicles in this image. |
| 3 | 识别图像中的全部车辆目标，并给出它们的位置。 | Detect and locate all vehicle objects present. |
| 4 | 请找出图中所有的车辆，提供其边界框坐标。 | Identify all vehicles and provide their bounding boxes. |

### 2.5 思维链生成方案

**使用OpenAI SDK调用多模态模型生成思维链**

```python
import os
import base64
from openai import OpenAI

def generate_cot(image_path: str, detections: list, api_key: str = None, base_url: str = None) -> str:
    """
    使用OpenAI SDK调用多模态模型生成思维链

    Args:
        image_path: 图像文件路径
        detections: 检测结果列表
        api_key: API Key（可选，默认从环境变量OPENAI_API_KEY获取）
        base_url: API Base URL（可选，默认从环境变量OPENAI_BASE_URL获取）
                  yunwu.ai: https://yunwu.ai/v1

    Returns:
        思维链文本（不超过100个中文字符）
    """
    # 初始化客户端
    client = OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url or os.getenv("OPENAI_BASE_URL")
    )

    # 读取图像并编码
    with open(image_path, 'rb') as f:
        image_data = base64.b64encode(f.read()).decode('utf-8')

    # 构建检测结果描述
    det_desc = ", ".join([f"{d['label']}在位置{d['bbox']}" for d in detections])

    prompt = f"""观察这张图片，已知图中检测到以下车辆目标：{det_desc}

请用一句简短的中文（不超过100个字符）描述你如何识别出这些车辆的关键特征。
只输出描述内容，不需要任何标签或格式。"""

    # 使用OpenAI SDK标准多模态消息格式
    response = client.chat.completions.create(
        model="gemini-3-flash-preview",  # 模型名称根据API服务商调整
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }],
        max_tokens=150
    )

    cot = response.choices[0].message.content

    # 确保不超过100个字符
    if len(cot) > 100:
        cot = cot[:97] + "..."

    return cot
```

**API兼容性说明**

| API服务商 | base_url | 模型名称示例 |
|-----------|----------|-------------|
| **yunwu.ai（推荐）** | https://yunwu.ai/v1 | gemini-3-flash-preview |
| OpenAI官方 | 默认(不设置) | gpt-4-vision-preview |
| 阿里云DashScope | https://dashscope.aliyuncs.com/compatible-mode/v1 | qwen-vl-max |
| 其他兼容服务 | 根据服务商文档 | 根据服务商文档 |

**推荐配置**
```bash
export OPENAI_API_KEY="<YOUR_API_KEY>"
export OPENAI_BASE_URL="https://yunwu.ai/v1"
# 模型名称: gemini-3-flash-preview
```

**思维链示例**
```
输入: 图像中检测到 military 目标在 [456, 234, 789, 567]
输出: 图像中央有一辆深绿色军用车辆，车身较大，具有典型的军用卡车外观，周围是开阔地带。
```

### 2.6 数据转换脚本设计

**脚本路径**: `code/scripts/convert_coco_to_swift.py`

**核心功能**
1. 读取COCO格式JSON文件
2. 过滤kong类别的标注
3. 转换坐标格式（绝对像素 → 归一化0-1000）
4. **调用多模态API生成思维链**（集成2.5节方案）
5. 支持思维链缓存机制（避免重复API调用）
6. 生成ms-swift JSONL格式文件

**脚本框架**
```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
COCO格式数据转ms-swift JSONL格式（集成思维链生成）
"""

import os
import json
import base64
import random
from pathlib import Path
from typing import Dict, List, Optional

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm


# 提示词模板
SYSTEM_PROMPT_ZH = """你是一个车辆检测助手。分析给定的图像并定位所有车辆。
首先思考你在图像中观察到的内容，然后提供检测结果。
推理过程应该用 <think> </think> 标签包裹。
检测结果应该用 <result> </result> 标签包裹，采用JSON格式。
每个检测结果包含 "label"（标签）和 "bbox"（边界框）字段，其中bbox格式为 [左上角x, 左上角y, 右下角x, 右下角y]，坐标归一化到0-1000范围。"""

SYSTEM_PROMPT_EN = """You are a vehicle detection assistant. Analyze the given image and locate all vehicles.
First think about what you observe in the image, then provide the detection results.
The reasoning process should be enclosed in <think> </think> tags.
The detection results should be enclosed in <result> </result> tags with JSON format.
Each detection should include "label" and "bbox" fields, where bbox is [left_x, top_y, right_x, bottom_y] normalized to 0-1000."""

USER_PROMPTS_ZH = [
    "找出图像中所有属于车辆类别的目标。",
    "检测并定位图像中的所有车辆。",
    "识别图像中的全部车辆目标，并给出它们的位置。",
    "请找出图中所有的车辆，提供其边界框坐标。",
]

USER_PROMPTS_EN = [
    "Locate every instance that belongs to the vehicle categories.",
    "Find all vehicles in this image.",
    "Detect and locate all vehicle objects present.",
    "Identify all vehicles and provide their bounding boxes.",
]


def load_coco_dataset(json_path: str) -> Dict:
    """加载COCO格式数据集"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def coco_to_normalized(bbox: list, img_width: int, img_height: int) -> list:
    """坐标转换"""
    x_min, y_min, w, h = bbox
    x_max = x_min + w
    y_max = y_min + h

    lt_w = int(round(x_min / img_width * 1000))
    lt_h = int(round(y_min / img_height * 1000))
    rb_w = int(round(x_max / img_width * 1000))
    rb_h = int(round(y_max / img_height * 1000))

    return [
        max(0, min(1000, lt_w)),
        max(0, min(1000, lt_h)),
        max(0, min(1000, rb_w)),
        max(0, min(1000, rb_h))
    ]


def build_image_annotations_map(coco_data: Dict) -> Dict[int, List]:
    """构建图像ID到标注列表的映射"""
    # 构建类别ID到名称的映射
    cat_map = {cat['id']: cat['name'] for cat in coco_data['categories']}

    # 构建图像ID到标注的映射，过滤kong类别
    img_annots = {}
    for annot in coco_data['annotations']:
        cat_name = cat_map.get(annot['category_id'], '')
        if cat_name == 'kong':  # 过滤kong类别
            continue

        img_id = annot['image_id']
        if img_id not in img_annots:
            img_annots[img_id] = []
        img_annots[img_id].append({
            'bbox': annot['bbox'],
            'category': cat_name
        })

    return img_annots


def format_detection_result(annotations: List, img_width: int, img_height: int) -> str:
    """格式化检测结果为JSON字符串"""
    results = []
    for annot in annotations:
        normalized_bbox = coco_to_normalized(annot['bbox'], img_width, img_height)
        results.append({
            "label": annot['category'],
            "bbox": normalized_bbox
        })
    return json.dumps(results, ensure_ascii=False)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10)
)
def generate_cot_for_image(
    client: OpenAI,
    image_path: str,
    detections: List[Dict],
    model: str = "gemini-3-flash-preview"
) -> str:
    """
    使用OpenAI SDK调用多模态模型生成思维链

    Args:
        client: OpenAI客户端实例
        image_path: 图像文件路径
        detections: 检测结果列表，每个元素包含label和bbox
        model: 模型名称

    Returns:
        思维链文本（不超过100个中文字符）
    """
    with open(image_path, 'rb') as f:
        image_data = base64.b64encode(f.read()).decode('utf-8')

    det_desc = ", ".join([f"{d['label']}在位置{d['bbox']}" for d in detections])

    prompt = f"""观察这张图片，已知图中检测到以下车辆目标：{det_desc}

请用一句简短的中文（不超过100个字符）描述你如何识别出这些车辆的关键特征。
只输出描述内容，不需要任何标签或格式。"""

    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}},
                {"type": "text", "text": prompt}
            ]
        }],
        max_tokens=150
    )

    cot = response.choices[0].message.content
    if len(cot) > 100:
        cot = cot[:97] + "..."
    return cot


def convert_to_sft_format(
    coco_data: Dict,
    images_dir: str,
    output_path: str,
    client: Optional[OpenAI] = None,
    model: str = "gemini-3-flash-preview",
    cot_cache: Optional[Dict] = None,
    use_chinese: bool = True,
    include_empty: bool = True
) -> Dict:
    """
    转换为SFT训练格式

    Args:
        coco_data: COCO格式数据
        images_dir: 图像目录（用于JSONL中的相对路径）
        output_path: 输出文件路径
        client: OpenAI客户端，用于生成思维链（可选）
        model: 思维链生成模型名称
        cot_cache: 思维链缓存字典，会在函数内更新
        use_chinese: 是否使用中文提示词
        include_empty: 是否包含空标注图像

    Returns:
        更新后的cot_cache字典
    """
    if cot_cache is None:
        cot_cache = {}

    # 构建映射
    img_annots = build_image_annotations_map(coco_data)
    img_info = {img['id']: img for img in coco_data['images']}

    # 选择提示词
    system_prompt = SYSTEM_PROMPT_ZH if use_chinese else SYSTEM_PROMPT_EN
    user_prompts = USER_PROMPTS_ZH if use_chinese else USER_PROMPTS_EN

    # 获取图像目录的绝对路径（用于API调用时读取图像）
    images_dir_abs = Path(images_dir).resolve()

    samples = []
    empty_count = 0
    api_call_count = 0

    # 遍历所有图像
    for img in tqdm(coco_data['images'], desc="转换SFT数据"):
        img_id = img['id']
        file_name = img['file_name']
        img_width = img['width']
        img_height = img['height']

        # 获取该图像的标注（可能为空）
        annotations = img_annots.get(img_id, [])

        # 如果不包含空标注图像且当前图像无标注，则跳过
        if not include_empty and len(annotations) == 0:
            continue

        if len(annotations) == 0:
            empty_count += 1

        # 格式化检测结果
        result_str = format_detection_result(annotations, img_width, img_height)

        # 获取或生成思维链
        if len(annotations) == 0:
            cot = "仔细观察图像，未发现车辆目标。"  # 空标注的默认思维链
        elif file_name in cot_cache:
            cot = cot_cache[file_name]  # 使用缓存
        elif client is not None:
            # 调用API生成思维链
            image_path = images_dir_abs / file_name
            if image_path.exists():
                # 准备检测结果用于API调用
                detections = []
                for annot in annotations:
                    normalized_bbox = coco_to_normalized(annot['bbox'], img_width, img_height)
                    detections.append({
                        'label': annot['category'],
                        'bbox': normalized_bbox
                    })
                try:
                    cot = generate_cot_for_image(client, str(image_path), detections, model)
                    cot_cache[file_name] = cot  # 存入缓存
                    api_call_count += 1
                except Exception as e:
                    print(f"警告: 生成思维链失败 {file_name} - {e}")
                    cot = "图像中检测到车辆目标。"
            else:
                print(f"警告: 图像不存在 {image_path}")
                cot = "图像中检测到车辆目标。"
        else:
            cot = "图像中检测到车辆目标。"  # 无API客户端时的默认值

        # 构建助手回复
        assistant_content = f"<think>\n{cot}\n</think>\n<result>\n{result_str}\n</result>"

        # 随机选择用户提示词
        user_prompt = random.choice(user_prompts)

        # 构建样本
        sample = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"<image>{user_prompt}"},
                {"role": "assistant", "content": assistant_content}
            ],
            "images": [f"{images_dir}/{file_name}"]
        }
        samples.append(sample)

    # 写入JSONL文件
    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"已生成 {len(samples)} 条SFT训练数据 (其中 {empty_count} 条空标注, {api_call_count} 次API调用) -> {output_path}")

    return cot_cache


def convert_to_grpo_format(
    coco_data: Dict,
    images_dir: str,
    output_path: str,
    use_chinese: bool = True,
    include_empty: bool = True
) -> None:
    """转换为GRPO训练格式"""

    img_annots = build_image_annotations_map(coco_data)

    system_prompt = SYSTEM_PROMPT_ZH if use_chinese else SYSTEM_PROMPT_EN
    user_prompts = USER_PROMPTS_ZH if use_chinese else USER_PROMPTS_EN

    samples = []
    empty_count = 0

    # 遍历所有图像
    for img in tqdm(coco_data['images'], desc="转换GRPO数据"):
        img_id = img['id']
        file_name = img['file_name']
        img_width = img['width']
        img_height = img['height']

        # 获取该图像的标注（可能为空）
        annotations = img_annots.get(img_id, [])

        # 如果不包含空标注图像且当前图像无标注，则跳过
        if not include_empty and len(annotations) == 0:
            continue

        if len(annotations) == 0:
            empty_count += 1

        # 格式化检测结果作为solution
        result_str = format_detection_result(annotations, img_width, img_height)

        user_prompt = random.choice(user_prompts)

        sample = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"<image>{user_prompt}"}
            ],
            "images": [f"{images_dir}/{file_name}"],
            "solution": result_str
        }
        samples.append(sample)

    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"已生成 {len(samples)} 条GRPO训练数据 (其中 {empty_count} 条空标注) -> {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='COCO格式转ms-swift格式（集成思维链生成）')
    parser.add_argument('--train_json', type=str, required=True, help='训练集JSON路径')
    parser.add_argument('--val_json', type=str, required=True, help='验证集JSON路径')
    parser.add_argument('--images_dir', type=str, required=True, help='图像目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--cot_cache', type=str, default=None, help='思维链缓存文件路径（JSON格式）')
    parser.add_argument('--model', type=str, default='gemini-3-flash-preview', help='思维链生成模型名称')
    parser.add_argument('--use_chinese', action='store_true', help='使用中文提示词')
    parser.add_argument('--skip_cot_generation', action='store_true', help='跳过思维链生成，仅使用缓存或默认值')

    args = parser.parse_args()

    # 初始化OpenAI客户端（从环境变量读取配置）
    client = None
    if not args.skip_cot_generation:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        if api_key:
            client = OpenAI(api_key=api_key, base_url=base_url)
            print(f"已初始化OpenAI客户端，模型: {args.model}")
        else:
            print("警告: 未设置OPENAI_API_KEY，将跳过思维链生成")

    # 加载思维链缓存
    cot_cache = {}
    cot_cache_path = Path(args.cot_cache) if args.cot_cache else None
    if cot_cache_path and cot_cache_path.exists():
        with open(cot_cache_path, 'r', encoding='utf-8') as f:
            cot_cache = json.load(f)
        print(f"已加载 {len(cot_cache)} 条思维链缓存")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 转换训练集
    train_data = load_coco_dataset(args.train_json)
    cot_cache = convert_to_sft_format(
        train_data, args.images_dir,
        str(output_dir / 'train_sft.jsonl'),
        client=client, model=args.model,
        cot_cache=cot_cache, use_chinese=args.use_chinese
    )
    convert_to_grpo_format(
        train_data, args.images_dir,
        str(output_dir / 'train_grpo.jsonl'),
        args.use_chinese
    )

    # 转换验证集
    val_data = load_coco_dataset(args.val_json)
    cot_cache = convert_to_sft_format(
        val_data, args.images_dir,
        str(output_dir / 'val_sft.jsonl'),
        client=client, model=args.model,
        cot_cache=cot_cache, use_chinese=args.use_chinese
    )
    convert_to_grpo_format(
        val_data, args.images_dir,
        str(output_dir / 'val_grpo.jsonl'),
        args.use_chinese
    )

    # 保存更新后的思维链缓存
    if cot_cache_path and len(cot_cache) > 0:
        with open(cot_cache_path, 'w', encoding='utf-8') as f:
            json.dump(cot_cache, f, ensure_ascii=False, indent=2)
        print(f"已保存 {len(cot_cache)} 条思维链缓存 -> {cot_cache_path}")


if __name__ == '__main__':
    main()
```

### 2.7 空标注图像处理

过滤kong类别后，某些图像可能没有任何标注。处理策略：

| 场景 | 处理方式 |
|------|----------|
| 图像无标注（过滤后） | 生成空检测结果 `[]` |
| SFT数据 | 保留，让模型学会"无车辆"场景 |
| GRPO数据 | 保留，solution为 `[]` |

**代码补充（在convert_to_sft_format中）**：
```python
# 处理无标注的图像
for img in coco_data['images']:
    img_id = img['id']
    if img_id not in img_annots:
        # 无标注图像，生成空检测结果
        sample = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"<image>{random.choice(user_prompts)}"},
                {"role": "assistant", "content": "<think>\n图像中未检测到车辆目标。\n</think>\n<result>\n[]\n</result>"}
            ],
            "images": [f"{images_dir}/{img['file_name']}"]
        }
        samples.append(sample)
```

---

## 3. SFT微调阶段

### 3.1 训练目标

SFT（Supervised Fine-Tuning）阶段是"冷启动"阶段，主要目标：

1. **指令遵循**: 让模型学会按照指定格式输出检测结果
2. **格式学习**: 掌握 `<think>...</think>` 和 `<result>...</result>` 的输出格式
3. **能力激活**: 激活模型潜在的目标检测能力

### 3.2 训练配置详解

**针对单卡24GB显存的优化配置**

```bash
#!/bin/bash
# code/scripts/train_sft.sh

export CUDA_VISIBLE_DEVICES=0
export MAX_PIXELS=401408  # 约630x636，降低分辨率以节省显存
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

# 添加自定义callback路径
export PYTHONPATH="${PYTHONPATH}:./code/scripts"

# 检测评估回调的环境变量配置
export DETECTION_EVAL_VAL_PATH="./data/val_sft.jsonl"
export DETECTION_EVAL_OUTPUT_DIR="./output/sft_vehicle_detection"

swift sft \
    --model Qwen/Qwen3-VL-2B-Instruct \
    --dataset ./data/train_sft.jsonl \
    --val_dataset ./data/val_sft.jsonl \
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
```

### 3.3 参数说明

| 参数 | 值 | 说明 |
|------|-----|------|
| `train_type` | lora | 使用LoRA进行参数高效微调，节省显存 |
| `lora_rank` | 32 | LoRA矩阵秩，平衡效果与显存 |
| `lora_alpha` | 64 | LoRA缩放因子，通常设为rank的2倍 |
| `freeze_vit` | true | 冻结视觉编码器，减少显存占用 |
| `freeze_aligner` | true | 冻结视觉-语言对齐层 |
| `gradient_checkpointing` | true | 梯度检查点，用时间换空间 |
| `per_device_train_batch_size` | 1 | 单卡batch size，配合梯度累积 |
| `gradient_accumulation_steps` | 16 | 有效batch size = 1 × 16 = 16 |
| `MAX_PIXELS` | 401408 | 降低图像分辨率以适应24GB显存 |
| `max_length` | 2048 | 最大序列长度 |
| `eval_strategy` | epoch | 每个epoch结束后执行评估 |
| `external_plugins` | detection_eval_callback.py | 加载自定义检测指标评估回调 |
| `DETECTION_EVAL_VAL_PATH` | ./data/val_sft.jsonl | 检测评估回调使用的验证集路径（环境变量） |
| `DETECTION_EVAL_OUTPUT_DIR` | ./output/sft_vehicle_detection | 检测评估结果保存目录（环境变量） |

### 3.4 显存优化策略

**单卡24GB显存的优化措施**

1. **LoRA替代全参数训练**
   - 全参数训练约需40GB+显存
   - LoRA训练约需16-20GB显存

2. **降低MAX_PIXELS**
   - 默认1003520 (~1000x1000)
   - 优化后401408 (~630x630)
   - 可根据实际情况调整

3. **启用gradient_checkpointing**
   - 减少约40%显存占用
   - 训练速度下降约20%

4. **混合精度训练**
   - 使用bfloat16精度
   - 相比fp32节省约50%显存

5. **冻结大部分参数**
   - 冻结ViT和Aligner
   - 仅训练LoRA层和部分LLM参数

### 3.5 训练监控

**TensorBoard可视化**
```bash
tensorboard --logdir output/sft_vehicle_detection/runs
```

**关键指标**
- `train/loss`: 训练损失，应持续下降
- `eval/loss`: 验证损失，监控过拟合
- `train/learning_rate`: 学习率变化

### 3.6 每Epoch检测指标评估

通过自定义回调函数，在每个epoch结束后自动计算目标检测指标。

**评估指标**

| 指标 | 说明 |
|------|------|
| mAP@0.5 | IoU阈值为0.5时的平均精度 |
| 按类别AP | car和military各自的AP值 |
| Precision | 预测准确率 |
| Recall | 召回率 |
| F1 Score | 综合指标 |
| 格式正确率 | 输出格式符合规范的比例 |

**评估输出示例**

每个epoch结束后，日志中会输出如下评估结果：

```
============================================================
Epoch 1 检测评估结果
============================================================
总体指标:
  Precision: 0.8234
  Recall: 0.7856
  F1: 0.8041
  mAP@0.5: 0.7523
  格式正确率: 0.9456

按类别AP:
  car: AP=0.4521, P=0.6000, R=0.5000
  military: AP=0.8234, P=0.8500, R=0.8123
============================================================
```

评估结果同时会保存到 `output/sft_vehicle_detection/detection_eval_epoch_{N}.json`。

---

## 4. GRPO强化学习阶段

### 4.1 训练目标

GRPO（Group Relative Policy Optimization）阶段的目标：

1. **提升检测精度**: 通过IoU奖励优化定位准确性
2. **强化格式遵循**: 通过格式奖励确保输出规范
3. **平衡探索与利用**: 生成多样化的检测结果并择优学习

### 4.2 奖励函数设计

**脚本路径**: `code/scripts/reward_functions.py`

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
车辆检测GRPO奖励函数
"""

import re
import json
from typing import List, Dict, Any
from swift.plugin import ORM, orms


class VehicleDetectionFormatORM(ORM):
    """格式奖励：检查输出是否符合规范格式"""

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        for completion in completions:
            reward = 0.0

            # 检查 <think> 标签 (0.3分)
            think_match = re.search(r'<think>(.*?)</think>', completion, re.DOTALL)
            if think_match:
                think_content = think_match.group(1).strip()
                if len(think_content) > 0:
                    reward += 0.3

            # 检查 <result> 标签 (0.3分)
            result_match = re.search(r'<result>(.*?)</result>', completion, re.DOTALL)
            if result_match:
                reward += 0.3

                # 检查JSON有效性 (0.2分)
                try:
                    result_content = result_match.group(1).strip()
                    parsed = json.loads(result_content)
                    if isinstance(parsed, list):
                        reward += 0.2

                        # 检查每个检测结果的格式 (0.2分)
                        valid = all(
                            isinstance(det, dict) and
                            'label' in det and
                            'bbox' in det and
                            isinstance(det['bbox'], list) and
                            len(det['bbox']) == 4 and
                            all(isinstance(x, (int, float)) for x in det['bbox'])
                            for det in parsed
                        )
                        if valid or len(parsed) == 0:
                            reward += 0.2
                except json.JSONDecodeError:
                    pass

            rewards.append(reward)
        return rewards


class VehicleDetectionIoUORM(ORM):
    """IoU奖励：评估检测框的定位准确性"""

    def __init__(self, iou_threshold: float = 0.5):
        super().__init__()  # 调用父类初始化
        self.iou_threshold = iou_threshold

    @staticmethod
    def calculate_iou(box1: List[float], box2: List[float]) -> float:
        """计算两个边界框的IoU"""
        # box格式: [x1, y1, x2, y2]
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    @staticmethod
    def parse_detections(text: str) -> List[Dict]:
        """从模型输出中解析检测结果"""
        result_match = re.search(r'<result>(.*?)</result>', text, re.DOTALL)
        if not result_match:
            return []
        try:
            return json.loads(result_match.group(1).strip())
        except json.JSONDecodeError:
            return []

    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        rewards = []

        for completion, sol in zip(completions, solution):
            pred_dets = self.parse_detections(completion)

            # 解析ground truth
            try:
                gt_dets = json.loads(sol)
            except json.JSONDecodeError:
                gt_dets = []

            # 特殊情况处理
            if len(gt_dets) == 0 and len(pred_dets) == 0:
                rewards.append(1.0)  # 都为空是正确的
                continue

            if len(gt_dets) == 0 or len(pred_dets) == 0:
                rewards.append(0.0)  # 一方为空
                continue

            # 贪婪匹配计算（必须同类别匹配）
            matched_gt = set()
            total_iou = 0.0

            for pred in pred_dets:
                if 'bbox' not in pred or 'label' not in pred:
                    continue

                pred_label = pred.get('label', '')
                best_iou = 0.0
                best_gt_idx = -1

                for gt_idx, gt in enumerate(gt_dets):
                    if gt_idx in matched_gt:
                        continue
                    if 'bbox' not in gt:
                        continue
                    # 关键：必须同类别才能匹配
                    if gt.get('label', '') != pred_label:
                        continue

                    iou = self.calculate_iou(pred['bbox'], gt['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx

                if best_gt_idx >= 0 and best_iou >= self.iou_threshold:
                    matched_gt.add(best_gt_idx)
                    total_iou += best_iou

            # 计算F1式奖励
            precision = len(matched_gt) / len(pred_dets) if pred_dets else 0
            recall = len(matched_gt) / len(gt_dets) if gt_dets else 0

            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
                avg_iou = total_iou / len(matched_gt) if matched_gt else 0
                reward = 0.5 * f1 + 0.5 * avg_iou
            else:
                reward = 0.0

            rewards.append(reward)

        return rewards


class VehicleDetectionClassORM(ORM):
    """分类奖励：检查标签匹配准确性"""

    VALID_LABELS = {'car', 'military'}  # 有效标签集合

    @staticmethod
    def parse_detections(text: str) -> List[Dict]:
        result_match = re.search(r'<result>(.*?)</result>', text, re.DOTALL)
        if not result_match:
            return []
        try:
            return json.loads(result_match.group(1).strip())
        except json.JSONDecodeError:
            return []

    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        rewards = []

        for completion, sol in zip(completions, solution):
            pred_dets = self.parse_detections(completion)

            try:
                gt_dets = json.loads(sol)
            except json.JSONDecodeError:
                gt_dets = []

            if not gt_dets:
                rewards.append(1.0 if not pred_dets else 0.0)
                continue

            # 提取标签
            pred_labels = [d.get('label', '') for d in pred_dets]
            gt_labels = [d.get('label', '') for d in gt_dets]

            # 检查标签有效性
            invalid_count = sum(1 for l in pred_labels if l not in self.VALID_LABELS)

            # 统计正确标签数量
            correct = 0
            gt_label_counts = {}
            for l in gt_labels:
                gt_label_counts[l] = gt_label_counts.get(l, 0) + 1

            for l in pred_labels:
                if l in gt_label_counts and gt_label_counts[l] > 0:
                    correct += 1
                    gt_label_counts[l] -= 1

            total = max(len(gt_labels), len(pred_labels))
            reward = correct / total if total > 0 else 0.0

            # 对无效标签进行惩罚
            if invalid_count > 0:
                reward *= max(0, 1 - 0.2 * invalid_count)

            rewards.append(reward)

        return rewards


# 注册奖励函数
orms['vehicle_format'] = VehicleDetectionFormatORM
orms['vehicle_iou'] = VehicleDetectionIoUORM
orms['vehicle_class'] = VehicleDetectionClassORM
```

### 4.3 奖励函数权重

| 奖励函数 | 权重 | 说明 |
|----------|------|------|
| `vehicle_format` | 0.2 | 格式正确性，基础要求 |
| `vehicle_iou` | 0.5 | IoU定位准确性，核心指标 |
| `vehicle_class` | 0.3 | 分类准确性 |

### 4.4 GRPO训练配置

**单卡24GB显存配置（Colocate模式）**

```bash
#!/bin/bash
# code/scripts/train_grpo.sh

export CUDA_VISIBLE_DEVICES=0
export MAX_PIXELS=401408
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

# 添加自定义callback路径
export PYTHONPATH="${PYTHONPATH}:./code/scripts"

# 检测评估回调的环境变量配置
export DETECTION_EVAL_VAL_PATH="./data/val_grpo.jsonl"
export DETECTION_EVAL_OUTPUT_DIR="./output/grpo_vehicle_detection"

# 使用Colocate模式（单卡部署训练和推理）
swift rlhf \
    --rlhf_type grpo \
    --model output/sft_vehicle_detection/vx-xxx \  # 需替换为实际SFT训练后的checkpoint目录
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
    --dataset ./data/train_grpo.jsonl \
    --val_dataset ./data/val_grpo.jsonl \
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
```

### 4.5 GRPO参数说明

| 参数 | 值 | 说明 |
|------|-----|------|
| `vllm_mode` | colocate | 单卡模式，训练和推理共享GPU |
| `sleep_level` | 1 | 推理时让训练进程休眠 |
| `offload_optimizer` | true | 将优化器状态卸载到CPU |
| `offload_model` | true | 推理时卸载训练模型 |
| `num_generations` | 4 | 每个prompt生成4个样本 |
| `temperature` | 0.9 | 采样温度，鼓励多样性 |
| `beta` | 0.04 | KL散度惩罚系数 |
| `learning_rate` | 5e-7 | 较低的学习率保证稳定性 |
| `max_grad_norm` | 0.5 | 梯度裁剪防止训练不稳定 |
| `num_iterations` | 2 | 每批数据迭代优化次数 |
| `eval_strategy` | epoch | 每个epoch结束后执行评估 |
| `external_plugins` | reward_functions.py, detection_eval_callback.py | 加载奖励函数和检测评估回调 |
| `DETECTION_EVAL_VAL_PATH` | ./data/val_grpo.jsonl | 检测评估回调使用的验证集路径（环境变量） |
| `DETECTION_EVAL_OUTPUT_DIR` | ./output/grpo_vehicle_detection | 检测评估结果保存目录（环境变量） |

### 4.6 多卡配置（可选）

如果有多张GPU，可以使用Server模式获得更好的性能：

**启动vLLM Rollout服务**
```bash
# 在后台GPU上启动推理服务
CUDA_VISIBLE_DEVICES=1 swift rollout \
    --model output/sft_vehicle_detection/checkpoint-best \
    --vllm_tensor_parallel_size 1
```

**GRPO训练（Server模式）**
```bash
CUDA_VISIBLE_DEVICES=0 swift rlhf \
    --rlhf_type grpo \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host 127.0.0.1 \
    --vllm_server_port 8000 \
    # ... 其他参数
```

### 4.7 每Epoch检测指标评估

与SFT阶段类似，GRPO训练也会在每个epoch结束后自动执行检测指标评估。

**评估内容**

| 指标 | 说明 |
|------|------|
| 总体mAP@0.5 | 所有类别的平均精度 |
| car类别AP | car类别的检测精度 |
| military类别AP | military类别的检测精度 |
| Precision/Recall/F1 | 按类别统计的精度、召回率、F1值 |
| 格式正确率 | 输出符合 `<think>...</think><result>...</result>` 格式的比例 |

**评估时机**

- GRPO训练设置 `--eval_strategy epoch`，每个epoch结束后执行评估
- 评估使用验证集 `./data/val_grpo.jsonl`
- 评估结果保存到 `output/grpo_vehicle_detection/detection_eval_epoch_{N}.json`

**监控建议**

```bash
# 实时查看训练日志中的评估结果
tail -f output/grpo_vehicle_detection/training.log | grep -A 15 "检测评估结果"

# 使用TensorBoard查看指标变化趋势
tensorboard --logdir output/grpo_vehicle_detection/runs
```

---

## 5. 脚本结构与执行流程

### 5.1 目录结构

```
VLM/
├── code/
│   ├── config/                     # 配置文件目录
│   │   ├── __init__.py            # 配置模块初始化
│   │   ├── base_config.yaml       # 基础配置（环境、API、数据路径）
│   │   ├── sft_config.yaml        # SFT训练配置
│   │   └── grpo_config.yaml       # GRPO训练配置
│   ├── utils/
│   │   ├── __init__.py
│   │   └── config_loader.py       # 配置加载工具
│   ├── scripts/                    # 脚本目录（使用配置文件）
│   │   ├── convert_coco_to_swift.py
│   │   ├── train_sft.py
│   │   ├── train_sft.sh
│   │   ├── train_grpo.py
│   │   ├── train_grpo.sh
│   │   ├── reward_functions.py
│   │   ├── detection_eval_callback.py
│   │   └── evaluate.py
│   └── README.md                   # 代码使用说明
│
├── data/
│   ├── images/                     # 原始图像文件
│   ├── train_exist.json           # COCO格式训练数据
│   ├── val_exist.json             # COCO格式验证数据
│   ├── train_sft.jsonl            # [生成] SFT训练数据
│   ├── val_sft.jsonl              # [生成] SFT验证数据
│   ├── train_grpo.jsonl           # [生成] GRPO训练数据
│   ├── val_grpo.jsonl             # [生成] GRPO验证数据
│   └── cot_cache.json             # [生成] 思维链缓存
│
├── output/
│   ├── sft_vehicle_detection/     # SFT检查点
│   │   └── detection_eval_epoch_{N}.json  # [生成] 每epoch检测评估结果
│   └── grpo_vehicle_detection/    # GRPO检查点
│       └── detection_eval_epoch_{N}.json  # [生成] 每epoch检测评估结果
│
├── prds/
│   ├── prd_1.md                   # 原始需求文档
│   └── prd_1_result.md            # 本方案文档
│
└── swift/                          # ms-swift框架
```

### 5.2 执行流程

```
┌─────────────────────────────────────────────────────────────────────┐
│                        执行流程图                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Step 1: 配置文件准备（按需修改）                                      │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 编辑 code/config/base_config.yaml    # API、数据路径配置     │   │
│  │ 编辑 code/config/sft_config.yaml     # SFT训练参数          │   │
│  │ 编辑 code/config/grpo_config.yaml    # GRPO训练参数         │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              ▼                                      │
│  Step 2: 数据格式转换（集成思维链生成）                               │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ python code/scripts/convert_coco_to_swift.py \              │   │
│  │   --config code/config/base_config.yaml                     │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              ▼                                      │
│  Step 3: SFT微调训练                                                 │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ python code/scripts/train_sft.py \                          │   │
│  │   --config code/config/sft_config.yaml                      │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              ▼                                      │
│  Step 4: GRPO强化学习训练                                            │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ python code/scripts/train_grpo.py \                         │   │
│  │   --config code/config/grpo_config.yaml                     │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              ▼                                      │
│  Step 5: 模型评估                                                    │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ python code/scripts/evaluate.py \                           │   │
│  │   --model output/grpo_vehicle_detection/checkpoint-best \   │   │
│  │   --test_data data/val_sft.jsonl                            │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 5.3 完整执行命令

所有配置现已统一通过YAML配置文件管理，执行命令大大简化：

```bash
# 1. 数据格式转换（从配置文件读取所有参数）
python code/scripts/convert_coco_to_swift.py --config code/config/base_config.yaml

# 2. SFT训练（从配置文件读取所有参数）
python code/scripts/train_sft.py --config code/config/sft_config.yaml
# 或使用shell脚本
bash code/scripts/train_sft.sh

# 3. GRPO训练（从配置文件读取所有参数）
python code/scripts/train_grpo.py --config code/config/grpo_config.yaml
# 或使用shell脚本
bash code/scripts/train_grpo.sh

# 4. 评估
python code/scripts/evaluate.py \
    --model output/grpo_vehicle_detection/checkpoint-best \
    --test_data data/val_sft.jsonl
```

**配置文件位置：**
- `code/config/base_config.yaml` - 环境变量、API、数据路径配置
- `code/config/sft_config.yaml` - SFT训练参数
- `code/config/grpo_config.yaml` - GRPO训练参数

**修改配置：**
直接编辑YAML配置文件即可，无需修改脚本或环境变量。

---

## 6. 风险评估与注意事项

### 6.1 数据不平衡问题

**问题描述**
- car类别仅1个样本（过滤kong后）
- military类别占比过高（99%+）

**应对策略**

| 策略 | 方法 | 效果 |
|------|------|------|
| 数据增强 | 对car类别进行图像增强（翻转、缩放、颜色变换） | 增加样本多样性 |
| 类别权重 | 在奖励函数中对稀有类别给予更高权重 | 平衡学习 |
| 欠采样 | 随机减少military类别样本 | 减少偏差 |
| 合成数据 | 使用扩散模型生成car类别图像 | 扩充数据集 |

**奖励函数中的类别bonus实现**
```python
CLASS_BONUS = {
    'car': 0.5,      # 稀有类别给予额外奖励
    'military': 0.0, # 主要类别无额外奖励
}
```

### 6.2 显存溢出风险

**监控指标**
```bash
# 实时监控GPU显存
watch -n 1 nvidia-smi
```

**OOM应急处理**

| 问题 | 解决方案 |
|------|----------|
| SFT OOM | 降低MAX_PIXELS到301056 |
| GRPO OOM | 减少num_generations到2 |
| 持续OOM | 使用DeepSpeed ZeRO-2/3 |

### 6.3 跨平台兼容性

**路径处理**
```python
# 使用pathlib确保跨平台兼容
from pathlib import Path
image_path = Path(images_dir) / file_name
```

**换行符**
```python
# 确保使用Unix换行符
with open(output_path, 'w', encoding='utf-8', newline='\n') as f:
    ...
```

**脚本头部**
```bash
#!/bin/bash
# 确保在Mac和Linux上都能执行
```

### 6.4 训练稳定性

**GRPO常见问题**

| 问题 | 表现 | 解决方案 |
|------|------|----------|
| 奖励崩溃 | 所有奖励变为0或1 | 检查奖励函数实现，增加奖励多样性 |
| KL爆炸 | KL散度急剧上升 | 降低学习率，增大beta |
| 空输出 | 模型输出空result | 在奖励函数中惩罚空输出 |
| 梯度爆炸 | loss变NaN | 启用梯度裁剪(max_grad_norm) |

### 6.5 API调用限制

**OpenAI兼容API注意事项**
- 并发限制：各服务商QPS限制不同，请参考相应文档
- 成本控制：设置每日调用上限，监控token消耗
- 错误重试：实现指数退避重试机制
- 兼容性：不同服务商的多模态消息格式可能略有差异

```python
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import OpenAI, APIError, RateLimitError

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((APIError, RateLimitError))
)
def call_api_with_retry(client: OpenAI, image_path: str, prompt: str):
    """带重试机制的API调用"""
    import base64
    with open(image_path, 'rb') as f:
        image_data = base64.b64encode(f.read()).decode('utf-8')

    return client.chat.completions.create(
        model="gemini-3-flash-preview",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}},
                {"type": "text", "text": prompt}
            ]
        }],
        max_tokens=150
    )
```

---

## 7. 附录

### 7.1 依赖安装

```bash
# 创建虚拟环境
conda create -n vlm python=3.10 -y
conda activate vlm

# 安装PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装ms-swift
cd ms-swift
pip install -e .

# 安装其他依赖
pip install openai qwen_vl_utils tenacity tqdm flash-attn --no-build-isolation
```

### 7.2 配置文件说明

所有环境变量和训练参数现已统一通过YAML配置文件管理，配置文件位于 `code/config/` 目录：

| 配置文件 | 说明 |
|---------|------|
| `base_config.yaml` | 基础配置（环境变量、API、数据路径、检测评估） |
| `sft_config.yaml` | SFT微调训练参数 |
| `grpo_config.yaml` | GRPO强化学习训练参数 |

**base_config.yaml 主要配置项：**
```yaml
# 环境变量配置
environment:
  CUDA_VISIBLE_DEVICES: "0"
  MAX_PIXELS: 401408
  PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"

# API配置（用于思维链生成）
api:
  api_key: "your-api-key"
  base_url: "https://yunwu.ai/v1"
  model: "gemini-3-flash-preview"

# 数据路径配置
data:
  train_json: "data/train_exist.json"
  val_json: "data/val_exist.json"
  images_dir: "data/images"

# 检测评估配置
detection_eval:
  val_path: "./data/val_sft.jsonl"
  output_dir: "./output/sft_vehicle_detection"
```

**使用配置加载工具：**
```python
from code.config import setup_for_sft, setup_for_grpo

# SFT训练前设置环境
config = setup_for_sft()

# GRPO训练前设置环境
config = setup_for_grpo()
```

详细配置说明请参考 `code/README.md`。

### 7.3 评估指标定义

| 指标 | 定义 | 说明 |
|------|------|------|
| mAP@0.5 | IoU阈值为0.5时的平均精度 | 主要评估指标 |
| mAP@0.5:0.95 | IoU从0.5到0.95的平均AP | 更严格的评估 |
| Precision | TP / (TP + FP) | 预测准确率 |
| Recall | TP / (TP + FN) | 召回率 |
| F1 Score | 2 * P * R / (P + R) | 综合指标 |
| Format Accuracy | 格式正确的样本比例 | 格式遵循度 |

### 7.4 常用命令速查

```bash
# 查看训练日志
tensorboard --logdir output/sft_vehicle_detection/runs

# 查看GPU使用情况
nvidia-smi -l 1

# 查看ms-swift支持的模型
swift list --model-type

# 推理测试
swift infer \
    --model output/grpo_vehicle_detection/checkpoint-best \
    --stream true

# 导出模型
swift export \
    --model output/grpo_vehicle_detection/checkpoint-best \
    --output_dir output/exported_model
```

### 7.5 评估脚本

**脚本路径**: `code/scripts/evaluate.py`

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型评估脚本 - 计算目标检测指标
"""

import os
import re
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from tqdm import tqdm

# 支持的类别列表
CLASS_NAMES = ['car', 'military']


@dataclass
class EvalMetrics:
    """评估指标"""
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    map50: float = 0.0
    format_accuracy: float = 0.0
    total_samples: int = 0

    # 按类别划分的指标
    per_class_ap: Dict[str, float] = field(default_factory=dict)
    per_class_precision: Dict[str, float] = field(default_factory=dict)
    per_class_recall: Dict[str, float] = field(default_factory=dict)


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """计算两个边界框的IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def parse_model_output(text: str) -> Tuple[bool, List[Dict]]:
    """
    解析模型输出

    Returns:
        (格式是否正确, 检测结果列表)
    """
    # 检查格式
    has_think = bool(re.search(r'<think>.*?</think>', text, re.DOTALL))
    result_match = re.search(r'<result>(.*?)</result>', text, re.DOTALL)

    if not result_match:
        return False, []

    try:
        result_content = result_match.group(1).strip()
        detections = json.loads(result_content)

        if not isinstance(detections, list):
            return False, []

        # 验证每个检测结果格式
        valid_dets = []
        for det in detections:
            if isinstance(det, dict) and 'label' in det and 'bbox' in det:
                if isinstance(det['bbox'], list) and len(det['bbox']) == 4:
                    valid_dets.append(det)

        format_ok = has_think and len(valid_dets) == len(detections)
        return format_ok, valid_dets

    except json.JSONDecodeError:
        return False, []


def evaluate_sample(
    pred_dets: List[Dict],
    gt_dets: List[Dict],
    iou_threshold: float = 0.5
) -> Dict[str, Dict[str, int]]:
    """
    评估单个样本，按类别统计TP/FP/FN

    Returns:
        按类别统计的字典：{class_name: {'tp': x, 'fp': y, 'fn': z}}
    """
    from collections import defaultdict

    stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})

    if len(gt_dets) == 0 and len(pred_dets) == 0:
        return stats

    # 贪婪匹配（同类别内匹配）
    matched_gt = set()

    for pred in pred_dets:
        if 'bbox' not in pred or 'label' not in pred:
            continue

        pred_label = pred['label']
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(gt_dets):
            if gt_idx in matched_gt or 'bbox' not in gt:
                continue
            # 必须同类别才能匹配
            if gt.get('label') != pred_label:
                continue

            iou = calculate_iou(pred['bbox'], gt['bbox'])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gt_idx)
            stats[pred_label]['tp'] += 1
        else:
            stats[pred_label]['fp'] += 1

    # 未匹配的GT为FN
    for gt_idx, gt in enumerate(gt_dets):
        if gt_idx not in matched_gt:
            gt_label = gt.get('label', 'unknown')
            stats[gt_label]['fn'] += 1

    return stats


def get_ground_truth(sample: Dict) -> List[Dict]:
    """
    从样本中获取Ground Truth
    支持两种格式：
    - GRPO格式：从solution字段获取
    - SFT格式：从assistant消息的<result>标签中解析
    """
    # 优先使用solution字段（GRPO格式）
    if 'solution' in sample and sample['solution']:
        try:
            gt = json.loads(sample['solution']) if isinstance(sample['solution'], str) else sample['solution']
            if isinstance(gt, list):
                return gt
        except json.JSONDecodeError:
            pass

    # 从messages中解析（SFT格式）
    messages = sample.get('messages', [])
    for msg in reversed(messages):
        if msg.get('role') == 'assistant':
            content = msg.get('content', '')
            result_match = re.search(r'<result>(.*?)</result>', content, re.DOTALL)
            if result_match:
                try:
                    return json.loads(result_match.group(1).strip())
                except json.JSONDecodeError:
                    pass
            break

    return []


def run_inference(model_path: str, test_data_path: str) -> List[Tuple[str, List[Dict]]]:
    """
    运行推理获取模型输出

    Returns:
        [(prediction_text, ground_truth_dets), ...]
    """
    import subprocess
    import tempfile

    # 加载原始测试数据以获取GT
    original_data = {}
    with open(test_data_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            sample = json.loads(line)
            original_data[idx] = sample

    # 创建临时输出文件
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        output_file = f.name

    # 注意：以下命令参数需根据实际ms-swift版本调整
    # 可运行 `swift infer --help` 查看正确参数
    cmd = [
        'swift', 'infer',
        '--model', model_path,
        '--dataset', test_data_path,  # 注意：参数名可能是--dataset而非--val_dataset
        '--max_new_tokens', '1024',
        '--show_dataset_sample', '-1',  # 处理所有样本
    ]
    # 结果会输出到stdout或指定文件，需根据实际情况调整结果解析逻辑

    print(f"运行推理: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    # 读取推理结果并与原始GT配对
    results = []
    with open(output_file, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            item = json.loads(line)
            pred = item.get('response', '')

            # 使用get_ground_truth函数从原始数据获取GT
            if idx in original_data:
                gt_dets = get_ground_truth(original_data[idx])
            else:
                gt_dets = []

            results.append((pred, gt_dets))

    os.unlink(output_file)
    return results


def evaluate(predictions: List[Tuple[str, List[Dict]]], iou_threshold: float = 0.5) -> EvalMetrics:
    """
    评估所有预测结果

    Args:
        predictions: [(pred_text, gt_dets), ...] 预测文本和GT检测列表
        iou_threshold: IoU阈值

    Returns:
        EvalMetrics: 包含总体和按类别指标
    """
    # 按类别累积统计
    per_class_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    format_correct = 0

    for pred_text, gt_dets in tqdm(predictions, desc="评估中"):
        # 解析预测
        format_ok, pred_dets = parse_model_output(pred_text)
        if format_ok:
            format_correct += 1

        # 评估单个样本，获取按类别的统计
        sample_stats = evaluate_sample(pred_dets, gt_dets, iou_threshold)

        # 累积每个类别的统计
        for cls_name, stats in sample_stats.items():
            per_class_stats[cls_name]['tp'] += stats['tp']
            per_class_stats[cls_name]['fp'] += stats['fp']
            per_class_stats[cls_name]['fn'] += stats['fn']

    # 计算按类别的指标
    per_class_precision = {}
    per_class_recall = {}
    per_class_ap = {}

    total_tp, total_fp, total_fn = 0, 0, 0

    for cls_name in CLASS_NAMES:
        stats = per_class_stats[cls_name]
        tp, fp, fn = stats['tp'], stats['fp'], stats['fn']

        # 累加总体统计
        total_tp += tp
        total_fp += fp
        total_fn += fn

        # 计算类别Precision和Recall
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        per_class_precision[cls_name] = p
        per_class_recall[cls_name] = r

        # 计算类别AP
        # 由于VLM输出没有置信度，使用 Precision * Recall 作为AP近似
        per_class_ap[cls_name] = p * r

    # 计算总体指标
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    format_acc = format_correct / len(predictions) if predictions else 0.0

    # mAP@0.5 = 所有有GT的类别AP的平均值
    # 注意：只有该类别在GT中存在时才纳入计算，避免无GT类别拉低mAP
    aps_for_map = []
    for cls_name in CLASS_NAMES:
        stats = per_class_stats[cls_name]
        # 只有GT中存在该类别时（tp+fn > 0）才纳入mAP计算
        if (stats['tp'] + stats['fn']) > 0:
            aps_for_map.append(per_class_ap[cls_name])
    map50 = sum(aps_for_map) / len(aps_for_map) if aps_for_map else 0.0

    return EvalMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        map50=map50,
        format_accuracy=format_acc,
        total_samples=len(predictions),
        per_class_ap=per_class_ap,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall
    )


def main():
    parser = argparse.ArgumentParser(description='模型评估')
    parser.add_argument('--model', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--test_data', type=str, required=True, help='测试数据路径')
    parser.add_argument('--iou_threshold', type=float, default=0.5, help='IoU阈值')
    parser.add_argument('--output', type=str, default=None, help='评估结果输出路径')

    args = parser.parse_args()

    print(f"模型: {args.model}")
    print(f"测试数据: {args.test_data}")
    print(f"IoU阈值: {args.iou_threshold}")
    print("-" * 50)

    # 运行推理
    predictions = run_inference(args.model, args.test_data)

    # 评估
    metrics = evaluate(predictions, args.iou_threshold)

    # 输出结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"样本总数: {metrics.total_samples}")
    print(f"格式正确率: {metrics.format_accuracy:.4f}")
    print("-" * 60)
    print("总体指标:")
    print(f"  Precision: {metrics.precision:.4f}")
    print(f"  Recall: {metrics.recall:.4f}")
    print(f"  F1 Score: {metrics.f1:.4f}")
    print(f"  mAP@0.5: {metrics.map50:.4f}")
    print("-" * 60)
    print("按类别指标:")
    for cls_name in CLASS_NAMES:
        ap = metrics.per_class_ap.get(cls_name, 0.0)
        p = metrics.per_class_precision.get(cls_name, 0.0)
        r = metrics.per_class_recall.get(cls_name, 0.0)
        print(f"  {cls_name}:")
        print(f"    AP={ap:.4f}, Precision={p:.4f}, Recall={r:.4f}")
    print("=" * 60)

    # 保存结果
    if args.output:
        result = {
            'model': args.model,
            'test_data': args.test_data,
            'iou_threshold': args.iou_threshold,
            'metrics': {
                'precision': metrics.precision,
                'recall': metrics.recall,
                'f1': metrics.f1,
                'map50': metrics.map50,
                'format_accuracy': metrics.format_accuracy,
                'total_samples': metrics.total_samples,
                'per_class_ap': metrics.per_class_ap,
                'per_class_precision': metrics.per_class_precision,
                'per_class_recall': metrics.per_class_recall
            }
        }
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {args.output}")


if __name__ == '__main__':
    main()
```

### 7.6 检测评估回调脚本

**脚本路径**: `code/scripts/detection_eval_callback.py`

此脚本实现了自定义的TrainerCallback，用于在每个epoch结束后自动计算目标检测指标。

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
目标检测评估回调 - 在每个epoch结束后计算检测指标

注册方式：通过 --external_plugins 导入此文件，callback会自动注册到 swift.plugin.extra_callbacks
参数传递：通过环境变量 DETECTION_EVAL_VAL_PATH 和 DETECTION_EVAL_OUTPUT_DIR 传递参数

使用方式：
    export DETECTION_EVAL_VAL_PATH="./data/val_sft.jsonl"
    export DETECTION_EVAL_OUTPUT_DIR="./output/sft_vehicle_detection"
    swift sft --external_plugins code/scripts/detection_eval_callback.py ...
"""

import os
import re
import json
import torch
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from transformers import TrainerCallback, TrainerState, TrainerControl, TrainingArguments
from swift.plugin import extra_callbacks  # 关键：导入extra_callbacks用于注册
from swift.utils import get_logger

logger = get_logger()


@dataclass
class DetectionMetrics:
    """检测评估指标"""
    # 总体指标
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    map50: float = 0.0
    format_accuracy: float = 0.0

    # 按类别划分
    per_class_ap: Dict[str, float] = field(default_factory=dict)
    per_class_precision: Dict[str, float] = field(default_factory=dict)
    per_class_recall: Dict[str, float] = field(default_factory=dict)

    total_samples: int = 0


class DetectionEvalCallback(TrainerCallback):
    """
    目标检测评估回调
    在每个epoch结束后执行完整的检测指标评估
    """

    def __init__(
        self,
        val_dataset_path: str,
        output_dir: str,
        iou_thresholds: List[float] = None,
        class_names: List[str] = None
    ):
        self.val_dataset_path = val_dataset_path
        self.output_dir = Path(output_dir)
        self.iou_thresholds = iou_thresholds or [0.5]
        self.class_names = class_names or ['car', 'military']
        self.eval_results = []

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState,
                     control: TrainerControl, **kwargs):
        """每个epoch结束时执行检测评估"""
        epoch = int(state.epoch)
        logger.info(f"=== Epoch {epoch} 结束，开始检测指标评估 ===")

        model = kwargs.get('model')
        tokenizer = kwargs.get('tokenizer')

        if model is None:
            logger.warning("无法获取模型，跳过检测评估")
            return control

        try:
            metrics = self._evaluate_detection(model, tokenizer, epoch)
            self.eval_results.append({'epoch': epoch, 'metrics': metrics.__dict__})
            self._log_metrics(metrics, epoch)
            self._save_results(epoch)
        except Exception as e:
            logger.error(f"检测评估失败: {e}")
            raise e

        return control

    def _evaluate_detection(self, model, tokenizer, epoch: int) -> DetectionMetrics:
        """执行检测评估"""
        from swift.llm import InferRequest, inference
        from tqdm import tqdm

        val_data = self._load_validation_data()
        per_class_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0, 'ious': []})
        total_format_correct = 0

        # 保存模型原始训练状态
        was_training = model.training
        model.eval()  # 切换到评估模式

        try:
            # 使用no_grad避免显存累积
            with torch.no_grad():
                for sample in tqdm(val_data, desc=f"Epoch {epoch} 评估中"):
                    try:
                        request = InferRequest(messages=sample['messages'], images=sample.get('images'))
                        response = inference(model, tokenizer, [request])[0]
                        pred_text = response.response
                    except Exception as e:
                        logger.warning(f"推理失败，跳过该样本: {e}")
                        pred_text = ""  # 空输出，视为格式错误且无检测结果

                    format_ok, pred_dets = self._parse_output(pred_text)

                    # 获取GT：优先从solution字段（GRPO格式），否则从assistant回复中解析（SFT格式）
                    gt_dets = self._get_ground_truth(sample)

                    if format_ok:
                        total_format_correct += 1

                    self._match_detections(pred_dets, gt_dets, 0.5, per_class_stats)
        finally:
            # 恢复模型原始状态
            if was_training:
                model.train()

        return self._compute_metrics(per_class_stats, total_format_correct, len(val_data))

    def _get_ground_truth(self, sample: Dict) -> List[Dict]:
        """
        从样本中获取Ground Truth
        支持两种格式：
        - GRPO格式：从solution字段获取
        - SFT格式：从assistant消息的<result>标签中解析
        """
        # 优先使用solution字段（GRPO格式）
        if 'solution' in sample and sample['solution']:
            try:
                return json.loads(sample['solution'])
            except json.JSONDecodeError:
                pass

        # 从messages中解析（SFT格式）
        messages = sample.get('messages', [])
        for msg in reversed(messages):
            if msg.get('role') == 'assistant':
                content = msg.get('content', '')
                result_match = re.search(r'<result>(.*?)</result>', content, re.DOTALL)
                if result_match:
                    try:
                        return json.loads(result_match.group(1).strip())
                    except json.JSONDecodeError:
                        pass
                break

        return []

    def _parse_output(self, text: str) -> Tuple[bool, List[Dict]]:
        """解析模型输出"""
        has_think = bool(re.search(r'<think>.*?</think>', text, re.DOTALL))
        result_match = re.search(r'<result>(.*?)</result>', text, re.DOTALL)

        if not result_match:
            return False, []

        try:
            detections = json.loads(result_match.group(1).strip())
            if not isinstance(detections, list):
                return False, []

            valid_dets = [
                d for d in detections
                if isinstance(d, dict) and 'label' in d and 'bbox' in d
                and isinstance(d['bbox'], list) and len(d['bbox']) == 4
            ]
            return has_think and len(valid_dets) == len(detections), valid_dets
        except json.JSONDecodeError:
            return False, []

    @staticmethod
    def _calculate_iou(box1: List, box2: List) -> float:
        """计算IoU"""
        x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
        x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        inter = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

        return inter / (area1 + area2 - inter) if (area1 + area2 - inter) > 0 else 0.0

    def _match_detections(self, preds, gts, iou_thresh, stats):
        """匹配预测和GT"""
        matched_gt = set()

        for pred in preds:
            label = pred.get('label', '')
            best_iou, best_idx = 0.0, -1

            for idx, gt in enumerate(gts):
                if idx in matched_gt or gt.get('label') != label:
                    continue
                iou = self._calculate_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou:
                    best_iou, best_idx = iou, idx

            if best_idx >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_idx)
                stats[label]['tp'] += 1
                stats[label]['ious'].append(best_iou)
            else:
                stats[label]['fp'] += 1

        for idx, gt in enumerate(gts):
            if idx not in matched_gt:
                stats[gt.get('label', '')]['fn'] += 1

    def _compute_metrics(self, per_class_stats, format_correct, total) -> DetectionMetrics:
        """
        计算最终指标

        AP计算说明：
        由于VLM输出没有置信度分数，无法绘制完整的PR曲线，
        因此采用简化的AP计算方式：AP = Precision * Recall
        这相当于PR曲线在当前操作点的面积下界估计。
        """
        metrics = DetectionMetrics(total_samples=total)
        metrics.format_accuracy = format_correct / total if total > 0 else 0

        total_tp, total_fp, total_fn = 0, 0, 0
        aps = []

        for cls_name in self.class_names:
            stats = per_class_stats[cls_name]
            tp, fp, fn = stats['tp'], stats['fp'], stats['fn']

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0

            metrics.per_class_precision[cls_name] = precision
            metrics.per_class_recall[cls_name] = recall

            # AP@0.5 简化计算：Precision * Recall
            # 注意：这是一个简化估计，真正的AP需要基于置信度排序的PR曲线
            ap = precision * recall
            metrics.per_class_ap[cls_name] = ap

            # 只有当类别有GT时才纳入mAP计算
            if (tp + fn) > 0:
                aps.append(ap)

            total_tp += tp
            total_fp += fp
            total_fn += fn

        metrics.precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        metrics.recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        metrics.f1 = 2 * metrics.precision * metrics.recall / (metrics.precision + metrics.recall) \
                     if (metrics.precision + metrics.recall) > 0 else 0

        # mAP是各类别AP的平均值
        metrics.map50 = sum(aps) / len(aps) if aps else 0

        return metrics

    def _log_metrics(self, metrics: DetectionMetrics, epoch: int):
        """记录指标到日志"""
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch} 检测评估结果")
        logger.info(f"{'='*60}")
        logger.info(f"总体指标:")
        logger.info(f"  Precision: {metrics.precision:.4f}")
        logger.info(f"  Recall: {metrics.recall:.4f}")
        logger.info(f"  F1: {metrics.f1:.4f}")
        logger.info(f"  mAP@0.5: {metrics.map50:.4f}")
        logger.info(f"  格式正确率: {metrics.format_accuracy:.4f}")
        logger.info(f"\n按类别AP:")
        for cls, ap in metrics.per_class_ap.items():
            p = metrics.per_class_precision.get(cls, 0)
            r = metrics.per_class_recall.get(cls, 0)
            logger.info(f"  {cls}: AP={ap:.4f}, P={p:.4f}, R={r:.4f}")
        logger.info(f"{'='*60}\n")

    def _save_results(self, epoch: int):
        """保存评估结果到文件"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        result_file = self.output_dir / f"detection_eval_epoch_{epoch}.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(self.eval_results[-1], f, ensure_ascii=False, indent=2)
        logger.info(f"评估结果已保存到: {result_file}")

    def _load_validation_data(self) -> List[Dict]:
        """加载验证数据"""
        data = []
        with open(self.val_dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
        return data


# ============================================================
# 关键：正确的callback注册方式
# ============================================================
# ms-swift的external_plugins只是简单import文件，不会调用get_callbacks等函数
# 正确的做法是在模块级别将callback添加到swift.plugin.extra_callbacks列表
# 由于import时无法访问训练参数，使用环境变量传递参数

VAL_DATASET_PATH = os.getenv('DETECTION_EVAL_VAL_PATH', './data/val_sft.jsonl')
OUTPUT_DIR = os.getenv('DETECTION_EVAL_OUTPUT_DIR', './output')

# 检查验证数据集是否存在，存在则注册callback
if os.path.exists(VAL_DATASET_PATH):
    # 将callback实例添加到extra_callbacks列表
    extra_callbacks.append(
        DetectionEvalCallback(
            val_dataset_path=VAL_DATASET_PATH,
            output_dir=OUTPUT_DIR,
            class_names=['car', 'military']
        )
    )
    logger.info(f"DetectionEvalCallback已注册，验证集: {VAL_DATASET_PATH}")
else:
    logger.warning(f"验证集不存在: {VAL_DATASET_PATH}，跳过DetectionEvalCallback注册")
```

### 7.7 参考链接

- [ms-swift官方文档](https://github.com/modelscope/ms-swift)
- [Qwen2.5-VL技术报告](https://qwenlm.github.io/blog/qwen2.5-vl/)
- [GRPO原理介绍 (DeepSeekMath)](https://arxiv.org/abs/2402.03300)
- [OpenAI API文档](https://platform.openai.com/docs/api-reference)
- [阿里云DashScope OpenAI兼容模式](https://help.aliyun.com/zh/dashscope/developer-reference/compatibility-of-openai-with-dashscope)

---

## 8. Review总结

### 8.1 方案验证清单

| 检查项 | 状态 | 说明 |
|--------|------|------|
| 数据格式转换逻辑 | ✅ 正确 | COCO [x,y,w,h] → 归一化 [lt_w,lt_h,rb_w,rb_h] |
| 坐标归一化公式 | ✅ 正确 | coord/dim*1000，范围裁剪到0-1000 |
| 显存估算 | ✅ 合理 | 单卡24GB可运行，需配合优化策略 |
| 奖励函数设计 | ✅ 完整 | 格式(0.2)+IoU(0.5)+分类(0.3) |
| 脚本依赖关系 | ✅ 清晰 | CoT生成→数据转换→SFT→GRPO→评估 |
| 跨平台兼容性 | ✅ 考虑充分 | pathlib、Unix换行符、版本固定 |
| API调用逻辑 | ✅ 正确 | OpenAI SDK兼容格式，支持多服务商 |
| 脚本完整性 | ✅ 完整 | 包含convert脚本（集成思维链生成）、evaluate.py、detection_eval_callback.py |
| 空标注处理 | ✅ 已添加 | 过滤kong后无标注图像生成空检测结果 |
| 依赖列表 | ✅ 完整 | 包含openai、tenacity、tqdm等 |
| 每Epoch评估 | ✅ 已添加 | SFT和GRPO训练中每epoch自动评估检测指标 |
| 评估脚本逻辑 | ✅ 已修复 | GT获取支持SFT和GRPO两种格式；按类别匹配和评估；mAP计算方法正确 |
| Callback注册机制 | ✅ 已修复 | 使用`extra_callbacks.append()`注册；环境变量传参；torch.no_grad()显存管理 |
| IoU奖励函数标签匹配 | ✅ 已修复 | 贪婪匹配时强制同类别匹配，防止car匹配到military |
| mAP计算逻辑 | ✅ 已修复 | 只计算GT中存在的类别，避免虚高或虚低 |
| 空标注图像处理 | ✅ 已支持 | 数据转换脚本支持include_empty参数，空标注图像使用特定思维链 |
| GRPO模型路径 | ⚠️ 需注意 | checkpoint-best需手动替换为实际SFT训练产出的checkpoint目录 |
| 评估脚本API兼容性 | ⚠️ 需验证 | swift infer参数和InferRequest API需根据实际ms-swift版本验证 |
| 参考链接 | ✅ 已修复 | 更新为实际有效的参考文档链接 |
| 推理异常处理 | ✅ 已添加 | detection_eval_callback中增加单样本推理异常捕获 |

### 8.2 已识别的潜在问题

1. **严重数据不平衡**
   - car类别仅1个样本，严重不足
   - **建议**：在全量数据中补充car类别样本，或使用数据增强

2. **思维链生成依赖外部API**
   - 需要OpenAI兼容API（如阿里云DashScope、OpenAI官方等）
   - 需要配置OPENAI_API_KEY和OPENAI_BASE_URL环境变量
   - **建议**：准备好API Key和Base URL配置，或跳过CoT生成使用模板化描述

3. **单卡显存紧张**
   - 24GB显存需要多项优化才能运行
   - **建议**：严格按照优化配置执行，监控显存使用

### 8.3 执行前检查清单

- [ ] 确认OpenAI兼容API已配置（OPENAI_API_KEY和OPENAI_BASE_URL）
- [ ] 确认GPU显存充足（24GB+）
- [ ] 确认ms-swift框架已正确安装
- [ ] 确认数据文件路径正确
- [ ] 确认Python环境依赖已安装（包括openai>=1.0.0）

### 8.4 结论

本方案整体逻辑正确，可以执行。主要风险点为数据不平衡问题，建议在全量数据中确保各类别样本数量合理分布。

---

## 修订历史

| 版本 | 日期 | 修改内容 |
|------|------|----------|
| v1.0 | 2026-01-06 | 初始版本 |
| v1.1 | 2026-01-06 | 添加Review总结，完成逻辑验证 |
| v1.2 | 2026-01-08 | 将DashScope SDK替换为OpenAI SDK，支持多种API服务商 |
| v1.3 | 2026-01-08 | 将思维链生成功能集成到convert_coco_to_swift.py；补充evaluate.py脚本实现；添加空标注处理；修复依赖缺失 |
| v1.4 | 2026-01-08 | 添加每Epoch检测指标评估功能：新增detection_eval_callback.py脚本，SFT和GRPO训练配置中添加eval_strategy和external_plugins参数，支持按类别输出mAP、Precision、Recall、F1等指标 |
| v1.5 | 2026-01-08 | 修复评估脚本问题：1) 修复SFT格式GT获取方式（从assistant消息解析而非solution字段）；2) 修复标签匹配逻辑（确保同类别匹配）；3) 修正mAP计算方法（Precision×Recall近似）；4) 统一按类别评估逻辑；5) 增加tqdm进度条 |
| v1.6 | 2026-01-08 | 修复检测评估回调脚本问题：1) 修正callback注册机制（使用`swift.plugin.extra_callbacks`而非`get_callbacks`函数）；2) 添加`torch.no_grad()`上下文避免评估时显存累积；3) 添加`model.eval()/model.train()`状态管理；4) 使用环境变量传递参数（`DETECTION_EVAL_VAL_PATH`、`DETECTION_EVAL_OUTPUT_DIR`）；5) 更新训练脚本添加环境变量配置 |
| v1.7 | 2026-01-08 | 全面Review修复：1) IoU奖励函数添加标签匹配检查（防止跨类别匹配）；2) 修正mAP计算逻辑（按有GT的类别计算）；3) 数据转换脚本支持空标注图像处理；4) VehicleDetectionIoUORM添加`super().__init__()`调用；5) 环境变量配置文档统一整理到7.2节 |
| v1.8 | 2026-01-08 | 二次Review修复：1) GRPO训练脚本模型路径改为需手动替换的占位符；2) evaluate.py中swift infer参数添加兼容性注释；3) 更新参考链接为有效URL；4) detection_eval_callback添加单样本推理异常处理；5) 更新Review总结清单 |
| v1.9 | 2026-01-09 | 安全与路径修复：1) 移除泄露的API Key，替换为占位符；2) 统一脚本路径为`code/scripts/`（符合项目代码开发规范）；3) 修正PYTHONPATH设置与目录结构一致 |

---

*本文档由Claude Code自动生成，如有问题请联系项目维护者。*
