#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
COCO格式数据转ms-swift JSONL格式（集成思维链生成）

功能：
1. 读取COCO格式JSON文件
2. 过滤kong类别的标注
3. 转换坐标格式（绝对像素 → 归一化0-1000）
4. 调用多模态API生成思维链（可选）
5. 支持思维链缓存机制
6. 生成ms-swift SFT/GRPO格式文件
"""

import os
import sys
import json
import base64
import random
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any

from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from code.utils.config_loader import load_config


# ============================================================
# 提示词模板
# ============================================================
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
    """
    加载COCO格式数据集

    Args:
        json_path: COCO格式JSON文件路径

    Returns:
        COCO格式数据字典

    Raises:
        FileNotFoundError: 文件不存在
        json.JSONDecodeError: JSON解析错误
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"数据集文件不存在: {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data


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


def build_image_annotations_map(
    coco_data: Dict,
    filter_categories: List[str] = None
) -> Dict[int, List]:
    """
    构建图像ID到标注列表的映射

    Args:
        coco_data: COCO格式数据
        filter_categories: 需要过滤的类别名称列表

    Returns:
        {image_id: [{'bbox': [...], 'category': '...'}, ...]}
    """
    if filter_categories is None:
        filter_categories = ['kong']

    # 构建类别ID到名称的映射
    cat_map = {cat['id']: cat['name'] for cat in coco_data['categories']}

    # 构建图像ID到标注的映射
    img_annots = {}
    for annot in coco_data['annotations']:
        cat_name = cat_map.get(annot['category_id'], '')

        # 过滤指定类别
        if cat_name in filter_categories:
            continue

        img_id = annot['image_id']
        if img_id not in img_annots:
            img_annots[img_id] = []
        img_annots[img_id].append({
            'bbox': annot['bbox'],
            'category': cat_name
        })

    return img_annots


def format_detection_result(
    annotations: List[Dict],
    img_width: int,
    img_height: int
) -> str:
    """
    格式化检测结果为JSON字符串

    Args:
        annotations: 标注列表
        img_width: 图像宽度
        img_height: 图像高度

    Returns:
        JSON格式的检测结果字符串
    """
    results = []
    for annot in annotations:
        normalized_bbox = coco_to_normalized(annot['bbox'], img_width, img_height)
        results.append({
            "label": annot['category'],
            "bbox": normalized_bbox
        })
    return json.dumps(results, ensure_ascii=False)


def init_openai_client(config: Dict) -> Optional[Any]:
    """
    初始化OpenAI客户端

    Args:
        config: 包含API配置的字典

    Returns:
        OpenAI客户端实例，如果无法初始化则返回None
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("警告: openai库未安装，跳过思维链生成")
        return None

    api_config = config.get('api', {})
    api_key = api_config.get('api_key', os.getenv('OPENAI_API_KEY'))
    base_url = api_config.get('base_url', os.getenv('OPENAI_BASE_URL'))

    if not api_key or api_key.startswith('${'):
        print("警告: 未设置OPENAI_API_KEY，跳过思维链生成")
        return None

    client = OpenAI(api_key=api_key, base_url=base_url)
    model = api_config.get('model', 'gemini-3-flash-preview')
    print(f"已初始化OpenAI客户端，base_url: {base_url}, 模型: {model}")
    return client


def generate_cot_for_image(
    client: Any,
    image_path: str,
    detections: List[Dict],
    model: str = "gemini-3-flash-preview",
    max_retries: int = 3
) -> str:
    """
    使用OpenAI SDK调用多模态模型生成思维链

    Args:
        client: OpenAI客户端实例
        image_path: 图像文件路径
        detections: 检测结果列表，每个元素包含label和bbox
        model: 模型名称
        max_retries: 最大重试次数

    Returns:
        思维链文本（不超过100个中文字符）
    """
    from tenacity import retry, stop_after_attempt, wait_exponential

    @retry(
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    def _call_api():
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

    return _call_api()


def convert_to_sft_format(
    coco_data: Dict,
    images_dir: str,
    output_path: str,
    config: Dict,
    client: Optional[Any] = None,
    cot_cache: Optional[Dict] = None
) -> Dict:
    """
    转换为SFT训练格式

    Args:
        coco_data: COCO格式数据
        images_dir: 图像目录（用于JSONL中的相对路径）
        output_path: 输出文件路径
        config: 配置字典
        client: OpenAI客户端（用于生成思维链）
        cot_cache: 思维链缓存字典

    Returns:
        更新后的cot_cache字典
    """
    if cot_cache is None:
        cot_cache = {}

    # 获取配置
    conversion_config = config.get('conversion', {})
    prompts_config = config.get('prompts', {})
    api_config = config.get('api', {})

    use_chinese = conversion_config.get('use_chinese', True)
    include_empty = conversion_config.get('include_empty', True)
    filter_categories = conversion_config.get('filter_categories', ['kong'])
    model = api_config.get('model', 'gemini-3-flash-preview')

    # 构建映射
    img_annots = build_image_annotations_map(coco_data, filter_categories)
    img_info = {img['id']: img for img in coco_data['images']}

    # 选择提示词
    if use_chinese:
        system_prompt = prompts_config.get('system_zh', SYSTEM_PROMPT_ZH).strip()
        user_prompts = prompts_config.get('user_zh', USER_PROMPTS_ZH)
    else:
        system_prompt = prompts_config.get('system_en', SYSTEM_PROMPT_EN).strip()
        user_prompts = prompts_config.get('user_en', USER_PROMPTS_EN)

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
            cot = "仔细观察图像，未发现车辆目标。"
        elif file_name in cot_cache:
            cot = cot_cache[file_name]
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
                    cot_cache[file_name] = cot
                    api_call_count += 1
                except Exception as e:
                    print(f"警告: 生成思维链失败 {file_name} - {e}")
                    cot = "图像中检测到车辆目标。"
            else:
                print(f"警告: 图像不存在 {image_path}")
                cot = "图像中检测到车辆目标。"
        else:
            cot = "图像中检测到车辆目标。"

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
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8', newline='\n') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"已生成 {len(samples)} 条SFT训练数据 (其中 {empty_count} 条空标注, {api_call_count} 次API调用) -> {output_path}")

    return cot_cache


def convert_to_grpo_format(
    coco_data: Dict,
    images_dir: str,
    output_path: str,
    config: Dict
) -> None:
    """
    转换为GRPO训练格式

    Args:
        coco_data: COCO格式数据
        images_dir: 图像目录
        output_path: 输出文件路径
        config: 配置字典
    """
    # 获取配置
    conversion_config = config.get('conversion', {})
    prompts_config = config.get('prompts', {})

    use_chinese = conversion_config.get('use_chinese', True)
    include_empty = conversion_config.get('include_empty', True)
    filter_categories = conversion_config.get('filter_categories', ['kong'])

    # 构建映射
    img_annots = build_image_annotations_map(coco_data, filter_categories)

    # 选择提示词
    if use_chinese:
        system_prompt = prompts_config.get('system_zh', SYSTEM_PROMPT_ZH).strip()
        user_prompts = prompts_config.get('user_zh', USER_PROMPTS_ZH)
    else:
        system_prompt = prompts_config.get('system_en', SYSTEM_PROMPT_EN).strip()
        user_prompts = prompts_config.get('user_en', USER_PROMPTS_EN)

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

    # 写入JSONL文件
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8', newline='\n') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"已生成 {len(samples)} 条GRPO训练数据 (其中 {empty_count} 条空标注) -> {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='COCO格式转ms-swift格式（集成思维链生成）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用配置文件（推荐）
  python convert_coco_to_swift.py --config code/config/base_config.yaml

  # 跳过思维链生成
  python convert_coco_to_swift.py --config code/config/base_config.yaml --skip_cot_generation

  # 使用命令行参数
  python convert_coco_to_swift.py \\
      --train_json data/train_exist.json \\
      --val_json data/val_exist.json \\
      --images_dir data/images \\
      --output_dir data
        """
    )

    parser.add_argument('--config', type=str, default=None,
                        help='配置文件路径（推荐使用）')
    parser.add_argument('--train_json', type=str, default=None,
                        help='训练集JSON路径')
    parser.add_argument('--val_json', type=str, default=None,
                        help='验证集JSON路径')
    parser.add_argument('--images_dir', type=str, default=None,
                        help='图像目录')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录')
    parser.add_argument('--cot_cache', type=str, default=None,
                        help='思维链缓存文件路径（JSON格式）')
    parser.add_argument('--skip_cot_generation', action='store_true',
                        help='跳过思维链生成，仅使用缓存或默认值')

    args = parser.parse_args()

    # 加载配置
    if args.config:
        config = load_config(args.config)
    else:
        config = {}

    # 命令行参数覆盖配置文件
    data_config = config.get('data', {})
    train_json = args.train_json or data_config.get('train_json', 'data/train_exist.json')
    val_json = args.val_json or data_config.get('val_json', 'data/val_exist.json')
    images_dir = args.images_dir or data_config.get('images_dir', 'data/images')
    output_dir = args.output_dir or data_config.get('output_dir', 'data')
    cot_cache_path = args.cot_cache or data_config.get('cot_cache_path')

    # 初始化OpenAI客户端
    client = None
    if not args.skip_cot_generation:
        client = init_openai_client(config)

    # 加载思维链缓存
    cot_cache = {}
    if cot_cache_path:
        cot_cache_path = Path(cot_cache_path)
        if cot_cache_path.exists():
            with open(cot_cache_path, 'r', encoding='utf-8') as f:
                cot_cache = json.load(f)
            print(f"已加载 {len(cot_cache)} 条思维链缓存")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 转换训练集
    print("\n" + "=" * 60)
    print("处理训练集")
    print("=" * 60)
    train_data = load_coco_dataset(train_json)
    cot_cache = convert_to_sft_format(
        train_data, images_dir,
        str(output_dir / 'train_sft.jsonl'),
        config=config, client=client, cot_cache=cot_cache
    )
    convert_to_grpo_format(
        train_data, images_dir,
        str(output_dir / 'train_grpo.jsonl'),
        config=config
    )

    # 转换验证集
    print("\n" + "=" * 60)
    print("处理验证集")
    print("=" * 60)
    val_data = load_coco_dataset(val_json)
    cot_cache = convert_to_sft_format(
        val_data, images_dir,
        str(output_dir / 'val_sft.jsonl'),
        config=config, client=client, cot_cache=cot_cache
    )
    convert_to_grpo_format(
        val_data, images_dir,
        str(output_dir / 'val_grpo.jsonl'),
        config=config
    )

    # 保存更新后的思维链缓存
    if cot_cache_path and len(cot_cache) > 0:
        with open(cot_cache_path, 'w', encoding='utf-8') as f:
            json.dump(cot_cache, f, ensure_ascii=False, indent=2)
        print(f"\n已保存 {len(cot_cache)} 条思维链缓存 -> {cot_cache_path}")

    print("\n" + "=" * 60)
    print("数据转换完成！")
    print("=" * 60)
    print(f"输出文件：")
    print(f"  - {output_dir / 'train_sft.jsonl'}")
    print(f"  - {output_dir / 'val_sft.jsonl'}")
    print(f"  - {output_dir / 'train_grpo.jsonl'}")
    print(f"  - {output_dir / 'val_grpo.jsonl'}")


if __name__ == '__main__':
    main()
