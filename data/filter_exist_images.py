#!/usr/bin/env python3
"""
筛选COCO数据集中images文件夹实际存在的图片记录
"""

import json
import os
from pathlib import Path


def filter_coco_by_existing_images(input_json_path: str, output_json_path: str, images_dir: str):
    """
    筛选COCO格式JSON中存在于images文件夹的图片记录

    Args:
        input_json_path: 输入JSON文件路径
        output_json_path: 输出JSON文件路径
        images_dir: 图片文件夹路径
    """
    # 读取images文件夹中所有文件名
    existing_files = set(os.listdir(images_dir))
    print(f"images文件夹中共有 {len(existing_files)} 个文件")

    # 读取COCO JSON
    with open(input_json_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)

    original_image_count = len(coco_data.get('images', []))
    original_anno_count = len(coco_data.get('annotations', []))

    # 筛选存在的图片
    filtered_images = []
    existing_image_ids = set()

    for img in coco_data.get('images', []):
        if img['file_name'] in existing_files:
            filtered_images.append(img)
            existing_image_ids.add(img['id'])

    # 筛选对应的annotations
    filtered_annotations = [
        anno for anno in coco_data.get('annotations', [])
        if anno['image_id'] in existing_image_ids
    ]

    # 构建输出数据
    output_data = {
        'info': coco_data.get('info', {}),
        'licenses': coco_data.get('licenses', []),
        'categories': coco_data.get('categories', []),
        'images': filtered_images,
        'annotations': filtered_annotations
    }

    # 写入输出文件
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)

    print(f"处理 {input_json_path}:")
    print(f"  原始图片数: {original_image_count} -> 筛选后: {len(filtered_images)}")
    print(f"  原始标注数: {original_anno_count} -> 筛选后: {len(filtered_annotations)}")
    print(f"  输出文件: {output_json_path}")
    print()


def main():
    # 获取当前脚本所在目录
    script_dir = Path(__file__).parent
    images_dir = script_dir / 'images'

    # 处理train.json
    filter_coco_by_existing_images(
        input_json_path=str(script_dir / 'train.json'),
        output_json_path=str(script_dir / 'train_exist.json'),
        images_dir=str(images_dir)
    )

    # 处理val.json
    filter_coco_by_existing_images(
        input_json_path=str(script_dir / 'val.json'),
        output_json_path=str(script_dir / 'val_exist.json'),
        images_dir=str(images_dir)
    )

    print("完成!")


if __name__ == '__main__':
    main()
