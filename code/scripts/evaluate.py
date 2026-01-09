#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型评估脚本 - 计算目标检测指标

功能：
1. 加载训练好的模型
2. 在测试集上进行推理
3. 计算检测指标（mAP, Precision, Recall, F1等）
4. 输出按类别的详细指标
"""

import os
import re
import json
import argparse
import subprocess
import tempfile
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
    cmd = [
        'swift', 'infer',
        '--model', model_path,
        '--val_dataset', test_data_path,
        '--max_new_tokens', '1024',
        '--show_dataset_sample', '-1',
    ]

    print(f"运行推理: {' '.join(cmd)}")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"推理失败: {e}")
        raise e

    # 读取推理结果并与原始GT配对
    results = []
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                item = json.loads(line)
                pred = item.get('response', '')

                if idx in original_data:
                    gt_dets = get_ground_truth(original_data[idx])
                else:
                    gt_dets = []

                results.append((pred, gt_dets))

        os.unlink(output_file)
    else:
        # 如果没有输出文件，尝试从其他方式获取结果
        print("警告: 未找到推理输出文件，请检查swift infer命令参数")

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
    per_class_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    format_correct = 0

    for pred_text, gt_dets in tqdm(predictions, desc="评估中"):
        # 解析预测
        format_ok, pred_dets = parse_model_output(pred_text)
        if format_ok:
            format_correct += 1

        # 评估单个样本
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

        total_tp += tp
        total_fp += fp
        total_fn += fn

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        per_class_precision[cls_name] = p
        per_class_recall[cls_name] = r
        per_class_ap[cls_name] = p * r

    # 计算总体指标
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    format_acc = format_correct / len(predictions) if predictions else 0.0

    # mAP@0.5
    aps_for_map = []
    for cls_name in CLASS_NAMES:
        stats = per_class_stats[cls_name]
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


def evaluate_from_file(predictions_file: str, test_data_path: str, iou_threshold: float = 0.5) -> EvalMetrics:
    """
    从预测结果文件评估

    Args:
        predictions_file: 预测结果文件路径（JSONL格式，每行包含response字段）
        test_data_path: 测试数据路径
        iou_threshold: IoU阈值
    """
    # 加载GT
    gt_data = []
    with open(test_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line)
            gt_data.append(get_ground_truth(sample))

    # 加载预测
    predictions = []
    with open(predictions_file, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            item = json.loads(line)
            pred_text = item.get('response', item.get('prediction', ''))
            gt_dets = gt_data[idx] if idx < len(gt_data) else []
            predictions.append((pred_text, gt_dets))

    return evaluate(predictions, iou_threshold)


def main():
    parser = argparse.ArgumentParser(
        description='模型评估脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用模型进行推理和评估
  python evaluate.py --model output/grpo_vehicle_detection/checkpoint-best \\
      --test_data data/val_sft.jsonl

  # 从已有的预测结果文件评估
  python evaluate.py --predictions_file predictions.jsonl \\
      --test_data data/val_sft.jsonl

  # 保存评估结果
  python evaluate.py --model output/grpo_vehicle_detection/checkpoint-best \\
      --test_data data/val_sft.jsonl --output eval_results.json
        """
    )

    parser.add_argument('--model', type=str, default=None,
                        help='模型检查点路径')
    parser.add_argument('--test_data', type=str, required=True,
                        help='测试数据路径')
    parser.add_argument('--predictions_file', type=str, default=None,
                        help='预测结果文件路径（如果已有预测结果）')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                        help='IoU阈值')
    parser.add_argument('--output', type=str, default=None,
                        help='评估结果输出路径')

    args = parser.parse_args()

    if args.model is None and args.predictions_file is None:
        parser.error("必须指定 --model 或 --predictions_file 之一")

    print("=" * 60)
    print("模型评估")
    print("=" * 60)
    if args.model:
        print(f"模型: {args.model}")
    if args.predictions_file:
        print(f"预测文件: {args.predictions_file}")
    print(f"测试数据: {args.test_data}")
    print(f"IoU阈值: {args.iou_threshold}")
    print("-" * 60)

    # 运行评估
    if args.predictions_file:
        metrics = evaluate_from_file(args.predictions_file, args.test_data, args.iou_threshold)
    else:
        predictions = run_inference(args.model, args.test_data)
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
