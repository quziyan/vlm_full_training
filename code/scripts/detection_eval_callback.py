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
from swift.plugin import extra_callbacks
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
            import traceback
            traceback.print_exc()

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
        model.eval()

        try:
            with torch.no_grad():
                for sample in tqdm(val_data, desc=f"Epoch {epoch} 评估中"):
                    try:
                        # 构建推理请求（只包含system和user消息）
                        messages = []
                        for msg in sample.get('messages', []):
                            if msg.get('role') in ['system', 'user']:
                                messages.append(msg)

                        request = InferRequest(
                            messages=messages,
                            images=sample.get('images')
                        )
                        response = inference(model, tokenizer, [request])[0]
                        pred_text = response.response
                    except Exception as e:
                        logger.warning(f"推理失败，跳过该样本: {e}")
                        pred_text = ""

                    format_ok, pred_dets = self._parse_output(pred_text)

                    # 获取GT
                    gt_dets = self._get_ground_truth(sample)

                    if format_ok:
                        total_format_correct += 1

                    self._match_detections(pred_dets, gt_dets, 0.5, per_class_stats)
        finally:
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
            if 'bbox' not in pred:
                continue

            best_iou, best_idx = 0.0, -1

            for idx, gt in enumerate(gts):
                if idx in matched_gt or gt.get('label') != label:
                    continue
                if 'bbox' not in gt:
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

            # AP@0.5 简化计算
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
# Callback注册
# ============================================================
VAL_DATASET_PATH = os.getenv('DETECTION_EVAL_VAL_PATH', './data/val_sft.jsonl')
OUTPUT_DIR = os.getenv('DETECTION_EVAL_OUTPUT_DIR', './output')

if os.path.exists(VAL_DATASET_PATH):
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
