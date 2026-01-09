#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
车辆检测GRPO奖励函数

提供三种奖励函数：
1. VehicleDetectionFormatORM - 格式奖励（0.2权重）
2. VehicleDetectionIoUORM - IoU奖励（0.5权重）
3. VehicleDetectionClassORM - 分类奖励（0.3权重）
"""

import re
import json
from typing import List, Dict

from swift.plugin import ORM, orms


class VehicleDetectionFormatORM(ORM):
    """
    格式奖励：检查输出是否符合规范格式

    评分规则：
    - <think>标签存在且有内容: 0.3分
    - <result>标签存在: 0.3分
    - result内容为有效JSON数组: 0.2分
    - 每个检测结果格式正确（包含label和bbox）: 0.2分

    总分: 0.0 - 1.0
    """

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
                        if len(parsed) == 0:
                            # 空列表是有效的格式
                            reward += 0.2
                        else:
                            valid = all(
                                isinstance(det, dict) and
                                'label' in det and
                                'bbox' in det and
                                isinstance(det['bbox'], list) and
                                len(det['bbox']) == 4 and
                                all(isinstance(x, (int, float)) for x in det['bbox'])
                                for det in parsed
                            )
                            if valid:
                                reward += 0.2
                except json.JSONDecodeError:
                    pass

            rewards.append(reward)
        return rewards


class VehicleDetectionIoUORM(ORM):
    """
    IoU奖励：评估检测框的定位准确性

    评分规则：
    - 使用贪婪匹配算法，每个预测框匹配最优的GT框
    - 只有同类别的预测和GT才能匹配
    - 计算F1式奖励：0.5 * F1 + 0.5 * 平均IoU
    - 如果预测和GT都为空，返回1.0（正确预测无目标）
    """

    def __init__(self, iou_threshold: float = 0.5):
        super().__init__()
        self.iou_threshold = iou_threshold

    @staticmethod
    def calculate_iou(box1: List[float], box2: List[float]) -> float:
        """
        计算两个边界框的IoU

        Args:
            box1, box2: [x1, y1, x2, y2] 格式的边界框

        Returns:
            IoU值 (0.0 - 1.0)
        """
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
        """
        从模型输出中解析检测结果

        Args:
            text: 模型输出文本

        Returns:
            检测结果列表
        """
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
    """
    分类奖励：检查标签匹配准确性

    评分规则：
    - 统计正确预测的标签数量
    - 对无效标签（不在有效标签集合中）进行惩罚
    - reward = (正确标签数 / 总标签数) * (1 - 0.2 * 无效标签数)
    """

    VALID_LABELS = {'car', 'military'}  # 有效标签集合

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


# ============================================================
# 注册奖励函数
# ============================================================
orms['vehicle_format'] = VehicleDetectionFormatORM
orms['vehicle_iou'] = VehicleDetectionIoUORM
orms['vehicle_class'] = VehicleDetectionClassORM

# 打印注册信息
print("已注册车辆检测奖励函数:")
print("  - vehicle_format: 格式奖励（权重建议0.2）")
print("  - vehicle_iou: IoU奖励（权重建议0.5）")
print("  - vehicle_class: 分类奖励（权重建议0.3）")
