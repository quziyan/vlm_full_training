#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置加载工具

提供YAML配置文件加载和环境变量设置功能
"""

import os
import re
from pathlib import Path
from typing import Dict, Any, Optional

import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载YAML配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典

    Raises:
        FileNotFoundError: 配置文件不存在
        yaml.YAMLError: YAML解析错误
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 处理环境变量占位符 ${VAR_NAME}
    config = _resolve_env_vars(config)

    # 如果有base_config，加载并合并
    if 'base_config' in config:
        base_path = config.pop('base_config')
        # 相对于项目根目录解析路径
        if not Path(base_path).is_absolute():
            base_path = Path(config_path).parent.parent.parent / base_path
        base_config = load_config(str(base_path))
        config = _merge_configs(base_config, config)

    return config


def _resolve_env_vars(obj: Any) -> Any:
    """
    递归解析配置中的环境变量占位符

    支持格式: ${VAR_NAME} 或 ${VAR_NAME:default_value}
    """
    if isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(item) for item in obj]
    elif isinstance(obj, str):
        # 匹配 ${VAR_NAME} 或 ${VAR_NAME:default}
        pattern = r'\$\{([^}:]+)(?::([^}]*))?\}'

        def replace(match):
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.getenv(var_name, default)

        return re.sub(pattern, replace, obj)
    return obj


def _merge_configs(base: Dict, override: Dict) -> Dict:
    """
    深度合并配置字典

    override中的值会覆盖base中的值
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_configs(result[key], value)
        else:
            result[key] = value
    return result


def setup_environment(config: Dict[str, Any]) -> None:
    """
    根据配置设置环境变量

    Args:
        config: 配置字典，包含environment字段
    """
    env_config = config.get('environment', {})
    for key, value in env_config.items():
        os.environ[key] = str(value)
        print(f"设置环境变量: {key}={value}")


def setup_detection_eval_env(config: Dict[str, Any], mode: str = 'sft') -> None:
    """
    设置检测评估回调的环境变量

    Args:
        config: 配置字典
        mode: 'sft' 或 'grpo'
    """
    detection_eval = config.get('detection_eval', {})

    if mode == 'sft':
        val_path = detection_eval.get('sft_val_path', './data/val_sft.jsonl')
        output_dir = detection_eval.get('sft_output_dir', './output/sft_vehicle_detection')
    else:
        val_path = detection_eval.get('grpo_val_path', './data/val_grpo.jsonl')
        output_dir = detection_eval.get('grpo_output_dir', './output/grpo_vehicle_detection')

    os.environ['DETECTION_EVAL_VAL_PATH'] = val_path
    os.environ['DETECTION_EVAL_OUTPUT_DIR'] = output_dir
    print(f"设置检测评估环境变量:")
    print(f"  DETECTION_EVAL_VAL_PATH={val_path}")
    print(f"  DETECTION_EVAL_OUTPUT_DIR={output_dir}")


def setup_for_sft(config_path: str = 'code/config/sft_config.yaml') -> Dict[str, Any]:
    """
    SFT训练前的环境设置

    Args:
        config_path: SFT配置文件路径

    Returns:
        加载的配置字典
    """
    config = load_config(config_path)
    setup_environment(config)
    setup_detection_eval_env(config, mode='sft')
    return config


def setup_for_grpo(config_path: str = 'code/config/grpo_config.yaml') -> Dict[str, Any]:
    """
    GRPO训练前的环境设置

    Args:
        config_path: GRPO配置文件路径

    Returns:
        加载的配置字典
    """
    config = load_config(config_path)
    setup_environment(config)
    setup_detection_eval_env(config, mode='grpo')
    return config


def get_swift_sft_args(config: Dict[str, Any]) -> list:
    """
    从配置生成swift sft命令行参数

    Args:
        config: 配置字典

    Returns:
        命令行参数列表
    """
    args = ['swift', 'sft']

    # 模型配置
    model = config.get('model', {})
    if 'name' in model:
        args.extend(['--model', model['name']])
    if 'train_type' in model:
        args.extend(['--train_type', model['train_type']])
    if 'torch_dtype' in model:
        args.extend(['--torch_dtype', model['torch_dtype']])

    # LoRA配置
    lora = config.get('lora', {})
    if 'rank' in lora:
        args.extend(['--lora_rank', str(lora['rank'])])
    if 'alpha' in lora:
        args.extend(['--lora_alpha', str(lora['alpha'])])
    if 'target_modules' in lora:
        args.extend(['--target_modules', lora['target_modules']])

    # 冻结配置
    freeze = config.get('freeze', {})
    if freeze.get('vit'):
        args.extend(['--freeze_vit', 'true'])
    if freeze.get('aligner'):
        args.extend(['--freeze_aligner', 'true'])

    # 训练参数
    training = config.get('training', {})
    training_args = [
        ('num_train_epochs', 'num_train_epochs'),
        ('per_device_train_batch_size', 'per_device_train_batch_size'),
        ('per_device_eval_batch_size', 'per_device_eval_batch_size'),
        ('gradient_accumulation_steps', 'gradient_accumulation_steps'),
        ('learning_rate', 'learning_rate'),
        ('lr_scheduler_type', 'lr_scheduler_type'),
        ('warmup_ratio', 'warmup_ratio'),
        ('max_length', 'max_length'),
        ('attn_impl', 'attn_impl'),
    ]
    for config_key, arg_name in training_args:
        if config_key in training:
            args.extend([f'--{arg_name}', str(training[config_key])])

    if training.get('gradient_checkpointing'):
        args.extend(['--gradient_checkpointing', 'true'])

    # 数据配置
    data = config.get('data', {})
    if 'train_dataset' in data:
        args.extend(['--dataset', data['train_dataset']])
    if 'val_dataset' in data:
        args.extend(['--val_dataset', data['val_dataset']])
    if 'dataloader_num_workers' in data:
        args.extend(['--dataloader_num_workers', str(data['dataloader_num_workers'])])

    # 评估配置
    evaluation = config.get('evaluation', {})
    eval_args = ['eval_strategy', 'save_strategy', 'save_total_limit', 'logging_steps']
    for arg in eval_args:
        if arg in evaluation:
            args.extend([f'--{arg}', str(evaluation[arg])])

    # 输出配置
    output = config.get('output', {})
    if 'output_dir' in output:
        args.extend(['--output_dir', output['output_dir']])
    if 'report_to' in output:
        args.extend(['--report_to', output['report_to']])

    # 插件配置
    plugins = config.get('plugins', {})
    if 'external_plugins' in plugins:
        args.extend(['--external_plugins'] + plugins['external_plugins'])

    return args


def get_swift_grpo_args(config: Dict[str, Any]) -> list:
    """
    从配置生成swift rlhf命令行参数

    Args:
        config: 配置字典

    Returns:
        命令行参数列表
    """
    args = ['swift', 'rlhf']

    # RLHF类型
    rlhf = config.get('rlhf', {})
    if 'type' in rlhf:
        args.extend(['--rlhf_type', rlhf['type']])

    # 模型配置
    model = config.get('model', {})
    if 'name' in model:
        args.extend(['--model', model['name']])
    if 'train_type' in model:
        args.extend(['--train_type', model['train_type']])
    if 'torch_dtype' in model:
        args.extend(['--torch_dtype', model['torch_dtype']])

    # vLLM配置
    vllm = config.get('vllm', {})
    if vllm.get('use_vllm'):
        args.extend(['--use_vllm', 'true'])
    if 'vllm_mode' in vllm:
        args.extend(['--vllm_mode', vllm['vllm_mode']])
    if 'sleep_level' in vllm:
        args.extend(['--sleep_level', str(vllm['sleep_level'])])
    if vllm.get('offload_optimizer'):
        args.extend(['--offload_optimizer', 'true'])
    if vllm.get('offload_model'):
        args.extend(['--offload_model', 'true'])

    # 奖励函数配置
    reward = config.get('reward', {})
    if 'funcs' in reward:
        args.extend(['--reward_funcs'] + reward['funcs'])
    if 'weights' in reward:
        args.extend(['--reward_weights'] + [str(w) for w in reward['weights']])

    # 训练参数
    training = config.get('training', {})
    training_args = [
        ('num_train_epochs', 'num_train_epochs'),
        ('per_device_train_batch_size', 'per_device_train_batch_size'),
        ('per_device_eval_batch_size', 'per_device_eval_batch_size'),
        ('gradient_accumulation_steps', 'gradient_accumulation_steps'),
        ('learning_rate', 'learning_rate'),
        ('warmup_ratio', 'warmup_ratio'),
        ('max_completion_length', 'max_completion_length'),
        ('max_grad_norm', 'max_grad_norm'),
    ]
    for config_key, arg_name in training_args:
        if config_key in training:
            args.extend([f'--{arg_name}', str(training[config_key])])

    # GRPO特有参数
    grpo = config.get('grpo', {})
    grpo_args = ['num_generations', 'temperature', 'num_iterations', 'beta']
    for arg in grpo_args:
        if arg in grpo:
            args.extend([f'--{arg}', str(grpo[arg])])
    if grpo.get('log_completions'):
        args.extend(['--log_completions', 'true'])

    # 数据配置
    data = config.get('data', {})
    if 'train_dataset' in data:
        args.extend(['--dataset', data['train_dataset']])
    if 'val_dataset' in data:
        args.extend(['--val_dataset', data['val_dataset']])
    if 'dataloader_num_workers' in data:
        args.extend(['--dataloader_num_workers', str(data['dataloader_num_workers'])])

    # 评估配置
    evaluation = config.get('evaluation', {})
    eval_args = ['eval_strategy', 'save_strategy', 'save_total_limit', 'logging_steps']
    for arg in eval_args:
        if arg in evaluation:
            args.extend([f'--{arg}', str(evaluation[arg])])

    # 输出配置
    output = config.get('output', {})
    if 'output_dir' in output:
        args.extend(['--output_dir', output['output_dir']])
    if 'report_to' in output:
        args.extend(['--report_to', output['report_to']])

    # 插件配置
    plugins = config.get('plugins', {})
    if 'external_plugins' in plugins:
        args.extend(['--external_plugins'] + plugins['external_plugins'])

    return args


if __name__ == '__main__':
    # 测试配置加载
    import sys

    if len(sys.argv) > 1:
        config = load_config(sys.argv[1])
        import json
        print(json.dumps(config, indent=2, ensure_ascii=False))
    else:
        print("用法: python config_loader.py <config_path>")
