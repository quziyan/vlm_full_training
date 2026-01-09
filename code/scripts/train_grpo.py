#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRPO强化学习训练脚本

基于ms-swift框架进行GRPO训练
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from code.utils.config_loader import (
    load_config,
    setup_environment,
    setup_detection_eval_env,
    get_swift_grpo_args
)


def main():
    parser = argparse.ArgumentParser(
        description='GRPO强化学习训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用配置文件（推荐）
  python train_grpo.py --config code/config/grpo_config.yaml

  # 指定SFT checkpoint路径
  python train_grpo.py --config code/config/grpo_config.yaml \\
      --sft_checkpoint output/sft_vehicle_detection/vx-xxx/checkpoint-xxx

  # 仅生成命令，不执行
  python train_grpo.py --config code/config/grpo_config.yaml --dry_run
        """
    )

    parser.add_argument('--config', type=str,
                        default='code/config/grpo_config.yaml',
                        help='配置文件路径')
    parser.add_argument('--sft_checkpoint', type=str, default=None,
                        help='SFT训练后的checkpoint路径（覆盖配置文件）')
    parser.add_argument('--dry_run', action='store_true',
                        help='仅打印命令，不执行')

    args = parser.parse_args()

    # 加载配置
    print(f"加载配置文件: {args.config}")
    config = load_config(args.config)

    # 如果指定了SFT checkpoint，覆盖配置
    if args.sft_checkpoint:
        config['model']['name'] = args.sft_checkpoint
        print(f"使用SFT checkpoint: {args.sft_checkpoint}")

    # 检查模型路径
    model_path = config.get('model', {}).get('name', '')
    if 'checkpoint-best' in model_path or 'vx-xxx' in model_path:
        print("\n" + "=" * 60)
        print("警告: 模型路径包含占位符，请指定实际的SFT checkpoint路径")
        print("=" * 60)
        print(f"当前配置的模型路径: {model_path}")
        print("\n请使用以下方式之一指定checkpoint:")
        print("  1. 编辑 code/config/grpo_config.yaml 中的 model.name")
        print("  2. 使用 --sft_checkpoint 参数")
        print("\n示例:")
        print("  python train_grpo.py --sft_checkpoint output/sft_vehicle_detection/vx-xxx/checkpoint-xxx")
        if not args.dry_run:
            sys.exit(1)

    # 设置环境变量
    print("\n设置环境变量...")
    setup_environment(config)
    setup_detection_eval_env(config, mode='grpo')

    # 添加scripts目录到PYTHONPATH（用于external_plugins）
    pythonpath = os.environ.get('PYTHONPATH', '')
    scripts_path = str(Path(__file__).parent)
    os.environ['PYTHONPATH'] = f"{pythonpath}:{scripts_path}" if pythonpath else scripts_path

    # 生成swift rlhf命令
    cmd_args = get_swift_grpo_args(config)
    cmd_str = ' '.join(cmd_args)

    print("\n" + "=" * 60)
    print("Swift RLHF (GRPO) 命令")
    print("=" * 60)
    print(cmd_str)
    print("=" * 60)

    if args.dry_run:
        print("\n[DRY RUN] 仅打印命令，不执行")
        return

    # 执行训练
    print("\n开始GRPO训练...")
    try:
        result = subprocess.run(
            cmd_args,
            check=True,
            cwd=str(project_root)
        )
        print("\n训练完成！")
    except subprocess.CalledProcessError as e:
        print(f"\n训练失败，退出码: {e.returncode}")
        raise e
    except KeyboardInterrupt:
        print("\n训练被用户中断")
        sys.exit(1)


if __name__ == '__main__':
    main()
