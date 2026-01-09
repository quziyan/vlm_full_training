#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SFT微调训练脚本

基于ms-swift框架进行LoRA微调训练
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
    get_swift_sft_args
)


def main():
    parser = argparse.ArgumentParser(
        description='SFT微调训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用配置文件（推荐）
  python train_sft.py --config code/config/sft_config.yaml

  # 仅生成命令，不执行
  python train_sft.py --config code/config/sft_config.yaml --dry_run
        """
    )

    parser.add_argument('--config', type=str,
                        default='code/config/sft_config.yaml',
                        help='配置文件路径')
    parser.add_argument('--dry_run', action='store_true',
                        help='仅打印命令，不执行')

    args = parser.parse_args()

    # 加载配置
    print(f"加载配置文件: {args.config}")
    config = load_config(args.config)

    # 设置环境变量
    print("\n设置环境变量...")
    setup_environment(config)
    setup_detection_eval_env(config, mode='sft')

    # 添加scripts目录到PYTHONPATH（用于external_plugins）
    pythonpath = os.environ.get('PYTHONPATH', '')
    scripts_path = str(Path(__file__).parent)
    os.environ['PYTHONPATH'] = f"{pythonpath}:{scripts_path}" if pythonpath else scripts_path

    # 生成swift sft命令
    cmd_args = get_swift_sft_args(config)
    cmd_str = ' '.join(cmd_args)

    print("\n" + "=" * 60)
    print("Swift SFT 命令")
    print("=" * 60)
    print(cmd_str)
    print("=" * 60)

    if args.dry_run:
        print("\n[DRY RUN] 仅打印命令，不执行")
        return

    # 执行训练
    print("\n开始SFT训练...")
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
