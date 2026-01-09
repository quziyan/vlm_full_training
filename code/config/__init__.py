# -*- coding: utf-8 -*-
"""
配置模块

提供配置加载和环境设置功能
"""

from code.utils.config_loader import (
    load_config,
    setup_environment,
    setup_for_sft,
    setup_for_grpo
)

__all__ = [
    'load_config',
    'setup_environment',
    'setup_for_sft',
    'setup_for_grpo'
]
