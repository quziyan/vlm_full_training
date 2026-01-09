<!--
 * @Description: 
 * @version: 
 * @Author: QuZhi
 * @Date: 2025-12-28 12:00:53
 * @LastEditors: QuZhi
 * @LastEditTime: 2026-01-07 10:27:57
-->

这是一个学习VLM后训练的项目。

# 基础库

利用的基础框架是ms-swift，我已经clone下来放到了 ./swift/ 目录下。
后续训练/验证/测试的基础框架都会使用ms-swift这个框架。

# 自有数据集(示例)

图像数据放在 ./data/images 目录下
训练数据集列表为 ./data/train_exist.json
验证数据集列表为 ./data/val_exist.json
这两个数据集格式都为COCO的detection格式。

数据、训练集/验证集列表都是全量数据的采样，不全。

# 开发环境和实际运行环境

这个项目在mac上开发，实际运行会在ubuntu系统中运行。
系统版本：Ubuntu 18.04.6 LTS

# 其他需要注意的事项

1. 我问的问题，你回答并执行后，需要整理成易读的文档，放到 ./QA/ 文件夹下
2. 如果你需要写代码写项目，注意其中的错误要raise出来，不能隐藏错误
3. 你只能在 ./code/ 文件夹下进行代码开发
4. 所有配置放在 ./code/config/ 文件夹下
5. 开发完代码后，需要在 ./code/README.md 文件中编写脚本使用说明
