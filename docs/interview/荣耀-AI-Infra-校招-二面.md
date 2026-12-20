---
title: "荣耀 AI Infra 校招 二面"
description: "荣耀 AI Infra 校招二面面试真题，涵盖推理优化等方向"
pubDate: 2026-04-17
company: "荣耀"
tier: "T5"
interviewType: "校招"
round: "二面"
order: 6016
tags: ["推理优化"]
---

以下为荣耀 AI Infra 校招二面考察内容。

### 推理优化

1. LLM（大语言模型）在 NPU（神经网络专用处理器）上进行推理时的主要性能瓶颈
2. Prefill（把整个输入提示词并行算一遍的阶段）阶段与 Decoding（逐字逐个生成输出的阶段）阶段各自的 Matmul（矩阵乘法）优化策略
3. 分块计算中如何保证数据在缓存中的连续性
4. 昇腾 NPU 架构对 Transformer 类模型的适配性如何

### 场景题

5. 量化（把权重和激活从高精度浮点换成更低位宽数）后的大模型（如 INT8/INT4）在运行时的内存占用约为多少
