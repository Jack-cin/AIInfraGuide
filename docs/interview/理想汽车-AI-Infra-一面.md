---
title: "理想汽车 AI Infra 一面"
description: "理想汽车 AI Infra 一面面试真题，涵盖算子优化等方向"
pubDate: 2026-04-17
company: "理想汽车"
tier: "T4"
interviewType: "未知"
round: "一面"
order: 5004
tags: ["算子优化"]
---

本轮以项目深入讨论为主，无基础知识考察。

### 项目经历

1. 投机解码（Speculative Decoding，先用小模型快速猜几个 token 再让大模型一次验证）的原理是什么？大模型与小模型如何选择搭配？是否进行过微调（在已有模型上用少量数据继续训练）？
2. CUDA（NVIDIA 的 GPU 编程平台）算子做了哪些层面的优化？
3. 项目中 Dense 模型与 MoE（混合专家，每个输入只激活部分子网络）模型在推理实现上有哪些差异？Expert Parallelism（EP，把不同专家分到不同设备上并行计算）是如何实现的？
4. 在实验室主要从事什么方向的研究工作？

### 编程题

5. 现场出题（基础难度）。
