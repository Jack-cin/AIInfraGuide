---
title: "元戎启行 AI Infra 校招 一面 (2)"
description: "元戎启行 AI Infra 校招一面面试真题，涵盖算子优化等方向"
pubDate: 2026-04-17
company: "元戎启行"
tier: "T4"
interviewType: "校招"
round: "一面"
order: 5021
tags: ["算子优化"]
---

### 编程题

1. 实现四维张量（四维数组，如批次×通道×高×宽）的 Concat（沿某个维度把两个张量拼起来）操作，分别描述在每个维度上进行拼接的处理方式。
2. 使用 CUDA 编写四维张量的 Concat Kernel（在 GPU 上并行执行的计算函数），针对不同维度分别实现。
3. 实现 LRU（Least Recently Used，最近最少使用，满了就淘汰最久没用的缓存）。
