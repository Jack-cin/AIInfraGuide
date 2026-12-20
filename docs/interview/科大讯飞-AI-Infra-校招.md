---
title: "科大讯飞 AI Infra 校招"
description: "科大讯飞 AI Infra 校招面试真题，涵盖高性能计算等方向"
pubDate: 2026-04-17
company: "科大讯飞"
tier: "T5"
interviewType: "校招"
order: 6009
tags: ["高性能计算"]
---

### 基础知识

1. FlashAttention（分块计算注意力、减少显存读写的加速算法）的核心优化点有哪些？分块加载 QKV（Query、Key、Value 三个矩阵）、Online Softmax（单遍扫描、边算边更新最大值的 softmax）以及显存复杂度从 O(N^2) 降至 O(N) 分别是如何实现的？
2. Self-Attention（序列中每个位置与其他位置互相打分的注意力机制）中为什么要对点积结果除以 sqrt(d)？不做缩放会导致什么问题？
3. 回调函数（作为参数传入、事后由别人调用的函数）的实现原理是什么？
4. 显存越界问题的常见排查方法有哪些？

### 项目经历

5. 项目经历深入考察。
