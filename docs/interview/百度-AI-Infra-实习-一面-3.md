---
title: "百度 AI Infra 实习 一面 (3)"
description: "百度 AI Infra 实习一面面试真题，涵盖推理优化、算子优化等方向"
pubDate: 2026-04-17
company: "百度"
tier: "T0"
interviewType: "实习"
round: "一面"
order: 1029
tags: ["推理优化", "算子优化"]
---

## 分布式训练

1. 解释 TP（张量并行，把一层内的矩阵运算切到多卡）、PP（流水线并行，按层切分模型、各卡接力计算）、DP（数据并行，每卡一份模型、各算不同数据）三种并行策略的含义及具体执行流程
2. 如何根据 TP 与 PP 的通信开销进行并行策略选择？

## 量化

3. 解释 per-tensor（整个张量共用一套量化参数）、per-channel（每个通道各用一套量化参数）、group-wise（把通道再分组、每组一套量化参数）三种量化粒度的区别
4. 不同量化方法之间的精度差异，以及 group-wise 为何能进一步降低量化误差
5. 各量化方式的计算开销对比及优化手段
6. 量化过程中如何处理异常值（outlier，数值特别大、会拉大量化误差的数）？
7. 分别介绍 GPTQ（逐层做后训练、用二阶信息补偿误差的权重量化方法）、AWQ（按激活重要度保护关键通道的权重量化方法）、SmoothQuant（把激活的离群值平滑转移到权重上的量化方法）的核心思路
8. KV Cache（缓存已算过的 K/V 向量以避免重复计算的显存）量化的原理与实现方式

## 注意力机制与推理优化

9. FlashAttention（分块计算注意力、省显存且提速的算子）的加速原理是什么？
10. FlashAttention v1 与 v2 之间的主要区别
11. FlashAttention 中 Bc 块的切分策略，以及 1-loop FlashAttention 的实现方式
12. PagedAttention（像操作系统内存分页那样按块管理 KV Cache 的注意力机制）的设计思路
13. 大模型 prefill 阶段（一次把整段输入算完）与 decoding 阶段（逐个 token 往后生成）的区别及其成因
14. FlashAttention 在 decoding 阶段存在什么问题？FlashDecoding（把 decoding 的 KV 切块并行计算以提速）的改进思路

## 算子实现

15. RMSNorm（只用均方根缩放、不算均值的归一化）的具体实现方式
16. CUDA（NVIDIA 的 GPU 并行计算平台）Kernel（在 GPU 上并行执行的函数）优化的一般思路与方法论
17. 给定 Conv2D（二维卷积）输入 [C=64, W=64, H=128]、卷积核 3x3、输出 [C=128, W=64, H=128]，计算参数量与 FLOPs（浮点运算次数）
18. 在 CPU 上进行算子优化有哪些方法（如 AVX-512（x86 CPU 的 512 位向量指令集）等）？

## C++ 基础

19. 智能指针的分类及使用场景

## 编程题

20. 实现 CUDA LayerNorm Kernel
