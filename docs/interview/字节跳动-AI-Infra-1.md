---
title: "字节跳动 AI Infra (1)"
description: "字节跳动 AI Infra 面试真题，涵盖推理优化、高性能计算等方向"
pubDate: 2026-04-17
company: "字节跳动"
tier: "T0"
interviewType: "未知"
order: 1042
tags: ["推理优化", "高性能计算"]
---

## 推理优化

1. 请阐述 KV Cache（把已算过的注意力键值缓存下来，避免每步重复计算）的工作原理及常见优化策略。
2. PagedAttention（把 KV Cache 像操作系统内存分页那样按块管理的注意力机制）的核心思想是什么？它如何提升显存利用率？
3. FlashAttention（分块计算注意力、不把完整注意力矩阵写回显存的加速算法）的实现原理是什么？相比标准 Attention 有哪些优势？
4. vLLM（开源的大模型推理服务框架）框架的核心设计理念是什么？
5. 从系统层面出发，有哪些综合性的推理加速策略？
