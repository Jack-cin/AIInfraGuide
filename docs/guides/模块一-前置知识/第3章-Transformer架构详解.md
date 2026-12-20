---
title: "第3章：AI Infra工程师学Transformer"
description: "深入理解 Transformer 的每一个组件：Self-Attention、FFN、位置编码、归一化层，以及从 MHA 到 GQA/MLA、从 FFN 到 MoE 的架构演进"
pubDate: 2026-04-16
category: "prerequisites"
order: 301
chapter: 3
tags: ["Transformer", "Attention", "RoPE", "MoE", "模型架构"]
---

## 本章简介

Transformer（靠注意力机制处理序列的大模型基础架构）是大模型时代的核心架构，也是 AI Infra 工程师必须深入理解的对象——你优化的每一个算子（模型里的一次基本计算，如矩阵乘）、设计的每一种并行策略，最终都作用在 Transformer 的某个组件上。

本章从 **Self-Attention（让每个词按相关度去看其他词的注意力机制）机制**出发，详解 Q/K/V 投影（把词向量乘成查询、键、值三组向量）、Attention 计算全流程及其 O(N²) 复杂度分析。接着覆盖 **FFN（每个词各自过一遍的前馈全连接层）与激活函数**（ReLU/GELU/SwiGLU）、**位置编码**（Sinusoidal/RoPE/ALiBi，作用是告诉模型每个词排在序列第几位）、**归一化层**（LayerNorm/RMSNorm、Pre-Norm vs Post-Norm，把数值缩放到统一尺度以免训练发散）。

**完整前向过程**部分将逐步追踪从 Token Embedding（把词元编号查表变成向量的层）到输出 Logits（模型给出的未归一化打分）的完整数据流，标注每一步的输入输出维度，并手算参数量。

最后从分布式与推理视角分析 **架构变种**：MHA（多头注意力，几组注意力并行计算）→ MQA（所有头共用一份键和值）→ GQA（若干头分组共用键和值）→ MLA（把键和值压缩成低维向量再算注意力）的演进动机，以及 FFN → GLU → MoE（多个专家网络只挑少数激活的稀疏结构）的变化如何影响并行切分和推理优化。
