---
title: "联想 AI Infra 实习 一面"
description: "联想 AI Infra 实习一面面试真题，涵盖AI Infra等方向"
pubDate: 2026-04-17
company: "联想"
tier: "T5"
interviewType: "实习"
round: "一面"
order: 6012
tags: []
---

### 基础知识

1. DeepSeek R1 采用了什么注意力优化方案？
2. 介绍 Transformer 的整体结构。
3. 当前主流大模型架构相比早期有哪些变化？
4. GRPO（组内相对打分、免 critic 的强化学习算法）有哪些改进方法？是否了解 GSPO（把重要性采样粒度从 token 提升到序列级的改进算法）？
5. 有哪些常见的 KV Cache（缓存历史 token 的 Key/Value，避免重复计算）优化方法？

### 项目经历

6. 介绍项目（背景、亮点、负责内容、遇到的问题与解决方案、技术选型原因、训练数据量、GPU 数量与训练时长、团队组成）。
7. 你认为实习项目中某个技术点是否有更好的实现方式？该方案的优缺点分别是什么？

### 编程题

8. 手写实现 Multi-Head Attention（把注意力拆成多个头并行计算），并说明 Masked 矩阵（遮住未来位置、防止偷看答案的掩码）应在哪一步引入。
