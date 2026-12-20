---
title: "阿里巴巴 AI Infra 校招 一面"
description: "阿里巴巴 AI Infra 校招一面面试真题，涵盖推理优化等方向"
pubDate: 2026-04-17
company: "阿里巴巴"
tier: "T0"
interviewType: "校招"
round: "一面"
order: 1008
tags: ["推理优化"]
---

## 基础知识

1. Transformer 相比 RNN（循环神经网络，按顺序逐个处理 token 的老架构）的核心优势是什么？Transformer 是否也存在 Scaling Law（模型、数据、算力越大效果越好的规律）？
2. KV-Cache（推理时缓存历史 Key/Value，免得每步重算）是在训练阶段还是推理阶段使用的？为什么训练阶段不使用 KV-Cache？
3. Flash Attention（分块计算注意力、减少显存读写的加速方法）的核心思想是什么？它如何优化注意力计算？
4. 除 Flash Attention 和 KV-Cache 外，还了解哪些注意力机制的优化方法？
5. 是否了解生成式推荐？其基本思路是什么？
6. SID（语义 ID，把物品转成的离散编号）的训练流程是怎样的？
7. Tiger 为何没有采用 Decoder-Only（只用解码器、逐 token 预测下一个的 GPT 式架构）的架构形式？

## 项目经历

8. 介绍你的实习经历及主要工作内容。
9. 介绍新闻推荐项目的整体方案与技术实现。
10. 新闻推荐任务中正负样本是如何确定的？

## 编程题

11. 接雨水问题（LeetCode 42）。
