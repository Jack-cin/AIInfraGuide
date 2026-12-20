---
title: "蚂蚁 AI Infra 校招 一面"
description: "蚂蚁 AI Infra 校招一面面试真题，涵盖推理优化等方向"
pubDate: 2026-04-17
company: "蚂蚁"
tier: "T1"
interviewType: "校招"
round: "一面"
order: 2017
tags: ["推理优化"]
---

### 基础知识

1. MLA（Multi-head Latent Attention，把 Key/Value 压成低维潜向量以大幅缩小 KV Cache 的多头注意力）相比 MHA（标准的多头注意力）的优势体现在哪些方面？
2. 权重吸收（Weight Absorption，把低秩分解里的矩阵提前乘进权重，省去推理时的额外计算）过程中可能遇到哪些问题？
3. KV Cache（缓存已算过 token 的 Key/Value，避免生成时重复计算）的离线预计算方案是什么？对于低频使用的 KV Cache，如何进行卸载与加载？
4. 除上述方法外，还有哪些 KV Cache 优化的技巧？

### 项目经历

5. 深入介绍项目与实习经历。
