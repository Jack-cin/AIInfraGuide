---
title: "小米 AI Infra 校招"
description: "小米 AI Infra 校招面试真题，涵盖推理优化等方向"
pubDate: 2026-04-17
company: "小米"
tier: "T1"
interviewType: "校招"
order: 2026
tags: ["推理优化"]
---

### 编程题

1. 在编辑器中手写实现 MGA（Multi-head Group Attention，多个查询头分组共享键值头的注意力机制），要求包括 init、forward 及注意力层的完整代码。
2. 若无法完整实现，描述从输入到输出的完整计算流程。

### 推理优化

3. 是否阅读过 vLLM（开源的大模型推理服务框架）和 SGLang（另一个开源大模型推理框架，擅长复用前缀）的底层源码？对其架构有何理解？
4. KV Cache（把已算过的注意力键值缓存起来、避免每一步重复计算）有哪些加载方式？
5. PD 分离（Prefill-Decode 分离，把处理提示词的前段和逐 token 生成的后段拆到不同机器上各自优化）机制的作用是什么？如何实现？
6. 是否使用 vLLM 部署过模型？实测吞吐量为多少？
7. 介绍 MTP（Multi-Token Prediction，让模型一次预测多个后续 token 的机制）机制的原理与作用。
