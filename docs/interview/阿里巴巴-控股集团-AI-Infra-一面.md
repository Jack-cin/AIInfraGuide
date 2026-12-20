---
title: "阿里巴巴 控股集团 AI Infra 一面"
description: "阿里巴巴 AI Infra 一面面试真题，涵盖高性能计算等方向"
pubDate: 2026-04-17
company: "阿里巴巴"
tier: "T0"
interviewType: "未知"
round: "一面"
order: 1014
tags: ["高性能计算"]
---

## 基础知识

1. 阐述 Expert Parallelism（专家并行，把 MoE 的不同专家放到不同卡上）中 Dispatch（把 token 发给对应专家）和 Combine（把专家算完的结果收回合并）的具体流程。
2. DeepSeek 系列模型的架构有哪些特点？
3. 在 Tensor Parallelism（张量并行，把一层的矩阵按行或列切到多卡上算）中，AllReduce（把各卡结果求和后广播回所有卡的集合通信）操作需要执行多少次？如何推导？
4. 如何计算 KV Cache（推理时缓存历史 Key/Value，免得每步重算）的显存占用大小？
5. vLLM（开源高吞吐 LLM 推理引擎，以 PagedAttention 著称）近期有哪些值得关注的新特性？

## 编程题

6. 手写 MQA（多查询注意力，所有查询头共用一个 KV 头）和 GQA（分组查询注意力，多个查询头共用一组 KV 头）的实现。
