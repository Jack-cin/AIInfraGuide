---
title: "阿里巴巴 AI Infra 一面 (1)"
description: "阿里巴巴 AI Infra 一面面试真题，涵盖AI Infra等方向"
pubDate: 2026-04-17
company: "阿里巴巴"
tier: "T0"
interviewType: "未知"
round: "一面"
order: 1003
tags: []
---

## 基础知识

1. Group Query Attention（分组查询注意力，多个查询头共用一组 KV 头以省显存）的设计动机与作用是什么？
2. MoE（混合专家，每个 token 只挑几个专家小网络来算）架构中，专家路由是针对每个 token（文本切成的词元小片段）进行还是针对每个序列进行？
3. 针对 KV Cache（推理时缓存历史 Key/Value，免得每步重算）有哪些常见的优化策略？
4. RAG（检索增强生成，先查资料再把查到的内容喂给模型）系统中检索模块的实现方案有哪些？
5. 预训练阶段常用的数据清洗方法有哪些？

## 项目经历

6. 请阐述你设计的 Agent（能自主调用工具、分步完成任务的 LLM 程序）系统的整体架构。

## 编程题

7. 实现一个 LRU Cache（容量满了就淘汰最久没用的数据的缓存）。
