---
title: "百度 AI Infra 一面 (1)"
description: "百度 AI Infra 一面面试真题，涵盖推理优化等方向"
pubDate: 2026-04-17
company: "百度"
tier: "T0"
interviewType: "未知"
round: "一面"
order: 1018
tags: ["推理优化"]
---

## 项目经历

1. 围绕项目进行深入提问

## 基础知识

2. 阐述 Attention（注意力机制，按相关性给各位置分配权重来汇总信息）机制的原理，并介绍近期关注的模型所采用的注意力机制
3. QKV（注意力里的查询 Query、键 Key、值 Value 三组向量）中 K 的作用是什么？能否省略 K 直接使用 V？
4. 对比 BatchNorm（按批次统计量做归一化）、LayerNorm（在单个样本内部做归一化）与 RMSNorm（只用均方根缩放、不算均值）的区别
5. 常见的位置编码（告诉模型 token 先后顺序的表示方式）方式有哪些？各自的特点
6. 介绍强化学习中的 PPO（近端策略优化，限制每步更新幅度）、DPO（用偏好对直接优化模型）与 GRPO（分组采样的 PPO 简化变体）算法
7. 为何当前 decoder-only（只用解码器堆叠、逐词预测下一个 token）架构比 encoder-decoder（先编码输入再解码输出）架构更为流行？
