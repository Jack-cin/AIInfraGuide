---
title: "腾讯 AI Infra 校招 一二面1"
description: "腾讯 AI Infra 校招一二面面试真题，涵盖算子优化等方向"
pubDate: 2026-04-17
company: "腾讯"
tier: "T0"
interviewType: "校招"
round: "一二面"
order: 1040
tags: ["算子优化"]
---

### 一面

#### 推理优化

1. 比较 TensorRT-LLM（NVIDIA 的大模型推理加速框架）、AGI 与 vLLM（开源大模型推理引擎，主打分页管理 KV Cache）的源码实现差异
2. continuous batching（请求随时进出批次、不等整批算完）的设计动机是什么
3. 介绍 fastllm.cpp 的源码结构与实现思路

#### 基础知识

4. Python 中计算密集型任务应使用多进程还是多线程
5. C++ 中继承的底层实现机制
6. YOLO（一次前向就输出检测框的单阶段目标检测模型）模型推理加速的常见方法

#### 编程题

7. 最大子数组和

---

### 二面

#### 推理优化

1. 介绍 vLLM 与 PagedAttention（把 KV Cache 像内存分页那样按块管理的注意力机制）的核心原理
2. 使用 Triton（用 Python 写 GPU 算子的编译器与语言）实现 PagedAttention 的思路

#### 基础知识

3. CUDA 内存模型的层次结构与特点
4. C++ 编译期运行的实现方式（constexpr 等）

#### 编程题

5. 计算一个整数的二进制表示中 1 的个数
