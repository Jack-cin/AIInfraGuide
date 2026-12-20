---
title: "小马智行 AI Infra 实习"
description: "小马智行 AI Infra 实习面试真题，涵盖算子优化、高性能计算等方向"
pubDate: 2026-04-17
company: "小马智行"
tier: "T4"
interviewType: "实习"
order: 5015
tags: ["算子优化", "高性能计算"]
---

### 基础知识

1. 什么是 CUDA Graph（把一串 GPU 操作录成图、整批提交执行，以减少 CPU 调度开销的机制）？为何使用 CUDA Graph 会占用更多显存？推理过程中哪个阶段更适合使用 CUDA Graph？
2. 阐述 NVIDIA GPU PTX（GPU 的底层虚拟指令集，类似 GPU 的汇编）机器模型的核心概念。
3. 描述 CUDA 代码的完整编译流程。
4. 介绍 MLIR（LLVM 推出的可自定义的多层中间表示编译框架）框架的设计目标，为什么需要 MLIR？

### 高性能计算

5. 说明跨 Block（线程块，GPU 上一起调度的一组线程）的通信方式以及 Warp 级原语（GPU 上 32 个线程组成、同步执行的一小队线程用的基本操作）。列举常用的 Warp 原语并描述其功能。

### 编程题

6. 实现归并排序算法。
