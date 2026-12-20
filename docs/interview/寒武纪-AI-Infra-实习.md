---
title: "寒武纪 AI Infra 实习"
description: "寒武纪 AI Infra 实习面试真题，涵盖算子优化等方向"
pubDate: 2026-04-17
company: "寒武纪"
tier: "T3"
interviewType: "实习"
order: 4006
tags: ["算子优化"]
---

### 第一轮

#### 算子优化

1. GEMM（通用矩阵乘法）中为什么通常让单个线程处理 8x8 的计算块？
2. 使用 CUDA 实现算子时的主要难点有哪些？
3. 是否使用 CUDA 实现过前缀和（prefix sum，数组每个位置存它前面所有元素之和）？
4. 什么是 bank conflict（同一 warp 里多个线程同时访问共享内存的同一 bank 导致的串行冲突）？有哪些减少 bank conflict 的方法？
5. Little's Law（利特尔法则：并发数＝到达率×平均耗时）中访存延迟（从内存取数据的等待时间）与计算延迟的关系是什么？

#### 项目经历

6. 介绍参与的开源项目。

### 第二轮

7. 主要沟通实习工作内容与安排。
