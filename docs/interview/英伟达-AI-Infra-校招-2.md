---
title: "英伟达 AI Infra 校招 (2)"
description: "英伟达 AI Infra 校招面试真题，涵盖算子优化等方向"
pubDate: 2026-04-17
company: "英伟达"
tier: "T3"
interviewType: "校招"
order: 4020
tags: ["算子优化"]
---

### 基础知识

1. SIMT（Single Instruction, Multiple Threads，一条指令同时驱动许多线程做同样的运算）的含义与工作原理。
2. Occupancy（GPU 上实际驻留运行的线程占硬件上限的比例）受哪些因素影响？如何进行调控？
3. Bank Conflict（共享内存里多个线程同时访同一存储体的不同地址而被迫排队）的粒度是多少？
4. GEMM（通用矩阵乘法）分块大小的选择受哪些因素制约？
5. 使用 float4（一次读写 4 个 float、共 16 字节的向量类型）读写全局内存（GPU 的主显存，所有线程都能访问）为何能提升性能？
6. 一个 Block（CUDA 中一组协作执行的线程）是否可能被调度到不同的 SM（流多处理器，GPU 上执行线程块的计算单元）上执行？
7. 主流 GPU 型号的 Cache（高速缓存，存最近用过的数据以减少显存访问）容量分别是多少？
8. Warp Divergence（同一 warp 内线程走不同分支只能分先后串行；warp 指 GPU 上 32 个一组的同步线程）对性能的具体影响。
9. NVIDIA GPU 中指令级并行（ILP，一条线程里互不依赖的指令重叠执行）的实现方式。

### 编程题

10. 实现 CUDA 矩阵转置。
11. 实现向量外积运算。
