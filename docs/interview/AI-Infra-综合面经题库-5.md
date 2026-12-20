---
title: "AI Infra 综合面经题库 (5)"
description: "AI Infra 面试真题，涵盖训练优化、高性能计算等方向"
pubDate: 2026-04-17
company: "综合"
tier: "综合"
interviewType: "未知"
order: 7
tags: ["训练优化", "高性能计算"]
---

## 项目经历

1. 项目深入考察

## 基础知识

2. 请解释 Python 全局解释器锁（GIL，让同一时刻只有一个线程执行 Python 字节码的锁）的作用及其对多线程的影响
3. Python 中不同进程之间有哪些 IPC（Inter-Process Communication，进程间交换数据的方式）？
4. All-Reduce（各卡数据汇总后发回每张卡的通信操作）的通信开销如何计算？请给出具体推导过程
5. tensor.view 与 tensor.contiguous 的区别与联系是什么？
6. 张量并行（把大矩阵按行或按列切给多张卡分担计算）中先按列切分与先按行切分有何区别？

## 编程题

7. 实现数值的整数次幂运算
8. 实现 Graph Fusion（计算图融合，把图中相邻算子合并成一个以减少读写开销）算法
