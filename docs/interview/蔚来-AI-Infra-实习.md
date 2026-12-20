---
title: "蔚来 AI Infra 实习"
description: "蔚来 AI Infra 实习面试真题，涵盖算子优化等方向"
pubDate: 2026-04-17
company: "蔚来"
tier: "T4"
interviewType: "实习"
order: 5007
tags: ["算子优化"]
---

### 项目经历

1. 项目经验讨论

### 算子优化

2. 共享内存（GPU 块内线程共享的片上高速内存）Bank Conflict（多个线程同时访问同一存储体的不同地址而被迫排队）的产生原因与解决方案
3. 同一 Warp（GPU 上 32 个线程组成、同步执行的一小队）内不同线程的访存约束条件
4. 共享内存中的广播机制 (Broadcast，同一 warp 内多个线程读同一地址时只读一次并分发给所有人)

### C++ 基础

5. 四种类型转换（reinterpret_cast、static_cast、dynamic_cast、const_cast）的区别与适用场景
6. 父类指针转子类指针的安全性问题及内存布局约束

### 编程题

7. 01 背包问题与完全背包问题的实现与对比
