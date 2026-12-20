---
title: "AI Infra 综合面经题库 (6)"
description: "AI Infra 面试真题，涵盖推理优化、训练优化、算子优化等方向"
pubDate: 2026-04-17
company: "综合"
tier: "综合"
interviewType: "未知"
order: 8
tags: ["推理优化", "训练优化", "算子优化"]
---

## CUDA 基础知识

1. CUDA Graph（把一串 GPU 内核调用录成图后一键重放、减少启动开销的机制）的作用与原理，kernel launch（从 CPU 发起一次 GPU 内核执行）的完整流程
2. 如何确定合适的 blockSize 与 gridSize？
3. 什么是 default stream（未显式指定时默认使用的 CUDA 执行队列）？它存在哪些潜在问题？
4. Shared Memory（同一线程块内共享的片上高速内存）的 bank conflict（多个线程同时访问同一存储体而被迫排队）产生原因及解决方法
5. threadfence（保证内存写入顺序、让其他线程看到最新值的栅栏操作）的作用是什么？
6. 如何调试 CUDA kernel（在 GPU 上并行执行的小函数）？
7. Unified Memory（CPU 与 GPU 共享同一地址空间、按需自动迁移数据的内存）与 Zero-Copy Memory（GPU 直接访问主机锁页内存、免去拷贝）的区别
8. CUDA 中排序算法如何实现？
9. sin 函数在 GPU 的哪个硬件单元上执行？该单元还支持哪些运算？
10. Volta 架构的特性，ITS（Independent Thread Scheduling，每个线程都能独立暂停和调度的机制）的概念
11. 在 3090 上单个 block 可使用的 Shared Memory 最大容量是多少？
12. PTX（NVIDIA 的虚拟指令集，介于 CUDA 源码与机器码之间）与 SASS（GPU 真正执行的汇编机器码）的区别是什么？
13. GPU 标称的 xx TFLOPS（每秒万亿次浮点运算）性能指标是如何计算的？

## C++ 基础知识

14. C++ 虚函数的实现机制，单继承、多继承、虚继承下的内存布局
15. 四种类型转换（static_cast / dynamic_cast / const_cast / reinterpret_cast）的用法与区别
16. 三种智能指针（unique_ptr / shared_ptr / weak_ptr）的适用场景
17. 函数模板的声明与定义能否分离到不同文件？
18. CRTP（Curiously Recurring Template Pattern，子类把自己作为模板参数传给基类以实现静态多态）实现静态多态的原理
19. vector 的扩容机制，resize 与 reserve 的区别
20. 单例模式的实现方式

## CUDA 编程题

1. Reduction 归约求和
2. Softmax 实现
3. 矩阵转置（Matrix Transpose）
4. 平均池化（Avg Pooling）
5. 计算两组 BBox（目标检测框）的 IoU（预测框与真实框的重叠面积占比）

## C++ 编程题

1. NMS（非极大值抑制，去掉重叠冗余检测框的后处理）
2. Conv2D 卷积实现
3. 双线性插值
4. LayerNorm 实现
5. 单例模式实现
