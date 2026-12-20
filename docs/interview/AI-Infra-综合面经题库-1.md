---
title: "AI Infra 综合面经题库 (1)"
description: "AI Infra 面试真题，涵盖推理优化、训练优化、算子优化、高性能计算等方向"
pubDate: 2026-04-17
company: "综合"
tier: "综合"
interviewType: "未知"
order: 3
tags: ["推理优化", "训练优化", "算子优化", "高性能计算"]
---

## 基础知识

1. Hopper 架构 TMA（Tensor Memory Accelerator，专门异步搬运大块数据的硬件单元）的优势是什么？其调用方式如何？数据传输是否需要经过 L1 缓存？
2. Flash Attention v2 中外层循环为何选择对 Q 进行遍历？Flash Decoding（把长序列切块并行解码以缩短长上下文推理时间的方法）的 combine kernel（把各分块结果合并起来的 GPU 小函数）耗时占比大约是多少？
3. 如何分析 MLA decode（用低秩矩阵压缩 KV 的注意力机制在解码阶段的表现）的计算访存比（每从内存读一字节能做多少计算的比值）？该比值与序列长度、batch size 是否存在关联？
4. Mooncake 中以 KV-Cache（把已算过的 Key/Value 缓存下来避免重算）为中心的 PD 分离（把预填充 Prefill 和解码 Decode 拆到不同机器上分别执行）方案的设计思路
5. DiT（Diffusion Transformer，用 Transformer 做图像生成的扩散模型）推理框架的设计与 LLM 推理框架有哪些异同？
6. 大语言模型的知识蒸馏（让小模型模仿大模型的输出，以更低成本获得相近能力）是否适合在预训练阶段进行？
7. Diffusion Model（扩散模型，从噪声逐步去噪生成样本的生成模型）的训练与推理步骤分别是什么？当推理 num_inference_steps 设为 40 时，为何训练的 timesteps 仍需设置为 1000？
8. 请介绍 dLLM（离散化大语言模型），它与自回归（AR，逐个 token 依次从前向后生成）模型有何本质区别？
9. torch.repeat 与 torch.expand 在功能和内存行为上有何差异？
10. torchrun（PyTorch 自带的分布式训练启动器）的启动参数有哪些？在 Linux 环境下如何批量终止包含 torchrun 的进程？

## CUDA 编程题

1. 实现支持 torch broadcast 语义的 4D tensor elementwise 乘法
2. 给定 A: (1, 256), B: (256, 128), C: (128, 256)，计算 (A * B) * C
3. Embedding Sparse Feature Pooling：A 为 100 万个离散 ID（范围 0~999），B 为 100 万个 float，计算长度为 1000 的数组 C，其中 C[i] = sum of B[j] for all j where A[j] = i

## PyTorch 编程题

1. 实现 LoRA（冻结原权重、只训练一对低秩小矩阵的微调方法）Adapter

## 算法题

1. 实现内存池（预先申请一大块内存、自己内部分配复用；需支持类似 new Foo[] / delete[] 的功能）
2. C++ 中如何比较两个 float 是否相等？
3. 实现 LRU 缓存（最久未使用的数据先被淘汰的缓存）
4. 岛屿数量问题
5. 二叉树的层序遍历
6. 计算 Hamming Weight（二进制数中 1 的个数）
7. K-Coverage Intervals 问题
