---
title: "AI Infra 综合面经题库 (3)"
description: "AI Infra 面试真题，涵盖推理优化、训练优化、算子优化、高性能计算等方向"
pubDate: 2026-04-17
company: "综合"
tier: "综合"
interviewType: "未知"
order: 5
tags: ["推理优化", "训练优化", "算子优化", "高性能计算"]
---

## 基础知识

1. CUDA Global Memory（所有线程都能访问的全局显存）与 Shared Memory（同一线程块共享的片上高速内存）在访存（数据在内存与计算单元之间的搬运）时分别需要关注哪些问题？
2. 已知训练所需的 Token（模型切分文本后的最小处理单位）总量，如何估算模型完成训练的总耗时？
3. Prefill（把整段输入一次性并行算完的阶段）阶段与 Decode（逐个 token 依次生成输出的阶段）阶段各有哪些主流优化技术？
4. Two-batch overlap（把两个批次的计算与通信错开重叠执行）的含义是什么？在哪些场景下 Two-batch overlap 反而会成为负优化？
5. Megatron-LM 中的通信优化是如何实现的？
6. 多机 PD 分离会引入 KV Cache（把已算过的 Key/Value 缓存下来避免重算）传输开销，为何仍有必要进行 PD 分离（把预填充 Prefill 和解码 Decode 拆到不同机器上执行）？
7. Muon 优化器（用矩阵正交化更新参数的新型优化器）与 AdamW 在 Pretrain（用海量数据从零训练）和 Post-train（预训练之后的微调与对齐）阶段为何不能混合使用？
8. 如何看待跨 SM（GPU 上能独立调度线程块的核心计算单元）的 PD 分离与 AF 分离方案？
9. DeepSeek-V3 有哪些关键优化点？
10. DeepSeek-DSA、NSA 与 MoBA 之间的区别是什么？
11. NCCL（NVIDIA 多卡集合通信库）中包含哪些通信原语（通信库提供的基本数据交换操作）？执行一次 All-Reduce（各卡数据汇总后发回每张卡的通信操作）参数更新需要几次通信？
12. 在小数据量场景下使用 NVSHMEM（让 GPU 直接读写彼此显存的跨卡共享内存库），让每个 GPU 直接读取其他 GPU 的数据并在本地进行 Reduce，相比 Ring All-Reduce（按环状顺序分段传递再逐步汇总的经典 All-Reduce 算法）有何优势？
13. 训练超长序列时应如何设计并行策略？
14. 将 Ampere 架构上的算子迁移适配到 Hopper 架构时，哪些方面需要进行升级改造？
