---
title: "字节跳动 AI Infra 实习 一面 (1)"
description: "字节跳动 AI Infra 实习一面面试真题，涵盖算子优化等方向"
pubDate: 2026-04-17
company: "字节跳动"
tier: "T0"
interviewType: "实习"
round: "一面"
order: 1047
tags: ["算子优化"]
---

## 算子优化

1. 是否有 kernel（GPU 上并行执行的函数）级别的优化经验？例如使用 CUTE DSL（NVIDIA 用 C++ 模板写 GPU 算子的库）或手写 CUDA 实现算子融合（把多个算子合成一个 kernel 一次算完），请具体介绍。
2. 进行 kernel fusion 时，通常倾向于采用哪种实现方式？
3. 是否遇到过 fusion 后性能反而下降的情况？原因是什么？
4. Hopper 架构（NVIDIA H100 这一代架构）中 warp specialization（让同一 block 里不同 warp 分别干加载、计算等活）的机制是什么？底层如何实现？
5. 如果去掉 warp specialization，仅保留 tiling（把大块数据切成小块分块计算）和 shared memory（GPU 每个 block 内线程共享的片上高速内存）优化，性能损失主要体现在哪些方面？

## 推理优化

6. 在 MoE 模型（混合专家模型，每个 token 只走部分专家子网络；如 RL（强化学习）场景中）的推理优化方面是否有实践经验？
7. 如何判断 MoE 模型确实学到了专家分工，而非仅仅将 dense 模型（每个 token 都过全部参数的普通模型）拆分？
8. 在 RL + MoE 训练中，是否遇到过 reward（奖励信号）导致 routing（决定每个 token 交给哪些专家的路由）退化的情况（即所有请求集中到少数 expert（专家子网络））？如何处理？

## 项目经历

9. 请介绍你的项目经历。
10. 请介绍你的实习经历，包括上线运行的推理服务做过哪些优化。
11. 是否尝试过使用 Agent（能自主规划并调用工具的 AI 智能体）生成 CUDA kernel？具体方案是什么？
