# PyTorch 框架快速入门

PyTorch 是当前大模型训练与推理的事实标准框架。本文面向 AI Infra 工程师，讲清楚六件事：数据怎么表示、梯度怎么来、模型怎么组织、训练怎么跑、怎么用低精度提速、怎么用 profiler（记录程序各部分耗时的性能分析工具）找到瓶颈。

**全文主线**：Tensor 装数据 → autograd（自动求导引擎，自动帮你算梯度）算梯度 → Module 管参数 → 循环反复更新 → 低精度提速 → profiler 定位瓶颈。这条线走通了，再去看 DeepSpeed、Megatron 的源码，只是在每一步上多了多卡和通信。

| 章节 | 解决的问题 |
| :--- | :--- |
| 1 Tensor | 数据怎么表示，形状、设备、精度怎么选 |
| 2 autograd | 梯度为什么不用手算 |
| 3 nn.Module | 模型怎么组织，参数怎么管 |
| 4 训练循环 | 一条数据怎么变成一次参数更新 |
| 5 GPU 训练 | 混合精度省在哪，显存怎么看 |
| 6 profiler | 慢在哪里，怎么用数据证明 |

---

## 1. Tensor：形状、设备、精度

模型参数、输入数据、中间结果，在 PyTorch 里全都是 Tensor。Tensor 就是一个多维数组，可以看作 NumPy `ndarray` 的 GPU 加速版，并且能参与自动微分。

这一章只解决一件事：**数据怎么表示**。形状、设备、精度三个维度定了，后面谈计算才有共同语言。

### 1.1 创建：能在建的时候定好的，别建完再改

**结论**：建张量这件事，一半是要顺手做对的细节（`from_numpy` 不拷贝、`*_like` 沿用属性、创建时带上 `device` 和 `dtype`），一半是容易踩的坑（`empty` 不初始化、整型不能求梯度）。

```python
# 目的：演示 Tensor 的常见创建方式（列表/全零/全一/随机/序列/仿形/NumPy 转换）
# 预期结果：得到各自形状与取值的 Tensor；from_numpy 与原 NumPy 数组共享内存，改写会互相可见
import torch
import numpy as np

a = torch.tensor([1.0, 2.0, 3.0])          # 从 Python 列表创建，dtype 由元素推断为 float32
zeros = torch.zeros(3, 4)                    # 3x4 全零矩阵
ones = torch.ones(2, 3, 4)                   # 2x3x4 全一张量
rand_normal = torch.randn(3, 4)              # 标准正态分布
seq = torch.arange(0, 10, 2)                 # tensor([0, 2, 4, 6, 8])，dtype 为 int64

x = torch.randn(3, 4)
y = torch.zeros_like(x)                      # 和 x 形状、dtype、device 都一样的全零 Tensor

t = torch.from_numpy(np.array([1.0, 2.0]))   # 从 NumPy 转换（共享内存，零拷贝）
```

这三条展开说：

- `from_numpy` **不做拷贝**，和原数组指向同一块内存，改一边另一边跟着变。想断开就用 `torch.tensor(arr)`。
- `*_like(x)` 沿用 x 的 shape、dtype、device 三件套，写代码时比重复传参数安全。
- 建张量时直接带 `device=`、`dtype=`，比建完再 `.to()` 少一次分配和拷贝——大张量上这是实打实的开销。

另外两个坑和“创建”直接相关：

- `torch.empty()` 只分配、不初始化，是所有创建方式里最快的，但内容是内存里的残留值。它适合“马上会被整块覆盖”的场景（比如 `out=` 参数），拿来当参数初始化会读到随机数——早期训练 loss 直接 NaN，常是这里出的问题。
- `torch.tensor([1, 2])` 的 dtype 是 `int64`，**整型张量不能求梯度**，`requires_grad=True` 会报 `Only Tensors of floating point and complex dtype can require gradients`。`torch.tensor([1.0])` 才是 fp32。

### 1.2 形状：真正决定顺序的是 stride

**先建立直觉**：Tensor 在内存里始终是一条一维的连续数组，`shape` 只是“怎么切它”的说法。真正决定怎么读的是 **stride**——沿着某一维走一步，在内存里跳过几个元素。`(3, 4)` 的张量 stride 是 `(4, 1)`：换一行跳 4 个元素，换一列跳 1 个。

理解了这一点，下面几个形状操作的差别就自然清楚了：

```python
# 目的：演示形状变换（view/reshape/permute/squeeze/unsqueeze）及其对 stride 的影响
# 预期结果：打印出 squeeze/unsqueeze 后的形状；permute 只重排 stride 不搬数据，之后若要 view 需先 contiguous()
import torch

x = torch.arange(12)             # 一维，12 个元素
a = x.view(3, 4)                 # 变成 3x4（要求内存连续，否则报错）
b = x.reshape(3, 4)              # 和 view 类似，但内存不连续时也能用（必要时自动拷贝）
c = x.view(-1, 4)                # -1 自动推断为 3

# permute：交换维度，Transformer 中常用（只改 stride，不拷贝数据）
t = torch.randn(2, 8, 12, 64)              # (batch, seq_len, heads, dim)
t_permuted = t.permute(0, 2, 1, 3)         # (batch, heads, seq_len, dim)

# squeeze/unsqueeze：去掉或插入大小为 1 的维度
e = torch.randn(1, 3, 1, 4)
print(e.squeeze().shape)                    # torch.Size([3, 4]) ← 两个 1 维都被删了
print(e.squeeze(0).shape)                   # torch.Size([3, 1, 4]) ← 只压第 0 维，可控
f = torch.randn(3, 4)
print(f.unsqueeze(0).shape)                 # torch.Size([1, 3, 4])
```

拿上面那个 `(2, 8, 12, 64)` 直接验：原始 stride 是 `(6144, 768, 64, 1)`，`permute(0, 2, 1, 3)` 之后变成 `(6144, 64, 768, 1)`——一个字节都没动，只是 stride 换了顺序。两个数字都能用 `t.stride()` 当场打出来核对。

麻烦正是从这里来的：“按内存顺序读”这个前提被破坏了，`view` 于是失败——它要求新形状能由原 stride 直接重新解释出来，做不到就抛 `view size is not compatible with input tensor's size and stride`。`contiguous()` 会按当前逻辑顺序重新分配、拷贝一份连续的，之后才能 view；`reshape` 则是“能 view 就 view，不能就拷”——元素数能对上就一定成功（对不上会报 `shape is invalid for input of size N`），代价是可能悄悄多了一次显存读写。

四个操作放一起对照，取舍就清楚了：

| 操作 | 搬不搬数据 | 什么时候用 | 坑 |
| :--- | :--- | :--- | :--- |
| `view` | 不搬 | 内存连续时改形状 | 不连续直接报错 |
| `reshape` | 必要时搬 | 不确定是否连续 | 可能静默复制，显存峰值升高 |
| `permute` / `transpose` | 不搬（只改 stride） | 交换维度顺序 | 之后要 `contiguous()` 才能 view |
| `squeeze(dim)` | 不搬 | 去掉长度为 1 的维 | 不带 `dim` 会删掉所有 1 维，batch=1 时 batch 维也没了 |
| `unsqueeze(dim)` | 不搬 | 插一个长度为 1 的维 | 位置写错会插到错误的维度上 |

典型场景是注意力里的 `(B, S, H, D) → (B, H, S, D)`：permute 换过去算完，再 permute 回来；如果中间要 view 成 `(B, S, H*D)`，就得先 `contiguous()`。

### 1.3 设备：跨设备搬运比想象中贵

**结论**：`.to('cuda')` 是一次真实的跨设备拷贝，比卡内访问慢一到两个数量级；所以**要搬就一次搬完**，别在循环里反复搬。

```python
# 目的：演示 CPU 与 GPU 之间搬运张量，以及直接在目标设备上创建
# 预期结果：torch.cuda.is_available() 返回 GPU 是否可用；.to('cuda') 触发一次真实的跨设备拷贝（走 PCIe）
import torch

print(torch.cuda.is_available())            # GPU 是否可用

x = torch.randn(3, 4)
x_gpu = x.to('cuda')                        # CPU → GPU（推荐写法）
x_gpu = x.cuda()                             # 等价简写
x_cpu = x_gpu.cpu()                          # GPU → CPU

# 直接在 GPU 上创建（避免多余的搬运）
x_gpu = torch.randn(3, 4, device='cuda')
```

`.to('cuda')` 是一次真实的跨设备拷贝，走 PCIe（主板上的通用扩展总线）：PCIe 3.0 x16 单向理论约 16 GB/s，4.0 x16 约 32 GB/s，5.0 x16 约 64 GB/s。而卡内 HBM（显卡上的高带宽显存）是 TB/s 量级（A100 80GB 约 2 TB/s，H100 SXM 约 3.35 TB/s），差两个数量级。所以同一个张量来回搬几次，代价可能超过你省下的那点计算。

实践上统一用 `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')` 管理——代码只有一处要改，就能整体切回 CPU 调试。

### 1.4 精度：差别只在指数位和尾数位

**结论**：三种精度的差别只在**指数位和尾数位怎么分配**——指数决定能表示多大的范围，尾数决定能表示多精细。记住这一句，后面的溢出问题就不用背。

```python
# 目的：演示 fp32/bf16/fp16 的创建与类型转换，理解每元素字节数与显存占用的关系
# 预期结果：同样 1000x1000 张量，fp32 占 4 字节/元素，bf16/fp16 占 2 字节/元素，显存约为一半
x_fp32 = torch.randn(1000, 1000, dtype=torch.float32)   # 4 bytes/element → 3906 KB
x_bf16 = torch.randn(1000, 1000, dtype=torch.bfloat16)  # 2 bytes/element → 1953 KB

x_half = x_fp32.half()                   # 转 fp16（指数位少，范围小）
x_bf16 = x_fp32.to(torch.bfloat16)       # 转 bf16（保留 fp32 的指数范围）
```

| dtype | 符号 / 指数 / 尾数 | 最大正规数 | 最小正规数 | 典型用途 |
| :--- | :--- | :--- | :--- | :--- |
| fp32 | 1 / 8 / 23 | ~3.4e38 | ~1.2e-38 | 默认精度、优化器状态、主权重 |
| fp16 | 1 / 5 / 10 | 65504 | ~6.1e-5 | 混合精度（需缩放）、推理 |
| bf16 | 1 / 8 / 7 | ~3.4e38 | ~1.2e-38 | 混合精度（推荐，Ampere+） |

三者都是浮点数，区别全在这几位怎么分配：**指数位决定能表示多大、多小的数（范围），尾数位决定能表示多精细（精度）**。

- fp16 把指数从左 8 位砍到 5 位，范围从 1e38 缩到 6e4——这就是它在训练中会溢出的根源。
- bf16 保留 8 位指数、只砍尾数，范围与 fp32 一致，代价是精度变粗（机器精度从 1.2e-7 掉到 7.8e-3，但配合 fp32 主权重足够用）。

显存速算就是 `参数量 × 每参数字节`：7B × 4 B ≈ 28 GB（fp32）、7B × 2 B ≈ 14 GB（bf16）。训练时还要再加梯度（同权重）和优化器状态（Adam 是权重的 2 倍），四项加起来才是真实占用。

到这里，“数据长什么样”就定了。但这些数字要怎么参与学习、参数凭什么自己往对的方向动？这就是下一章的事。

---


## 2. autograd：PyTorch 是怎么自动算梯度的？

训练一个模型，通常分三步：**先算损失，再算损失对参数的梯度，最后用梯度更新参数**。`autograd` 负责第二步。它不替你决定参数怎么更新，而是回答一个问题：**如果某个参数变动一点，损失会怎么变？**

我们从一个只有两步运算的例子开始，把前向计算和反向传播接起来看。

### 2.1 从一个例子看懂计算图和反向传播

```python
# 目的：搭建最小计算图 y = x * 3、loss = sum(y)，观察前向结果与自动求导所需的图结构
# 预期结果：y 为 tensor([6., 9.])，loss 为 tensor(15., grad_fn=<SumBackward0>)；x 因 requires_grad=True 成为叶子节点
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)  # 叶子张量，开启梯度追踪
y = x * 3                                          # 非叶子节点，记录 MulBackward0
loss = y.sum()                                     # 归约为标量，记录 SumBackward0，可直接 backward
```

**前向计算**从 `x` 出发，先乘以 3 得到 `[6., 9.]`，再求和得到 `15.`。因为 `x` 设置了 `requires_grad=True`，PyTorch 在算出结果的同时，也记录了这些结果是通过什么运算得到的：

```text
x = [2, 3]  ──乘以 3──▶  y = [6, 9]  ──求和──▶  loss = 15
```

这条依赖关系就是这里的**计算图**。它是运行代码时建出来的：如果代码里有 `if/else`，本次前向执行了哪个分支，图里就记录哪个分支实际做过的运算。这就是**动态建图**。

**反向传播**则从 `loss` 出发，沿着这条路径倒着问：

1. **先过求和。** `loss` 是 `y` 的两个元素之和。`y` 的任意一个元素增加一点，`loss` 就增加同样多，所以传给 `y` 两个元素的梯度都是 1。
2. **再过乘法。** `x` 的任意一个元素增加一点，对应的 `y` 元素就增加三倍。因此，从 `y` 传回来的梯度还要乘以 3，最终 `x` 两个元素的梯度都是 3。

第二步把「`x` 对 `y` 的影响」和「`y` 对 `loss` 的影响」乘起来，这就是**链式法则**。我们刚才分两步想明白的事，PyTorch 用一行代码就能完成：

```python
# 目的：对上面的例子执行反向传播，验证链式法则的结果
# 预期结果：x.grad 为 tensor([3., 3.])（loss 对 x 每个元素的偏导都是 3）；backward 只写梯度，不修改 x 本身
loss.backward()
print(x.grad)  # tensor([3., 3.])
```

注意，`backward()` **只计算并累加梯度，不修改 `x`**。在训练循环里，真正更新参数的是 `optimizer.step()`。

### 2.2 梯度明明经过了 `y`，为什么只在 `x.grad` 里看得到？

这里要区分两件事：**反传时计算过梯度**，不等于**反传后把梯度保存在 `.grad` 里**。

- `x` 是我们直接创建的，不是由图里的其他张量算出来的，所以它是**叶子张量**。因为它还设置了 `requires_grad=True`，反传后梯度默认累加到 `x.grad`。
- `y` 和 `loss` 是运算结果，属于**非叶子张量**。PyTorch 会使用中间梯度继续向前传，但默认不把它们留在 `.grad` 中。如果你想检查 `y` 的梯度，在反传前调用 `y.retain_grad()`；反传后，`y.grad` 就是 `tensor([1., 1.])`。

如果想检查的是「这个值怎么来的」，而不是「梯度是多少」，看的是 `grad_fn`：

```python
# 目的：区分叶子张量与非叶子张量，并通过 grad_fn 查看运算来源
# 预期结果：x.is_leaf=True，y/loss.is_leaf=False；y.grad_fn 指向 MulBackward0，loss.grad_fn 指向 SumBackward0
print(x.is_leaf)   # True
print(y.is_leaf)   # False
print(y.grad_fn)   # <MulBackward0 ...>：y 来自乘法
print(loss.grad_fn)  # <SumBackward0 ...>：loss 来自求和
```

`grad_fn` 指向生成该张量的反向运算节点；沿着 `loss.grad_fn.next_functions`，还能找到上游的乘法节点。简单记：**`grad_fn` 帮你看运算从哪来，`.grad` 帮你看保存下来的梯度。**

### 2.3 `backward()` 为什么有时需要传参数？

上面的 `loss` 只有一个数。反传从「`loss` 对自身的导数是 1」出发，所以直接写 `loss.backward()` 就行。

但如果跳过 `.sum()`，直接对 `y = x * 3` 调用 `y.backward()`，情况就不同了：`y` 有两个元素，PyTorch 不知道你是想让它们**等权相加**，还是想让其中某个元素的影响更大。你可以显式给出每个输出元素的上游梯度：

```python
# 目的：演示非标量输出调用 backward 时，用 gradient 参数显式指定上游梯度
# 预期结果：等价于对 loss = y[0] + 0.5*y[1] 求导，x.grad 为 tensor([3.0000, 1.5000])
x = torch.tensor([2.0, 3.0], requires_grad=True)
y = x * 3

y.backward(gradient=torch.tensor([1.0, 0.5]))  # 每个输出元素的上游权重
print(x.grad)  # tensor([3.0000, 1.5000])
```

在这个例子里，这等价于先写出标量目标 `loss = y[0] + 0.5 * y[1]`，再调用 `loss.backward()`。同理，传入 `torch.ones_like(y)` 就等价于对 `y.sum()` 反传。

还有两个容易混淆的操作：

- **想用同一次前向的结果再反传一次**：第一次反传后，PyTorch 默认会释放许多反传所需的中间数据，以节省内存。确实需要复用同一张图时，可以在第一次反传时传入 `retain_graph=True`；一般训练则是重新做一次前向，建一张新图。`retain_graph()` 不是这里的调用方式，`retain_graph=True` 是 `backward()` 的参数；它和保存中间张量梯度的 `retain_grad()` 不是一回事。
- **只想验证或推理，不打算求梯度**：用 `with torch.no_grad():` 包住前向计算，避免记录反传所需的信息。它和 `model.eval()` 分工不同：前者关闭梯度记录，后者切换 Dropout（训练时随机丢掉一部分神经元防过拟合）、BatchNorm（按一批数据把数值拉齐做归一化）等层的行为。验证时通常两者一起用。

### 2.4 为什么每次更新前要清理梯度？

每次调用 `backward()`，新梯度会**加到**已有的 `.grad` 上，而不是覆盖它。下面两次前向各自建图，但反传最终都写入同一个 `x.grad`：

```python
# 目的：验证 backward 的梯度是“累加”写入 .grad，而不是覆盖
# 预期结果：第一次反传后 x.grad=2，第二次后变为 5（2 + 3）；因此训练循环中每步需要 zero_grad
x = torch.tensor(1.0, requires_grad=True)

(x * 2).backward()
print(x.grad)  # tensor(2.)

(x * 3).backward()
print(x.grad)  # tensor(5.)，之前的 2 加上这次的 3
```

这也解释了普通训练循环里为什么有 `zero_grad()`：**如果这次更新只想用当前批次的梯度，就得先清掉上次留下的梯度。**

```python
# 目的：展示标准单步训练循环的四个动作及正确顺序：清零 → 前向/损失 → 反传 → 更新
# 预期结果：用当前批次的梯度更新一次参数；set_to_none=True 把 .grad 置为 None 而非写零，省一次显存写
for x_batch, y_batch in loader:
    optimizer.zero_grad(set_to_none=True)          # 每步开头清零，避免旧梯度叠加（放 step 之后同理）
    loss = criterion(model(x_batch), y_batch)      # 前向计算 + 计算标量损失
    loss.backward()                                # 反传，梯度累加到各参数的 .grad
    optimizer.step()                               # 读取 .grad 更新参数（必须在清零之前）
```

这里 `set_to_none=True` 会让参数的 `.grad` 变成 `None`，而不是把现有的梯度张量逐项写成零。下一次反传时，需要的梯度会重新写入。

### 2.5 梯度累积：分几次算梯度，只更新一次

**显存一次只能放 8 条样本，但你想攒够 32 条样本再更新参数。怎么办？分 4 次算梯度，中间不清零，也不更新；等 4 次都算完，再更新一次。**

为什么中间不能清零？因为 `backward()` 会把新梯度**加到** `.grad` 里。假设某个参数从 4 个小批次算出的梯度分别是 2、4、6、8：

- **每次都清零**：第 4 次反传后，`.grad` 只剩最后一批的梯度 8。
- **中间不清零**：第 4 次反传后，`.grad` 里有四批的贡献，合计 20。

但如果每个小批次的 loss 都是 **8 条样本的平均损失**，我们要的就是四批梯度的**平均值 5**，而不是总和 20。所以每次先把 loss 除以 4 再反传：`.grad` 依次累加 `0.5`、`1`、`1.5`、`2`，最后正好得到 `5`。

```python
# 目的：用梯度累积在有限显存下模拟大 batch——4 个 micro-batch（把大 batch 拆成的几个小批次）累积梯度后才更新一次参数
# 预期结果：loss 先除以 4 再反传，.grad 中累积的是 4 批梯度的平均，效果等价于一次用 4×8=32 条样本更新
# micro_batches 恰好包含 4 个小批次，每批 8 条样本
optimizer.zero_grad(set_to_none=True)  # 整组开始前，清一次

for x, y in micro_batches:
    loss = criterion(model(x), y)     # 当前 8 条样本的平均损失
    (loss / 4).backward()             # 除以累积步数后反传，梯度按批累加到 .grad（中间不清零）

optimizer.step()                      # 4 批都算完，只更新一次
```

**记住顺序：清零一次 → 反传四次 → 更新一次。** 如果每次反传后都调用 `step()`，那就是用 8 条样本更新了 4 次，不是用 32 条样本更新了 1 次。


### 2.6 手写梯度下降：看清每一步在改什么

不用 optimizer，纯手动看梯度如何把参数推向正确答案。目标是拟合 `y = 2x + 1`：

```python
# 目的：不借助 optimizer，手写线性回归 y = 2x + 1 的梯度下降，看清“前向→反传→更新→清零”的训练内核
# 预期结果：w、b 从 0 收敛到约 2.0 和 1.0（100 轮约 2.07/0.79，1000 轮约 2.00/0.99）
import torch

w = torch.tensor([0.0], requires_grad=True)   # 权重，叶子张量，反传后梯度写入 w.grad
b = torch.tensor([0.0], requires_grad=True)   # 偏置，同样是叶子张量
x_train = torch.tensor([1.0, 2.0, 3.0, 4.0])
y_train = torch.tensor([3.0, 5.0, 7.0, 9.0])

for epoch in range(100):
    loss = ((w * x_train + b - y_train) ** 2).mean()  # MSE（均方误差，预测与真实值之差的平方取平均）损失，标量，可直接 backward
    loss.backward()                                    # 计算 dloss/dw、dloss/db 并累加到 .grad
    with torch.no_grad():          # 改参数本身不该建图，否则会把更新也记进计算图
        w -= 0.01 * w.grad         # 学习率 0.01，沿负梯度方向更新参数
        b -= 0.01 * b.grad
    w.grad.zero_()                 # 手动清零梯度，防止下一轮累加
    b.grad.zero_()

print(f"学到的模型: y = {w.item():.2f}x + {b.item():.2f}")
```

**实测**：100 轮只到 `w = 2.07、b = 0.79`，还在往 2 和 1 收敛的路上；跑到 1000 轮是 `2.00、0.99`。想快一点可以把学习率提到 0.02。

这段代码就是训练循环的全部内核：算损失 → 反传 → 按梯度改参数 → 清零。第 4 章做的只是把它包装成 batch、加上数据加载和调度。

---

## 3. nn.Module：模型怎么组织

真实模型有几百层、上亿参数。`nn.Module` 解决的就是“参数太多，怎么打包、怎么找、怎么存”的问题。

### 3.1 定义模型：三个约定缺一不可

**结论**：三个约定缺一不可——先调 `super().__init__()`、子模块挂成属性、用 `model(x)` 而不是 `model.forward(x)`。

```python
# 目的：用 nn.Module 定义两层全连接模型，演示三个约定：super().__init__()、子模块挂属性、用 model(x) 调用
# 预期结果：输出形状 torch.Size([32, 10])；子模块被自动登记，可被 .parameters()/.to() 递归管理
import torch
import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()               # 必须先调用：父类在此建立参数/子模块注册表
        self.linear1 = nn.Linear(input_dim, hidden_dim)  # 赋值即自动登记进 _modules
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # 前向：Linear(784→256) → ReLU → Linear(256→10)
        return self.linear2(self.relu(self.linear1(x)))

model = SimpleModel(784, 256, 10)
output = model(torch.randn(32, 784))    # 用 model(x)，不要直接调用 forward（会绕过 forward hook）
print(output.shape)                       # torch.Size([32, 10])
```

三个约定，都不是风格问题：

- **必须先 `super().__init__()`**。父类构造函数里建了 `_parameters`、`_modules`、`_buffers` 三个字典，子模块和参数的登记全靠它们（类型都是 `dict`，Python 3.7 起字典本身保插入顺序）。不调用的后果是下一步 `self.linear1 = ...` 直接报 `AttributeError: cannot assign module before Module.__init__() call`。
- **子模块用属性挂**。`nn.Module` 重写了 `__setattr__`，赋值时自动登记进 `_modules`，于是 `.to()`、`.parameters()`、`state_dict()` 才能递归找到它。塞进普通 `list` 不触发登记，要用 `nn.ModuleList`。
- **用 `model(x)` 而不是 `model.forward(x)`**。`__call__` 会先跑 forward hook（挂在前向调用上自动执行的钩子函数）——profile、梯度裁剪、量化观测都挂在这上面，直接调 forward 就全绕过了。

### 3.2 参数管理：三个入口，各管一段

**结论**：三个入口分工明确：`parameters()` 交给优化器、`named_parameters()` 用于筛选和打印、`state_dict()` 用来存盘。

```python
# 目的：演示 nn.Module 的三个参数管理入口：named_parameters / parameters / state_dict
# 预期结果：打印 weight [5, 10] 与 bias [5]，参数量 55；state_dict 键为 ['weight', 'bias']
model = nn.Linear(10, 5)
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}")   # weight: [5, 10], bias: [5]

total_params = sum(p.numel() for p in model.parameters())  # numel 统计每个参数的元素个数
print(f"参数量: {total_params}")       # 55

print(model.state_dict().keys())       # odict_keys(['weight', 'bias'])
```

| API | 返回什么 | 什么时候用 |
| :--- | :--- | :--- |
| `parameters()` | 递归产出所有 `nn.Parameter` | 交给 optimizer |
| `named_parameters()` | 带名字的参数迭代器 | 打印、分层设学习率、按名字筛选 |
| `state_dict()` | `名字 → 张量` 的扁平字典，含 buffer | 保存 / 加载权重 |

关键区别在 `state_dict()` 多出来的 **buffer**：它们不是参数、不参与梯度，但必须跟着模型走，典型是 BatchNorm 的 `running_mean`、`running_var`。这就是存档要用 `state_dict()` 而不是 `parameters()` 的原因——只存参数会把 BN 的统计量丢掉，加载后推理结果对不上。

这三个入口之外，还有两个操作常被混为一谈：`to(device)` 和 `train()` / `eval()`。前者是模块级搬运，一次带走全部参数和 buffer；后者只切换 `self.training` 这个标志——Dropout 从“随机置零”变成恒等，BatchNorm 从用 batch 统计量变成用 running 统计量。注意它**不关梯度**，省显存得靠 `no_grad()`。

### 3.3 常用层：读源码只需认识四个

**结论**：这四个层吃掉了模型绝大部分参数和算力，记住形状约定，读源码就不会卡在维度上。

```python
# 目的：认识大模型中最常用的四个基础层：Linear / Embedding / LayerNorm / Dropout
# 预期结果：创建各层并验证形状，如 Embedding 将 2 个 token id（词表里的编号）映射为 [2, 768] 的稠密向量
import torch
import torch.nn as nn

# nn.Linear：大模型中用最多的层（Attention Q/K/V 投影、FFN——前馈网络，Transformer 里的全连接子层）
linear = nn.Linear(512, 256)

# nn.Embedding：将 token id 映射为稠密向量（大模型第一层）
embedding = nn.Embedding(num_embeddings=50000, embedding_dim=768)
print(embedding(torch.tensor([0, 42])).shape)   # torch.Size([2, 768])

# nn.LayerNorm：Transformer 每个子层后都有，稳定训练（归一化最后一维）
layer_norm = nn.LayerNorm(768)

# nn.Dropout：训练时随机丢弃神经元，model.eval() 后自动关闭
dropout = nn.Dropout(p=0.1)
```

| 层 | 作用 | 在大模型里的位置 | 要记住的形状 |
| :--- | :--- | :--- | :--- |
| `nn.Linear(in, out)` | 矩阵乘 + 偏置 | Q/K/V 投影、FFN | 权重 `[out, in]`，等价于 `x @ W.T + b` |
| `nn.Embedding(V, d)` | id → 稠密向量 | 第一层 | 本质是查表，参数量 = V × d |
| `nn.LayerNorm(d)` | 归一化 | 每个子层之后 | 归一化最后一维，与 batch 大小无关 |
| `nn.Dropout(p)` | 随机置零 | 残差、FFN 内 | 由 `training` 标志控制 |

四个层里，`nn.Linear` 值得多说一句：它是算力主力。`[out, in]` 里的 `in` 就是 GEMM（通用矩阵乘法）的 K (相乘相加操作)、`out` 是 N，而 M 是这一层的 token 数（batch × 序列长度）。K 和 N 由模型结构定死，M 随 batch 变——推理时 batch 小，M 很小，就可能出现“矩阵很扁”，算力利用率上不去（访存受限）。做优化时先看这三个维度有没有对齐 Tensor Core（专门做矩阵乘法的硬件单元）的 tile（分块，一次处理的一小块矩阵，fp16 的 mma 指令宽度是 16×8×16，所以 M 对齐 16、N 对齐 8、K 对齐 16 比较理想）。

### 3.4 两层 MLP：参数量可以手算

**结论**：把层拼起来就是模型，参数量可以逐层手算——这个算法就是第 5 章估显存的起点。

```python
# 目的：组合两个 Linear + ReLU + Dropout 构建两层 MLP（多层感知机，多个全连接层堆起来的小神经网络），并手算参数量
# 预期结果：参数量 203,530（784×256+256 加上 256×10+10），输入 [64, 784] 输出 [64, 10]
class TwoLayerMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)   # 784 → 256
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)            # 训练时随机置零，eval 模式关闭
        self.fc2 = nn.Linear(hidden_dim, output_dim)  # 256 → 10

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))

model = TwoLayerMLP(784, 256, 10)
print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")  # 203,530
print(model(torch.randn(64, 784)).shape)  # torch.Size([64, 10])
```

参数量核对：`784×256 + 256 = 200,960`，`256×10 + 10 = 2,570`，合计 203,530。这个“逐层相加”的算法，就是第 5 章估显存的基础。

---

## 4. 训练循环：从一条数据到一次参数更新

模型定义好了，参数还是随机的。训练循环要做的就是：反复喂数据、算损失、按梯度改参数，直到损失降下来。

### 4.1 数据管道：两个角色，一条原则

**一句话**：数据管道只有一个目标——**别让 GPU 等数据**。判断写得好不好，看的就是这一条。

| 组件 | 职责 |
| :--- | :--- |
| `Dataset` | 定义“数据集里有什么”和“怎么取一条数据”（`__len__` / `__getitem__`） |
| `DataLoader` | 定义“怎么分 batch 喂给模型”（batching、shuffling、多进程加载） |

```python
# 目的：自定义 Dataset（描述有哪些数据、怎么取一条）并用 DataLoader 负责分 batch、打乱和多进程加载
# 预期结果：得到可迭代的 loader，每批 64 条样本（1000 条数据、drop_last=True 丢弃最后不足一批的 40 条）
import torch
from torch.utils.data import Dataset, DataLoader

class SimpleDataset(Dataset):
    def __init__(self, data, labels):
        self.data, self.labels = data, labels
    def __len__(self):
        return len(self.data)                    # 数据集总样本数
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]  # 按索引返回一条 (样本, 标签)

dataset = SimpleDataset(torch.randn(1000, 784), torch.randint(0, 10, (1000,)))
# num_workers=4 多进程预取防止 GPU 饥饿；pin_memory 锁页内存加速 H2D 拷贝；drop_last 丢弃不足一个 batch 的尾部
loader = DataLoader(dataset, batch_size=64, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)
```

两个参数决定 GPU 会不会饿着：

- **`num_workers` 是进程数**。每个 worker 独立按索引取数据、做 transform，主进程只负责把 batch 拼起来送上 GPU。worker 太少，GPU 排空队列后只能空转等下一条——这就是“数据加载瓶颈”。
- **`pin_memory=True` 让 batch 放进锁页内存**。普通内存页（页是·操作系统管理内存的最小单位，通常 4KB）可能被换出，GPU 不能直接对它做 DMA（直接内存访问），驱动得先拷到一块临时锁页缓冲（中转用）；锁页后这一步省掉，而且 H2D 拷贝（从主机（CPU 内存）拷到设备（GPU 显存））可以和计算重叠。

### 4.2 五个动作，顺序不能换

**结论**：五步的先后不是习惯问题——每一步都在消费上一步的产物，顺序错了要么报错，要么静默失效。

```
forward → loss → backward → optimizer.step() → optimizer.zero_grad()
```

逐行解释这五步为什么不能换：

| 步骤 | 作用 | 顺序为什么是这样 |
| :--- | :--- | :--- |
| `forward` | 算预测，同时往图里加节点 | 必须在 backward 之前 |
| `loss` | 算损失，图继续延伸 | 最后要能归约成标量 |
| `backward` | 沿图反传，梯度写进 `.grad` | 只能在 loss 之后；此时 `.grad` 必须是干净的，否则旧梯度会叠进来 |
| `optimizer.step()` | 读 `.grad` 更新参数 | 必须在清零**之前** |
| `optimizer.zero_grad()` | 清空 `.grad` | 放最后或放循环开头都行 |

这就是第 2.4 节“梯度累加”的直接后果：`step()` 读的是 `.grad`，所以清零只能发生在它之后（或下一个 step 的 backward 之前）。谁要是把 `zero_grad()` 写在 backward 和 step 中间，等于用全零梯度更新——参数一动不动，loss 纹丝不动，而且很难查。这不是猜测：把 SGD（最朴素的随机梯度下降优化器）的三步顺序改成 `backward → zero_grad → step` 跑 3 轮，权重变化量精确为 0.0；改回正确顺序，同样的代码权重正常更新。

另外三个容易漏的点：训练前 `model.train()`（否则 Dropout 不生效），验证前 `model.eval()` + `torch.no_grad()`（否则 BN 用 batch 统计量、显存按 batch 累积），日志别每步 `.item()`（设备搬运成本）。

### 4.3 学习率调度：前期敢走，后期敢停

**结论**：调度器只做一件事——让学习率随训练推进变小，前期敢走、后期敢停。

```python
# 目的：为优化器配置学习率调度器，让学习率随训练推进逐步衰减
# 预期结果：StepLR 每 10 个 epoch 把 lr 乘 0.1；CosineAnnealingLR 在 T_max=100 个 epoch 内按余弦曲线平滑降到接近 0
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
# 常用调度器（二选一）
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
# 每个 epoch 结束后调用 scheduler.step()（StepLR/Cosine 按 epoch 调用；OneCycle/warmup 按 step 调用）
```

`StepLR` 是每 10 个 epoch 把学习率乘 0.1，简单粗暴；`CosineAnnealingLR` 按余弦曲线从初始值平滑降到接近 0，是现在最常用的——前期大步走，后期小步收敛，不会像固定学习率那样在最优解附近震荡。

**调用频率必须和调度器的设计匹配**，放错不会报错，只是曲线不是你想要的：`StepLR`、`CosineAnnealingLR` 按 epoch 调（放 epoch 循环末尾）；`OneCycleLR` 和带 warmup 的 `LambdaLR` 按 step 调（放 `optimizer.step()` 之后）。

大模型还普遍在前面加几百到几千步 warmup——学习率从接近 0 线性升到设定值，避免一上来就用大步长把随机初始化的参数冲散。

### 4.4 Checkpoint：断点恢复要存全

**结论**：断点恢复要存的不只是权重，**优化器状态和训练进度一样不能少**。

```python
# 目的：演示完整 checkpoint 的保存与加载（模型权重 + 优化器状态 + 训练进度）
# 预期结果：生成 checkpoint.pt；恢复后权重、AdamW 动量与 epoch/loss 都能接着训练而不丢状态
# 保存（模型 + 优化器 + 训练进度，断点恢复需要全部保存）
torch.save({
    'epoch': epoch, 'model_state_dict': model.state_dict(),       # 模型权重与训练进度
    'optimizer_state_dict': optimizer.state_dict(), 'loss': avg_loss,  # 优化器动量状态与当前 loss
}, 'checkpoint.pt')

# 加载（PyTorch 2.6 起 weights_only 默认为 True，只放行张量、基础类型和字典；
# epoch、loss 是 int/float，不受影响；若存了 numpy 数组或自定义对象才需要关掉）
ckpt = torch.load('checkpoint.pt', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])          # 恢复模型参数
optimizer.load_state_dict(ckpt['optimizer_state_dict'])  # 恢复优化器状态（如 Adam 一/二阶动量）
```

**关于 `weights_only`**：2.6 之前默认 `False`，走完整 pickle（Python 的通用序列化格式，能把几乎任何对象存成字节流。加载时可以执行任意代码，所以不安全）；2.6 起默认 `True`，不许反序列化过程动态导入任何东西，增强安全性。上面这个 checkpoint 里只有张量、int、float、dict，全部在白名单内【允许导入的】——实测 `weights_only=True` 能正常加载。真会报 `UnpicklingError` 的是塞了 numpy 数组、`argparse.Namespace`、自定义配置类的存档，那时才需要显式传 `False`。

为什么必须存优化器：AdamW 的更新依赖一阶、二阶动量的滑动平均。只恢复权重，动量从 0 重新累积，【前几十步的更新幅度会明显偏离原来的轨迹】（Adam 的一阶矩还没收敛，二阶矩又偏小，等效步长被放大）。严格的断点恢复还要补调度器`scheduler.state_dict()` 和随机数状态（`torch.get_rng_state()`），否则数据顺序和 dropout 掩码都对不上。

更进一步，工程上还有个现实问题：checkpoint 的体积等于权重 + 梯度 + 优化器状态，7B 模型按 fp32 算就是 28 + 28 + 56 ≈ 112 GB，单次落盘能把 step 时间拉出一个尖刺。常见做法是【异步落盘】、只让 rank 0（分布式里的 0 号进程）写完再广播，或直接用 `torch.distributed.checkpoint` 分片保存。

### 4.5 完整脚本：MNIST 训练 + 验证 + 存档

把前面所有零件串起来，这是最小可用的训练骨架：

```python
# 目的：把 Dataset/DataLoader、模型、训练五步、验证、checkpoint 串成最小可用的训练脚本（MNIST 分类）
# 预期结果：运行后在 ./checkpoints 生成 last.pt（可续训）与 best_model.pt（最佳验证精度权重），并逐 epoch 打印 loss/acc
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------- 模型 ----------------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Sequential 按顺序串联各层：Flatten 把 [B,1,28,28] 展平为 [B,784]
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)


# ---------------- checkpoint ----------------
def save_checkpoint(path, epoch, model, optimizer, scheduler, best_acc):
    state = {
        "epoch": epoch,                                   # 已完成的 epoch(从 0 计)
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_acc": best_acc,
        "rng_cpu": torch.get_rng_state(),                 # 保存 RNG（随机数生成器）状态，续训时数据打乱/dropout 可复现
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = path + ".tmp"
    torch.save(state, tmp)            # 先写临时文件
    os.replace(tmp, path)          # 原子替换,避免写到一半崩溃损坏旧存档


def load_checkpoint(path, model, optimizer, scheduler):
    # checkpoint 加入 scheduler 和 RNG 状态: 续训时学习率和随机性才能对上
    # 先加载到 CPU:RNG 状态必须是 CPU 上的 ByteTensor;
    # optimizer.load_state_dict 会自动把状态搬到参数所在设备
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])            # 恢复权重
    optimizer.load_state_dict(ckpt["optimizer"])    # 恢复优化器动量
    scheduler.load_state_dict(ckpt["scheduler"])    # 恢复学习率进度
    torch.set_rng_state(ckpt["rng_cpu"])            # 恢复 CPU 随机数状态
    if ckpt["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["rng_cuda"])  # 恢复各 GPU 随机数状态
    return ckpt["epoch"] + 1, ckpt["best_acc"]   # 返回下一个起始 epoch


# ---------------- 评估 ----------------
@torch.no_grad()   # 验证阶段不建计算图，省显存也省时间
def evaluate(model, loader, criterion, device):
    model.eval()   # 关闭 Dropout、BN 改用 running 统计量
    loss_sum = torch.zeros((), device=device)   # 标量累加器放 GPU，避免每 batch 同步回 CPU
    correct = torch.zeros((), device=device)
    n = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += criterion(logits, labels) * labels.size(0)  # 按样本数加权还原总损失
        correct += (logits.argmax(1) == labels).sum()           # 统计预测正确的样本数
        n += labels.size(0)
    # 整个评估只同步一次
    return loss_sum.item() / n, correct.item() / n


# ---------------- 主流程 ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="checkpoint 路径")
    args = parser.parse_args()

    torch.manual_seed(args.seed)                   # 固定随机种子，保证实验可复现
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    os.makedirs(args.ckpt_dir, exist_ok=True)      # 确保 checkpoint 目录存在

    # 数据
    transform = transforms.Compose([
        transforms.ToTensor(),                     # PIL 图像 → [0,1] 范围的 Tensor
        transforms.Normalize((0.1307,), (0.3081,)),  # 用 MNIST 全局均值/标准差做标准化
    ])
    train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST("./data", train=False, download=True, transform=transform)

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=use_cuda,                         # 只有用 GPU 时才有意义（锁页内存加速 H2D）
        persistent_workers=args.workers > 0,         # 避免每个 epoch 重建 worker
    )
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)   # 训练集每 epoch 打乱
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)    # 验证集无需打乱

    # 模型 / 优化器 / 调度器
    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()              # 内部含 log_softmax，输入应为 raw logits（模型输出的未归一化原始分数）
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch, best_acc = 0, 0.0
    if args.resume:                                # 断点续训：恢复模型/优化器/调度器/RNG 状态
        start_epoch, best_acc = load_checkpoint(args.resume, model, optimizer, scheduler)
        print(f"Resumed from {args.resume}, start at epoch {start_epoch + 1}")

    # 训练
    for epoch in range(start_epoch, args.epochs):
        model.train()                              # 开启 Dropout 等训练行为
        loss_sum = torch.zeros((), device=device)    # 累加器放在 GPU 上
        seen = 0

        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            loss = criterion(model(images), labels)  # 前向 + 交叉熵损失
            loss.backward()                          # 反传，梯度写入 .grad
            optimizer.step()                         # 用当前梯度更新参数
            optimizer.zero_grad(set_to_none=True) #set_to_none: 少一次清零写显存操作

            bs = labels.size(0)
            loss_sum += loss.detach() * bs      # detach:不让计算图被累加操作一直挂着    # 按样本数加权,最后一个小 batch 也准确
            seen += bs

            if step % args.log_every == 0:           # 只在需要打印时才同步（.item 会触发同步）
                print(f"  [ep {epoch + 1}] step {step}/{len(train_loader)} "
                      f"loss {loss.item():.4f}")

        scheduler.step()                             # 每个 epoch 末尾推进学习率
        train_loss = loss_sum.item() / seen          # 每个 epoch 同步一次

        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        print(f"Epoch {epoch + 1}/{args.epochs} | lr {scheduler.get_last_lr()[0]:.2e} "
              f"| train loss {train_loss:.4f} | val loss {val_loss:.4f} "
              f"| val acc {val_acc * 100:.2f}%")

        # 保存:最新一份(用于续训)+ 最佳模型：前者用于续训,后者用于推理
        save_checkpoint(os.path.join(args.ckpt_dir, "last.pt"),
                        epoch, model, optimizer, scheduler, max(best_acc, val_acc))
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, "best_model.pt"))
            print(f"  ↳ new best: {best_acc * 100:.2f}%")


if __name__ == "__main__":   # num_workers>0 时,Windows/macOS 必须有这个保护
    main()
```

逐段对照前面的规则：`model.train()` 在最外层、`model.eval()` 在验证前；`zero_grad()` 跟在 `step()` 后面；验证包在 `no_grad()` 里；`total_loss` 累加的是 `.item()` 取出的 Python 数，不会把计算图留住。分布式训练时，这个循环的形状完全不变，只是多卡之间插入了梯度同步。

---

## 5. GPU 训练：精度与显存

第 4 章的代码在 CPU 上也能跑，但大模型的参数量和计算量必须靠 GPU。这一章讲两件事：怎么用低精度换速度，以及显存到底被什么吃掉。

### 5.1 设备对齐：模型和数据得在同一张卡上

**结论**：模型和数据必须在同一设备上。报错信息很直白，但真出问题时，漏搬的那个张量通常来自数据管道。

```python
# 目的：演示模型与输入数据放到同一设备后再做前向计算
# 预期结果：model(x) 正常返回 [32, 10]；若模型在 cuda 而数据在 cpu，会报 Expected all tensors to be on the same device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = nn.Linear(100, 10).to(device)   # 参数搬到目标设备
x = torch.randn(32, 100).to(device)     # 模型和数据必须在同一设备上
y = model(x)
```

模型在 cuda、数据还在 cpu 时，会报 `Expected all tensors to be on the same device`。用统一的 `device` 变量管理，比到处写 `.cuda()` 更稳，也便于同一份代码切回 CPU 调试。

### 5.2 混合精度：低精度算，高精度存

**核心思路**：前向和反向用低精度加速计算，参数更新用高精度保证不丢信息。类比：算草稿用铅笔（快），写定稿用钢笔（准）。

```python
# 目的：对比 bf16 与 fp16 两种混合精度训练写法，理解 autocast 与 GradScaler 的分工
# 预期结果：前向/反向以低精度加速，权重与参数更新保持 fp32；fp16 由 GradScaler 缩放梯度避免下溢
# BF16 混合精度（推荐，Ampere+ GPU，不需要 GradScaler）
for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):   # 按算子自动选择低精度或 fp32
        loss = nn.functional.cross_entropy(model(images), labels)
    loss.backward()        # 反向自动沿用 autocast 记录的策略
    optimizer.step()       # 以 fp32 主权重更新参数
    optimizer.zero_grad()

# FP16 混合精度（需要 GradScaler 防止梯度下溢）
scaler = torch.cuda.amp.GradScaler()          # 新版写法：torch.amp.GradScaler('cuda')
for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        loss = nn.functional.cross_entropy(model(images), labels)   # 前向在 fp16 下计算
    scaler.scale(loss).backward()   # 反传前把 loss 乘 scale，梯度整体放大避免下溢为 0
    scaler.step(optimizer)          # 内部先 unscale 回真实梯度再更新；遇 inf/nan 跳过并调低 scale
    scaler.update()                 # 根据本步是否溢出调整下一轮的 scale
    optimizer.zero_grad()
```

**`autocast` 到底做了什么**：它不是“把整个模型转成半精度”，而是【针对每个算子都注册了精度策略】——矩阵乘、卷积这类吃 Tensor Core 的走低精度；softmax、LayerNorm、loss 这类对数值敏感的强制留 fp32；其余的跟随输入。参数本身从不被改写，它只是每次 dispatch 时查表选一下。所以退出 `autocast` 块后，一切照旧。

顺带区分一个常被混用的写法：`model.half()` 是把权重整个换成 fp16，之后每一步计算都在 fp16 里跑，常见于推理；`autocast` 只在算子级别临时降精度，权重自始至终是 fp32。训练时用前者会掉精度甚至发散，这就是训练一律用 `autocast`、不用 `.half()` 的原因。

**为什么 fp16 要缩放**：fp16 的 5 位指数把最小正规数压在 6.1e-5，而反传时梯度常在 1e-8 量级——直接落进次正规区，甚至被冲成 0，参数就再也学不动了。`GradScaler` 干三件事：
1. 反传前把 loss 乘一个 scale（如 2^16），梯度整体上移 16 个二进制数量级，回到能表示的范围；
2. `step()` 前 unscale 除回去，保证更新用的是真实梯度；
3. 乘除之间若出现 inf/nan，说明这一步梯度本来就炸了，跳过更新并把 scale 调低，连续正常则调高。

**为什么 bf16 不用缩放**：bf16 保留了 8 位指数，最小正规数 1.2e-38，梯度再小也在范围内。它砍的是尾数（10 位 → 7 位），牺牲的是精度而非范围，所以不需要缩放。


### 5.3 显存观测：`allocated` 与 `reserved` 差在哪

**结论**：`allocated` 是张量真实占用，`reserved` 是缓存池 向 驱动要的总量——**两者差值就是碎片和空闲块**，OOM（显存不够用）时先分清是哪一种。

```python
# 目的：观测 GPU 显存分配情况（当前/峰值/汇总），并演示重置峰值统计以单独测量某段代码
# 预期结果：打印已分配与峰值显存（GB）及 memory_summary 分配池信息；reset 后运行目标代码可得到该段独立峰值
print(f"已分配: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")   # 张量实际占用
print(f"峰值:   {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
print(torch.cuda.memory_summary(abbreviated=True))   # 含 allocated / reserved 等分配池详情

torch.cuda.reset_peak_memory_stats()   # 只重置峰值计数器，不释放已占用的显存
# ... 运行目标代码 ...
print(f"峰值: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
```

PyTorch 释放张量时并不把显存还给驱动，而是留在池子里复用——所以 `reserved` 通常大于 `allocated`，两者差值就是碎片和空闲块。
OOM 时的排查顺序：先看 `reserved` 是否已经顶到卡的上限。顶到了是真不够——降 batch、上梯度累积、上 ZeRO；没顶到却报错，说明是碎片，`empty_cache()` 或者换分配策略。

最后把这笔账摊开。训练显存由四部分组成：权重（fp32 时 4 字节/参数）、梯度（与权重同字节数）、优化器状态（Adam 存两份 fp32 动量，等于权重的 2 倍字节）、激活值（与 batch × 序列长度成正比）。
前两项加起来只有参数量的 4 倍字节，规模是确定的；后两项里，**优化器状态是固定开销，激活值是可变的**。小 batch 时优化器状态占大头，当batch 和序列一放大，激活值很快就会成为瓶颈——所以显存不够时，先缩 batch 最有效。

### 5.4 混合精度到底省多少

**结论**：autocast 只压缩激活值，权重和优化器状态仍是 fp32，所以在下面的实验条件下省的是 30% 上下，不是 50%。

```python
# 目的：对比同一模型/批次在 FP32 与 BF16 autocast 下单步训练的峰值显存，量化混合精度的真实节省
# 预期结果：打印 FP32、BF16 峰值及节省比例（A100 参考：1881.6 MB vs 1246.6 MB，节省约 33.7%）
import torch
import torch.nn as nn

assert torch.cuda.is_available(), "需要 GPU"
device = torch.device('cuda')
criterion = nn.CrossEntropyLoss()

# batch 要足够大，让激活值成为显存主项。混合精度不会缩小 FP32 权重和优化器状态，
# batch 太小时这部分固定开销会完全掩盖激活值的收益，甚至出现"负节省"
BATCH = 65536
data = torch.randn(BATCH, 1024, device=device)       # 大 batch 输入，放大激活值占比
labels = torch.randint(0, 10, (BATCH,), device=device)

def make_model():
    return nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(),
                         nn.Linear(2048, 1024), nn.ReLU(),
                         nn.Linear(1024, 10)).to(device)

def step_peak(amp_dtype=None):
    # 每次重新构建模型/优化器，独立测量一次完整训练步的峰值显存
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.cuda.synchronize()                  # 等之前异步的 kernel 完成，避免干扰本轮到峰值
    torch.cuda.reset_peak_memory_stats()      # 只重置峰值计数
    if amp_dtype is None:
        loss = criterion(model(data), labels)
    else:
        with torch.autocast(device_type='cuda', dtype=amp_dtype):  # 前向在低精度下执行
            loss = criterion(model(data), labels)
    loss.backward()                           # 反传（构建激活/梯度峰值的关键阶段）
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1024**2   # 单位 MB
    # 关键：必须真正释放本轮的模型和优化器状态，否则会叠加到下一轮的峰值里
    del model, opt, loss
    torch.cuda.empty_cache()
    return peak

fp32_peak = step_peak(None)                    # 基线：纯 FP32
bf16_peak = step_peak(torch.bfloat16)          # 实验组：BF16 autocast
print(f"FP32: {fp32_peak:.1f} MB | BF16: {bf16_peak:.1f} MB | 节省: {(1-bf16_peak/fp32_peak)*100:.1f}%")
# 参考输出（A100 80GB 上测得，换卡数字会变，比例大致不变）：
# FP32: 1881.6 MB | BF16: 1246.6 MB | 节省: 33.7%
```

**两个必踩的坑**，根因都是“混合精度只省激活值”这一句：

- `reset_peak_memory_stats()` 只重置峰值计数器，**不释放已占用的显存**。测 bf16 时上一轮的 fp32 模型和优化器还活着，它们会被算进本轮峰值，结果出现负节省。必须 `del` 掉对象再 `empty_cache()`。
- 权重、梯度、AdamW 的两个动量全是 fp32，不随 autocast 改变。模型小、batch 小的时候这部分固定开销占绝对主导，测出来会是“节省 0%”——要把 batch 或序列长度放大到激活值占主导，才看得到 30%~50% 的预期收益。

精度和显存都讲完了。但还剩最后一个问题没答：代码写对了、显存也够，跑起来还是慢——慢在哪一步？这不能靠猜，得用数据说话。

---

## 6. profiler：慢在哪里

代码能跑只是第一步。要优化，先得知道时间花在哪——靠感觉猜是最容易走偏的方式，profiler 提供的是证据。

### 6.1 前提：CUDA 是异步执行的

这一点不理解，profiler 的表基本读不懂。

Python 侧调用一个 CUDA 算子时，并不会等它算完：kernel（在 GPU 上运行的计算函数）被塞进 stream（GPU 上的异步任务队列）的队列里，CPU 立刻返回去准备下一个。GPU 从队列里取任务执行，只有遇到同步点（`.item()`、`.cpu()`、`print(tensor)`）才会等。

由此得到两个判据：

- **CPU 总时间远大于 CUDA 总时间** → CPU 提交得慢，GPU 大部分时间在等活干。
- **时间轴上 GPU 那一行出现空白** → 队列被排空，GPU 真的在空转。空隙前面那个调用，就是罪魁祸首。

### 6.2 采集：四个开关决定你能看到什么

**结论**：能不能看出问题，取决于 `activities`、`record_shapes`、`profile_memory` 给没给全，以及 `record_function` 打得够不够细。

```python
# 目的：用 torch.profiler 采集 CPU+CUDA 活动、张量形状与显存数据，并用 record_function 给前向/反向打标签
# 预期结果：打印按 CUDA 总耗时排序的 Top-10 算子表（key_averages），据此定位最耗时的算子
import torch
from torch.profiler import profile, record_function, ProfilerActivity

model = torch.nn.Linear(1024, 1024).cuda()
x = torch.randn(64, 1024).cuda()

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],   # 同时采 CPU 与 GPU
             record_shapes=True, profile_memory=True) as prof:           # 记录张量形状与显存
    with record_function("forward_pass"):     # 自定义事件名，便于在表中聚合这段耗时
        output = model(x)
    with record_function("backward_pass"):
        output.sum().backward()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

三个参数各管一件事：`activities` 要同时给 CPU 和 CUDA，只给一个另一侧就是空白；`record_shapes=True` 让表里带上张量形状，能看出算子和尺寸的关系；`profile_memory=True` 附带显存。`record_function` 把一段代码包成具名事件，否则表里只剩零散的 aten kernel，看不出“这段时间在干什么”。

另一个容易踩的前提是 warmup（先空跑几步，把首次初始化的开销排除掉）：首次调用要选 cuDNN（NVIDIA 的深度学习算子库）算法、扩显存池，这几步的耗时是稳态的几十倍，混进来会把真实的 kernel 淹掉。上面这段只作演示，正式采集时要先空跑几步（写法见 6.6）。

在 CPU-only 的机器上，`sort_by="cuda_time_total"` 照样能跑，只是那几列全是 0——表里一片空白不代表没有瓶颈，可能只是没在 `activities` 里给 `ProfilerActivity.CUDA`。

### 6.3 读表：三步固定顺序

**结论**：读表有固定顺序——先比 CPU 与 GPU 的总时间，再看时间轴空隙，最后按调用次数找小算子。

| 列名 | 含义 | 怎么用 |
| :--- | :--- | :--- |
| `Name` | 操作名称 | 找出耗时最多的算子 |
| `CPU total` | CPU 端总耗时 | 远大于 CUDA total 说明 CPU 是瓶颈 |
| `CUDA total` | GPU 端总耗时 | 核心指标，反映真实算力消耗 |
| `# of Calls` | 调用次数 | 次数多、单次极短 = launch 开销主导 |

判读顺序固定三步：先看 CPU 与 GPU 的总时间比例，再看时间轴上的空隙，最后按调用次数找小算子。先看比例是因为它能直接分出“主机瓶颈”还是“设备瓶颈”，后面的分析才有方向。

这里说的**时间轴**不是表格，而是 `export_chrome_trace()` 导出的 trace 文件（记录程序运行的详细时间线）：浏览器打开 `chrome://tracing` 拖进去，能看到 CPU 一条泳道、GPU 一条泳道，GPU 泳道上的空白一眼就能找到。

### 6.4 四类典型瓶颈

**一句话**：线上慢的原因基本落在四类里，看到现象就能反推对策。

| 现象 | 原理 | 对策 |
| :--- | :--- | :--- |
| CPU total ≫ CUDA total | CPU 提交速度跟不上 GPU 消费，队列长期空 | 加 `num_workers`、减少 Python 循环、把逐元素操作合并 |
| 时间轴上 GPU 行有空白 | 队列排空，GPU 在等下一个 kernel 或等数据 | `prefetch_factor`、`pin_memory`、增大 batch |
| 大量极短的 CUDA kernel | 每次 launch（发起一次 kernel 调用）有几微秒固定开销，小算子被开销淹没 | `torch.compile`、算子融合、增大 batch |
| 出现 `memcpy` 或同步调用 | 有 H2D 拷贝，或强制同步点 | 一次性 `.to(device)`，日志每 N 步记一次 |

### 6.5 隐式同步：最容易被忽视的一类

**结论**：`.item()`、`print(tensor)` 这类取值操作会打断流水线，日志必须降频。

```python
# 目的：对比“每步同步取 loss”与“降频记录日志”两种写法对训练流水线的影响
# 预期结果：两者输出同样的 loss，但前者每步触发隐式同步打断 GPU 流水线，后者每 100 步才同步一次
# 不好：每步都同步
for batch in dataloader:
    loss = train_step(batch)
    print(f"loss: {loss.item()}")       # 每步同步！.item() 要把 GPU 标量取回 CPU，必须等待流清空

# 好：每 100 步记录一次
for i, batch in enumerate(dataloader):
    loss = train_step(batch)
    if i % 100 == 0:
        print(f"step {i}, loss: {loss.item()}")
```

`.item()` 要把 GPU 上的标量取回 CPU，必须等这个 kernel 执行完、流被清空，整条流水线断一次。`print(tensor)`、`if tensor > 0`、把 tensor 转成 numpy 也是同理。这类操作在 trace 里表现为频繁的 `cudaStreamSynchronize`，前面紧挨着的就是那个 `.item()`。

### 6.6 完整脚本：给一个 step 分段计时

**一句话**：用 `record_function` 把一个 step 切成四段，各段占比一眼可见。

```python
# 目的：对一个训练 step 按 data_to_gpu / forward / backward / optimizer_step 四段做 profiler 分段计时
# 预期结果：打印按 CUDA 耗时排序的算子表并导出 trace.json，可在 chrome://tracing 查看各段占比与 GPU 空隙
import torch
import torch.nn as nn
from torch.profiler import profile, record_function, ProfilerActivity

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(),
                      nn.Linear(4096, 4096), nn.ReLU(),
                      nn.Linear(4096, 10)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
data = torch.randn(128, 1024, device=device)
labels = torch.randint(0, 10, (128,), device=device)

# warmup（避免首次调用的初始化开销：cuDNN（NVIDIA 的深度学习加速库）选算法、显存池扩容等）
for _ in range(3):
    criterion(model(data), labels).backward()
    optimizer.step(); optimizer.zero_grad()

# profiler 分析
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True, profile_memory=True) as prof:
    with record_function("data_to_gpu"):
        d = torch.randn(128, 1024).to(device)        # 模拟主机到设备的数据搬运
        l = torch.randint(0, 10, (128,)).to(device)
    with record_function("forward"):
        loss = criterion(model(d), l)
    with record_function("backward"):
        loss.backward()
    with record_function("optimizer_step"):
        optimizer.step(); optimizer.zero_grad()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
prof.export_chrome_trace("trace.json")   # 可在 chrome://tracing 中可视化
```

判读基准：backward 通常是 forward 的 1.5~2 倍（要对输入和对权重各算一遍），明显超出这个范围就该看是不是反传里有额外同步；`data_to_gpu` 占比过高说明搬运没和计算重叠；`optimizer_step` 异常慢通常是显存不足导致的换页或 kernel 碎片。

真跑长训练时还有一点：不要整段 profile，采样本身就会拖慢训练。用 `schedule(wait=1, warmup=1, active=3, repeat=2)` 只采中间几个 step，配合 `tensorboard_trace_handler` 落盘。

---

## 7. 总结

**一句话回顾**：六层能力串成一条链，缺哪一环，读框架源码时都会卡住。

| 层次 | 内容 | 核心能力 |
| :--- | :--- | :--- |
| Tensor | 数据表示与操作 | 形状操作、设备管理、dtype 选择 |
| autograd | 自动微分 | 计算图、梯度计算、梯度清零 |
| nn.Module | 模型组织 | 定义模型、参数管理、常用层 |
| 训练循环 | 端到端训练 | DataLoader、训练五步、checkpoint |
| GPU 训练 | 硬件加速 | 混合精度、显存管理 |
| 性能分析 | 瓶颈定位 | profiler 使用、瓶颈识别 |

这套东西是读 DeepSpeed、Megatron 源码的前提。那些框架做的事，本质上是把本文的每一步替换成多卡版本：DataLoader 换成分布式采样器，`optimizer.step()` 前后插入梯度 all-reduce（把所有卡的梯度加起来再分给每张卡），`.to('cuda')` 换成按 rank 绑定设备，checkpoint 换成分片存储。**单卡循环的形状不变**——这是理解分布式代码最省力的切入点。

---

## 8. 自我检验清单

下面八条覆盖了全文的主干。每条先自己答一遍，再看答案；答案里给的是“要点 + 为什么 + 易错”，只记住结论不够，能讲出原因才算过关。

### Q1｜能用 `randn`、`zeros` 建任意形状的 Tensor，并用 `view`、`permute`、`squeeze` 变换形状吗？

**要点**：`zeros/ones/empty/randn(*shape)` 建张量，`arange` 建序列，`*_like(x)` 沿用 shape/dtype/device；还有 `torch.tensor()` 从 Python 数据构建、`from_numpy()` 零拷贝接入 NumPy。

**为什么**：所有这些操作背后都是同一件事——Tensor 在内存里是一条连续数组，`shape` 只是解释方式，`stride` 才决定怎么读。`permute` 只重排 stride，不搬数据；`view` 要求“能按原 stride 重新切”，所以 permute 后失败；`contiguous()` 会真正拷一份连续的，`reshape` 则自动判断要不要拷。

**易错**：`squeeze()` 不带 `dim` 会把所有长度为 1 的维都删掉，batch=1 时 batch 维直接消失；`reshape` 在需要拷贝时会抬高清显存峰值，大张量上要留意。

### Q2｜能解释 `requires_grad=True` 的作用，手动构建计算图并调用 `backward()` 获取梯度吗？

**要点**：`requires_grad=True` 把张量标成需要梯度的叶子节点；之后每个运算都会被记录成图上的一个节点（结果带 `grad_fn`）；`backward()` 从输出标量出发，用链式法则把各层局部导数乘回叶子，累加进 `.grad`。

**为什么**：反向传播的起点需要一个“上游梯度”作为系数，标量天然给出 1.0，所以只有标量能直接 `backward()`；中间结果的梯度不保存，是因为它们的数量等于激活值，全存显存翻倍，而更新参数只需要参数自己的梯度。

**易错**：非标量要传同形状的 `gradient`；想取中间梯度得 `retain_grad()`；图默认反传后释放，二次反传要 `retain_graph=True`；`.grad` 是累加的，不清零就会串味。

### Q3｜能解释为什么每个 step 都要 `optimizer.zero_grad()`，以及梯度累积的原理吗？

**要点**：`.grad` 是缓冲区，`backward()` 执行的是 `+=`，不是赋值。不清零，上一步的梯度会叠进来，等于用越来越大、方向也错的梯度更新参数。

**为什么**：这个“累加”是刻意设计的，为的是梯度累积——把一个大 batch 拆成 k 个 micro-batch 分别反传，梯度自然求和，凑满 k 次再 `step()`，与直接跑大 batch 数学等价（求导是线性的）。所以 loss 要先除以 k：每个 micro-batch 的 `mean` 是按 `N/k` 求的，累加 k 次相当于放大 k 倍。

**易错**：新版 `zero_grad()` 默认 `set_to_none=True`，`.grad` 是 None 而不是全零张量——`.grad` 为 None 时 `backward()` 直接写入，非 None 才是累加，所以手写“梯度裁剪、修改 `.grad`”之类的逻辑前要先判空；累积时别在循环末尾无条件清零，否则累积等于没做。

### Q4｜能继承 `nn.Module` 实现自定义模型，并用 `parameters()` 和 `state_dict()` 管理参数吗？

**要点**：继承 `nn.Module` → 先 `super().__init__()` → 子模块以属性方式挂载 → 实现 `forward` → 用 `model(x)` 调用。`parameters()` 递归给出所有参数交给优化器；`state_dict()` 给出 `名字 → 张量` 的扁平字典，用于存档。

**为什么**：`__setattr__` 被重写，赋值时自动登记进 `_modules`，`.to()`、`.parameters()`、`state_dict()` 才能递归找到全部内容；`model(x)` 走 `__call__`，会触发 forward hook，直接调 `forward` 会绕过。

**易错**：不调 `super().__init__()` 会在赋值子模块时报错（注册表还没建）；子模块塞进普通 `list` 不会登记，要用 `nn.ModuleList`；`state_dict()` 比 `parameters()` 多出 buffer（如 BN 的 `running_mean`），存档必须用它，否则 BN 统计量会丢。

### Q5｜能写出完整的训练循环：DataLoader → forward → loss → backward → step → checkpoint 吗？

**要点**：Dataset 定义取数逻辑，DataLoader 负责 batch、shuffle、多进程、锁页内存；每个 epoch：`model.train()` → 逐 batch 搬设备、forward、算 loss、`backward()`、`step()`、`zero_grad()`、累计 loss → `scheduler.step()` → `model.eval()` + `no_grad()` 验证 → 存 checkpoint（模型 + 优化器 + epoch + loss）。

**为什么**：`step()` 读的是 `.grad`，所以 `zero_grad()` 只能在 step 之后或下一步 backward 之前；存优化器是因为 AdamW 的动量是滑动平均，不恢复就得重新累积，loss 会先跳一下；验证用 `no_grad()` 是因为不建图，省显存也省时间。

**易错**：`zero_grad()` 写在 backward 与 step 之间（等于用全零梯度更新）；漏 `model.train()/eval()`（Dropout、BN 行为错）；每步 `.item()` 做日志（触发同步，拖慢训练）。

### Q6｜能使用 `torch.autocast` 实现 bf16/fp16 混合精度训练，并解释 GradScaler 的作用吗？

**要点**：`with torch.autocast(device_type='cuda', dtype=torch.bfloat16)` 包住前向和 loss 计算，反向自动跟随；fp16 版本要额外用 `GradScaler`：`scale(loss).backward()` → `step(optimizer)` → `update()`。

**为什么**：`autocast` 是按算子查表选精度——矩阵乘、卷积走低精度吃 Tensor Core，softmax、LayerNorm、loss 保持 fp32，参数始终以 fp32 保存，所以退出代码块后不会有副作用。fp16 的 5 位指数把最小正规数压在 6.1e-5，而梯度常在 1e-8，会被冲成 0，所以要先把 loss 放大 2^16 让梯度回到可表示区间，更新前再 unscale 回来，并检测 inf/nan 跳过坏步。

**易错**：bf16 不需要 scaler（8 位指数，范围同 fp32），混用反而会多出无意义的开销；`autocast` 只负责前向，backward 不用再包一层；`GradScaler` 的 `step/update` 不能省，否则等于没缩放。

### Q7｜能使用 `torch.profiler` 分析训练 step，读懂输出并识别数据加载和 CPU-GPU 传输瓶颈吗？

**要点**：`profile(activities=[CPU, CUDA], record_shapes=True, profile_memory=True)` + `record_function` 分段，先 warmup 再采；`key_averages().table()` 看汇总，`export_chrome_trace()` 看时间轴。

**为什么**：CUDA kernel 是异步提交的，CPU 塞完就返回，所以 `CPU total` 远大于 `CUDA total` 意味着提交跟不上；时间轴上 GPU 行出现空白，意味着队列被排空、GPU 在等数据——这两条判据分别对应主机瓶颈和设备空转。

**易错**：不 warmup 会让首次 cuDNN 选核、显存扩容混进结果；只看 kernel 宽度不看空隙，会漏掉数据加载问题；把 `.item()`、`print(tensor)` 留在热点循环里，凭空造出同步点；长训练整段 profile，本身就把训练拖慢数倍。

### Q8｜能解释 fp32、fp16、bf16 三种精度的区别及选择依据吗？

**要点**：三者都遵循 `符号 / 指数 / 尾数` 的浮点格式——fp32 是 1/8/23，fp16 是 1/5/10，bf16 是 1/8/7。指数位决定范围（最大/最小能表示的数），尾数位决定精度（能分辨多小的差异）。

**为什么**：fp16 用 5 位指数换来了同样的 16 位宽度，代价是范围只剩 6e-5 ~ 65504，训练中容易下溢，所以必须配 GradScaler；bf16 用 8 位指数保住 fp32 的范围，砍的是尾数，因此不需要缩放，只是数值精度变粗。选择依据是硬件和阶段：Ampere 及以上首选 bf16；Volta/Turing 等老卡用 fp16 + GradScaler；优化器状态和主权重始终留 fp32。

**易错**：以为混合精度能把显存减半——它只省激活值和中间结果，权重、梯度、动量仍是 fp32，整体通常只有 30%~50%；以为 bf16 精度更高——恰恰相反，bf16 的尾数比 fp16 更少，只是范围大。

---

## 9. 参考资料

- [PyTorch 官方文档](https://pytorch.org/docs/stable/index.html)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [autograd 机制详解](https://pytorch.org/docs/stable/notes/autograd.html)
- [torch.profiler 文档](https://pytorch.org/docs/stable/profiler.html)
- [Automatic Mixed Precision (AMP)](https://pytorch.org/docs/stable/amp.html)
- [Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [Deep Learning with PyTorch: A 60 Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
