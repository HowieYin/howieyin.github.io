# 大模型训练的四种并行：DP、EP、PP、TP 怎么选、怎么算、怎么配

AI Surveys · 训练基础设施 · 2026-12-30

拿到 8 台各有 8 张 GPU 的机器，要训练一个有 16 个专家的语言模型。启动了 64 个进程，一个训练样本究竟会经过几张卡？哪几张卡应该读相同的数据，哪几张卡需要交换 token？答案取决于**这一步在共享什么**。数据并行共享一次参数更新，张量并行共同完成一层计算，流水线并行接力计算不同层，专家并行把 token 送到持有对应专家的设备。理解这四件事，就能从模型和机器推导启动参数。

## 从一个训练步看四条路线

![四条路线分别解决样本、宽度、深度与专家容量的瓶颈，汇合在同一机群](assets/parallelism-map.svg)

| 需求与代表节点 | 怎么拆 | 获得什么，又要等什么 |
|---|---|---|
| 一份模型能放下，还想每秒多读样本 → 同步数据并行；PyTorch DDP（2020）记录分桶实现 | 不同副本各读一份数据，同步梯度 | 增加样本吞吐；最后到齐的梯度桶可能拖住更新 |
| 整个网络太深 → GPipe（2018 年预印本，2019 年发表） | 连续层分段，微批次交错进入 | 每卡只存部分层；填充、排空和慢阶段消耗时间 |
| 单层太宽 → Megatron-LM（2019） | 在一次矩阵乘法内部拆列、拆行 | 大层可以跨卡；每层的集合通信都在关键路径上 |
| 总参数主要来自大量专家 → GShard（2020 年预印本，2021 年发表） | 不同设备持有不同专家，路由器按 token 选择 | 稀疏激活扩大容量；热门专家与跨卡交换决定尾延迟 |
| 约束同时出现 → Megatron 的三维组合（2021）及后续专家独立分组 | 同一进程按所执行的层加入不同通信组 | 可以按互联、层大小和批量选不同切法；总卡数和组成员必须相容 |

沿第一列从自己的瓶颈进入。GPipe 和早期 Megatron 分别沿深度与宽度切模型，两条路线可以汇合；GShard 增加了按输入选择参数的分支。上表用代表工作解释机制，年份对应公开记录。本文覆盖同步、decoder-only Transformer 预训练，工程配置固定到 NVIDIA Megatron-LM 的 `core_v0.13.0`。上下文并行（CP）、优化器分片和推理只在会改变选择的地方讨论。已有的[张量并行通信详解](https://howieyin.github.io/foundations/tensor-parallel-communication.html)和[MoE 模型综述](https://howieyin.github.io/surveys/moe-models/)分别展开层内通信量与路由模型设计。

## 先画清楚数据和通信

一次语言模型训练，从一批 token 序列出发，用前缀预测下一个 token。模型产生词表分数，与向右错一位的目标计算交叉熵。反向传播产生梯度，优化器更新权重。训练要保留一部分前向激活，还要保存梯度和优化器状态。显存峰值可以出现在前向、反向，甚至优化器第一次更新时。定位峰值比只看参数文件大小更有用。

下文默认每张 GPU 一个进程，**rank** 是进程的全局编号。**进程组**规定一项通信的参与者。一次 **AllReduce** 把各参与方的同形张量逐元素求和，并让每方得到完整结果；**ReduceScatter** 把求和结果分片留下，**AllGather** 把各分片收集齐。**AllToAll** 则允许每个发送方给各接收方发送不同内容。PP 相邻阶段通常只需点对点发送。参与者、载荷和发生频率三者一起决定通信成本。底层如何经过 NVLink、PCIe 和网卡，可参阅站内的 [GPU 通信路径综述](https://howieyin.github.io/surveys/gpu-communication/)。

| 维度 | 各 rank 做的工作 | 主要传什么、何时传 | 单纯调大它会怎样 |
|---|---|---|---|
| DP · Data Parallelism | 同一模型分片处理不同样本 | 每次更新前归约同名参数的梯度，可与反向重叠 | 普通 DDP 仍保留完整本地分片；固定全局批量时每个副本微批数会下降 |
| TP · Tensor Parallelism | 同一样本、同一层，计算不同通道或注意力头 | 每层多个集合操作，前向和反向都有 | 单层权重和部分激活变小；矩阵过小或慢链路会降低效率 |
| PP · Pipeline Parallelism | 同一微批依次通过不同层段 | 每个微批跨边界传激活，反向传激活梯度 | 每卡层数变少；批量不足或阶段不均会产生空等 |
| EP · Expert Parallelism | 同一 MoE 层，不同 rank 持有不同专家 | 按路由派发 token，再把专家输出送回原位置 | 每卡持有的专家变少；热点、通信和更碎的本地矩阵可能主导耗时 |

## DP：先让每个副本算对同一次更新

设两个副本从相同权重出发，各读 8 条等长、有效 token 数相同的序列，各算本地平均梯度。把两份梯度取平均，两个优化器就能对相同参数采取相同的一步。标准 PyTorch DDP 用独立进程处理各自输入，用户通常用分布式采样器切分数据；DDP 自身不会替用户切样本。如果各 rank 意外读到一样的样本，即便通信完全正确，也浪费了新增的算力。

![两个副本如何按梯度桶归约；PyTorch Distributed 图 4，PDF 第 6 页](assets/ddp-f4.png)

图中灰色方块是参数，橙色是梯度。沿任一侧从 loss 反向追踪，梯度会陆续就绪，复制进桶；中间红线只连接两侧对应桶。一个桶就绪即可启动归约，剩余层仍可反传。设两张卡分别处理不同句子，权重编号相同的梯度要互相平均，词元或原句不需要在卡间交换。图画的是经典 DDP。[Li 等，图 4](https://www.vldb.org/pvldb/vol13/p3005-li.pdf#page=6)

![16 张 GPU 上桶大小与每次迭代延迟；PyTorch Distributed 图 7，PDF 第 9 页](assets/ddp-f7.png)

图 7 横轴是桶容量（MB），纵轴是每次迭代的秒数，越低越好；四栏分别组合 ResNet-50、BERT 与 NCCL、Gloo 后端。看第一栏，极小桶会引入很多次通信启动；桶变大后又要等更多梯度才能发出。不同模型与后端的拐点不同。论文使用每节点 8 张 V100 的集群，多数实验使用合成输入和标签。这张图能指导桶大小消融，不能衡量语料上的收敛。[Li 等，§5、图 7](https://www.vldb.org/pvldb/vol13/p3005-li.pdf#page=9)

**怎么设。** 模型、梯度、激活和优化器能在单卡容纳时，从一台机器纯 DP 开始。有梯度累积时，每个副本连续做多个微批，最后同步一次；使用 PyTorch 的 `no_sync()` 时应将前向和反向一起放进上下文。等长、等权微批取平均时要按累积次数归一化。若各 rank 的非填充目标数不同，简单平均各 rank 的局部均值会改变目标，应按全局有效 token 总数归一化。若单卡主要装不下 Adam 状态，可先评估分布式优化器或 FSDP 的状态分片；它们会引入新的参数收集或梯度分发模式。

### 一次能复现的错误：每张卡的 loss 都算对了，梯度仍然会错

假设两张卡各有一条做过 padding 的样本，第一张只有 1 个有效目标，第二张有 3 个。为看清分母，用最简单的单参数回归代替语言模型：输入都为 1，参数从 0 开始，单个目标的损失为平方误差的一半。第一张卡的目标为 0，第二张卡的三个目标都为 2。单个目标对参数的梯度因此分别是 0、−2、−2、−2。

| 归一化方式 | rank 0 参与 DDP 平均的梯度 | rank 1 参与 DDP 平均的梯度 | 两个 rank 最终各得到 |
|---|---:|---:|---:|
| 各自取有效目标平均 | 0 | −2 | −1 |
| 各自先求梯度和，乘以进程数，再除以全局有效目标数 | 0 | −3 | −1.5 |
| 单进程把 4 个目标拼起来 | — | — | −1.5 |

这次用 PyTorch 的 CPU/Gloo 后端启动了两个独立进程，实际执行 DDP 反向传播，结果如表。第一行让每张卡各占一半权重，只有一个目标的那张卡就把这个目标放大了。第二行抵消 DDP 自带的按进程数平均，让每个有效目标占四分之一。实际语言模型要先确定 loss 的训练目标究竟按样本还是按有效 token 加权；有多次梯度累积时，分母还得覆盖**整次更新**，包括各微批和各数据副本。[实验脚本](reproduction/parallel_checks.py) · [两个进程的输出](reproduction/parallel_checks.json)

## TP：跟着一个 token 穿过两次矩阵乘法

考虑前馈网络的两层线性变换。第一层把隐藏维扩展，再逐元素做激活。把第一层权重沿输出维度切成两份，两张卡各算一半中间通道；逐元素激活可在各自卡上做。第二层按输入维度切，两张卡各得到对同一输出的部分贡献，这时才需要相加。

$$Y=\phi(XA_1)B_1+\phi(XA_2)B_2$$

这是原论文 MLP 的两路等价改写，省略偏置和 dropout。把一个微批的 token 摊成矩阵，$X$ 每行是一个 token、每列是一个隐藏通道。若隐藏宽 8、中间宽 32，两个 $A_i$ 各为 8 行 16 列，两个 $B_i$ 各为 16 行 8 列。两项的输出同形，逐元素相加还原宽度 8；若在第一层任意切输入再分别做非线性，一般不能这样合并。

![Megatron-LM 前馈与注意力中的切分和归约，图 3，PDF 第 4 页](assets/tp-f3.png)

上半图中同色分支保存各自中间通道，沿箭头读到右端的 g 才合并。下半图把查询、键、值按头分给各卡，每张卡对完整序列计算自己负责的头，输出投影再合并。原始布局中 f 前向是恒等、反向求和，g 前向求和、反向是恒等。因此每个标准 Transformer 块的前向有两处归约，反向也有两处。启用序列并行时，部分归约可换成 ReduceScatter 和 AllGather，实际 trace 会不同。[Shoeybi 等，图 3、§3](https://arxiv.org/pdf/1909.08053v4#page=4)

![四组模型尺寸与两组弱扩展效率，Megatron-LM 表 1 和图 5，PDF 第 6 页](assets/tp-f5.png)

先看表中模型也在变大，再看蓝柱（只用模型并行）与绿柱（叠加 DP）。在 V100 集群上，8.3B 模型用 8 路模型并行得到 77% 的弱扩展效率，用 512 张卡、64 份数据副本得到 74%；共同基线是 1.2B 单卡模型的 39 TFLOP/s。这里的百分比描述相对该基线的扩展效率，不能读成同一模型加卡后的加速倍数或 GPU 峰值利用率。[Shoeybi 等，§5.1、表 1、图 5](https://arxiv.org/pdf/1909.08053v4#page=6)

**怎么设。** 一层的权重或矩阵临时量已经放不下时，单纯增加 PP 无法拆开这一层。优先测试同一高速互联域内的 TP=2、4、8；每次检查隐藏维、FFN 宽度、注意力头与实现的切分约束。分组查询注意力还要检查 KV 头的分片或复制策略。TP 跨节点时，每层都会反复使用跨节点链路。测量时同时看矩阵运算时间、集合通信暴露在关键路径上的时间，以及它们争用计算资源后的总步时。

## PP：为什么切成四段还要切批次

令一段负责一串连续层。第一段把一个微批的激活送到下一段后，可以立即处理第二个微批。最后一段算完 loss 后，梯度沿相反方向逐段返回。每个微批仍经过全部层。同步流水线让来自同一次更新的微批使用同一版本的参数。

![GPipe 分段、单批次空闲与微批调度，图 2，PDF 第 3 页](assets/pp-f2.png)

图中 (a) 从下往上沿 F 看前向，沿 B 看反向。(b) 横轴是时间，四台设备在单个大批次上接力，大量行同时留白。(c) 同一行相邻小块处理不同微批，斜对角方向是一个微批依次到达各段。中央标出的 bubble 是必须等待依赖的空档。若某一段层数相同却多出很重的词表输出层，其余段还会额外等待。[Huang 等，图 2、§2.2](https://proceedings.neurips.cc/paper_files/paper/2019/file/093f65e080a295f8076b1c5722a46aa2-Paper.pdf#page=3)

$$u_{\mathrm{idle}}=\frac{P-1}{M+P-1}$$

$P$ 是流水段数，$M$ 是每个稠密副本每次更新的微批数。以各段耗时相同、固定微批、无通信开销的非交错同步流水为例，上式把空等除以**总时长**。四段、四个微批约有 43% 的理想空闲；四段、32 个微批约为 8.6%。用有效计算时间作分母会得到另一种“气泡开销”口径。实际中，提高微批数可能要求缩小每微批，进而降低矩阵效率。

![GPipe 在 TPU 上改变段数和微批数，表 2，PDF 第 5 页](assets/pp-t2.png)

沿 Transformer 三列看，在 8 段处，微批数从 1 增到 32，归一化吞吐由 1.3 增为 6.3；同组的 2 段、1 微批是 1。相邻 AmoebaNet 列的提升小得多，论文指出层间负载更难均衡。两套模型各自归一化，而且作者在必要时调了批量以适应显存，不能据此断言两个模型的绝对吞吐之比。[Huang 等，§3、表 2](https://proceedings.neurips.cc/paper_files/paper/2019/file/093f65e080a295f8076b1c5722a46aa2-Paper.pdf#page=5)

![非交错和交错 1F1B 调度，Megatron SC 2021 图 4，PDF 第 3 页](assets/sc-f4.png)

GPipe 先完成所有前向再开始反向，早期阶段需保留多个微批的激活。图 4 上半的 1F1B 在预热后交替执行一次前向和一次反向，使激活更早释放；下半给每个设备放多个不连续层块，深浅颜色区分设备上的不同块，灰色空等减少。这样的交错调度会增加跨段发送次数。选择 PP 时，先对普通 1F1B 测各段时间和峰值显存，再决定是否值得把层切得更细。[Narayanan 等，图 4、§2.2](https://people.eecs.berkeley.edu/~matei/papers/2021/sc_megatron_lm.pdf#page=3)

## EP：跟踪一个被分给两位专家的 token

混合专家（MoE）层包含一组前馈网络和一个路由器。假设某 token 的 top-2 为专家 3 和 12。发送端先保存原始 token 位置和两个权重，按专家目的地重新排列隐藏向量，把它们派发给持有这两个专家的 rank。接收端把同专家的 token 拼成矩阵，计算专家输出。结果返回后，发送端恢复顺序，按路由权重加权相加。反向要沿这些对应关系送回梯度。各专家参数彼此不同，同一专家的梯度只应在持有相同分片的副本间归约。

![稠密编码器、加入稀疏层、按设备放置专家，GShard 图 3，PDF 第 5 页](assets/ep-f3.png)

从左向右读，蓝色注意力层一直保留，中间的稀疏层取代部分前馈层，右边多个设备各存一部分专家。图里的多条路由描述来自不同 token 的目的地；每个 token 只访问少数专家。GShard 的分组与容量限制给每组专家预留接收空间；拥塞时部分分配会溢出。现代 dropless 实现可以保留这些分配，但热门专家的计算时间、显存峰值和通信量仍然会增长。[Lepikhin 等，图 3、§2](https://arxiv.org/pdf/2006.16668v1#page=5)

![两种消息大小下 AllToAll 与 AllReduce 的扩展曲线，GShard 图 9，PDF 第 23 页](assets/ep-f9.png)

图 9 的横轴是分区数，纵轴是微秒，两轴均为对数。菱形表示 AllToAll，圆形表示 AllReduce；两种颜色对应每个分区初始持有 8 MB 或 32 MB。随着分区数增加，AllToAll 要把固定总量切给更多目的地，其耗时在这套 TPU 网格上总体增长，AllReduce 曲线相对平坦。这是特定拓扑和消息负载的实测，不能把图上的趋势线套到任意 GPU 集群。真正的一层还要加排列、专家计算和逆向合并。[Lepikhin 等，图 9、§5](https://arxiv.org/pdf/2006.16668v1#page=23)

**怎么设。** 确认每个 MoE 层的专家数能被 EP 整除。16 个专家、EP=4 时，每个 EP 位置负责 4 个专家；若还设专家 TP=2，每个位置由两张卡共同持有这 4 个专家的张量分片。top-2 是每个 token 选择的专家数，与 EP=4 含义独立。比较 EP 候选时固定路由策略和容量设置，记录每层每专家的 token 数、最忙 rank 的计算时间、丢弃率，以及 dispatch 和 combine 的尾延迟。即便所有 rank 的平均负载相等，单步热点也可能轮流出现在不同 rank 上。

### 把派发的 token 接回来：两个进程上的一次往返

让 rank 0 持有专家 0、1，rank 1 持有专家 2、3。每个进程起初有两个 token。为能手算，取专家函数 $f_e(x)=(e+1)x$，其中 $e$ 是从 0 开始的专家编号，$x$ 是 token 的标量输入。若每个专家都返回相同的结果，错发给别的专家也可能通过校验；使用不同倍数可以暴露这类错位。

| 输入 token（原位置） | 路由到的专家及权重 | 返回后在原位置合并 |
|---|---|---|
| A，rank 0，输入 1 | 专家 0 占 ¾；专家 2 占 ¼ | 本地得 1，远端得 3，加权得 **1.5** |
| B，rank 0，输入 2 | 专家 2、3 各占 ½ | 两项都在远端计算，6 和 8 合并得 **7** |
| C，rank 1，输入 3 | 专家 1 占 ¼；专家 2 占 ¾ | 远端得 6，本地得 9，加权得 **8.25** |
| D，rank 1，输入 4 | 专家 0、1 各占 ½ | 两项都在远端计算，4 和 8 合并得 **6** |

沿 B 走一次：rank 0 先把 B 的两条分配都排进发给 rank 1 的缓冲区。rank 1 收到后，要用专家编号区分 B 在本地的两次计算。返回时，即使同一目的 rank 的数据在内存中相邻，发送端也得保留各分配的原 token 位置和权重，否则就可能把 A 的结果加给 B。

脚本实际交换了每个目的地的计数，再用两次可变长 `all_to_all_single` 完成派发和回传。两个进程的发送计数分别是 `[1, 3]` 和 `[3, 1]`，下标为目的 rank；8 条专家分配中有 6 条跨进程。合并后的四个值逐项等于在原地直接调用专家的参考值。这里统计的是**逻辑分配数**。生产 dispatcher 可以合并同一 token 发往同一设备的重复载荷，再在接收端展开，所以不能把这 6 条直接当成网络上的 6 次发送。这项 CPU 实验检验索引和权重，不测 GPU 交换速度。[脚本与单进程对照](reproduction/parallel_checks.py) · [实际输出](reproduction/parallel_checks.json)

要在本机复查两组结果，下载上面的脚本，在安装了 PyTorch 且支持 Gloo 的环境执行下列命令（38879 须为空闲本机端口）。输出中的 `sent_by_destination` 以目的 rank 排列，`output` 以本进程最初的 token 顺序排列。

```bash
python -m torch.distributed.run --master-addr 127.0.0.1 --master-port 38879 --nproc-per-node=2 parallel_checks.py
```

## 64 卡算例：同一批卡，两张进程组表

在 8 台各有 8 张卡的节点上，用 24 层 decoder、16 个专家、普通多头注意力；每节点分配连续 8 个全局 rank。令总卡数为 $W$，稠密层的张量、流水、数据并行度分别为 $T,P,D$。专家层的张量并行度为 $T_e$，专家并行度为 $E$，同一专家分片的副本数为 $D_e$。在此例的 CP=1、全机群参与且无独立编码器的条件下，有两种观察同一机群的方式。

$$W=T\times P\times D=T_e\times E\times P\times D_e$$

稠密侧设 TP=4、PP=2，得到 DP=8。专家侧设专家 TP=2、EP=4，沿用 PP=2，得到专家 DP=4。两边都正好用完 64 张卡。若专家 TP 恰好等于稠密 TP，专家 DP 才简化成稠密 DP 除以 EP。普通稠密模型没有专家组。其他框架、混合编码器布局或 CP 配置应回到各自的分组实现核对。[Megatron Core，initialize_model_parallel](https://github.com/NVIDIA/Megatron-LM/blob/c550cf6c41c31cd3ec72e05c25ea0c979f2b6631/megatron/core/parallel_state.py#L690-L809)

| 从 rank 0 看 | 同组 rank | 这组要一起做什么 |
|---|---|---|
| 稠密 TP | 0, 1, 2, 3 | 同一微批、同一段内共同算一层 |
| 稠密 DP | 0, 4, 8, 12, 16, 20, 24, 28 | 汇合同名稠密分片在不同样本上的梯度 |
| PP | 0, 32 | 跨两个阶段传递激活和反向梯度 |
| 专家 TP | 0, 1 | 共同算一组专家的矩阵分片 |
| EP | 0, 2, 4, 6 | 四个持有不同专家集合的位置交换 token |
| 专家 DP | 0, 8, 16, 24 | 汇合同一专家分片的梯度 |

![从 rank 0 看六个通信组。每个小框都是同一片 8 节点 × 8 GPU 的机群，实心格标出组成员](assets/rank-groups.svg)

在图上找同一条序列。若它分给包含 rank 0 的稠密副本，在第一段由 rank 0–3 共同算注意力；传到第二段，对应的是 rank 32–35。第一段的稠密 DP 同伴 rank 4 在处理另一份样本。到了 MoE 层，rank 4 又与 rank 0 同属 EP 组，可以接收由这条序列路由过来的 token。**数据副本之间各读各的样本，与专家之间互相派发 token，可以发生在同一步训练里。** 图里星号一直停在 rank 0，改变的是操作所选的通信组。其他路由结果可能让同一条序列的 token 访问不同专家，不能只凭总卡数给每条序列指定一串固定的访问设备。

这些成员来自本次在 CPU 上执行固定版本的 `RankGenerator`，采用默认 `tp-cp-ep-dp-pp` 顺序。两张表的 PP 组逐一相同，每个维度的所有组也都恰好覆盖 64 个 rank。例如 rank 0 与 rank 2 可交换不同专家的 token，而 rank 0 与 rank 8 汇合同一专家分片的梯度。把这两种通信组对调，就会把不同专家的参数更新混在一起。这里 TP 和 EP 均落在一个 8 卡节点内，而 PP 跨节点。真实机器要对照进程绑卡和互联拓扑；上述编号只适用于所写的放置顺序。

$$B_{\mathrm{global}}=b\times M\times D$$

$b$ 是一个稠密副本每微批的序列数，$M$ 是每次更新累积的微批数，$D$ 是稠密 DP。全局批量 256、每微批 2 条、DP=8，得到 16 个微批；PP=2 的理想空闲占比约 5.9%。若保持这些批量，把更多卡分给 DP，同一副本分到的微批会变少。TP、PP、EP 共同处理已经计数的样本，均不再乘进全局批量。定长 2,048 token 的算例对应每步 524,288 个输入位置；计吞吐时要明确是否扣掉填充和屏蔽目标。

### 参数怎样落到启动命令

下面是 **Megatron-LM core_v0.13.0** 的短程合成数据配置，面向 8 节点 × 8 GPU、支持 BF16 的 CUDA 环境。先在所有节点使用同一版本的 PyTorch、CUDA、NCCL 与相容的 Transformer Engine，进入同一版仓库根目录。由调度器提供各节点不同的 `NODE_RANK`（0 至 7）、都可到达的 `MASTER_ADDR` 及相同空闲端口。示例按 A100 和普通优化器设置连接数。这里只核对参数和进程组，显存、端到端启动和性能需在目标集群验证。

```bash
export CUDA_DEVICE_MAX_CONNECTIONS=1
torchrun --nnodes=8 --nproc-per-node=8 \
  --node-rank="${NODE_RANK:?}" --master-addr="${MASTER_ADDR:?}" \
  --master-port="${MASTER_PORT:?}" pretrain_gpt.py \
  --num-layers 24 --hidden-size 1024 --num-attention-heads 16 \
  --ffn-hidden-size 4096 --seq-length 2048 --max-position-embeddings 2048 \
  --tensor-model-parallel-size 4 --pipeline-model-parallel-size 2 \
  --expert-tensor-parallel-size 2 --expert-model-parallel-size 4 \
  --num-experts 16 --moe-router-topk 2 --moe-layer-freq 2 \
  --moe-token-dispatcher-type alltoall --sequence-parallel \
  --micro-batch-size 2 --global-batch-size 256 --bf16 \
  --transformer-impl transformer_engine --mock-data \
  --tokenizer-type NullTokenizer --vocab-size 32000 \
  --train-iters 20 --lr 0.0001 --min-lr 0.00001 --lr-decay-style cosine \
  --log-interval 1 --eval-iters 0
```

在这一版本，DP 由 world size 和非专家模型切分推导；命令中不用另填 DP=8。`--moe-layer-freq 2` 表示每两层安排一层 MoE，`--sequence-parallel` 满足 TP 与 EP 同时大于 1 时的配置要求。专家 TP 默认跟随普通 TP，此处显式覆盖为 2。dispatcher 默认是 allgather，示例显式选择 alltoall。合成数据适合验证启动、计时和显存；替换为训练语料时还应提供真实分词器、数据路径、划分与 checkpoint 配置。[CLI 参数](https://github.com/NVIDIA/Megatron-LM/blob/c550cf6c41c31cd3ec72e05c25ea0c979f2b6631/megatron/training/arguments.py) · [模型并行约束](https://github.com/NVIDIA/Megatron-LM/blob/c550cf6c41c31cd3ec72e05c25ea0c979f2b6631/megatron/core/model_parallel_config.py#L350-L391)

### 预算 80 GB 显存时，先给三份候选配置算账

换一个便于估算的模型，保持 64 卡布局，设稠密参数合计 40 亿、专家参数合计 480 亿，后者含所有专家。假设层在两段间均分，稠密参数均匀切给 4 路 TP，专家内部用 2 路 TP。为单独观察 EP 的影响，固定稠密 DP=8、PP=2 和每层 16 个专家，改变 EP 后由同一批卡推导专家 DP。

先用一种明确的训练状态记账：每参数 2 字节模型权重、2 字节梯度、4 字节主权重、8 字节 Adam 的两个 FP32 矩，共 16 字节，暂不做优化器分片。每个 rank 的稠密份额是 5 亿参数。专家份额用 480 亿依次除以 PP、专家 TP 和 EP 即可。下表 GB 使用十进制；不同梯度精度、共享参数和分片优化器要用各自的字节数重算。这是独立的容量算例，与上面合成训练命令的模型尺寸不同。

| EP / 专家 DP | 每卡专家参数 | 每卡训练状态（含稠密部分） | 按图中 rank 排序，要付出什么 |
|---|---:|---:|---|
| 2 / 8 | 60 亿 | 104 GB | 专家通信局限在节点内，但仅常驻训练状态就超过 80 GB |
| 4 / 4 | 30 亿 | 56 GB | 专家 TP 与 EP 正好占 8 卡。剩余约 24 GB 要容纳激活、通信缓冲和临时工作区 |
| 8 / 2 | 15 亿 | 32 GB | 专家 TP 与 EP 共占 16 卡，跨越两台机器。显存余量增加，同时要测跨机派发的代价 |

为什么不用“每个 token 只激活两个专家”去折算 480 亿？因为一次只调用两个专家，下一条 token 仍可能调用其余专家；持有者要保存本地所有专家的权重与训练状态。如果 56 GB 那一档仍 OOM，先分清峰值落在哪里：减小微批或激活重计算可以处理反向前仍存活的激活；优化器状态太大则要核对分片策略；个别 rank 偶发峰值还应记录专家负载。由账本可以直接排除第一档；第二和第三档谁更快，需要在放得下的前提下计时。

### 较小集群从哪里开始

| 硬件和症状 | 首个可比较的候选（CP=1） | 看什么决定下一步 |
|---|---|---|
| 单机 8 卡；稠密模型可在单卡完成更新 | TP=1、PP=1、DP=8；不配置 MoE | 与单卡对照有效 token/s、峰值显存和 loss；卡少时先排除数据等待 |
| 两机各 8 卡；稠密模型需要切宽度 | TP=4、PP=1、DP=4；再试 TP=8、DP=2 | 固定全局批量、序列长度与精度；比较是否因本地矩阵过小或跨节点梯度归约而变慢 |
| 两机各 8 卡；模型深度或激活仍超限 | TP=4、PP=2、DP=2；24 层可先按每段 12 层 | 核对嵌入层和输出层负担，按实测段时调分段；微批不足时先估气泡 |
| 64 卡；切换到含 16 个专家的模型 | 使用上面的两套布局；再固定稠密布局扫描 EP | 每次同步调整专家 DP，检查专家数整除、每专家 token 数与跨域通信量 |

## 实测应该回答什么

![三维并行的模型、卡数与吞吐条件，Megatron SC 2021 表 1，PDF 第 8 页](assets/sc-t1.png)

从最后一行倒推：1,008B 参数、128 层、TP=8、PP=64、3,072 张 GPU，对应 DP=6。全局批量 3,072，序列长 2,048。作者在每节点 8 张 A100 80 GB、节点内 NVLink/NVSwitch、跨节点 HDR InfiniBand 的 Selene 集群上，使用混合精度、交错调度和 scatter/gather 优化，报告每卡 163 TFLOP/s，集群约 502 PFLOP/s，约为该精度理论峰值的 52%。表中卡数、模型和批量一起变化，属于弱扩展；这组数据验证组合能支撑该规模，不能推导当前任意 64 卡配置的吞吐或最优切法。[Narayanan 等，§5.1、表 1](https://people.eecs.berkeley.edu/~matei/papers/2021/sc_megatron_lm.pdf#page=8)

### 同样是 64 张 A100，哪条曲线能指导选型？

上面的万亿参数表回答能否扩到某个规模。要选 TP 和 PP 的配比，下面的实验更直接：作者固定 GPU 数和模型，在**同一条曲线内也固定全局批量**，只重新分配这 64 张卡。

![固定 64 张 A100 扫描 PP 与 TP 的配比。Narayanan 等，图 13，PDF 第 10 页](assets/sc-f13.png)

横轴每对数的顺序是 **(PP, TP)**。从左往右，流水段数从 2 增到 32，每段内部的 TP 从 32 减到 2；纵轴是每卡 TFLOP/s。图注给出的 GPT 规模为 162.2B（同文 §5.4.1 正文约写作 161B）。看蓝色圆点，全局批量 32 时，中间的 (8, 8) 最高，继续切成 32 段后明显回落；橙色菱形对应批量 128，右端回落温和得多。集群每节点 8 卡，左端的 TP 需要跨节点做逐层集合通信；右端虽能把 TP 留在节点内，却要填更多流水段。较大批量给后者更多微批可用。曲线测到了整步吞吐，两种开销各占多少还需要 trace 才能分解。[原图及 §5.4.1](https://people.eecs.berkeley.edu/~matei/papers/2021/sc_megatron_lm.pdf#page=10)

![固定 TP=8、PP=8，改变微批大小。Narayanan 等，图 16，PDF 第 10 页](assets/sc-f16.png)

选好布局后，还要选每微批放几条序列。图 16 换成 91B GPT，仍用 64 张 A100，固定 TP=8、PP=8、DP=1。横轴为每微批的序列数，蓝色圆点与橙色菱形分别代表全局批量 128 和 512。两条曲线都在微批大小 2 处达到本图最高点。以蓝线为例，从 2 调到 8，每次更新的微批数从 64 降为 16；单个矩阵变大，流水线能交错处理的微批却变少了。反过来，从 2 调到 1 虽然有更多微批，测得的吞吐也略低。实际调参时，先固定模型、卡数与全局批量选布局，再在每个有希望的布局内扫微批大小。两个实验使用不同模型，不能把两图的纵坐标拼成一条曲线。[原图及 §5.5](https://people.eecs.berkeley.edu/~matei/papers/2021/sc_megatron_lm.pdf#page=10)

**在自己的集群上做一轮可比较的实验。** 先固定模型、优化器、精度、序列长度、全局有效 token 数、输入顺序与硬件放置。记录版本、拓扑和是否启用重计算、优化器分片、通信重叠。预热至编译和缓存稳定，再对同一段训练步计时；同时记录步时中位数与 P95、有效目标 token/s、每个 rank 峰值显存。计时边界需含优化器更新，说明是否包含数据加载、评估和写盘。维度必须凑齐总卡数；一次只比较一组明确的资源重分配，保留相同预算的基线。

| 观察 | 第一项核对 | 能区分原因的对照 |
|---|---|---|
| 增加 DP 后步时长尾上升 | 最后一个梯度桶何时就绪？是否有慢数据 rank？ | 用相同张量形状的合成数据再跑；比较归约开始和结束时间 |
| PP 中多数卡等待 | 所有段都在填充排空时等，还是固定等同一段？ | 前者调微批数，后者查看逐段前后向耗时、重计算和输出层 |
| TP 翻倍反而更慢 | 小矩阵利用率是否下降，TP 组是否跨机？ | 把分组映射到物理节点，对比算子耗时与未被重叠的集合通信时间 |
| 某些 MoE 步骤暴涨或 OOM | 专家分配的最大值、分位数和丢弃率是否跳变？ | 固定种子回放同一批路由，分别计时重排、派发、专家计算与合并 |
| 吞吐提升但 loss 轨迹改变 | 有效目标分母、采样、梯度累积和容量策略是否一致？ | 在小模型固定一批输入，用容差比较一次更新前后的 loss 和权重差 |

真实数据需报告语料版本、训练与验证划分、分词和 packing 策略。合成数据可隔离算子代价，却不会还原长短句混合或语义相关的专家热点；同一检查点也应在保留的验证集比较 token 级 loss。弱扩展、固定模型加卡的强扩展、固定总卡数换布局是三个不同问题。本文截至 2026-12-30 核验的是有明确条件的代表实验；现有结果没有覆盖所有模型、互联和批量，无法选出一个通用最快配置。

## 从训练迁移到推理时，哪些判断会变

在线服务没有反向传播和梯度同步。DP 常表现为多个服务副本各接不同请求；TP 仍须在层内合并输出，逐 token 解码时消息小、固定通信延迟更突出。PP 仍要等待相邻阶段；足够多的并发请求或微批才能把流水填起来。MoE 仍需派发和合并，但低并发解码时各专家分到的 token 更少。训练中最有吞吐优势的布局，应分别在长 prompt 的 prefill 与自回归 decode 上测首 token 延迟、后续 token 间隔、服务端 P95 和给定延迟目标下的每秒 token 数。

还有两项值得实验的改进。其一是按阶段实际耗时重新分层，或细分虚拟流水段；若空闲减少而点对点通信暴露增多，两者要在同一次端到端 trace 里比较。其二是优化 MoE 的派发、合并及与本地计算的重叠。DeepEP 已提供面向训练与推理的通信内核；通信也会占用 GPU 的执行资源，最快的孤立通信内核未必给出最短的训练步。用同一路由回放和同一专家矩阵工作量比较，才有机会区分网络、排列与计算的影响。[DeepEP 官方实现](https://github.com/deepseek-ai/DeepEP/blob/f6aa38fe06cd4a0489e7730365d4e0114970a2f3/README.md)

动手配置时可以按三个问题收尾：**哪份状态放不下？实际是哪组 rank 在等？固定同样的有效 token 后，每次更新快了多少？** 第一问缩小可选切法，第二问决定放置和通信，最后一问检验改动在整次训练中是否值得。

## 推理部署实战：Qwen4-35B-A3B-FP8 在 A100 和 H20 上怎么分卡

假设有一台 8 卡服务器，只做文本生成。运维问的是“高峰每秒能完成多少请求”，产品问的是“一个人聊天时，第一个字和后续每个字要等多久”。这两个问题可以得到不同的最优配置。下面先读真实模型和硬件，再用一组 **Qwen4 FP8 在 H20 上的 TP1、TP2、TP4 公开对照**做选择。这里的 DP 指服务副本数；除特别注明，EP 关闭、PP=1。

### 选型前，把四类输入填全

| 手里有什么 | 还要查什么 | 它决定哪一步 |
|---|---|---|
| 模型总参数、每 token 激活参数 | 权重索引的总字节，专家、共享层、查表、视觉塔和草稿层分别放在哪里；加载时会不会重排或反量化 | 权重能否装下；DP 多开一份要付多少 GPU 和主存 |
| config、modeling 和每个子层的 dtype | 分开看存储、乘法、累加、KV 与循环状态的精度；核对 Q/KV 头、专家数、矩阵维度、实际执行的内核 | TP 能切到几路、会不会复制 KV、EP 组多大、临时缓冲和缓存随什么增长 |
| 卡型、卡数、HBM 容量和带宽、不同精度算力 | 精确到 PCIe/SXM 和显存 SKU；读实际空闲显存与卡间拓扑，测对应消息尺寸的 AllReduce/AllToAll；查 CPU 主存、NUMA 和 PCIe 路径 | 单卡算得快不快，跨卡省下的计算能否盖过通信，host offload 是否会卡住 |
| 线上流量与验收目标 | 输入／输出长度的联合分布、到达率与突发、峰值并发、前缀复用率、是否开 MTP 和多模态、精度容差，以及业务的尾延迟要求 | 决定该优化首 token、逐 token、总吞吐，还是在延迟达标时的有效吞吐 |

**把“性能”写成指标。** TTFT 是请求发出到收到首个输出 token 的时间，在线测量时包括排队；TPOT 是首 token 后平均每个后续 token 的用时，ITL 则保留相邻输出的间隔。离线批处理可最大化整机输出 token/s。交互服务更适合固定请求分布，最大化同时满足 TTFT 和逐 token 延迟目标的请求数/秒（goodput）。同一份 C64 测试里，较高的 token/s 并不足以证明 P95 达标。

### 从 checkpoint 算到能承接的上下文

取 Qwen 官方 Apache-2.0 权重，模型 revision 为 `96ea0a85`。名称里的 35B 是主模型规模，单 token 激活约 3B；官方另列约 20B 的 n-gram 表和约 2B 的 MTP 模块。索引 `metadata.total_size` 是 **60,156,564,986 字节，约 60.16 GB / 56.03 GiB**。vLLM 的这版配方将约 20.5 GB 的查找表放在主存，约 39.7 GB 为模型权重预算。把 PLE 表留在 GPU 的实现会给出另一份账单。多副本也要核实宿主机是否共享查找表，以及锁页缓冲和 NUMA 放置。[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/README.md) · [权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/model.safetensors.index.json) · [vLLM 固定版配方](https://github.com/vllm-project/vllm/blob/2019f279fe82ce652848c4813beaf65cbf769c1c/recipes/models/Qwen/Qwen4-35B-A3B.yaml)

| 子层或状态 | 这份模型的实际结构／精度信息 | 部署时怎么用 |
|---|---|---|
| 路由专家和共享分支 | 40 层，每层 256 个路由专家，top-8，另有 1 个共享专家。隐藏宽 2,048，专家中间宽 512。量化配置为块 FP8，块 128×128，动态激活策略；路由 gate 和共享专家投影列在排除清单中 | 先核对引擎选择 W8A8 还是 W8A16 内核。无 EP 时 TP4 已把中间宽切到 128；再加卡要查块大小、内核对齐和矩阵效率 |
| 注意力与其投影 | 30 层 Gated DeltaNet，10 层 Qwen Sparse Attention（QSA）。QSA 有 16 个 Q 头、2 个 KV 头，每头宽 256。若干投影、索引投影和输出头也在 FP8 排除清单中，文本默认 dtype 为 BF16 | TP1→2 有两个 KV 头可分；TP4 起须查实现是复制 KV 头还是采用其他布局。不能把所有缓存一律除以 TP |
| 持久状态 | DeltaNet 有 32 个 value 头，K/V 头宽均 128；config 的 SSM 状态为 FP32。H20 实测命令显式改用 BF16 状态及 FP8 索引器 | 用**运行参数**算状态大小。FP8 权重、索引器缓存、主 KV 缓存是三个可独立变化的项目 |
| 查表、激活和工作区 | n-gram 表在指定层查行；残差有 4 路、隐藏宽 2,048。prefill 的活跃行数可能远大于一次 decode | 例如 8,192 个活跃 token 的一份四路 BF16 隐状态就是 **128 MiB**。这是一个张量；峰值还含同时存活的中间量、图捕获、通信区、页碎片。实测要跑过最大 prefill 和稳态 decode |

精度排除项可在 `modules_to_not_convert` 查到。执行时还要核对加载日志与 profiler；例如 A100 的 Marlin 路径能保留 8 位权重、以 16 位激活计算，不能据 checkpoint 名称把所有算子记成 FP8。[config 与量化清单](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json) · [Transformers 模型实现](https://github.com/huggingface/transformers/blob/c7965fa96761e91b547751dadd3c65fb6d50dbb3/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

**算一个缓存边界。** 按 TP1、BF16 主 KV、全部历史 K/V 留在 GPU、无前缀复用，10 个 QSA 层每个历史 token 共占 **20 KiB**（10 层，每层 K、V 各有 2 个头，每头 256 个两字节元素）。32 个请求若各已有 32,768 个 token，光这部分就是 **20 GiB**。另按每层一份循环矩阵算，30 个 DeltaNet 层对每序列需要约 **60 MiB（FP32）或 30 MiB（BF16）**；卷积历史、索引池和 MTP 验证状态另计。QSA 每步选约 2,048 个 token 参与注意力，参考实现仍先更新 K/V 历史再选位置。把读取预算当存储上限会严重低估长上下文显存。压缩 KV、CPU 分层缓存、共享前缀都要另建账本，不能把此 BF16 算例当引擎峰值。[模型实现](https://github.com/huggingface/transformers/blob/c7965fa96761e91b547751dadd3c65fb6d50dbb3/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) · [缓存与主存放置选项](https://github.com/vllm-project/vllm/blob/2019f279fe82ce652848c4813beaf65cbf769c1c/recipes/models/Qwen/Qwen4-35B-A3B.yaml)

### A100 与 H20：先确认算子路径，再谈卡数

| 本例 SKU | 容量、带宽和算力参照 | 对这份 FP8 权重的影响 |
|---|---|---|
| A100 PCIe 80 GB，SM80 | AIConfigurator 的该 SKU 规格输入为 1.935 TB/s、312 BF16 Tensor TFLOP/s；同容量 SXM 的带宽输入为 2.039 TB/s | 缺少原生 FP8 Tensor Core 路径。先验证专家重排、QSA decode、PLE 放置、图捕获和输出正确性，再测 TP。多一张卡不能补上缺失内核 |
| H20 96 GB，SM90 | 公开工程记录给出约 4 TB/s HBM 带宽、148 BF16 TFLOP/s；具体互联看整机拓扑 | Hopper 可用块 FP8 专家内核。小批 decode 对权重流量和启动延迟敏感；大批 prefill、专家矩阵和跨卡通信可能换成别的瓶颈 |

带宽和算力是上限量级。举例说，若某算子确定要从 HBM 读 1 GB，忽略缓存命中、计算与其他操作，单按上表带宽，理想读取时间约为 A100 PCIe **0.52 ms**、H20 **0.25 ms**。需要再用实际 dtype 的计算量除以相应有效算力，并看未被重叠的通信，才能估计关键路径。这个读数不能按比例换算成 TTFT 或整机吞吐。[A100 PCIe 建模规格](https://github.com/ai-dynamo/aiconfigurator/blob/6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39/aic-core/src/aiconfigurator_core/systems/a100_pcie.yaml) · [A100 SXM](https://github.com/ai-dynamo/aiconfigurator/blob/6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39/aic-core/src/aiconfigurator_core/systems/a100_sxm.yaml) · [H20 带宽记录](https://github.com/Tencent/hpc-ops/issues/80) · [H20 算力记录](https://github.com/sgl-project/sglang/pull/58665)

把这个办法用到专家层：一次普通 decode 若只有一个 token，40 层各访问 8 个路由专家，每个专家的 gate/up/down 三个矩阵各有 2,048 × 512 个 FP8 权重。合计约 **1.01 GB** 的路由专家权重参与运算；仅计原始权重，未加 scale、共享专家、注意力或 LM head。相同专家被批内多个 token 选中时，权重有机会复用而矩阵计算随 token 增加。小批先看访存和调度，大批再看矩阵利用率与专家负载分布。对一个候选布局，可分别用“该 rank 的字节数 ÷ 有效带宽”和“该 rank 的运算量 ÷ 实测同形状算力”取较大者作为单算子的乐观耗时，然后沿关键路径加上暴露的集合通信、派发与排队。只有 FLOPS 铭牌时，这个模型适合排除不合理的候选。

**A100 有一个可核验的起点。** SGLang 的一份贡献者报告在 **1 张 A100 PCIe 80 GB、TP1** 上用 Marlin W8A16 运行这个 FP8 checkpoint，PLE 留在 GPU、QSA 走 Triton、NEXTN 开 2 步／3 个 draft token。短提示、单流、温度 0 时报告约 **192 个解码 token/s**；另一次 200 题 GSM8K 得 195/200。截至 2026-12-30，该报告使用的 SM80 改动仍在未合并的 PR 中；报告也没有同一台机器的 TP1/2/4 完整对照。部署到 A100 时，先用能再现这些路径的构建做单卡参照，再用同一负载比较 TP2；不宜把这个单流值拿来和 H20 的无 MTP 结果排名。[A100 构建、正确性与实测速率](https://github.com/sgl-project/sglang/pull/57721)

### H20 实测：同一个模型，三个“最佳”答案

SGLang 的公开实验在一台 **8×H20 96 GB** 上比较了单个副本占用 1、2 或 4 张卡的表现。下表取同一份优化后内核表（原报告 B 组），FP8、CUDA Graph 开、MTP 关、EP 关、PP1。ShareGPT 回放种子为 1，并发 1、16、64 分别跑 64、256、1,024 个提示；交换 GPU 集合后重复，两次取平均。环境含 PyTorch 2.14.1+cu130、Triton 3.8.0。以下为**社区端到端实测**；最后一列由实测吞吐除以 TP 卡数得到。[SGLang #56573，End to end](https://github.com/sgl-project/sglang/pull/56573)

| 每副本 TP | 并发 1 TPOT | 并发 16 TPOT | 并发 64 TPOT | 并发 64，每副本输出 token/s | 每张卡输出 token/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.05 ms | 17.05 ms | 44.49 ms | 1,384 | **1,384** |
| 2 | 5.40 ms | 13.26 ms | 31.29 ms | 1,958 | 979 |
| 4 | **5.04 ms** | **11.30 ms** | **25.61 ms** | **2,383** | 596 |

![同一组 H20 测量。并发 64 时，TP4 的单副本吞吐最高，TP1 的每卡吞吐最高；下图由上图按卡数归一化](assets/qwen4-h20-throughput.png)

- **求一个交互请求的解码延迟。** 在这三种候选和这套无 MTP 设置里，TP4 的 TPOT 最低。TP2 比 TP1 省 0.65 ms/token，TP4 比 TP2 再省 0.36 ms/token。若业务只要求该单流口径低于 5.5 ms，TP2 是表中满足要求且用卡最少的一档。表里没有 P95 TTFT，首字延迟或尾延迟优先的服务还需单独验收。
- **求一个副本在高并发下的最高吞吐。** C64 时 TP4 胜出。把卡数从 1 增到 4，副本速率只变成约 1.72 倍。一个计算步骤被拆开后还有同步、较小的矩阵和未切分的工作，因此单副本加速与整机扩容是两个问题。
- **求固定 8 张卡的饱和总吞吐。** 先测 **8 个 TP1 独立副本**，再测 **4 个 TP2** 和 **2 个 TP4**。若每个副本都能维持 C64、流量均匀且互不争用，线性外推分别为 **11,072、7,832、4,766 输出 token/s**。这是三个不同总并发（512、256、128）的容量推算；实际只有整机 64 个在途请求时，三个布局平均每副本约分到 8、16、32 个请求，必须用这个真实负载重测。某一档若超了 TTFT、逐 token 延迟或显存目标，就不能拿它的饱和 token/s 当达标吞吐。

若允许投机解码，同一报告还测了 NEXTN 3 步、top-1、4 个 draft token：TP4 单流 TPOT 从 **5.04 降至 2.33 ms**，C64 单副本输出从 **2,383 升至 2,977 token/s**。这比无 MTP 时从 TP2 加到 TP4 的单流收益更大。应在真实代码、中文对话和结构化输出上分别测接受长度与质量；ShareGPT 的接受率无法代替线上分布。[同一硬件的 MTP 对照](https://github.com/sgl-project/sglang/pull/56573)

### 把候选变成一轮能做决定的压测

**先起一个有依据的基线。** 下面是 H20 公开实验使用的 SGLang 参数组合，取 TP2、单副本、不启用 MTP。复测时用包含上述优化表的构建，固定 checkpoint 和软件版本，核实启动日志里的 FP8 专家实现、索引器、KV dtype、状态 dtype、GPU 缓存容量。再只改可见卡和 TP 取 1 或 4。复制副本时给每个进程分配互不重叠的 GPU 和端口，请求由负载均衡器分发。[上游参数及调优版本](https://github.com/sgl-project/sglang/pull/56573)

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server \
  --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
  --trust-remote-code --tp 2 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --reasoning-parser auto --tool-call-parser auto
```

| 遇到的情况 | 第一轮候选 | 哪项测量会改变选择 |
|---|---|---|
| 单卡放得下，请求彼此独立，等待队列持续增长 | 复制 TP1 服务；用同一台 8 卡机对照 TP2×4 副本 | 固定整机到达率和前缀命中率。若拆散后的 batch 太小、主存查表争用或热点前缀无法共享，TP1 多副本可能达不到外推值 |
| 单用户逐 token 太慢，或者长 prompt 首字太慢 | 分别测试 TP2、TP4；前者场景另做 MTP 对照，后者扫描 chunked prefill 的批 token 上限 | 分开记录冷前缀 TTFT、排队时间和流式 ITL；较大 prefill 批量若挤占 decode，要看混合流量的 P95 |
| 热点集中在路由专家，或单份专家放置限制并发 | 固定同样的卡组，做专家张量切分与专家按 EP 放置的对照；例如用 4 卡比较 EP 关闭与 EP4（引擎支持时） | EP4 均分时每个位置持有 64 个路由专家。先看每层最忙专家的 token 数、dispatch/combine 耗时和最小本地矩阵。小批时交换往往难摊薄；大批时 EP 才有机会用更完整的专家矩阵抵消交换成本 |
| 一台机器放不下或跨机 TP 集合通信成了瓶颈 | 引擎与该模型支持分段时，先试机内 TP、机间 PP2，并测足够并发填流水 | 量每段权重、缓存与耗时，单列嵌入和输出端。PP 对单个请求增加串行阶段和边界传输。上述 H20 表没有 PP 或 EP 扫描，无法据此给两者判第一 |

独立副本 DP 与引擎内部的 attention-DP 要分别记录。后者可以让注意力分摊不同请求，同时让 MoE 在同一组卡上做 EP。例如，同模型的另一份 **BF16** H20 报告在 8 卡上同时写 TP8、attention-DP8、EP8，这三项共用这 8 张卡。该报告在 C32 打开 MTP 后，总输出由 1,419 增到 1,882 token/s，P50 TPOT 却由 8.88 增到 12.49 ms；输入为 1,024、输出为 128 的合成请求，单轮测试。这个反例说明目标为何要写清，也不能混入上面的 FP8 排名。[8 卡分组与测量条件](https://github.com/sgl-project/sglang/pull/63090)

**验收时保持整机负载一致。** 用同一份带到达时间的请求轨迹、同样的输入／输出长度和采样参数。分别测冷缓存和稳定命中后的表现，预热编译与图捕获，逐档增加到达率，重复运行。每档记录整机输出 token/s、达标请求/s、P50/P95 TTFT、逐请求 TPOT、流式 ITL、每卡峰值显存、抢占／换页及失败率，并用固定样例核对输出质量。最终应能写出这样的结论：“在这台 8 卡机、这份流量与指定 P95 目标下，哪一档能承接最高到达率”；换卡型、上下文或引擎版本时，保留同一套验收方法，重新挑赢家。

## 参考来源

1. Li 等，*PyTorch Distributed: Experiences on Accelerating Data Parallel Training*，PVLDB 2020。梯度归约与桶容量消融，图 4、7。<https://www.vldb.org/pvldb/vol13/p3005-li.pdf>
2. Huang 等，*GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*，2018 年首次公开，NeurIPS 2019 版。微批与气泡，图 2、表 2。<https://proceedings.neurips.cc/paper_files/paper/2019/file/093f65e080a295f8076b1c5722a46aa2-Paper.pdf>
3. Shoeybi 等，*Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*，2019 年首次公开，截图采用 2020 年 v4。层内切分、弱扩展，图 3、5 和表 1。<https://arxiv.org/pdf/1909.08053v4>
4. Lepikhin 等，*GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*，2020 年预印本 v1，后发表于 ICLR 2021。专家放置和通信基准，图 3、9。<https://arxiv.org/pdf/2006.16668v1>
5. Narayanan 等，*Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*，SC 2021 作者归档版。1F1B 与交错调度、三维并行弱扩展、等卡数布局对照与微批消融，图 4、13、16 和表 1。<https://people.eecs.berkeley.edu/~matei/papers/2021/sc_megatron_lm.pdf>
6. NVIDIA，Megatron-LM 官方代码，core_v0.13.0，2025-07-25 对应提交。各组计算、参数与约束见正文对应源码行。<https://github.com/NVIDIA/Megatron-LM/tree/c550cf6c41c31cd3ec72e05c25ea0c979f2b6631>
7. DeepSeek，DeepEP 官方仓库，固定 README 快照。训练／推理的派发、合并及扩展方向。<https://github.com/deepseek-ai/DeepEP/blob/f6aa38fe06cd4a0489e7730365d4e0114970a2f3/README.md>
8. Qwen 官方 FP8 模型、配置与张量索引，固定 revision 96ea0a85。<https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e>
9. SGLang，H20 上的同模型 FP8 TP1/2/4 对照实验、端到端设置及 MTP 消融。<https://github.com/sgl-project/sglang/pull/56573>
10. SGLang，A100 PCIe 80 GB 的 SM80 Marlin 路径与单流验证。<https://github.com/sgl-project/sglang/pull/57721>
