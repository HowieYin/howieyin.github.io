# LLM 云推理服务调优：从 token 预算到 PCIe 通信

一条 8,192 token 的长提示进入队列时，另外 32 个用户正在等下一个字。把整段提示马上送上卡，新用户可能早一点看到首字，原来的用户却会同时感到停顿。把提示切得很碎，旧用户读得流畅，新用户又可能一直等。在线推理优化的目标，是在约定的首字时间、生成间隔和质量下，让每张卡每秒完成更多请求。一次 forward 更快，只有在它缩短了请求的关键路径时，才会改善这个指标。

## 一条请求串起三代调度方法

<figure class="evolution"><ol><li><strong>2022 · Orca</strong><span>整批等待最慢请求 → 每轮重选请求。新的约束是不同长度的历史状态如何共存。</span></li><li><strong>2023 · PagedAttention</strong><span>按最长序列预留 → 逻辑块映射物理页。更多请求能驻留，但长 prefill 仍会阻塞 decode。</span></li><li><strong>2024 · Sarathi-Serve</strong><span>整段提示占据一次迭代 → 切块后与 decode 混批。块越小，重复调度与访存的代价越明显。</span></li><li><strong>当代运行时 · 同一轮里的两条并行路线</strong><span>设备侧用图回放、融合和状态精度减少提交或搬运；多卡侧用专家重叠、按拓扑选择 collective 缩短同步等待。两条路线共享显存、带宽与流资源。</span></li></ol></figure>

从上往下读，前三步分别改变了调度单位、内存分配单位、长提示的执行单位。最后两条路线可以叠加。本文覆盖自回归文本服务的稳态与冷启动，追踪一次请求从 CPU 入队、设备执行到 TP/EP 通信的过程。模型权重和 tokenizer 固定，没有训练目标或新监督数据。模型能力只在改变数值路径时做回归检查。论文用于解释演进和实验，工程接口以 2026-12-30 核对的公开版本为准。站内另有[多卡通信原理](../gpu-communication/)和[专家权重预取](../moe-expert-prefetch/)。

### 调度器每轮获得一次重新选择的机会

![Orca 原文图 4。虚线标出每轮都发生的调度器、请求池与执行引擎交互。](assets/orca-4.png)

沿图中虚线看，scheduler 从池中选出请求，engine 执行一轮后交回 token，池中每条请求的历史随之更新。图里的 x₃ 还只有输入，x₁ 已生成两个 token，它们可以进入同一轮。投影等能拼接的线性算子共享一个大运算，attention 仍要按各请求自己的历史取数。下一轮可以退出已结束的序列、接纳新到达的序列，免去了在空槽上继续计算的浪费。[Orca，§3–4](https://www.usenix.org/system/files/osdi22-yu.pdf#page=6)

![Orca 原文图 10。横轴是请求吞吐，纵轴是按输出长度归一化的请求延迟中位数。](assets/orca-10.png)

图 10 中间面板是 FP16、175B、16 张 40 GB A100，层间切为两段、段内 8 卡。输入长度从 32–512 均匀采样，生成上限从 1–128 均匀采样。作者在约 190 ms/输出 token 的归一化中位延迟处比较，FasterTransformer 为 0.185 req/s，Orca 为 6.81 req/s。左图 101B 的低负载段，两边都凑不齐 batch，调度优势随之缩小。这里的纵轴包含排队和 prefill，不能当作两次流式输出之间的间隔；2022 年基线也不能用于推算当前服务收益。[Orca，§6.2](https://www.usenix.org/system/files/osdi22-yu.pdf#page=12)

## 每轮能算多少，整张卡能留多少

**先分清两笔预算。** vLLM 的 `max_num_batched_tokens` 是一个调度步允许处理的新 token 总量，`max_num_seqs` 约束这一轮能调度的序列数，`max_model_len` 则约束单条请求的上下文长度。已有的 8K 历史会被 attention 读取，但一个普通单步 decode 通常只消耗一个新 token 名额。开启推测解码、并行草稿或多模态输入时，要按实际调度计数重新核对。[vLLM 调度器](#ref-sched)

在开头的例子里，假定 decode 优先、每条序列只取一个新 token，且还有序列槽和空闲 KV 页。若预算为 512，32 个 decode 占去 32 个名额，长提示这一轮最多前进 480 个 token；预算为 2,048 时最多前进 2,016 个。增大预算通常有利于较大 prefill 矩阵乘，单轮运行时间、临时激活和其他用户的等待也可能增加。先按输入长度分桶看 TTFT 和逐 token 间隔，再看调度日志中实际装进了多少 token；配额长期用不满时，增大上限通常解决不了问题。[vLLM 调优指南](#ref-opt)

![PagedAttention 原文图 6。左边是请求的逻辑 KV 块，中间是块表，右边是 GPU 的物理块。](assets/paged-6.png)

左侧连续的历史按逻辑位置分组，块表把三组历史映到右侧物理块 7、1、3。即使没有足够长的连续空洞，只要池中还有页就能继续生成。分页减掉预留和外部碎片，末页仍可能留空。复制分支共享同一段因果前缀时可以共享物理页，写入共享尾块需处理写时复制。对话文字相似不足以断定能共享，模型、adapter、位置和前缀语义也必须匹配。[PagedAttention，§4](https://arxiv.org/pdf/2309.06180v1#page=6)

一张卡上每个已缓存 token 的 KV 有多大？先只看相同结构的全历史 attention 层，用本 rank 实际保存的头数估算。

$$b_{KV}=2L H_{KV,local} d_h s$$

前面的 2 分别计 K 和 V，L 是本卡承载的层数，H 是每层本卡实际存储的 KV 头数，d 是 head dimension，s 是元素字节数。取 32 层、8 个本地 KV 头、维度 128、BF16 每元素 2 字节，结果为 **128 KiB/token**。一条已缓存 8,192 token 的请求需要 **1 GiB**，16 token 的页为 2 MiB。若专用于这些页的池有 24 GiB，理论能存 196,608 个 token，即最多 24 条这样的满长请求；继续生成要留页。这里忽略末页浪费、对齐、元数据和共享。TP 复制部分头时直接用本地头数，混合滑窗、MLA 和 SSM 则分别按各层的状态布局核算。

**从启动日志识别 KV 池的分配模式。** `gpu_memory_utilization` 描述实例的设备内存预算，和监控里的 GPU 忙碌率是两个量。在本文核对的 vLLM 快照，CUDA/ROCm 的 extensible KV 路径在图捕获、预热后按可用内存定容，保留瞬态使用量和安全余量，该路径解析出的默认比例为 1.0；估算路径的默认值为 0.92。显式 `kv_cache_memory_bytes` 则单独指定每卡 KV 字节预算，覆盖比例定容。记录启动时的实际模式、可用块数和总 token 数，再决定是否调整。图桶、通信 workspace、临时激活或同卡其他进程都可能改变结果。[vLLM 缓存配置与分配说明](#ref-cache)

![PagedAttention 原文图 12。六个子图按 OPT 模型规模和请求分布分组；曲线向右推迟陡升表示能承受更高到达率。](assets/paged-12.png)

图 12 的纵轴是归一化延迟，横轴是请求到达率。同一面板中，对比 vLLM 和三种 Orca 分配策略，蓝线在更高到达率才进入长队列。跨面板的模型、GPU 数或长度分布发生变化。图 18 给出理解曲线所需的反例：context 64/128/256、batch 8/32 的 attention 微基准中，作者报告块表访存等因素使单个 attention 算子比 FasterTransformer 慢 20–26%。右侧增大 block size 后，不同长度分布的曲线也会分开。服务收益来自可驻留请求增加，不能把它归因于一次 attention 延迟下降。[PagedAttention，§6–7](https://arxiv.org/pdf/2309.06180v1#page=12)

![PagedAttention 原文图 18。左图是 kernel 延迟，右图是 block size 对端到端归一化延迟的影响。](assets/paged-18.png)

**线上判别。** TTFT 升、等待队列长、池接近耗尽且 preemption/recompute 增长，先看每请求存活 token 数、前缀命中和取消后释放。若池有余量而 decode 间隔跟大块 prefill 同时尖峰，先扫 token 预算。若卡已出现 OOM，保存失败时的 shape、图桶、各 rank 的峰值和 workspace，再比较小预算或少捕获桶的基线。盲目扩大 KV 池可能挤掉下一轮的临时空间。

## 长提示与流式输出怎样共用一轮

![Sarathi-Serve 原文图 7。沿时间轴看 A、B 正在 decode 时，C、D 的新提示如何插入。](assets/sarathi-7.png)

上方一次处理完整新提示，A、B 的两个输出 token 之间夹入长 prefill。中间只顾老请求时，新请求等得更久。底部将 C 的提示拆成多轮；每轮给活跃 decode 留位置，再填入短 prefill。它利用 decode 较低 batch 时的计算余量，同时限制一次 prefill 的干扰。图中「no stalls」描述的是没有因插入整轮 prefill 而跳过旧请求，实际混批仍会拉长某一轮。[Sarathi-Serve，§4](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=7)

![Sarathi-Serve 原文图 10。上下分别是聊天和论文摘要长度分布，每组内比较严格与宽松延迟门槛下的容量。](assets/sarathi-10.png)

在 Yi-34B、TP2、两张 80 GB A100 的聊天负载上，以 P99 TBT（相邻 token 时间）不超过 0.2 s 为严格条件，作者报告最大可持续请求率是当时 vLLM 的 3.7 倍、Orca 的 4.0 倍。作者按泊松到达产生请求，聊天和摘要的输入长度中位数分别为 1,730 和 7,059，剔除总长超过 8,192 和 16,384 的请求，并限制调度延迟中位数。该实验复用了长度特征，不能覆盖真实多轮前缀命中、突发到达或租户争用。图中的倍数也不能用于现在已采用 chunked prefill 的 vLLM。[实验协议与图 10](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=11)

![Sarathi-Serve 原文表 4。固定 Yi-34B、两张 A100、128 个请求和 1,024 token 预算，分离混批与切块的作用。](assets/sarathi-T4.png)

表 4 的单位都是秒。读聊天两列：只混批的 P50 TTFT / P99 TBT 是 **0.53 / 0.68**，只切块是 **1.04 / 0.17**，组合是 **0.76 / 0.14**。组合显著缓解生成间隔，也比只切块更早出首字；若只比较首字，只混批仍占优。论文摘要工作负载的组合值变为 3.90 / 0.17，长 prompt 的读取成本仍在。这组消融解释了为什么服务压测至少需要同时记录两种延迟。[表 4 与 §5.4](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=14)

## CUDA Graph、ACLGraph 与算子融合

**先看时间线上空白在哪里。** 一串短 kernel 之间，设备常等待 CPU 提交下一项工作。CUDA Graph 在预热后捕获一组操作及依赖，再用一次 replay 提交。常见实现按 batch/token shape 分桶，复用静态输入缓冲区，在回放前更新内容。覆盖更多桶可以减少回退或 padding，也会增加冷启动时间、图池占用和测试面。记录「实际 token 数 → 捕获桶 → padding 数 → replay 或 eager」直方图。若大 prefill 已经长时间占满矩阵单元，消除 launch 间隙的收益会很有限。[vLLM CUDA Graph 设计](#ref-cuda)

在 CUDA 上，把 eager 作为执行参考，再分别比较 piecewise 与 full。在动态算子、不同 attention backend 或 mixed batch 上，分段捕获可以保留不适合整图的路径。比较首轮冷启动、稳定后每步 host 提交时间、device 时间和 KV 页数。`--enforce-eager` 还会影响编译，拿它和默认路径做 A/B 时得到的是组合开销；要归因到回放，保持编译产物和融合策略一致，只改 capture 模式。[vLLM 图模式与调优说明](#ref-opt)

**Ascend 的软件层次。** CANN 提供昇腾算子、编译与设备运行时，torch_npu 连接 PyTorch 与 NPU，vLLM Ascend 决定哪些 batch 进入图路径。在核对版本的常规编译路径中，Npugraph_ex 在捕获前优化 FX 图，ACLGraph 经 `torch.npu.NPUGraph` 完成运行期 capture/replay。`FULL_AND_PIECEWISE` 可让 uniform decode 走整图、mixed batch 走分段；Ascend 复用了 `cudagraph_mode` 配置名。该版本还注明部分模型已默认使用 Breakable ACLGraph，并计划移除旧的 torch.compile 路径。发布记录应固定 NPU、驱动/固件、CANN、torch_npu、插件与模型版本，再从日志确认真正执行的路径。[vLLM Ascend 图模式指南](#ref-asc)

遇到 capture 失败，先区分输入 shape 不支持、显存不足和 stream 资源不足。指南列出错误码 207008 与 “Stream resources are insufficient” 的组合，此时可以减少捕获档位或最大档位，再验证覆盖率。用 msprof 或 torch_npu profiler 对齐 host 提交、device task、HCCL 和同步，比较相同请求分布的 eager、分段与整图。CUDA 上的 SM、NCCL 和图池结论需要在昇腾侧重新验证。[ACLGraph 设计与运行约束](#ref-acl)

### fuse_norm_quant、fuse_act_quant 和 fuse_attn_quant 实际少了哪次搬运

|vLLM PassConfig 字段|匹配的相邻操作|需要在编译结果里确认什么|
|---|---|---|
|`fuse_norm_quant`|RMSNorm（可带 residual add）→ 量化|归一化结果由同一 kernel 量化写出，残差旁路与 scale 输出仍正确|
|`fuse_act_quant`|SiLU 与另一分支逐元素乘 → 量化|门控激活的临时结果消失，分组宽度、scale 和布局符合下游 GEMM|
|`fuse_attn_quant`|attention **输出** → 量化|attention backend 能直接生成下一算子消费的低精度张量；与 KV cache 量化分开验证|

若中间激活有 N 个 BF16 元素，单独物化再供下一 kernel 读取，逻辑上包含一次 2N 字节写和一次 2N 字节读。融合有机会省掉这 4N 字节的中间读写；cache 命中、scale 的读写和寄存器压力决定实际 HBM 变化。Graph replay 能把两个 kernel 一起提交，却仍可能完整保留这次中间物化。编译器生成的融合 kernel 也可能比手工 custom op 快。逐个字段切换，比较编译前后匹配数、实际 kernel 名称、DRAM bytes、输出 dtype/scale 与服务延迟；源码给出的支持矩阵随平台、量化格式和 attention backend 改变。[vLLM fusion 设计与配置示例](#ref-fuse)

## MoE 的共享专家何时值得重叠

一个 MoE 层中，所有 token 都经过 shared expert，路由器还会为每个 token 选择若干 routed experts。后者若分布在不同设备，需要派发 token、做 grouped GEMM、再 combine。共享分支也使用原始 hidden states，通常可以在路由分支处理期间先算；两路真正的依赖出现在输出合并前。若原串行的两路分别耗时 60 和 90 μs，理想重叠最多省 60 μs，合并、事件和两路资源竞争都会吃掉这部分收益。这里是关键路径算例。

vLLM 的 runner 区分三条路径：kernel 内部处理重叠、辅助流执行 shared expert、串行执行。辅助流先等 input-ready 事件，完成后记录 output-ready，主流在消费结果前等待。`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` 限制何时选辅助流，`VLLM_DISABLE_SHARED_EXPERTS_STREAM` 可用作辅助流对照，内核内部重叠需另行辨认。大 batch 的两组 GEMM 可能争用同一组 SM 或 HBM。完全分片的 LoRA 在两条流都可能使用同一 TP communicator，当前实现主动关闭该类重叠；开启 EPLB 时还依赖 all-to-all backend。[vLLM SharedExperts](#ref-moe)

检验时保留同一批路由输入，在每个 rank 上标出 dispatch、共享/路由计算、combine、join wait 和整层结束点。若两块 GPU kernel 确实同时运行，但最慢 rank 更晚结束，瓶颈可能是热点专家或通信资源争用。按每专家 token 数、关键 rank 完成时间和 p99 decode 间隔判定，不能把时间线上的交叠面积当成省下的墙钟时间。

## PCIe 上的 AllReduce、AllGather 与 ReduceScatter

假设两卡分别持有部分结果 [1,2]、[10,20]。求和 AllReduce 后两卡都有 [11,22]；求和 ReduceScatter 后各留 [11]、[22]；对这两个分片再做 AllGather，两卡就都得到 [11,22]。若直接对原始两个向量做 AllGather，则两卡得到 [1,2,10,20]。先确定下一算子要完整结果还是本 rank 分片，才能决定是否需要把数据再传一遍。TP 的行并行线性层常需汇总部分和；序列并行能在部分算子间保持分片，把 gather 推迟到真正需要完整输入的位置。

**FlashInfer PCIe IPC AllReduce。** 单机进程通过 CUDA IPC 映射对端 GPU 缓冲区，用 P2P 访问在 PCIe 上传输。IPC 是共享映射机制，链路仍承担流量。小 decode 消息常受每次启动与 rendezvous 延迟支配，通信路径、workspace 生命周期和 capture 时的流归属都重要。本文核对的 vLLM wrapper 接受 TP 2/4/8、FP16/BF16，并检查 capability 对应的大小上限、全组同机、实际 P2P、连续二维张量、hidden size、16 字节对齐和已准备行数。还要让各 rank 的选择一致；不符合条件时转到其他后端。DBO/多微批在该快照被排除。库能构建 workspace 并不保证当前机器的服务会命中它。[vLLM PCIe IPC wrapper 与分发](#ref-ar)

对照实验固定 rank 排序、消息 dtype、形状和 CUDA Graph 模式，以 NCCL 为基线。预热和 tune 完成之后，分别测实际 decode 桶和较大 prefill 桶，记录实际选中后端、每次 collective 的 p50/p99、整个 decode 步和每卡 workspace。可用 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` 排除这一分支，但要核对剩余分支中实际选中了什么。改变拓扑或 shape 后重做 tuning。跨节点要另测网卡与网络路径，此 IPC 路径只面向单机。[后端准入与 shape 准备](#ref-dispatch)

**PCIe AllGather / ReduceScatter 的拓扑算例。** FlashInfer 对有序 4+4 的 TP8 给出可核算的模型：设 S 为每 rank 的 AG 输入或 RS 输出字节。平铺向对岛四个 rank 各发一片，跨岛定向 payload 共 32S；分层调度只跨岛交换一个片或局部和，共 8S。每 rank 总 peer payload 仍为 7S。AG 可先同 XOR 4 的对端交换，再在岛内按 XOR 2、1 扩散；RS 先在四卡岛内合并，再跨岛交换 owner partial。跨岛字节减为四分之一，实际延迟还包括 barrier、排队、本地读写和 copy 提交。[FlashInfer AG/RS 设计](#ref-agrs)

|路径|何时可能有利|实验必须覆盖的边界|
|---|---|---|
|AG flat push / recursive doubling|小消息偏好少同步，拓扑不均衡时递归交换能改变流量分布|flat push 的该实现限 TP4；递归路径支持 2/4/8|
|AG copy engine|有序 4+4 TP8、连续块较大时可由复制引擎负责部分搬运|提交成本、与 H2D 的 copy engine 争用；小消息需单测|
|RS flat / 两岛分层|TP2/4 用 flat；满足准入的 TP8 可先在岛内归约|分层 partial 转回输出 dtype 时会多一次舍入，按容差核对数值|
|缺少拓扑证据|先以 NCCL 建立稳态对照|当前库要求逻辑 rank 0–3、4–7 对应两岛；TP8 RS 可报 unsupported，业务调用端必须有回退|

先看 `nvidia-smi topo -m` 和 GPU/进程绑定，再对照库的双向 NVML 证据与实际 peer 测试。分别记录单 rank 分片字节和完整逻辑消息字节，在同一口径下画延迟对大小的曲线。若模型只使用 AllReduce，AG/RS microbenchmark 变快不会自动改变服务，需要确认框架实际调用了对应 collective。[FlashInfer 接口、variant 与 admission](#ref-agrs)

## BF16 SSM、pinned memory 和主机侧串行

**SSM 缓存存的是递推状态。** 状态空间模型每步从上一步状态和当前输入生成新状态。简化成下面的逐步更新，A 和 B 可以随输入变化，实际实现可能包含卷积和门控。

$$h_t=A_t h_{t-1}+B_t x_t$$

h 是每条活跃序列持有的状态。与全历史 attention 的 KV 不同，一层纯递推在增量 decode 中可以只保留固定形状的当前状态。设每层每序列有 D 个状态元素，单次读旧状态并写新状态的逻辑字节从 FP32 的 8D 降到 BF16 的 4D；只针对状态数组，混合模型中的 attention KV、卷积缓存和计算累加精度另算。vLLM 的 `mamba_ssm_cache_dtype` 单独控制 SSM state，`auto` 会参考 `mamba_cache_dtype`，后者也涉及卷积状态。要从实际已分配 tensor 查 dtype 和 stride。有效的比较是同一模型只改 state dtype，并记录 kernel 是否支持该布局。[vLLM CacheConfig](#ref-cache)

BF16 有与 FP32 相同宽度的指数域，但有效精度更低，每轮写回的舍入会进入下一轮更新。用同一段 token 强制逐步喂入，分别在短序列和长序列的早、中、末位置比 FP32 参考的状态相对误差、logits 与 top-k；再做真实生成和任务质量回归。自由生成在一次采样分岔后会迅速走向不同上下文，单比最终文本很难定位误差来源。若状态更小却吞吐不变，检查 kernel 是否内部升精度、重复转换，或主要时间仍花在权重和 attention KV。

本次用 CPU 做了一个舍入实验。令状态从 1 开始，每步加 1/1,024，计算后按最近偶数舍入并写回，共做 1,024 步。FP32 最终为 **2.0**，BF16 每步写回后仍为 **1.0**。在 1 附近，BF16 相邻可表示数相差 1/128，这个增量小于半个间距。真实 SSM 的衰减、输入和累加方式各异，这个实验只说明小更新可能在状态写回时消失，模型质量仍需在目标任务上验证。

**pinned 与 coalesced 发生在不同环节。** 主机端预先分配可复用的页锁定缓冲区，H2D 可用 DMA 异步搬运；在独立 stream 上排队，配合设备复制引擎与正确依赖，才有机会和计算重叠。用完源缓冲区必须等复制完成，D2H 到主机后也须等 event 再读。每次请求临时 `pin_memory()` 需要额外复制，可能抵消收益。池按大小分档，量测池命中率、锁页占用、实际传输时长和 NUMA 位置。[PyTorch pinned memory 实验指南](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)

「合并」至少有两个可分别测量的含义。主机可以把多个小 tensor 的 token IDs、offsets 等打包成连续区，一次提交 H2D，再用 offsets 找回各字段。收益来自减少小复制的固定开销，代价是打包、对齐、等待凑包。设备上的 coalesced access 指一个 warp 的线程访问相邻且合适对齐的地址，能用较少内存事务服务同样的有效字节。前者看 memcpy 次数与 CPU 打包耗时，后者看访问 stride、事务或 sector 数与有效带宽。把非连续 view 做成 contiguous 也可能引入一整次复制，必须计入端到端耗时。

**怎样读 `_gpu_lock`。** 截至核对日期，已查的公开 vLLM 调度与缓存配置中没有可映射的同名服务开关。以下按应用层互斥锁给出诊断，具体默认值和作用域需要实现方的定义。先找锁的定义、所有 acquire/release、持有者、作用对象和临界区：锁覆盖整个流式生成时，一条慢请求就可能挡住随后所有请求；只锁入队或共享缓冲区更新时，模型执行仍可并发。线程锁、进程锁和设备 stream event 的作用域不同。主机 launch 返回时设备可能仍在使用那块内存。

给请求记录「尝试拿锁、成功拿锁、提交设备任务、释放锁、设备完成」五个时间戳，争用等待与持锁时长分别做分位数，关联队列长度和 GPU 空洞。若瓶颈是把多个独立请求包进同一长临界区，可在受控副本把入队元数据保护与设备缓冲区生命周期分开，或交由单消费者动态组批。并发、取消、超时、异常和流式输出均须验证请求与缓存槽对应正确。直接移除锁可能破坏状态所有权。

## 从压测结果决定下一步

**把客户端时间和服务器时间对齐。** TTFT 从请求发出到收到首个输出 token，含网络、排队、分词和 prefill；TPOT 可按一条请求的末 token 与首 token 时间差除以后续 token 数计算，只有一个输出 token 时不定义。ITL 是每一对相邻 token 的间隔，一次长停顿容易被平均 TPOT 掩盖。流式协议若合并多个 token 成一包，客户端得到的是包间隔，需要额外的服务端 token 时间戳。吞吐分别报完成 req/s 和输出 tok/s，输入与输出混合计数另列。

$$G=\frac{\sum_i \mathbf{1}[\mathrm{success}_i\land\mathrm{TTFT}_i\leq T_f\land\mathrm{TPOT}_i\leq T_p]}{\Delta t}$$

G 是本次定义的 request goodput，单位 req/s，两个 T 是预先约定的门槛，分子只数在统计窗内完成且两个目标都满足的请求。约定长短输出分组、单 token 请求的门槛处理方式，单列错误、超时和拒绝率。在同样 60 秒、同样稳态观察窗中，若 A 完成 600 条、480 条达标，B 完成 560 条、520 条达标，A 原始吞吐为 10 req/s，B 约 9.33；goodput 分别为 8 和 8.67。此处是定义算例。若产品要求「生成中不能卡顿」，另加每请求最大或高分位 ITL 条件。成本可用整组副本每小时价格除以每小时达标输出的百万 token 数，并说明空闲副本是否在成本内。

|线上症状|优先做的一组对照|决定是否保留的观测|
|---|---|---|
|长提示到达时，其他流同时停顿|固定 KV 池和并发，只扫 512 / 1,024 / 2,048 的步预算|按输入长度分组的 TTFT、p99 ITL、实际 prefill chunk 与 goodput|
|并发升高后抢占、重算，排队持续增长|固定预算，改变可用 KV 页或活跃序列上限|每 rank 峰值、抢占率、前缀命中、队列能否回落|
|小 batch decode 满是短 kernel 与间隙|同一批 shape 对比回放档位，再单独消融每个融合 pass|捕获或回退比例、冷启动秒数、kernel 数、设备总步时|
|MoE 或 TP 扩卡后更慢|固定卡数和映射，分别切换 shared overlap、通信后端|关键 rank、专家倾斜、collective 消息分布、输出误差|
|CPU 忙、GPU 间歇空闲|预分配 pinned buffer，分开比较 pack、异步复制与锁作用域|CPU 排队/锁等待、H2D 次数、event 因果、端到端尾延迟|
|短输入通过，长生成质量下降|固定 token 前缀，FP32/BF16 状态对照；量化融合另做一组|分位置 logits、任务质量、超长序列状态误差和吞吐|

### 一次可复用的在线实验

1. **冻结基线。** 记录模型 revision、tokenizer、硬件与 rank/NUMA 映射、功率/频率策略、引擎/驱动/通信库版本、精度、TP/EP、起始 KV 页数、捕获桶和命中的后端。先让模型在各组完成相同预热，冷启动和稳态分别计时。
2. **保存工作负载。** 保留每条请求的到达间隔、输入/输出长度、共享前缀、租户和取消事件。一个固定长度合成集适合归因；长短混合、突发与前缀复用的流量回放检验上线条件。对比时固定 tokenizer、采样种子、实际输出或统一停止策略，分别运行冷、热前缀缓存。
3. **先扫负载再扫开关。** 用开环请求率从低压到队列无法回落的区间，观察饱和点；固定并发的闭环测试可补测单用户体验，但会因服务变慢而自动降载。每档重复多轮，报告样本数、观测窗、每轮 p50/p95/p99 和波动；分位数样本不足时保留原始分布。
4. **保留实际命中证据。** 每个候选先单独改变，再测最可能互相影响的组合，例如预算 × 图桶、图池 × KV、shared overlap × collective、packing × pinned。按 request ID 对齐调度日志与短窗口 profiler；稳态吞吐单独在关闭详细追踪时复测。
5. **用达标请求决定上线。** 相同卡数下检查 goodput、质量、错误率和故障后恢复；再把副本数、冷启动时间及突发扩容算入成本。一次高负荷跑完仍有积压时，分别报告到达率、完成率与 drain 时间。保留基线配置作回滚点。

下面是 vLLM 的最小形状对照示例。服务与压测客户端分别在两个终端运行，MODEL 指向同一个已部署模型。固定长度随机请求用于验证调度比较；替换为流量回放后再作容量结论。

```bash
# Server
vllm serve "$MODEL" --max-model-len 12288 \
  --max-num-batched-tokens 1024 --max-num-seqs 64

# Client
vllm bench serve --model "$MODEL" --dataset-name random \
  --random-input-len 8192 --random-output-len 128 \
  --num-prompts 256 --request-rate 2 --seed 17 --ignore-eos \
  --goodput ttft:1500 tpot:80 --percentile-metrics ttft,tpot,itl
```

模型须支持示例上下文并能装入设备，且开启支持分块的 prefill 路径。两个演示门槛分别是 1,500 ms 首字与 80 ms TPOT。客户端忽略 EOS 以固定合成负载的实际输出长度，生产回放时恢复真实停止条件。256 个请求可用于初筛，要估计稳定的请求级 p99 还需扩大样本。本文中的 GPU 服务性能数值来自原论文，容量、通信字节和 goodput 的算例为推导，本次未运行 GPU/NPU 压测。[vLLM bench serve](#ref-bench)

### 还有哪些部署问题没有一个固定答案

当长 prefill 持续妨碍 decode，可以进一步比较分池部署：分别为两阶段选择并行度，交换 KV，使 decode 卡免受长 prefill 干扰。代价转移到 KV 传输、连接器、排队和资源配比。用上文的 1 GiB 请求估算有效链路带宽下的传输下界，并量出网络拥塞时的 p99，再和混部的实际停顿比较。另一条路线是按历史前缀路由至已有 KV 的副本，代价是命中率与负载均衡之间的冲突。未来是否需要动态改变 chunk 或图桶，应由到达分布变化后的达标率、重捕获成本与稳定性回答。本文没有跨平台同条件的统一领先者。[vLLM 的分配与调度约束](#ref-opt)

## 来源与版本

<p id="ref-orca"><strong>Orca · OSDI 2022 · Yu 等，§3–4、§6.2</strong><br><a href="https://www.usenix.org/system/files/osdi22-yu.pdf">https://www.usenix.org/system/files/osdi22-yu.pdf</a></p>

<p id="ref-paged"><strong>PagedAttention · SOSP 2023 · Kwon 等，arXiv v1（2023-09-12），§4、§6–7</strong><br><a href="https://arxiv.org/pdf/2309.06180v1">https://arxiv.org/pdf/2309.06180v1</a></p>

<p id="ref-sarathi"><strong>Sarathi-Serve · OSDI 2024 · Agrawal 等，2024 年 3 月公开预印本，本文使用会议版 §4–5</strong><br><a href="https://www.usenix.org/system/files/osdi24-agrawal.pdf">https://www.usenix.org/system/files/osdi24-agrawal.pdf</a></p>

<p id="ref-sched"><strong>vLLM · SchedulerConfig · 调度 token 与序列预算</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/config/scheduler.py">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/config/scheduler.py</a></p>

<p id="ref-opt"><strong>vLLM · Optimization and Tuning · extensible KV、抢占与分块</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/docs/configuration/optimization.md">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/docs/configuration/optimization.md</a></p>

<p id="ref-cache"><strong>vLLM · CacheConfig · 设备内存预算、KV 和 Mamba 状态精度</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/config/cache.py">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/config/cache.py</a></p>

<p id="ref-cuda"><strong>vLLM · CUDA Graphs · 模式、图桶与调度</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/docs/design/cuda_graphs.md">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/docs/design/cuda_graphs.md</a></p>

<p id="ref-asc"><strong>vLLM Ascend · Graph Mode Guide · CANN 环境、模型支持与 stream 资源</strong><br><a href="https://github.com/vllm-project/vllm-ascend/blob/80bba545a9430c800f4e56d9d0b7c65ffced45aa/docs/source/user_guide/feature_guide/graph_mode.md">https://github.com/vllm-project/vllm-ascend/blob/80bba545a9430c800f4e56d9d0b7c65ffced45aa/docs/source/user_guide/feature_guide/graph_mode.md</a></p>

<p id="ref-acl"><strong>vLLM Ascend · ACL Graph Design · 捕获、回放和动态形状</strong><br><a href="https://github.com/vllm-project/vllm-ascend/blob/80bba545a9430c800f4e56d9d0b7c65ffced45aa/docs/source/developer_guide/Design_Documents/ACL_Graph.md">https://github.com/vllm-project/vllm-ascend/blob/80bba545a9430c800f4e56d9d0b7c65ffced45aa/docs/source/developer_guide/Design_Documents/ACL_Graph.md</a></p>

<p id="ref-fuse"><strong>vLLM · Fusion Passes · 量化生产者和平台支持矩阵</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/docs/design/fusions.md">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/docs/design/fusions.md</a></p>

<p id="ref-moe"><strong>vLLM · SharedExperts · 分支选择、事件与限制</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/model_executor/layers/fused_moe/runner/shared_experts.py">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/model_executor/layers/fused_moe/runner/shared_experts.py</a></p>

<p id="ref-ar"><strong>vLLM · FlashInfer PCIe IPC AllReduce · 准入、调优、prepare 与回放</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py</a></p>

<p id="ref-dispatch"><strong>vLLM · CudaCommunicator · all-reduce 分发与回退</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/distributed/device_communicators/cuda_communicator.py">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/distributed/device_communicators/cuda_communicator.py</a></p>

<p id="ref-agrs"><strong>FlashInfer · PCIe IPC AllGather / ReduceScatter schedules · 拓扑、算法、流量与数值</strong><br><a href="https://github.com/flashinfer-ai/flashinfer/blob/cc8fce04be6d1948d0705fd8fec6a755db8f7688/docs/design_docs/pcie_ipc_ag_rs.rst">https://github.com/flashinfer-ai/flashinfer/blob/cc8fce04be6d1948d0705fd8fec6a755db8f7688/docs/design_docs/pcie_ipc_ag_rs.rst</a></p>

<p id="ref-pin"><strong>PyTorch · A guide on good usage of non_blocking and pin_memory() · 主机缓冲区与正确同步</strong><br><a href="https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html">https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html</a></p>

<p id="ref-bench"><strong>vLLM · Serving Benchmark · 请求率、测量口径与结果字段</strong><br><a href="https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/benchmarks/serve.py">https://github.com/vllm-project/vllm/blob/bbf66cffbbe4eb24a4bcd1a30b22a45d0bd1cd5f/vllm/benchmarks/serve.py</a></p>

