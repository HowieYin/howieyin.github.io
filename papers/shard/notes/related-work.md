## 2. Related Work：宽度、token、深度与精度是不同的调节轴

**Paper · p.2。**静态压缩改变单个模型；supernet 和 slimmable networks 让一套权重覆盖多个宽度；token pruning/merging 改变序列长度；early exit 改变有效深度。MatFormer 主要嵌套 FFN，Scala 缩放整体宽度，Elastoformer 从预训练 ViT 出发进行 prune-and-grow。SHARD 选择整体宽度缩放，但对注意力保留所有 heads。

| 方法轴 | 改变什么 | 对参数驻留的影响 | 与 SHARD 的关系 |
|---|---|---|---|
| 量化 / 剪枝 | 数值精度 / 权重结构 | 可减少每档存储 | 可组合；本论文实验仍为 FP32 |
| Token merging / pruning | token 数 L | 通常不减少模型权重 | 可与宽度嵌套组合 |
| Early exit | 实际执行层数 | 完整骨干及出口通常驻留 | 输入难度轴，与资源轴互补 |
| MatFormer | FFN 内层宽度 | 共享参数覆盖多个点 | 不同步缩小全部 attention / residual 宽度 |
| Scala / Elastoformer | 整体宽度、head 子集 | 嵌套或派生模型 | 头的处理和训练初始化不同 |
| SHARD | D、每头 h、MLP 宽度 | 一个活跃子模型 + 外存 deltas | 保留 head 数、联合优化前缀 |

**External / Caveat。**论文把 token 方法概括成主要依输入、难以满足硬预算，这个概括偏宽。ToMe 的 merge rate 可由用户设置，改变每层 token 数；外部系统也能为 early exit 或 token 方法增加资源策略。固定 FLOPs 只是计算图操作量确定，仍不构成真实设备上的硬延迟保证。量化也可以有多档配置，因此“静态压缩不可调整”只适用于单一固定导出。

**Interpretation。**SHARD 的差异应限定在“预训练结构保持 + 全层宽度嵌套 + 参数切换”。sandwich sampling、in-place distillation 和嵌套前缀本身在更早的 slimmable 研究中已有基础。



## External：技术演进与截至 2026-12-09 的研究

以下比较以原论文、作者项目页和官方出版页面为依据。SHARD v1 发布仅两天，本次定向检索未找到可核实的后续论文、独立复现或产业落地；“未找到”不表示不存在。

| 时间 / 工作 | 核心技术 | 优点 | 边界 | 与 SHARD 的关系 |
|---|---|---|---|---|
| 2019 · [US-Nets](https://arxiv.org/abs/1903.05134) | sandwich rule、in-place distillation、任意宽度共享 | 多预算训练基础成熟 | 主要以 CNN 为背景 | SHARD 联合宽度训练的重要前序思想 |
| 2022/2023 · [ToMe](https://arxiv.org/abs/2210.09461) | 合并相似 tokens，用户可调 merge rate | 现成 ViT 可无需重新训练应用 | 权重常驻，序列路由另有开销 | 可与 head-aware 宽度缩放组合 |
| 2023/2024 · [MatFormer](https://arxiv.org/abs/2310.07707) | FFN 内部 Matryoshka nesting、mix’n’match | 一次训练导出多种细粒度子模型 | residual 与 MHA 宽度固定 | 不等于 SHARD 的全层同步切宽 |
| 2024 · [Scala](https://arxiv.org/abs/2412.04786) | 整体宽度切片，isolated activation、scale coordination | 多容量 Transformer 共享 | 从零训练与结构处理影响成本 | SHARD 的直接 slimmable 对照 |
| SEC 2025 / arXiv 2026 · [Elastoformer](https://arxiv.org/html/2609.10018) | 预训练 prune-and-grow、部分冻结 | 避免整个 supernet 从零训练 | 串行阶段、头子集、训练预算权衡 | 同样继承预训练；不可都归为从零训练 |
| CVPR 2026 · [ThinkingViT](https://openaccess.thecvf.com/content/CVPR2026/html/Hojjat_ThinkingViT_Matryoshka_Thinking_Vision_Transformer_for_Elastic_Inference_CVPR_2026_paper.html) | Matryoshka thinking、递增 heads、confidence routing、token recycling | 按样本难度分配计算 | 可能多次前向，评价轴不同 | 与 SHARD 的设备资源轴互补；非后续成果 |
| 2026-10 / v2 11-13 · [AdaptViT](https://arxiv.org/abs/2610.02288) | RISC-V 单 binary，以 mask/loop bounds 切 subnet，配合自定义 ISA | 减少多版本 binary，软硬件共设计 | 特定 ISA、CPU 环境、模型预算 | 对照“运行时表示与编译产物”的另一条路 |
| 2026-12-07 · [SHARD](https://arxiv.org/abs/2612.11081v1) | 头内等比例切片、联合训练、base+deltas | 预训练适配与参数增量切换 | controller、统一 ONNX 路径、热/尾延迟证据不足 | 本次精读对象 |

### Before / This Paper / After / Current State

**Before。**US-Nets 建立共享宽度训练；MatFormer 将嵌套用于 Transformer FFN；Scala 探索全宽缩放；Elastoformer 降低预训练 ViT 的派生成本。ToMe、early exit 和 ThinkingViT 则发展输入相关计算。

**This Paper。**SHARD 把 head 内宽度作为资源档位变量，保留预训练 head 的多样性，同时将模型切换的数据搬运降到新增坐标。新意集中在 Transformer 结构处理及其与 runtime 的组合。

**After。**截至本次阅读，没有可核实的 SHARD follow-up。Swin、CLIP、token merging、controller 都是作者未来计划，不能放到“已实现进展”中。ThinkingViT 和 AdaptViT 在 SHARD 之前或同期，不能画成它的后继。

**Current State。**没有统一的“自适应 ViT SOTA”：分类 accuracy–FLOPs、输入平均吞吐、设备功耗、参数驻留、切换时延、编译产物大小分别有不同 frontier。工程上应先决定任务和硬件，再建立可比较的预算曲线。

### 当前前沿为什么不能直接排一个冠军

| 研究 | Benchmark / 规模 | 报告指标 | 开放情况 | 能否与 SHARD 数字直接比较 |
|---|---|---|---|---|
| SHARD | DeiT-B 五档，ImageNet-1k，Orin Nano | 80.39–83.03% top-1，4.62–17.59 GFLOPs，稳态能耗与切换 | 作者代码和权重入口 | 是本文中心设置；与其他 recipe 仍需匹配 |
| ThinkingViT | ImageNet-1k，嵌套 ViT，作者同吞吐/GMAC 对照 | 相对其对照同吞吐 +2.0 pp、同 GMAC +2.9 pp | 官方论文及代码入口 | 不同结构、硬件、MAC/FLOP 口径；不能用增益排位 |
| MatFormer | 语言和视觉任务，多种 submodel | 最新 v2 报告 850M→582M 等可抽取范围 | [项目页](https://devvrit.github.io/matformer/)及论文 | 不同模型规模、FFN-only 轴，非 Orin 同场测试 |
| AdaptViT | 自适应 ViT / RISC-V 软件与 ISA | 单 binary 163 MB vs 约 800 MB，多项加速；ISA 扩展报告 1.56×、33% 节能及 24.7% 面积增加 | 论文与研究实现信息 | 不是 Jetson/GPU，面积和 energy 都有不同基准 |

**引用口径。**以上外部增益均是各作者在自身设置中的报告。不同 MAC、FLOP 定义、预训练数据、模型大小、后端和统计方法无法直接归一成一条 SOTA 排名。
