## Implementation Audit：把论文公式与公开代码对齐

下面链接均固定到本次审计 commit，避免后续主分支变化影响复核。这里报告的是静态核对和官方文档值，未自行训练或跑 Jetson benchmark。

| 检查项 | 论文叙述 | 固定代码 / 文档 | 对复现的影响 |
|---|---|---|---|
| 模型骨干 | DeiT-B，ImageNet-21k teacher | [architecture.md](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/docs/architecture.md) 指最终为 DeiT-III；参数略不同 | 固定 `shard_deit_v3`、checkpoint 和配置；不混用早期默认 |
| 每步档位 | Algorithm 1 遍历五档 | [trainer L129–159](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/training/shard_trainer.py#L129-L159) 默认 sampled=4 | 明确 `simple` 或 sample 数，否则计算预算和训练频率不同 |
| teacher / loss | 最大档预训练 teacher、式 (7) | [trainer L193–270](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/training/shard_trainer.py#L193-L270) 最大档 teacher 默认关；窄档 KL+CE | 需要显式还原 recipe，核对 gradient scale |
| 跨档读取 | 描述为读取所需 delta | [move_to L69–91](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/networks/level_delta_utils.py#L69-L91) 逐个中间档执行 | 0→4 的四跳不能直接用相邻均值代表 |
| 降档内存 | 卸载参数，降低 memory | [linear.py](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/shard_modules/linear.py) 通过 view 缩小 `.data` | 检查 storage、allocator、RSS；必要时 clone 紧凑张量 |
| 分类头共享 | 描述为嵌套参数子模型 | [linear_select.py](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/shard_modules/linear_select.py) 每档独立 Linear | 骨干嵌套与独立 head 分开计入存储和替换 |
| Delta 大小 | overhead <5%，新增档几 MB | [drm.md](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/docs/drm.md) 364.5 vs 346 MB，新增块几十 MB | 区分参数增量与格式 overhead |
| ONNX 衔接 | DRM + ONNX deployment pipeline | [benchmark L112–165](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/utils/jetson_harness/benchmark_levels.py#L112-L165) 逐档导出并建 session | 公开证据尚未覆盖 session 内在线权重更新 |
| 输入计时 | GPU 预分配输入 | 同一 benchmark 默认计入 `x.cpu().numpy()` | 统一输入搬运、I/O Binding 及 provider |
| 能量 | 执行窗口采样积分 | [energy_stats L1–48](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/utils/jetson_harness/energy_stats.py#L1-L48) 功率快照×时长 | 精度依赖采样周期及稳态假设 |
| 检索特征 | generic feature extractors | [evaluate_retrieval.py](https://github.com/sudaksh14/SHARD/blob/eebad6d7f694a82cd6ab38957ab50e3163186cb7/scripts/evaluate_retrieval.py) 归一化分类 logits | 不等同任意 embedding 对齐 |

### 可执行复现路线与服务部署建议

1. 固定作者 commit 与 final model config，记录 teacher 来源、训练初始化、五档实际参数量、pretrained 权重条款。
2. 先做输出一致性：每档 base copy 与共享模型对齐，测试 0→4→2→0、多跳与随机轨迹；同时检验 head-aware W_O、bias、LayerScale、LN 和 classifier。
3. 显式配置全档/采样训练、teacher 和 loss 权重，报告实际 sample 计数、wall time、GPU-hours 及估计 EFLOPs。
4. 使用统一静态图后端公平比较所有子网。GPU I/O Binding 与包含复制的测试分开；同精度、batch、分辨率、provider、warmup 和功率模式。
5. 参数切换与 backend session 生命周期做联合实验。若保留五个 session，要计入常驻内存；若重建 session，要计入导出/初始化/优化时长；若改为自定义 runtime，要证明权重更新一致性。
6. 测试降档物理 storage 回收、升档瞬时峰值、并发同步、p99、cold/warm cache、30 分钟热稳态及 deadline miss。
7. 加入资源策略和真实输入流，报告档位分布、任务质量、平均/尾延迟、总能量与切换能量。频繁切换加 hysteresis。

**移动端迁移 · Interpretation。**对 QNN/HTP 或其他 NPU，通常应先验证固定形状的各档导出、算子支持和编译产物。共享浮点权重不会自动使五个编译 context 共享 NPU 内存；各档量化 calibration scale、packed layout 和 graph initialization 也可能不同。论文未测试 INT8/INT4、TensorRT 或 QNN，无法直接宣称保持同样节能。端侧预算表应来自真机测量，再由 controller 选择满足延迟、温度和质量约束的档位。



## My Takeaways：优点、代价与下一步实验

**Strengths。**head-aware 切片简单明确，能从预训练权重直接构建合法子网；同条件 head-selection 消融较有针对性；参数、算量、训练、端侧和下游任务覆盖面较全；公开代码让关键实现差异可以复核。增量参数管理比完整模型热加载更契合嵌套共享。

**Weaknesses。**训练 recipe 的公平性限制跨方法归因；性能结果受静态图和 baseline 实现影响；能量积分描述与公开估计方式不一致；DRM 和 ONNX session 的在线衔接没有完整展示；平均切换时延不足以支持 QoS 保证；物理内存回收和实际 serialized overhead 需重新测量。

**Hidden trade-offs。**最窄前缀被所有档位更新，较宽坐标训练频率不同；更多档位增加训练计算和调度复杂度；相邻升档块仍是几十 MB，非免费小量；升档分配会造成瞬时峰值，降档 view 可能保留旧存储；多个静态 session 常驻与按需 session 初始化各有成本。宽度降低可改善功耗，却不减少固定 head 数下的 score tensor。

**Novelty / correctness / scalability。**保留所有 heads 的结构设计具有明确区分，训练和 deltas 的基础思想有前序来源。矩阵维度需补全 W_O 并统一存储方向；跨层次 backbone、不同 head 数、Swin window 和量化 packed layout 都需新的切片规则。ImageNet 下游示例不足以保证语言模型或多模态表示对齐。结果依赖 Jetson、FP32、batch 1 和特定 backend，不能无条件外推。

**如果我是 reviewer，最希望看到三组实验。**

1. **结构×后端的四格对照。**head-aware / whole-head 两种结构各自用动态 PyTorch 与静态 ONNX，初始化、数据、训练预算和输入复制完全相同；分离精度来源与 runtime 来源。
2. **真正在线的 base+deltas 服务。**一个实际推理后端，连续请求、冷热缓存、多跳、30 分钟 thermal、p99、丢帧和内存峰值；确认 delta 输出与目标静态档一致。
3. **质量约束下的资源闭环。**在固定质量下限比较 controller、token merging、early exit 及其组合，测真实档位分布、切换能量和总任务收益，而非五档等权平均。

**我的判断。**SHARD 值得作为资源自适应 Transformer 的结构与加载机制参考，尤其适合“少数固定预算点 + 已有预训练模型”的场景。若目标是移动端 NPU 落地，优先完成统一导出、量化及 context 生命周期验证，再讨论动态 QoS；如果只需静态低预算模型，可先抽取单档，减少 runtime 复杂度。
