# SHARD：保留每个注意力头，让 ViT 随资源预算改变宽度

一句话：SHARD 从预训练 ViT 中构建五档共享权重的子模型，每档保留全部注意力头、缩小头内通道，再以增量参数加载降低切换开销。

## Paper Metadata

| 字段 | 已核实信息 |
|---|---|
| Original title | SHARD: Sub-Transformer Harnessing for Adaptive Resource-Aware Deployment |
| Authors / Institution | Sudaksh Kalra、Rob Bieman、Dolly Sapra / University of Amsterdam |
| Version | arXiv:2612.11081v1，2026-12-07 提交，8 页 |
| Venue | 已接收 ASP-DAC 2027；会议将于 2027-01-25–28 举行 |
| DOI | [10.1145/3840404.3848329](https://doi.org/10.1145/3840404.3848329)；[arXiv DOI](https://doi.org/10.48550/arXiv.2612.11081) |
| Sources | [v1 PDF](https://arxiv.org/pdf/2612.11081v1) · [arXiv](https://arxiv.org/abs/2612.11081v1) · [v1 HTML](https://arxiv.org/html/2612.11081v1) · [保存的 PDF](sources/2612.11081v1.pdf) |
| Code | [作者仓库](https://github.com/sudaksh14/SHARD)，本文审计固定到 eebad6d7f694a82cd6ab38957ab50e3163186cb7 |
| Reading / Last updated | 2026-12-09；首次发布 |

本文按原论文 Abstract → §1 → §2 → §3.1–3.3 → §4.1–4.8 → §5 的顺序精读，随后给出独立代码审计、技术演进和个人判断。**Paper** 表示作者报告，**External** 表示外部一手资料，**Interpretation** 表示本精读的推导或判断。所有性能数字均来自论文；本次没有在 Jetson、ImageNet 或 ADE20K 上复现实验。未发现单独的附录、补充材料、项目页面或作者演讲资料。

## Abstract / TL;DR

**一段话。**边缘设备的可用功耗、内存和算力会随温度、其他任务及电源状态变化。固定 ViT 只能在一个预算点工作；独立保存五个模型又使存储和切换成本成倍增长。SHARD 将预训练 ViT 的注意力头显式展开，对每个头都取较小的通道前缀，同时缩小残差宽度、MLP、归一化和 patch embedding。五档子模型共同训练，并通过宽模型向窄模型的蒸馏提升低预算精度。Delta Runtime Manager（DRM）利用权重嵌套关系读取新增参数。论文报告 100 epochs 的增量训练、Jetson Orin 上最高 2.07× 推理加速，以及相对原始满宽模型 65.1% 的五档平均稳态节能。

五个关键点：

1. **缩小每个头的宽度，保留全部 12 个头。**D 从 768 降到 384 时，每个头从 64 维降到 32 维，头数保持不变。
2. **前缀可用性来自联合训练。**论文没有假设预训练权重的前半部分天然更重要，也没有用重要性排序重排通道。
3. **精度随预算变化。**五档 top-1 为 80.39%→83.03%；最窄档比满宽低 2.64 个百分点。“无精度退化”不能理解为各档精度相同。
4. **三个收益有不同的测量边界。**训练 GPU-hours、ONNX 稳态推理、PyTorch 参数切换分别测量，不能合成为已验证的端到端服务性能。
5. **还缺闭环控制与部署衔接证据。**DRM 执行外部请求，不选择档位；公开代码没有展示对正在运行的 ONNX session 增量更新权重。

> **Interpretation · 为什么值得读。**这篇论文把“Transformer 应如何切宽度”与“端侧应如何搬权重”放到同一个设计里。最有说服力的贡献是预训练结构与嵌套权重的兼容性；最需要复核的是系统结果中结构、静态图和测量方式各自贡献了多少。

## 1. Introduction：设备状态变化时，模型容量也应能变化

**Paper · pp.1–2。**ViT 精度强，但固定计算和内存需求不适合动态资源预算。手机或嵌入式设备可能在电量充足时运行大模型，温度升高或与其他任务竞争资源时运行小模型。独立模型热切换需要完整加载，传统静态剪枝、量化、NAS 通常只给出某一个预算点。

作者观察到，CNN 的普通通道截断不完全适合多头注意力。Q、K、V 必须匹配同一 head 的通道；直接取扁平输出的前半段，可能保留少数完整头而丢掉其他头。图 1 的区别是**截断位置**：沿每个头的内部维度切，还是沿排列在一起的头切。

<figure class="original" id="figure-1"><div class="panel"><span class="original-label">FIGURE 1(a) · ORIGINAL</span><img src="assets/original/head_aware_sharding.svg" alt="SHARD 原论文图 1(a)：head_aware_sharding" width="1238" height="724" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S1.F1.sf1.3" style="font-size:90%;">(a)</span> </span><span class="ltx_text" id="S1.F1.sf1.4" style="font-size:90%;">Head-Aware Sharding</span></p></div><div class="panel"><span class="original-label">FIGURE 1(b) · ORIGINAL</span><img src="assets/original/slimmable_slicing.svg" alt="SHARD 原论文图 1(b)：slimmable_slicing" width="1270" height="626" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S1.F1.sf2.3" style="font-size:90%;">(b)</span> </span><span class="ltx_text" id="S1.F1.sf2.4" style="font-size:90%;">Slimmable approaches</span></p></div><figcaption class="ltx_caption ltx_centering"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S1.F1.3" style="font-size:90%;">Figure 1</span>. </span><span class="ltx_text" id="S1.F1.4" style="font-size:90%;">Head-Aware Sharding (top) vs. other slimmable approaches (bottom) for the MHA layer. The heads are of equal size in both scenarios; the wider heads in (a) are shown solely for improved readability.
</span></figcaption><p class="asset-credit">Source: Kalra et al., SHARD v1, Figure 1. 原图完整转换；点击或按 Enter 放大。</p></figure>

**图 1 深读。**上图是 Head-Aware Sharding，下图是常规 slimmable 切法。彩色块表示注意力头及其子空间，输入列和输出行共同缩小；上图在每个 head 中保留同样宽度的条带，下图保留少数完整 heads。读图时跟随输入→QKV→多头输出的连接，观察哪些颜色还在。原 caption 特别说明：两种方案的头本来等大，上图画得更宽只为清晰展示。

**Interpretation。**保留头索引使窄模型有机会继承更多种预训练关注模式，避免一次删除整组表示。但保留索引并不保证语义完全保持：QK 内积的通道、缩放因子和 LayerNorm 统计都会变化。图 1 是结构示意，直接精度证据在图 7 的同条件消融。

作者贡献可分为四项：预训练 ViT 的嵌套子模型、head-aware 切片、参数增量切换机制，以及 Jetson 实验。论文目标是**设备资源驱动的容量选择**，不是逐样本早退或降低输入分辨率。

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

## 3. The SHARD Approach：重构整个子模型

论文方法有三个阶段：先按结构切出子模型，再联合训练，最后离线序列化 base + deltas 并执行资源档位切换。下面的图是本文绘制的流程重构，虚线边界区分已实现的参数管理与仍需衔接的推理后端。

<figure class="generated" id="diagram-pipeline"><img src="assets/generated/pipeline.svg" alt="方法重构：结构、训练、参数管理与后端边界" loading="lazy"><figcaption>Interpretation · 本文绘制 Mermaid：方法重构：结构、训练、参数管理与后端边界。<a href="assets/generated/pipeline.mmd">源文件</a></figcaption></figure>

### 3.1 Head-Aware Sharding：显式展开 head 再取前缀

**输入与输出。**公开配置使用 224×224 RGB 输入，patch size 16，产生 196 个 patch tokens，加一个 CLS token，共 L=197。模型深度为 12；五档残差维度 D={384,480,576,672,768}，head 数 H=12，对应 h={32,40,48,56,64}。每档分类输出均为 [B,1000]。序列长度、输入分辨率和分类数保持不变。

一个 block 的重构链路是：`[B,L,D] → LayerNorm → QKV → attention → W_O → residual → LayerNorm → Linear(D,4D) → GELU → Linear(4D,D) → residual`。发布的最终 `shard_deit_v3` 还含 DeiT-III 的 LayerScale；位置编码、CLS token、投影 bias 和分类头也必须随 D 保持一致，不能只切 QKV。

<div class="equation" id="equation-1" role="region" tabindex="0" aria-label="原论文公式 1"><span class="equation-label">EQUATION 1 · ORIGINAL MATHML</span><table class="ltx_eqn_table"><tbody id="S3.E1"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_eqno ltx_align_middle ltx_align_left" rowspan="1"><span class="ltx_tag ltx_tag_equation ltx_align_left">(1)</span></td>
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle\tilde{W}_{\mathrm{qkv}}" class="ltx_Math" display="inline" id="S3.E1.m1" intent=":literal"><semantics><msub><mover accent="true"><mi>W</mi><mo>~</mo></mover><mi>qkv</mi></msub><annotation encoding="application/x-tex">\displaystyle\tilde{W}_{\mathrm{qkv}}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle=\mathrm{reshape}\!\big(W_{\mathrm{qkv}}^{\mathrm{full}}\big)\in\mathbb{R}^{3\times\mathcal{H}\times h_{\max}\times D_{\max}}," class="ltx_Math" display="inline" id="S3.E1.m2" intent=":literal"><semantics><mrow><mrow><mphantom></mphantom><mo>=</mo><mrow><mpadded style="width:3.317em;" width="3.317em"><mi>reshape</mi></mpadded><mo>⁡</mo><mrow><mo maxsize="1.200em" minsize="1.200em">(</mo><msubsup><mi>W</mi><mi>qkv</mi><mi>full</mi></msubsup><mo maxsize="1.200em" minsize="1.200em">)</mo></mrow></mrow><mo>∈</mo><msup><mi>ℝ</mi><mrow><mn>3</mn><mo lspace="0.222em" rspace="0.222em">×</mo><mi class="ltx_font_mathcaligraphic">ℋ</mi><mo lspace="0.222em" rspace="0.222em">×</mo><msub><mi>h</mi><mi>max</mi></msub><mo lspace="0.222em" rspace="0.222em">×</mo><msub><mi>D</mi><mi>max</mi></msub></mrow></msup></mrow><mo>,</mo></mrow><annotation encoding="application/x-tex">\displaystyle=\mathrm{reshape}\!\big(W_{\mathrm{qkv}}^{\mathrm{full}}\big)\in\mathbb{R}^{3\times\mathcal{H}\times h_{\max}\times D_{\max}},</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody></table><details class="latex-source"><summary>LaTeX source</summary><code>\displaystyle\tilde{W}_{\mathrm{qkv}}
\displaystyle=\mathrm{reshape}\!\big(W_{\mathrm{qkv}}^{\mathrm{full}}\big)\in\mathbb{R}^{3\times\mathcal{H}\times h_{\max}\times D_{\max}},</code></details></div>

**式 (1)：先识别权重的真实轴。**D_max=768，H=12，h_max=64。PyTorch 的 Linear 权重按 `[out,in]` 存储，所以完整 QKV 是 [2304,768]；reshape 后得到 [3,12,64,768]。四个轴依次为 Q/K/V、head、head 内通道、输入通道。reshape 本身只是重新解释布局；真正的宽度选择在下一式。

<div class="equation" id="equation-2" role="region" tabindex="0" aria-label="原论文公式 2"><span class="equation-label">EQUATION 2 · ORIGINAL MATHML</span><table class="ltx_eqn_table"><tbody id="S3.E2"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_eqno ltx_align_middle ltx_align_left" rowspan="1"><span class="ltx_tag ltx_tag_equation ltx_align_left">(2)</span></td>
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle\tilde{W}_{\mathrm{qkv}}^{(i)}" class="ltx_Math" display="inline" id="S3.E2.m1" intent=":literal"><semantics><msubsup><mover accent="true"><mi>W</mi><mo>~</mo></mover><mi>qkv</mi><mrow><mo stretchy="false">(</mo><mi>i</mi><mo stretchy="false">)</mo></mrow></msubsup><annotation encoding="application/x-tex">\displaystyle\tilde{W}_{\mathrm{qkv}}^{(i)}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle=\tilde{W}_{\mathrm{qkv}}[:,:,0{:}h_{i},0{:}D_{i}]" class="ltx_math_unparsed" display="inline" id="S3.E2.m2" intent=":literal"><semantics><mrow><mo>=</mo><msub><mover accent="true"><mi>W</mi><mo>~</mo></mover><mi>qkv</mi></msub><mrow><mo stretchy="false">[</mo><mo rspace="0em">:</mo><mo>,</mo><mo rspace="0em">:</mo><mo>,</mo><mn>0</mn><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>h</mi><mi>i</mi></msub><mo>,</mo><mn>0</mn><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>D</mi><mi>i</mi></msub><mo stretchy="false">]</mo></mrow></mrow><annotation encoding="application/x-tex">\displaystyle=\tilde{W}_{\mathrm{qkv}}[:,:,0{:}h_{i},0{:}D_{i}]</annotation></semantics></math></td>
<td class="ltx_td ltx_eqn_cell"></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle\in\mathbb{R}^{3\times\mathcal{H}\times h_{i}\times D_{i}}," class="ltx_Math" display="inline" id="S3.E2.m3" intent=":literal"><semantics><mrow><mrow><mphantom></mphantom><mo>∈</mo><msup><mi>ℝ</mi><mrow><mn>3</mn><mo lspace="0.222em" rspace="0.222em">×</mo><mi class="ltx_font_mathcaligraphic">ℋ</mi><mo lspace="0.222em" rspace="0.222em">×</mo><msub><mi>h</mi><mi>i</mi></msub><mo lspace="0.222em" rspace="0.222em">×</mo><msub><mi>D</mi><mi>i</mi></msub></mrow></msup></mrow><mo>,</mo></mrow><annotation encoding="application/x-tex">\displaystyle\in\mathbb{R}^{3\times\mathcal{H}\times h_{i}\times D_{i}},</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody></table><details class="latex-source"><summary>LaTeX source</summary><code>\displaystyle\tilde{W}_{\mathrm{qkv}}^{(i)}
\displaystyle=\tilde{W}_{\mathrm{qkv}}[:,:,0{:}h_{i},0{:}D_{i}]
\displaystyle\in\mathbb{R}^{3\times\mathcal{H}\times h_{i}\times D_{i}},</code></details></div>

**式 (2)：保留全部 heads。**选择 `[:, :, :h_i, :D_i]`，D=384 时形状是 [3,12,32,384]。每个头各保留 32 行，同时输入列保留 384 列。与普通 `W[:3D_i,:D_i]` 不同，后者在 Q/K/V 堆叠和 head 边界上可能取错语义块。实际 QKV 切片通常需要 reshape/contiguous 后打包，原大矩阵中的 head 前缀不等于一个全局连续存储块。

**一个能手算的例子。**假设 H=4、h_max=4、D_max=16，要降到 D=8。SHARD 每头保留 2 维：原 head 通道索引 `{0,1;4,5;8,9;12,13}`，保留 4 个 heads。整头选择保留 `{0,1,2,3;4,5,6,7}`，只剩 2 个 heads。这是结构对照，不是两个完整模型的等 FLOPs 实验复现。

<section class="interactive" id="interactive-heads" aria-labelledby="heads-title"><span class="component-label">INTERACTIVE 1 · TENSOR STRUCTURE</span><h4 id="heads-title">每个头都留下多少通道？</h4><p>调节档位，观察 12 个头内部保留的前缀。灰色虚线区域是省去的通道，非被删除的头。</p><label for="head-level">资源档位 L0→L4<input id="head-level" type="range" min="0" max="4" step="1" value="0"></label><div class="head-cells" id="heads-view" aria-hidden="true"></div><output id="heads-output" aria-live="polite"></output><p class="fine" id="toy-indices"></p><p class="fine">本文绘制的结构演示；一格示意 8 维，不表示精度实验或权重重要性。</p></section>

<div class="equation" id="equation-3" role="region" tabindex="0" aria-label="原论文公式 3"><span class="equation-label">EQUATION 3 · ORIGINAL MATHML</span><table class="ltx_eqn_table"><tbody id="S3.E3"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_eqno ltx_align_middle ltx_align_left" rowspan="1"><span class="ltx_tag ltx_tag_equation ltx_align_left">(3)</span></td>
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle\left[Q,K,V\right]" class="ltx_Math" display="inline" id="S3.E3.m1" intent=":literal"><semantics><mrow><mo>[</mo><mrow><mi>Q</mi><mo>,</mo><mi>K</mi><mo>,</mo><mi>V</mi></mrow><mo>]</mo></mrow><annotation encoding="application/x-tex">\displaystyle\left[Q,K,V\right]</annotation></semantics></math></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle=X\,\big(W_{\mathrm{qkv}}^{(i)}\big)^{\top}" class="ltx_Math" display="inline" id="S3.E3.m2" intent=":literal"><semantics><mrow><mphantom></mphantom><mo>=</mo><mrow><mi>X</mi><mo lspace="0.170em" rspace="0em">​</mo><msup><mrow><mo maxsize="1.200em" minsize="1.200em">(</mo><msubsup><mi>W</mi><mi>qkv</mi><mrow><mo stretchy="false">(</mo><mi>i</mi><mo stretchy="false">)</mo></mrow></msubsup><mo maxsize="1.200em" minsize="1.200em">)</mo></mrow><mo>⊤</mo></msup></mrow></mrow><annotation encoding="application/x-tex">\displaystyle=X\,\big(W_{\mathrm{qkv}}^{(i)}\big)^{\top}</annotation></semantics></math></td>
<td class="ltx_td ltx_eqn_cell"></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle\in\mathbb{R}^{L\times 3D_{i}}," class="ltx_Math" display="inline" id="S3.E3.m3" intent=":literal"><semantics><mrow><mrow><mphantom></mphantom><mo>∈</mo><msup><mi>ℝ</mi><mrow><mrow><mi>L</mi><mo lspace="0.222em" rspace="0.222em">×</mo><mn>3</mn></mrow><mo lspace="0em" rspace="0em">​</mo><msub><mi>D</mi><mi>i</mi></msub></mrow></msup></mrow><mo>,</mo></mrow><annotation encoding="application/x-tex">\displaystyle\in\mathbb{R}^{L\times 3D_{i}},</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody></table><details class="latex-source"><summary>LaTeX source</summary><code>\displaystyle\left[Q,K,V\right]
\displaystyle=X\,\big(W_{\mathrm{qkv}}^{(i)}\big)^{\top}
\displaystyle\in\mathbb{R}^{L\times 3D_{i}},</code></details></div>

**式 (3)：从切片权重投影到 QKV。**矩阵式 X=[L,D_i] 乘 W_qkvᵀ=[D_i,3D_i]，得到 [L,3D_i]。包含 batch 后转成 [3,B,H,L,h_i]，每个 Q_j、K_j、V_j 都是 [B,L,h_i]。对 Q、K、V 必须使用相同的 head/通道索引，否则注意力乘法虽可能形状合法，语义配对已经错误。

<div class="equation" id="equation-4" role="region" tabindex="0" aria-label="原论文公式 4"><span class="equation-label">EQUATION 4 · ORIGINAL MATHML</span><table class="ltx_eqn_table"><tbody id="S3.E4"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_eqno ltx_align_middle ltx_align_left" rowspan="1"><span class="ltx_tag ltx_tag_equation ltx_align_left">(4)</span></td>
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle\mathrm{head}_{j}" class="ltx_Math" display="inline" id="S3.E4.m1" intent=":literal"><semantics><msub><mi>head</mi><mi>j</mi></msub><annotation encoding="application/x-tex">\displaystyle\mathrm{head}_{j}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle=\mathrm{Softmax}\!\left(\frac{Q_{j}K_{j}^{\top}}{\sqrt{h_{i}}}\right)V_{j}," class="ltx_Math" display="inline" id="S3.E4.m2" intent=":literal"><semantics><mrow><mrow><mphantom></mphantom><mo>=</mo><mrow><mrow><mpadded style="width:3.922em;" width="3.922em"><mi>Softmax</mi></mpadded><mo>⁡</mo><mrow><mo>(</mo><mstyle displaystyle="true"><mfrac><mrow><msub><mi>Q</mi><mi>j</mi></msub><mo lspace="0em" rspace="0em">​</mo><msubsup><mi>K</mi><mi>j</mi><mo>⊤</mo></msubsup></mrow><msqrt><msub><mi>h</mi><mi>i</mi></msub></msqrt></mfrac></mstyle><mo>)</mo></mrow></mrow><mo lspace="0em" rspace="0em">​</mo><msub><mi>V</mi><mi>j</mi></msub></mrow></mrow><mo>,</mo></mrow><annotation encoding="application/x-tex">\displaystyle=\mathrm{Softmax}\!\left(\frac{Q_{j}K_{j}^{\top}}{\sqrt{h_{i}}}\right)V_{j},</annotation></semantics></math></td>
<td class="ltx_td ltx_eqn_cell"></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle j=1,\dots,\mathcal{H}," class="ltx_Math" display="inline" id="S3.E4.m3" intent=":literal"><semantics><mrow><mrow><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mo>,</mo><mi mathvariant="normal">…</mi><mo>,</mo><mi class="ltx_font_mathcaligraphic">ℋ</mi></mrow><mo>,</mo></mrow><annotation encoding="application/x-tex">\displaystyle j=1,\dots,\mathcal{H},</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody><tbody id="S3.Ex1"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle\mathrm{MHA}_{i}(X)" class="ltx_Math" display="inline" id="S3.Ex1.m1" intent=":literal"><semantics><mrow><msub><mi>MHA</mi><mi>i</mi></msub><mo lspace="0em" rspace="0em">​</mo><mrow><mo stretchy="false">(</mo><mi>X</mi><mo stretchy="false">)</mo></mrow></mrow><annotation encoding="application/x-tex">\displaystyle\mathrm{MHA}_{i}(X)</annotation></semantics></math></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle=\mathrm{Concat}(\mathrm{head}_{1},\ldots,\mathrm{head}_{\mathcal{H}})" class="ltx_Math" display="inline" id="S3.Ex1.m2" intent=":literal"><semantics><mrow><mphantom></mphantom><mo>=</mo><mrow><mi>Concat</mi><mo>⁡</mo><mrow><mo stretchy="false">(</mo><msub><mi>head</mi><mn>1</mn></msub><mo>,</mo><mi mathvariant="normal">…</mi><mo>,</mo><msub><mi>head</mi><mi class="ltx_font_mathcaligraphic">ℋ</mi></msub><mo stretchy="false">)</mo></mrow></mrow></mrow><annotation encoding="application/x-tex">\displaystyle=\mathrm{Concat}(\mathrm{head}_{1},\ldots,\mathrm{head}_{\mathcal{H}})</annotation></semantics></math></td>
<td class="ltx_td ltx_eqn_cell"></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle\in\mathbb{R}^{L\times D_{i}}." class="ltx_Math" display="inline" id="S3.Ex1.m3" intent=":literal"><semantics><mrow><mrow><mphantom></mphantom><mo>∈</mo><msup><mi>ℝ</mi><mrow><mi>L</mi><mo lspace="0.222em" rspace="0.222em">×</mo><msub><mi>D</mi><mi>i</mi></msub></mrow></msup></mrow><mo lspace="0em">.</mo></mrow><annotation encoding="application/x-tex">\displaystyle\in\mathbb{R}^{L\times D_{i}}.</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody></table><details class="latex-source"><summary>LaTeX source</summary><code>\displaystyle\mathrm{head}_{j}
\displaystyle=\mathrm{Softmax}\!\left(\frac{Q_{j}K_{j}^{\top}}{\sqrt{h_{i}}}\right)V_{j},
\displaystyle j=1,\dots,\mathcal{H},
\displaystyle\mathrm{MHA}_{i}(X)
\displaystyle=\mathrm{Concat}(\mathrm{head}_{1},\ldots,\mathrm{head}_{\mathcal{H}})
\displaystyle\in\mathbb{R}^{L\times D_{i}}.</code></details></div>

**式 (4)：缩小通道，不缩小注意力矩阵。**Q_jK_jᵀ 得到 [B,L,L]，除以 √h_i、按 key 轴做 Softmax，再乘 V_j 得到 [B,L,h_i]。12 个头 concat 后回到 [B,L,D_i]。h 变化时缩放因子也变化；不能继续固定使用 √64。

**工程补全。**原式把 concat 作为 MHA 输出，没有写标准 attention output projection W_O。完整 ViT 仍需要 W_O；官方 attention 模块按 head-aware 索引切它的输入列，并切输出到 D_i。切 QKV 而不切 W_O、残差和 bias 会破坏 block 一致性。LayerNorm 对当前 D_i 维重新求均值和方差，因此窄档输出不是满宽输出的简单前缀。

<div class="equation" id="equation-5" role="region" tabindex="0" aria-label="原论文公式 5"><span class="equation-label">EQUATION 5 · ORIGINAL MATHML</span><table class="ltx_eqn_table"><tbody id="S3.E5"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_eqno ltx_align_middle ltx_align_left" rowspan="1"><span class="ltx_tag ltx_tag_equation ltx_align_left">(5)</span></td>
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle W_{1}^{(i)},b_{1}^{(i)}" class="ltx_Math" display="inline" id="S3.E5.m1" intent=":literal"><semantics><mrow><msubsup><mi>W</mi><mn>1</mn><mrow><mo stretchy="false">(</mo><mi>i</mi><mo stretchy="false">)</mo></mrow></msubsup><mo>,</mo><msubsup><mi>b</mi><mn>1</mn><mrow><mo stretchy="false">(</mo><mi>i</mi><mo stretchy="false">)</mo></mrow></msubsup></mrow><annotation encoding="application/x-tex">\displaystyle W_{1}^{(i)},b_{1}^{(i)}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle=W_{1}^{\mathrm{full}}[0{:}D_{i},0{:}M_{i}];\;b_{1}^{\mathrm{full}}[0{:}M_{i}]" class="ltx_math_unparsed" display="inline" id="S3.E5.m2" intent=":literal"><semantics><mrow><mo>=</mo><msubsup><mi>W</mi><mn>1</mn><mi>full</mi></msubsup><mrow><mo stretchy="false">[</mo><mn>0</mn><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>D</mi><mi>i</mi></msub><mo>,</mo><mn>0</mn><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>M</mi><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mo rspace="0.447em">;</mo><msubsup><mi>b</mi><mn>1</mn><mi>full</mi></msubsup><mrow><mo stretchy="false">[</mo><mn>0</mn><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>M</mi><mi>i</mi></msub><mo stretchy="false">]</mo></mrow></mrow><annotation encoding="application/x-tex">\displaystyle=W_{1}^{\mathrm{full}}[0{:}D_{i},0{:}M_{i}];\;b_{1}^{\mathrm{full}}[0{:}M_{i}]</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody></table><details class="latex-source"><summary>LaTeX source</summary><code>\displaystyle W_{1}^{(i)},b_{1}^{(i)}
\displaystyle=W_{1}^{\mathrm{full}}[0{:}D_{i},0{:}M_{i}];\;b_{1}^{\mathrm{full}}[0{:}M_{i}]</code></details></div>

<div class="equation" id="equation-6" role="region" tabindex="0" aria-label="原论文公式 6"><span class="equation-label">EQUATION 6 · ORIGINAL MATHML</span><table class="ltx_eqn_table"><tbody id="S3.E6"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_eqno ltx_align_middle ltx_align_left" rowspan="1"><span class="ltx_tag ltx_tag_equation ltx_align_left">(6)</span></td>
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle W_{2}^{(i)},b_{2}^{(i)}" class="ltx_Math" display="inline" id="S3.E6.m1" intent=":literal"><semantics><mrow><msubsup><mi>W</mi><mn>2</mn><mrow><mo stretchy="false">(</mo><mi>i</mi><mo stretchy="false">)</mo></mrow></msubsup><mo>,</mo><msubsup><mi>b</mi><mn>2</mn><mrow><mo stretchy="false">(</mo><mi>i</mi><mo stretchy="false">)</mo></mrow></msubsup></mrow><annotation encoding="application/x-tex">\displaystyle W_{2}^{(i)},b_{2}^{(i)}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle=W_{2}^{\mathrm{full}}[0{:}M_{i},0{:}D_{i}];\;b_{2}^{\mathrm{full}}[0{:}D_{i}]." class="ltx_math_unparsed" display="inline" id="S3.E6.m2" intent=":literal"><semantics><mrow><mo>=</mo><msubsup><mi>W</mi><mn>2</mn><mi>full</mi></msubsup><mrow><mo stretchy="false">[</mo><mn>0</mn><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>M</mi><mi>i</mi></msub><mo>,</mo><mn>0</mn><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>D</mi><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mo rspace="0.447em">;</mo><msubsup><mi>b</mi><mn>2</mn><mi>full</mi></msubsup><mrow><mo stretchy="false">[</mo><mn>0</mn><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>D</mi><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mo lspace="0em">.</mo></mrow><annotation encoding="application/x-tex">\displaystyle=W_{2}^{\mathrm{full}}[0{:}M_{i},0{:}D_{i}];\;b_{2}^{\mathrm{full}}[0{:}D_{i}].</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody></table><details class="latex-source"><summary>LaTeX source</summary><code>\displaystyle W_{2}^{(i)},b_{2}^{(i)}
\displaystyle=W_{2}^{\mathrm{full}}[0{:}M_{i},0{:}D_{i}];\;b_{2}^{\mathrm{full}}[0{:}D_{i}].</code></details></div>

**式 (5)、(6)：MLP 同步缩小两侧。**论文以数学 `[in,out]` 写 W₁=[D_max,rD_max]、W₂=[rD_max,D_max]，r=4；D=384 时 M=1536。先将输入映射到 1536 维，再映射回 384 维，bias 分别取前 1536、384 维。PyTorch `nn.Linear` 权重方向与这里相反，实现应分别切 `[M_i,D_i]`、`[D_i,M_i]`，不是照抄论文坐标顺序。

**其他模块。**LayerNorm 的 γ、β 取前 D_i 维，patch projection 的输出通道取前 D_i 维；patch 空间布局不变。位置编码和 CLS token 的最后一维缩小，分类头保留 1000 个输出类而缩小输入维。共享关系是**骨干参数坐标集合嵌套**，不是各档中间激活或最终预测互为子集。发布的最终模型以 `LinearSelect` 给各档配置独立分类头，因此并非完整网络的每个参数都严格嵌套；分类头切换另需保存和替换。

**复杂度重构 · Interpretation。**按一次乘加计 2 FLOPs、忽略 bias/softmax/LN，一个 block 的主要成本为：

| 运算 | 主要 FLOPs | 缩窄时的变化 |
|---|---:|---|
| QKV projection | 6BLD² | 随 D² |
| Output projection | 2BLD² | 随 D² |
| QKᵀ 与 AV | 4BL²D | 随 D；head 数固定 |
| 两个 MLP Linear，r=4 | 16BLD² | 随 D² |
| Block 合计 | 24BLD² + 4BL²D | 不会精确等于宽度比的平方 |

D=768→384 时，线性权重主项约降为 1/4，但 QK/AV 主项只降为 1/2，attention probability 张量 [B,12,L,L] 的大小不变。L=197、B=1 时一个 FP32 score 张量约 1.86 MB；若后端分别存 logits 和 probabilities、或保留多层激活，峰值更大。这里是张量尺寸计算，非测得的 RAM。

表 2 的权重从 86.57M 降到 22.05M，按 FP32 是约 346.28→88.20 MB 的裸参数字节；真实 RSS 还包含 runtime、CUDA context、workspace、allocator、输入输出及复制。ViT 图像编码不进行自回归解码，因此本论文没有逐 token 增长的 KV cache；不能把语言模型 cache 优化套到这里。

### 3.2 SHARD Training：同批数据、多档反传、一次更新

**Paper · pp.3–4。**每个子模型继承预训练参数，却不能仅靠初始切片保证窄档精度。联合训练使公共前缀承受多个档位的监督，额外通道主要接受较宽档位梯度。最大模型由预训练 teacher 监督，较宽档给较窄档提供蒸馏目标。

<figure class="algorithm" id="algorithm-1"><figcaption>Algorithm 1 · SHARD Training（原算法逐行转录）</figcaption><div class="code-frame"><div class="code-head"><span>ORIGINAL ALGORITHM · WIDEST FIRST</span><button type="button" class="copy-button">Copy</button></div><pre><code>1  Initialize width list W = {w_max, …, w_min}
2  for each training iteration do
3      Sample mini-batch B
4      for each width w ∈ W do
5          Configure network to width w
6          Forward pass on B to obtain output y_hat_w
7          Compute loss L_w
8          Backpropagate L_w
9      end for
10     Update shared parameters with accumulated gradients
11 end for</code></pre></div><p class="asset-credit">Source: SHARD v1, Algorithm 1. 名称与循环顺序保持原意；公式符号采用纯文本便于复制。</p></figure>

**Algorithm 1 原意。**宽度从最大到最小遍历；同一 mini-batch 分别前向、计算损失和反传；所有梯度累积后更新一次。宽档前向得到的预测供下一档蒸馏，teacher 目标应停止梯度。顺序反传避免一次保存五档全部计算图，但仍需 optimizer state、最大档激活以及 teacher 成本。

<div class="equation" id="equation-7" role="region" tabindex="0" aria-label="原论文公式 7"><span class="equation-label">EQUATION 7 · ORIGINAL MATHML</span><table class="ltx_eqn_table"><tbody id="S3.E7"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_eqno ltx_align_middle ltx_align_left" rowspan="1"><span class="ltx_tag ltx_tag_equation ltx_align_left">(7)</span></td>
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle\mathcal{L}_{w}" class="ltx_Math" display="inline" id="S3.E7.m1" intent=":literal"><semantics><msub><mi class="ltx_font_mathcaligraphic">ℒ</mi><mi>w</mi></msub><annotation encoding="application/x-tex">\displaystyle\mathcal{L}_{w}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_left ltx_eqn_cell"><math alttext="\displaystyle=(1-\alpha)\,\mathcal{L}_{\mathrm{CE}}+\alpha\,\mathcal{L}_{\mathrm{KD}}," class="ltx_Math" display="inline" id="S3.E7.m2" intent=":literal"><semantics><mrow><mrow><mphantom></mphantom><mo>=</mo><mrow><mrow><mrow><mo stretchy="false">(</mo><mrow><mn>1</mn><mo>−</mo><mi>α</mi></mrow><mo stretchy="false">)</mo></mrow><mo lspace="0.170em" rspace="0em">​</mo><msub><mi class="ltx_font_mathcaligraphic">ℒ</mi><mi>CE</mi></msub></mrow><mo>+</mo><mrow><mi>α</mi><mo lspace="0.170em" rspace="0em">​</mo><msub><mi class="ltx_font_mathcaligraphic">ℒ</mi><mi>KD</mi></msub></mrow></mrow></mrow><mo>,</mo></mrow><annotation encoding="application/x-tex">\displaystyle=(1-\alpha)\,\mathcal{L}_{\mathrm{CE}}+\alpha\,\mathcal{L}_{\mathrm{KD}},</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody></table><details class="latex-source"><summary>LaTeX source</summary><code>\displaystyle\mathcal{L}_{w}
\displaystyle=(1-\alpha)\,\mathcal{L}_{\mathrm{CE}}+\alpha\,\mathcal{L}_{\mathrm{KD}},</code></details></div>

**式 (7)：监督与蒸馏的权衡。**α=0.5 时标签 CE 与 KD 各占一半。CE 使用同一任务标签；KD 用 teacher 的概率分布约束学生。以 soft KD 的一种明确实现为例，可写 T²·KL(softmax(z_t/T)‖softmax(z_s/T))，teacher logits detach。原式未明确给出温度、KL 归一化、是否逐档平均，不能自行认定这些细节已固定。

**为什么保留前缀不等于重要性假设。**训练通过共同目标把较窄的前缀变成可用网络，宽度切片只是参数共享的组织方式。公共前缀可能遇到梯度竞争；增加档位不是免费，它增加前向和反向工作，也改变不同坐标被训练的频率。

**代码核对。**固定版本支持 `simple` 全档训练和 `sampled` sandwich 训练；默认是最大、最小加随机两档，共 4 档。最大档的 `distillation_type='none'` 默认不启用预训练外部 teacher。窄档 `_level_loss` 默认是 `KL + ce_coefficient×CE`，并非直接写成式 (7) 的凸组合；系数为 1 时比例相同但总梯度尺度相差两倍。配置可以改成更接近论文 recipe，不能把代码默认配置宣称为已复现论文设置。

### 3.3 Delta Runtime Manager：切换时搬新增坐标

**Paper · p.4。**DRM 离线导出最小模型及相邻档参数块，在磁盘记录 byte offsets。升档时读取新增 rows、columns、bias 段；降档时将模型缩到目标维度。它不决定何时切换，应用的电量、延迟、内存或 QoS 策略需单独提供。

<div class="equation" id="equation-8" role="region" tabindex="0" aria-label="原论文公式 8"><span class="equation-label">EQUATION 8 · ORIGINAL MATHML</span><table class="ltx_eqn_table"><tbody id="S3.E8"><tr class="ltx_equation ltx_eqn_row ltx_align_baseline">
<td class="ltx_eqn_cell ltx_eqn_eqno ltx_align_middle ltx_align_left" rowspan="1"><span class="ltx_tag ltx_tag_equation ltx_align_left">(8)</span></td>
<td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>
<td class="ltx_td ltx_align_right ltx_eqn_cell"><math alttext="\displaystyle\theta_{\Delta}^{(i\to j)}=\theta_{\text{full}}\left[D_{i}:D_{j}\right]." class="ltx_math_unparsed" display="inline" id="S3.E8.m1" intent=":literal"><semantics><mrow><msubsup><mi>θ</mi><mi mathvariant="normal">Δ</mi><mrow><mo stretchy="false">(</mo><mrow><mi>i</mi><mo stretchy="false">→</mo><mi>j</mi></mrow><mo stretchy="false">)</mo></mrow></msubsup><mo>=</mo><msub><mi>θ</mi><mtext>full</mtext></msub><mrow><mo>[</mo><msub><mi>D</mi><mi>i</mi></msub><mo lspace="0.278em" rspace="0.278em">:</mo><msub><mi>D</mi><mi>j</mi></msub><mo>]</mo></mrow><mo lspace="0em">.</mo></mrow><annotation encoding="application/x-tex">\displaystyle\theta_{\Delta}^{(i\to j)}=\theta_{\text{full}}\left[D_{i}:D_{j}\right].</annotation></semantics></math></td>
<td class="ltx_eqn_cell ltx_eqn_center_padright"></td></tr></tbody></table><details class="latex-source"><summary>LaTeX source</summary><code>\displaystyle\theta_{\Delta}^{(i\to j)}=\theta_{\text{full}}\left[D_{i}:D_{j}\right].</code></details></div>

**式 (8) 是示意记法。**θ_full[D_i:D_j] 应理解为嵌套参数的**坐标集合差**，不是权重数值相减，也不是所有矩阵只取一条对角切片。对一个从 a×b 扩到 A×B 的矩阵，新增集合可无重叠地拆为 `[a:A,:b]` 与 `[:A,b:B]`；两者共同包含扩展的右下角。

例：2×2 扩为 3×3，从 4 个值增到 9 个值，需要新增 5 个值：底部左边 2 个，加完整右列 3 个。只取 `[2:3,2:3]` 会遗漏 4 个。这种 delta 可以离线打包成连续文件，但“原权重切片连续”和“磁盘 serialized block 连续”是不同的性质。

<figure class="original" id="figure-2"><div class="panel"><span class="original-label">FIGURE 2 · ORIGINAL</span><img src="assets/original/deltas.svg" alt="SHARD 原论文图 2：deltas" width="1575" height="353" loading="lazy"></div><figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S3.F2.4" style="font-size:90%;">Figure 2</span>. </span><span class="ltx_text" id="S3.F2.5" style="font-size:90%;">Delta loading and unloading.</span></figcaption><p class="asset-credit">Source: Kalra et al., SHARD v1, Figure 2. 原图完整转换；点击或按 Enter 放大。</p></figure>

**图 2 深读。**图中嵌套容量和加载/卸载箭头说明 base 与新增参数块的关系。读图时把公共区域看成已驻留权重，把边缘扩展区域看成升档新增量。该图展示的是机制，不包含随机读取、反序列化、GPU copy、分配或 session 初始化的时间分布。

<figure class="generated" id="diagram-switching"><img src="assets/generated/switching.svg" alt="DRM 重构：逐跳增量读取与安全切换" loading="lazy"><figcaption>Interpretation · 本文绘制 Mermaid：DRM 重构：逐跳增量读取与安全切换。<a href="assets/generated/switching.mmd">源文件</a></figcaption></figure>

**公开实现的真实路径。**`BaseDeltaManager.move_to(4)` 从 level 0 出发会依次应用 1、2、3、4 的四个 up-deltas。每一跳读取一个 serialized chunk，不是任意跨度都一次读。升档使用 pad/cat 分配更大张量并填入新增值；降档通过 `.data[:out,:in]` 取 view，底层旧 storage 可能仍存活。执行 forward 和改权重不能并发，服务需要在安全边界完成切换。

<section class="interactive" id="interactive-delta" aria-labelledby="delta-title"><span class="component-label">INTERACTIVE 3 · DELTA COORDINATES</span><h4 id="delta-title">从当前档到目标档，实际走几跳？</h4><p>选择两档，展示公开 DRM 的相邻路径与官方文档报告的上行参数块大小。</p><div class="controls"><label for="delta-from">当前档<select id="delta-from"><option value="0" selected>L0 · D=384</option><option value="1">L1 · D=480</option><option value="2">L2 · D=576</option><option value="3">L3 · D=672</option><option value="4">L4 · D=768</option></select></label><label for="delta-to">目标档<select id="delta-to"><option value="0">L0 · D=384</option><option value="1">L1 · D=480</option><option value="2">L2 · D=576</option><option value="3">L3 · D=672</option><option value="4" selected>L4 · D=768</option></select></label></div><button id="delta-swap" type="button">交换升档 / 降档</button><div id="delta-track" class="delta-track" aria-hidden="true"></div><output id="delta-output" aria-live="polite"></output><div class="delta-grid" id="delta-grid" aria-hidden="true"></div><p id="delta-example" class="fine"></p><p class="fine">绿色是新增坐标，蓝色是 base；不是 θ_j−θ_i 的数值差。尺寸来自代码文档，非本地测量；没有模拟多跳延迟。</p></section>

> **Caveat · 存储与后端。**代码文档报告 ViT-B delta 文件 364.5 MB，完整 state dict 346 MB，约多 5.35%；各次 up-delta 为 50.3 / 61.3 / 72.3 / 83.3 MB。“每加一档仅几 MB”描述的是额外序列化开销，不能当作新增权重的真实大小。公开 DRM 修改 PyTorch 模型；ONNX benchmark 为各档分别导出静态图、创建 session，尚未展示二者合成在线增量 ONNX 切换。

## 4. Evaluation and Results：先定义比较口径

### 4.1 Experimental Setup

**Paper · p.4。**ImageNet-1k，预训练 DeiT-B（ImageNet-21k teacher），100 epochs，batch 256，2×RTX 6000 Ada 48 GB；LAMB、初始 LR 5×10⁻⁴、cosine schedule、5 epochs warmup、stochastic depth 0.1、α=0.5。指标是分类 top-1、GFLOPs、训练小时和端侧 latency/energy/memory。

部署为 Jetson Orin Nano 8 GB、15 W 模式、论文记载 1.51 GHz、L4T R35.5、CUDA 11.4、PyTorch 2.1、ONNX Runtime 1.15.1、FP32、batch 1，无 TensorRT。不要把未区分的 1.51 GHz 直接标成 GPU 核心时钟。各项排除 20 次 warmup、平均 100 次运行，论文称测试前清 OS page cache。

**实验范围。**图像分类没有 LLM 的 context length 或 training tokens；关键长度是 197 个 tokens，来自代码配置。论文训练成本是已有预训练 checkpoint 之后的增量成本，不包含 ImageNet-21k 预训练的全生命周期支出。最终代码文档称骨干为 DeiT-III，早期 benchmark 默认架构为 `shard_vit`，复现时应固定具体模型类及 checkpoint。

### 4.2 Design Time：最少 GPU-hours，不是最少 FLOPs

<figure class="original-table" id="table-1">
<figcaption class="ltx_caption ltx_centering"><span class="ltx_tag ltx_tag_table"><span class="ltx_text" id="S4.T1.3" style="font-size:90%;">Table 1</span>. </span><span class="ltx_text" id="S4.T1.4" style="font-size:90%;">Training cost for a 5-level adaptive ViT on <math alttext="2\times" class="ltx_math_unparsed" display="inline" id="S4.T1.m3" intent=":literal"><semantics><mrow><mn>2</mn><mo lspace="0.222em">×</mo></mrow><annotation encoding="application/x-tex">2\times</annotation></semantics></math> RTX 6000 Ada
(1 EFLOP <math alttext="=10^{18}" class="ltx_Math" display="inline" id="S4.T1.m4" intent=":literal"><semantics><mrow><mphantom></mphantom><mo>=</mo><msup><mn>10</mn><mn>18</mn></msup></mrow><annotation encoding="application/x-tex">=10^{18}</annotation></semantics></math> FLOPs).</span></figcaption>
<div aria-label="完整原论文 Table 1" class="table-wrap" role="region" tabindex="0"><table class="ltx_tabular ltx_centering ltx_align_middle" id="S4.T1.5">
<tbody class="ltx_tbody">
<tr class="ltx_tr" id="S4.T1.5.1">
<td class="ltx_td ltx_align_left ltx_border_tt" id="S4.T1.5.1.1" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.1.1.1">Approach</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T1.5.1.2" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.1.2.1">Epochs</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T1.5.1.3" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.1.3.1">Train-hr</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T1.5.1.4" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.1.4.1">GPU-hr</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T1.5.1.5" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.1.5.1">EFLOPs</span></td></tr>
<tr class="ltx_tr" id="S4.T1.5.2">
<td class="ltx_td ltx_align_left ltx_border_t" id="S4.T1.5.2.1" style="padding-left:2.5pt;padding-right:2.5pt;">Independent</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T1.5.2.2" style="padding-left:2.5pt;padding-right:2.5pt;">500<sup class="ltx_sup" id="S4.T1.5.2.2.1">*</sup></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T1.5.2.3" style="padding-left:2.5pt;padding-right:2.5pt;">500</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T1.5.2.4" style="padding-left:2.5pt;padding-right:2.5pt;">1000</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T1.5.2.5" style="padding-left:2.5pt;padding-right:2.5pt;">20.3</td></tr>
<tr class="ltx_tr" id="S4.T1.5.3">
<td class="ltx_td ltx_align_left" id="S4.T1.5.3.1" style="padding-left:2.5pt;padding-right:2.5pt;">Scala</td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.3.2" style="padding-left:2.5pt;padding-right:2.5pt;">300</td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.3.3" style="padding-left:2.5pt;padding-right:2.5pt;">436</td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.3.4" style="padding-left:2.5pt;padding-right:2.5pt;">872</td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.3.5" style="padding-left:2.5pt;padding-right:2.5pt;">57.9</td></tr>
<tr class="ltx_tr" id="S4.T1.5.4">
<td class="ltx_td ltx_align_left" id="S4.T1.5.4.1" style="padding-left:2.5pt;padding-right:2.5pt;">Elastoformer</td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.4.2" style="padding-left:2.5pt;padding-right:2.5pt;">250<sup class="ltx_sup" id="S4.T1.5.4.2.1">†</sup></td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.4.3" style="padding-left:2.5pt;padding-right:2.5pt;">150</td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.4.4" style="padding-left:2.5pt;padding-right:2.5pt;">300</td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.4.5" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.4.5.1">10.2</span></td></tr>
<tr class="ltx_tr" id="S4.T1.5.5">
<td class="ltx_td ltx_align_left" id="S4.T1.5.5.1" style="padding-left:2.5pt;padding-right:2.5pt;">SHARD</td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.5.2" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.5.2.1">100</span></td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.5.3" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.5.3.1">100</span></td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.5.4" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text ltx_font_bold" id="S4.T1.5.5.4.1">200</span></td>
<td class="ltx_td ltx_align_center" id="S4.T1.5.5.5" style="padding-left:2.5pt;padding-right:2.5pt;">19.3</td></tr>
<tr class="ltx_tr" id="S4.T1.5.6">
<td class="ltx_td ltx_align_left ltx_border_tt" colspan="5" id="S4.T1.5.6.1" style="padding-left:2.5pt;padding-right:2.5pt;"><span class="ltx_text" id="S4.T1.5.6.1.1" style="font-size:80%;">* 100 epochs <math alttext="\times" class="ltx_Math" display="inline" id="S4.T1.m5" intent=":literal"><semantics><mo>×</mo><annotation encoding="application/x-tex">\times</annotation></semantics></math> 5 models; † 50 epochs <math alttext="\times" class="ltx_Math" display="inline" id="S4.T1.m6" intent=":literal"><semantics><mo>×</mo><annotation encoding="application/x-tex">\times</annotation></semantics></math> 5 subnetworks.</span></td></tr>
</tbody>
</table></div>
</figure>

**表 1 怎么读。**Epochs 对 independent 和 Elastoformer 是五个模型的累加，脚注分别为 100×5、50×5；Train-hr 是墙钟时长，GPU-hr 是两张卡的累计占用时间。EFLOPs 是训练算量估计，包含约 3×前向成本及 teacher forward。

**关键结果。**SHARD 200 GPU-hr 对 Scala 872，下降 77.06%；对 independent 1000，下降 80%；对 Elastoformer 300，下降 33.33%。19.3 EFLOPs 相比 Scala 57.9 为三分之一，但相比 Elastoformer 10.2 为 1.89×。原表的最佳加粗分别落在不同列，不能改成 SHARD 全列最佳。

**Interpretation。**墙钟时间与 FLOPs 的差异可能来自串行训练阶段、冻结梯度、kernel 利用率、数据开销及并行效率。论文归因于 Elastoformer 的 sequential prune-and-grow 和 partial freezing，但未给出逐 kernel profile，不能由表 1 推算 MFU。预训练、训练 recipe 和初始化不同，训练成本比较证明特定方案达到结果的预算，不单独隔离 sharding 的因果贡献。

### 4.3 Performance Evaluation：五档曲线与比较公平性

<figure class="original" id="figure-3"><div class="panel"><span class="original-label">FIGURE 3(a) · ORIGINAL</span><img src="assets/original/ablation_levels_flops.svg" alt="SHARD 原论文图 3(a)：ablation_levels_flops" width="351" height="207" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F3.sf1.3" style="font-size:90%;">(a)</span> </span><span class="ltx_text" id="S4.F3.sf1.4" style="font-size:90%;">Granularity vs. accuracy–efficiency trade-offs; the 5-level (384 → 768) setup provides the best balance.</span></p></div><div class="panel"><span class="original-label">FIGURE 3(b) · ORIGINAL</span><img src="assets/original/accuracy_comparison_SOTA.svg" alt="SHARD 原论文图 3(b)：accuracy_comparison_SOTA" width="349" height="207" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F3.sf2.3" style="font-size:90%;">(b)</span> </span><span class="ltx_text" id="S4.F3.sf2.4" style="font-size:90%;">Accuracy vs. GFLOPs comparison with popular slimmable approaches</span></p></div><figcaption class="ltx_caption ltx_centering"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F3.3" style="font-size:90%;">Figure 3</span>. </span><span class="ltx_text" id="S4.F3.4" style="font-size:90%;">Scalability of SHARD across varying compute budgets, illustrating the impact of sub-transformer granularity and the resulting accuracy–efficiency trade-offs.</span></figcaption><p class="asset-credit">Source: Kalra et al., SHARD v1, Figure 3. 原图完整转换；点击或按 Enter 放大。</p></figure>

**图 3(a) 深读。**横轴是 GFLOPs，纵轴是分类 top-1；不同曲线表示不同宽度范围和层级粒度。越靠左上越好，但五档 D=384→768 的选择同时考虑低算量精度、工作点分布与冗余。它是候选设置中的经验选择，并未证明所有设备、任务或档位数下的全局最优。

**图 3(b) 深读。**在共同算量范围读 SHARD、Scala、MatFormer 等曲线的相对位置。SHARD 的低算量点更有利，但初始化及训练设置不同：预训练再微调与从零训练不应解释成仅由切片位置引起的提升。图中曲线不提供每点训练种子方差；本页保留原图，不凭像素制造精确的新数据表。

<figure class="original-table" id="table-2">
<figcaption class="ltx_caption ltx_centering"><span class="ltx_tag ltx_tag_table"><span class="ltx_text" id="S4.T2.4" style="font-size:90%;">Table 2</span>. </span><span class="ltx_text" id="S4.T2.5" style="font-size:90%;">SHARD levels vs. reported early-exit ViTs<sup class="ltx_sup" id="S4.T2.5.1">†</sup>
(DeiT-B backbone, ImageNet-1k).</span></figcaption>
<div aria-label="完整原论文 Table 2" class="table-wrap" role="region" tabindex="0"><table class="ltx_tabular ltx_centering ltx_guessed_headers ltx_align_middle" id="S4.T2.6">
<tbody class="ltx_tbody">
<tr class="ltx_tr" id="S4.T2.6.1">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_tt" id="S4.T2.6.1.1"><span class="ltx_text ltx_font_bold" id="S4.T2.6.1.1.1">Config</span></th>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T2.6.1.2"><span class="ltx_text ltx_font_bold" id="S4.T2.6.1.2.1">Params (M)</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T2.6.1.3"><span class="ltx_text ltx_font_bold" id="S4.T2.6.1.3.1">GFLOPs</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T2.6.1.4"><span class="ltx_text ltx_font_bold" id="S4.T2.6.1.4.1">Acc (%)</span></td></tr>
<tr class="ltx_tr" id="S4.T2.6.2">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_t" id="S4.T2.6.2.1">SHARD-384</th>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T2.6.2.2">22.05</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T2.6.2.3">4.62</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T2.6.2.4">80.39</td></tr>
<tr class="ltx_tr" id="S4.T2.6.3">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row" id="S4.T2.6.3.1">SHARD-480</th>
<td class="ltx_td ltx_align_center" id="S4.T2.6.3.2">34.20</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.3.3">7.08</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.3.4">81.48</td></tr>
<tr class="ltx_tr" id="S4.T2.6.4">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row" id="S4.T2.6.4.1">SHARD-576</th>
<td class="ltx_td ltx_align_center" id="S4.T2.6.4.2">49.00</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.4.3">10.06</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.4.4">82.25</td></tr>
<tr class="ltx_tr" id="S4.T2.6.5">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row" id="S4.T2.6.5.1">SHARD-672</th>
<td class="ltx_td ltx_align_center" id="S4.T2.6.5.2">66.46</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.5.3">13.56</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.5.4">82.61</td></tr>
<tr class="ltx_tr" id="S4.T2.6.6">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row" id="S4.T2.6.6.1">SHARD-768</th>
<td class="ltx_td ltx_align_center" id="S4.T2.6.6.2">86.57</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.6.3">17.59</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.6.4">83.03</td></tr>
<tr class="ltx_tr" id="S4.T2.6.7">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_t" id="S4.T2.6.7.1">LGViT <cite class="ltx_cite ltx_citemacro_citep">(<a class="ltx_ref" href="#bib.bib34" title="">Xu et al., 2023</a>)</cite></th>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T2.6.7.2">102</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T2.6.7.3">10.90<sup class="ltx_sup" id="S4.T2.6.7.3.1">*</sup></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T2.6.7.4">81.7</td></tr>
<tr class="ltx_tr" id="S4.T2.6.8">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row" id="S4.T2.6.8.1">ViT-EE <cite class="ltx_cite ltx_citemacro_citep">(<a class="ltx_ref" href="#bib.bib2" title="">Bakhtiarnia et al., 2021</a>)</cite></th>
<td class="ltx_td ltx_align_center" id="S4.T2.6.8.2">93</td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.8.3">13.28<sup class="ltx_sup" id="S4.T2.6.8.3.1">*</sup></td>
<td class="ltx_td ltx_align_center" id="S4.T2.6.8.4">80.5</td></tr>
</tbody>
<tfoot class="ltx_tfoot">
<tr class="ltx_tr" id="S4.T2.6.9">
<th class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_tt" colspan="4" id="S4.T2.6.9.1"><span class="ltx_text" id="S4.T2.6.9.1.1" style="font-size:80%;">† reported in <cite class="ltx_cite ltx_citemacro_citep">(<a class="ltx_ref" href="#bib.bib34" title="">Xu et al., 2023</a>)</cite>; * average, input-dependent FLOPs.</span></th></tr>
</tfoot>
</table></div>
</figure>

**表 2 的每列。**Params 是参数百万数，GFLOPs 是单次分类操作量，Acc 是 ImageNet-1k top-1。SHARD 五档是固定图，LGViT/ViT-EE 的星号表示输入相关的平均 FLOPs；末尾 dagger 指向原文引用的 early-exit 报告。

**可以算的比较。**SHARD-576 相比 LGViT，精度 82.25−81.7=+0.55 pp，GFLOPs 从 10.90 降到 10.06，下降约 7.71%，参数从 102M 降到 49M。SHARD-384 相比自身满宽，算量降 73.73%，裸参数约降 74.53%，精度低 2.64 pp。这里的百分点与相对百分比不可混用。

**Caveat。**早退模型的训练数据、recipe、出口结构和平均操作量口径与 SHARD 不完全匹配。确定的 10.06 GFLOPs 不等于 deadline 保证；系统争用、DVFS、温度和 IO 仍可能改变延迟。图 7 的相同训练预算 head-selection 消融，比跨论文曲线更适合识别结构效果。

<section class="interactive" id="interactive-budget" aria-labelledby="budget-title"><span class="component-label">INTERACTIVE 2 · AUTHOR-REPORTED OPERATING POINTS</span><h4 id="budget-title">预算变小，质量和代价如何变化？</h4><p>五档数值来自原表 2、3。切换能量未计入；裸参数 MB 按 FP32 计算。</p><div class="controls"><label for="budget-level">档位<input id="budget-level" type="range" min="0" max="4" step="1" value="2"></label><label for="energy-reference">能量比较基准<select id="energy-reference"><option value="original">Original 满宽 485.3 mJ</option><option value="scala">Scala 五档平均 316.7 mJ</option><option value="independent">Independent 五档平均 304.9 mJ</option></select></label></div><div class="metric-bars" id="budget-bars" aria-hidden="true"></div><output id="budget-output" aria-live="polite"></output><p class="fine" id="budget-footnote"></p></section>

### 4.4 Inference Latency Evaluation：静态图是收益的一部分

<figure class="original" id="figure-4"><div class="panel"><span class="original-label">FIGURE 4 · ORIGINAL</span><img src="assets/original/latency_flops_comparison_orin.svg" alt="SHARD 原论文图 4：latency_flops_comparison_orin" width="351" height="207" loading="lazy"></div><figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F4.4" style="font-size:90%;">Figure 4</span>. </span><span class="ltx_text" id="S4.F4.5" style="font-size:90%;">Inference latency on Jetson Orin.</span></figcaption><p class="asset-credit">Source: Kalra et al., SHARD v1, Figure 4. 原图完整转换；点击或按 Enter 放大。</p></figure>

**图 4 深读。**横轴是 FLOPs 工作点，纵轴是 Jetson 单次推理毫秒；比较各方案在同设备上的延迟变化。论文报告 SHARD 约 20–35 ms、最高 2.07× 加速。观察曲线增长是否与算量成比例，以及满宽时是否仍与 baseline 有差距；这能提示后端开销的重要性。

**Paper 的解释。**每档可独立导出静态 ONNX 图，不需要在 forward 中动态切片，因此可利用固定形状优化。这是系统设计收益。**Interpretation。**满宽 D=768 时 attention head sharding 没有减少模型维度，同宽仍出现明显差距，说明后端、导出和基线实现也参与了收益。各 slimmable 子网也可以离线导出为静态图；论文“动态切片方案不能利用静态图”的绝对表述缺少这种对照。

公开代码默认把 `x.cpu().numpy()` 放入 ONNX 计时区，numpy 输入再由 ORT 处理；这与原文“输入预分配 GPU、计时无输入搬运”的描述需要复现者澄清。建议同时报告纯 GPU I/O Binding、包含输入输出复制、包含模型切换的三种时长，统一每个 baseline 的优化级别。

### 4.5 Power, Energy, and Memory Tradeoffs：功率、能量、RAM 分开读

<figure class="original" id="figure-5"><div class="panel"><span class="original-label">FIGURE 5(a) · ORIGINAL</span><img src="assets/original/power_mW.svg" alt="SHARD 原论文图 5(a)：power_mW" width="353" height="208" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F5.sf1.3" style="font-size:90%;">(a)</span> </span><span class="ltx_text" id="S4.F5.sf1.4" style="font-size:90%;">Power averaged per inference</span></p></div><div class="panel"><span class="original-label">FIGURE 5(b) · ORIGINAL</span><img src="assets/original/ram.svg" alt="SHARD 原论文图 5(b)：ram" width="353" height="208" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F5.sf2.3" style="font-size:90%;">(b)</span> </span><span class="ltx_text" id="S4.F5.sf2.4" style="font-size:90%;">Memory utilization per level</span></p></div><figcaption class="ltx_caption ltx_centering"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F5.3" style="font-size:90%;">Figure 5</span>. </span><span class="ltx_text" id="S4.F5.4" style="font-size:90%;">Power (a) and memory (b) utilization measured on Jetson Orin per sub-transformer level for each approach. DeiT-B always runs on max FLOPs.</span></figcaption><p class="asset-credit">Source: Kalra et al., SHARD v1, Figure 5. 原图完整转换；点击或按 Enter 放大。</p></figure>

**图 5(a) 深读。**纵轴为功率，随运行过程展示小档到大档；不同轨迹对应方案。观察各档稳态功率、升档瞬态与噪声。功率更低不必然每次推理能量更低，必须结合运行时间；若采样周期比推理长，短 spike 可能被平滑。

**图 5(b) 深读。**各档 memory utilization 用来比较驻留负担，论文报告相比 Scala 平均约少 17%、最高 FLOPs 约少 15%，峰值接近原始 ViT。该图的 RAM 不是裸参数字节数；它没有完整区分模型 storage、runtime、allocator 和峰值换档瞬态。缩小 view 的逻辑形状，也不证明物理内存已经回收。

<figure class="original-table" id="table-3">
<figcaption class="ltx_caption ltx_centering"><span class="ltx_tag ltx_tag_table"><span class="ltx_text" id="S4.T3.3" style="font-size:90%;">Table 3</span>. </span><span class="ltx_text" id="S4.T3.4" style="font-size:90%;">Energy per inference (mean <math alttext="\pm" class="ltx_Math" display="inline" id="S4.T3.m3" intent=":literal"><semantics><mo>±</mo><annotation encoding="application/x-tex">\pm</annotation></semantics></math> std over 100 runs, in mJ) on Jetson Orin. The last columns report the average and maximum energy savings relative to the Original pretrained baseline (<math alttext="485.3\pm 22.9" class="ltx_Math" display="inline" id="S4.T3.m4" intent=":literal"><semantics><mrow><mn>485.3</mn><mo>±</mo><mn>22.9</mn></mrow><annotation encoding="application/x-tex">485.3\pm 22.9</annotation></semantics></math> mJ).</span></figcaption>
<div aria-label="完整原论文 Table 3" class="table-wrap" role="region" tabindex="0"><table class="ltx_tabular ltx_centering ltx_align_middle" id="S4.T3.5">
<tbody class="ltx_tbody">
<tr class="ltx_tr" id="S4.T3.5.1">
<td class="ltx_td ltx_align_left ltx_border_tt" id="S4.T3.5.1.1"><span class="ltx_text ltx_font_bold" id="S4.T3.5.1.1.1">Approach</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" colspan="6" id="S4.T3.5.1.2"><span class="ltx_text ltx_font_bold" id="S4.T3.5.1.2.1">Energy per Inference in mJ (GFLOPs)</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T3.5.1.3"><span class="ltx_text ltx_font_bold" id="S4.T3.5.1.3.1">Avg</span></td>
<td class="ltx_td ltx_align_center ltx_border_tt" id="S4.T3.5.1.4"><span class="ltx_text ltx_font_bold" id="S4.T3.5.1.4.1">Max</span></td></tr>
<tr class="ltx_tr" id="S4.T3.5.2">
<td class="ltx_td" id="S4.T3.5.2.1"></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.2.2"><span class="ltx_text ltx_font_bold" id="S4.T3.5.2.2.1">Level 0</span></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.2.3"><span class="ltx_text ltx_font_bold" id="S4.T3.5.2.3.1">Level 1</span></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.2.4"><span class="ltx_text ltx_font_bold" id="S4.T3.5.2.4.1">Level 2</span></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.2.5"><span class="ltx_text ltx_font_bold" id="S4.T3.5.2.5.1">Level 3</span></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.2.6"><span class="ltx_text ltx_font_bold" id="S4.T3.5.2.6.1">Level 4</span></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.2.7"><span class="ltx_text ltx_font_bold" id="S4.T3.5.2.7.1">Avg</span></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.2.8"><span class="ltx_text ltx_font_bold" id="S4.T3.5.2.8.1">Saving (%)</span></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.2.9"><span class="ltx_text ltx_font_bold" id="S4.T3.5.2.9.1">Saving (%)</span></td></tr>
<tr class="ltx_tr" id="S4.T3.5.3">
<td class="ltx_td" id="S4.T3.5.3.1"></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.3.2">(4.62)</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.3.3">(7.08)</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.3.4">(10.06)</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.3.5">(13.56)</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.3.6">(17.59)</td>
<td class="ltx_td" id="S4.T3.5.3.7"></td>
<td class="ltx_td" id="S4.T3.5.3.8"></td>
<td class="ltx_td" id="S4.T3.5.3.9"></td></tr>
<tr class="ltx_tr" id="S4.T3.5.4">
<td class="ltx_td ltx_align_left ltx_border_t" id="S4.T3.5.4.1">Original</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.4.2">–</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.4.3">–</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.4.4">–</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.4.5">–</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.4.6"><math alttext="485.3\pm 22.9" class="ltx_Math" display="inline" id="S4.T3.m5" intent=":literal"><semantics><mrow><mn>485.3</mn><mo>±</mo><mn>22.9</mn></mrow><annotation encoding="application/x-tex">485.3\pm 22.9</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.4.7">485.3</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.4.8">–</td>
<td class="ltx_td ltx_align_center ltx_border_t" id="S4.T3.5.4.9">–</td></tr>
<tr class="ltx_tr" id="S4.T3.5.5">
<td class="ltx_td ltx_align_left" id="S4.T3.5.5.1">Independent</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.5.2"><math alttext="150.2\pm 34.1" class="ltx_Math" display="inline" id="S4.T3.m6" intent=":literal"><semantics><mrow><mn>150.2</mn><mo>±</mo><mn>34.1</mn></mrow><annotation encoding="application/x-tex">150.2\pm 34.1</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.5.3"><math alttext="209.1\pm 8.6" class="ltx_Math" display="inline" id="S4.T3.m7" intent=":literal"><semantics><mrow><mn>209.1</mn><mo>±</mo><mn>8.6</mn></mrow><annotation encoding="application/x-tex">209.1\pm 8.6</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.5.4"><math alttext="301.2\pm 59.1" class="ltx_Math" display="inline" id="S4.T3.m8" intent=":literal"><semantics><mrow><mn>301.2</mn><mo>±</mo><mn>59.1</mn></mrow><annotation encoding="application/x-tex">301.2\pm 59.1</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.5.5"><math alttext="388.2\pm 15.4" class="ltx_Math" display="inline" id="S4.T3.m9" intent=":literal"><semantics><mrow><mn>388.2</mn><mo>±</mo><mn>15.4</mn></mrow><annotation encoding="application/x-tex">388.2\pm 15.4</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.5.6"><math alttext="475.7\pm 24.8" class="ltx_Math" display="inline" id="S4.T3.m10" intent=":literal"><semantics><mrow><mn>475.7</mn><mo>±</mo><mn>24.8</mn></mrow><annotation encoding="application/x-tex">475.7\pm 24.8</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.5.7">304.9</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.5.8">37.1</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.5.9">69.1</td></tr>
<tr class="ltx_tr" id="S4.T3.5.6">
<td class="ltx_td ltx_align_left" id="S4.T3.5.6.1">Scala</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.6.2"><math alttext="162.6\pm 47.1" class="ltx_Math" display="inline" id="S4.T3.m11" intent=":literal"><semantics><mrow><mn>162.6</mn><mo>±</mo><mn>47.1</mn></mrow><annotation encoding="application/x-tex">162.6\pm 47.1</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.6.3"><math alttext="210.0\pm 8.2" class="ltx_Math" display="inline" id="S4.T3.m12" intent=":literal"><semantics><mrow><mn>210.0</mn><mo>±</mo><mn>8.2</mn></mrow><annotation encoding="application/x-tex">210.0\pm 8.2</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.6.4"><math alttext="293.3\pm 12.4" class="ltx_Math" display="inline" id="S4.T3.m13" intent=":literal"><semantics><mrow><mn>293.3</mn><mo>±</mo><mn>12.4</mn></mrow><annotation encoding="application/x-tex">293.3\pm 12.4</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.6.5"><math alttext="401.8\pm 20.0" class="ltx_Math" display="inline" id="S4.T3.m14" intent=":literal"><semantics><mrow><mn>401.8</mn><mo>±</mo><mn>20.0</mn></mrow><annotation encoding="application/x-tex">401.8\pm 20.0</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.6.6"><math alttext="515.7\pm 98.8" class="ltx_Math" display="inline" id="S4.T3.m15" intent=":literal"><semantics><mrow><mn>515.7</mn><mo>±</mo><mn>98.8</mn></mrow><annotation encoding="application/x-tex">515.7\pm 98.8</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.6.7">316.7</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.6.8">34.7</td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.6.9">66.5</td></tr>
<tr class="ltx_tr" id="S4.T3.5.7">
<td class="ltx_td ltx_align_left" id="S4.T3.5.7.1">SHARD<sup class="ltx_sup" id="S4.T3.5.7.1.1">*</sup></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.7.2"><math alttext="\mathbf{103.2\pm 15.9}" class="ltx_Math" display="inline" id="S4.T3.m16" intent=":literal"><semantics><mrow><mn class="ltx_mathvariant_bold" mathvariant="bold">103.2</mn><mo>±</mo><mn class="ltx_mathvariant_bold" mathvariant="bold">15.9</mn></mrow><annotation encoding="application/x-tex">\mathbf{103.2\pm 15.9}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.7.3"><math alttext="\mathbf{134.4\pm 15.7}" class="ltx_Math" display="inline" id="S4.T3.m17" intent=":literal"><semantics><mrow><mn class="ltx_mathvariant_bold" mathvariant="bold">134.4</mn><mo>±</mo><mn class="ltx_mathvariant_bold" mathvariant="bold">15.7</mn></mrow><annotation encoding="application/x-tex">\mathbf{134.4\pm 15.7}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.7.4"><math alttext="\mathbf{164.3\pm 5.8}" class="ltx_Math" display="inline" id="S4.T3.m18" intent=":literal"><semantics><mrow><mn class="ltx_mathvariant_bold" mathvariant="bold">164.3</mn><mo>±</mo><mn class="ltx_mathvariant_bold" mathvariant="bold">5.8</mn></mrow><annotation encoding="application/x-tex">\mathbf{164.3\pm 5.8}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.7.5"><math alttext="\mathbf{218.5\pm 34.0}" class="ltx_Math" display="inline" id="S4.T3.m19" intent=":literal"><semantics><mrow><mn class="ltx_mathvariant_bold" mathvariant="bold">218.5</mn><mo>±</mo><mn class="ltx_mathvariant_bold" mathvariant="bold">34.0</mn></mrow><annotation encoding="application/x-tex">\mathbf{218.5\pm 34.0}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.7.6"><math alttext="\mathbf{225.2\pm 36.5}" class="ltx_Math" display="inline" id="S4.T3.m20" intent=":literal"><semantics><mrow><mn class="ltx_mathvariant_bold" mathvariant="bold">225.2</mn><mo>±</mo><mn class="ltx_mathvariant_bold" mathvariant="bold">36.5</mn></mrow><annotation encoding="application/x-tex">\mathbf{225.2\pm 36.5}</annotation></semantics></math></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.7.7"><span class="ltx_text ltx_font_bold" id="S4.T3.5.7.7.1">169.1</span></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.7.8"><span class="ltx_text ltx_font_bold" id="S4.T3.5.7.8.1">65.1</span></td>
<td class="ltx_td ltx_align_center" id="S4.T3.5.7.9"><span class="ltx_text ltx_font_bold" id="S4.T3.5.7.9.1">78.7</span></td></tr>
<tr class="ltx_tr" id="S4.T3.5.8">
<td class="ltx_td ltx_align_left ltx_border_tt" colspan="9" id="S4.T3.5.8.1"><span class="ltx_text" id="S4.T3.5.8.1.1" style="font-size:80%;">* SHARD natively supports ONNX Runtime static graphs for deployment.</span></td></tr>
</tbody>
</table></div>
</figure>

**表 3 必须保留的边界。**能耗是 100 次的 mean±std，单位 mJ，排除切换瞬态。Original 只在最大档运行，基准为 485.3±22.9 mJ；五档平均对各档等权，不是某个应用实际运行轨迹的加权平均。SHARD 行脚注指出 ONNX 静态图部署。

**重新计算 headline。**SHARD 五档均值 (103.2+134.4+164.3+218.5+225.2)/5=169.12 mJ，相对 485.3 节约 65.15%，原表四舍五入为 65.1%。最大节约发生在 L0：1−103.2/485.3=78.73%。若使用表中四舍五入后的平均数 169.1 mJ，相对 Scala 的 316.7 mJ 节约 46.61%；相对 independent 的 304.9 mJ 为 44.54%。不能把 65.1% 直接写成“相对现有 adaptive 方法”。

**满宽对照。**SHARD L4=225.2 mJ 对 Original=485.3 mJ，约少 53.60%。这个同宽收益不是减少 D 所能独立解释，需要匹配静态图、输入复制和运行实现再归因。

**测量核查。**论文写执行窗口内采样积分；公开 `energy_stats.py` 实际计算 `power_mW/1000 × latency_ms`，使用每次运行的 jtop 功率快照。jtop interval=0.1 s，大于约 20–35 ms 推理时间。该估计在功率稳定时有参考意义，但不是逐次高频积分；std 也不能作为多随机种子模型效果的置信区间。建议提供原始时间戳、采样轨迹、同步方式、板级/芯片级功率域、空闲基线及 batch 连续窗口的积分结果。

### 4.6 Adaptation Latency Evaluation：平均快切换仍需 tail latency

| 切换方向 | Independent (ms) | SHARD (ms) | 由原数计算的加速 |
|---|---:|---:|---:|
| 升档 | 455.7 | 32.8 | 13.89× |
| 降档 | 422.4 | 6.9 | 61.22× |
| 平均 | 439.1 | 19.9 | 22.07× |

**Paper。**100 次切换周期，平均减少约 95.5%。比完整卸载/加载快很多，且升档明显慢于降档，符合“新增参数搬运”与“缩小视图”的差异。

**Caveat。**均值 19.9 ms 小于大多数单次推理，但升档均值 32.8 ms 大于最窄档约 20 ms。没有 p95/p99、队列负载、线程同步、deadline miss 和频繁热状态测试，就不能证明“最多影响一个在途推理”。DRM 代码也明确不是线程安全的；需要暂停请求或在安全批次边界切换。冷缓存测试不等于生产长期运行缓存状态。

**Interpretation · 何时值得升档。**若每次升档需 E_switch 额外能量、未来执行 n 次高档推理，系统必须同时计入 `n×E_level + E_switch`。本论文没有提供切换能量，不能据此计算电池收益或能耗 break-even。频繁降档/升档宜采用 hysteresis、最小驻留时间和预取策略。

### 4.7 Generalization on Downstream Tasks：分割与检索的证据范围

<figure class="original" id="figure-6"><div class="panel"><span class="original-label">FIGURE 6(a) · ORIGINAL</span><img src="assets/original/segmentation.svg" alt="SHARD 原论文图 6(a)：segmentation" width="207" height="207" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F6.sf1.3" style="font-size:90%;">(a)</span> </span><span class="ltx_text" id="S4.F6.sf1.4" style="font-size:90%;">Segmentation</span></p></div><div class="panel"><span class="original-label">FIGURE 6(b) · ORIGINAL</span><img src="assets/original/retrieval.svg" alt="SHARD 原论文图 6(b)：retrieval" width="207" height="207" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F6.sf2.3" style="font-size:90%;">(b)</span> </span><span class="ltx_text" id="S4.F6.sf2.4" style="font-size:90%;">Image Retrieval</span></p></div><figcaption class="ltx_caption ltx_centering"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F6.3" style="font-size:90%;">Figure 6</span>. </span><span class="ltx_text" id="S4.F6.4" style="font-size:90%;">Performance of SHARD as a generic feature extractor for adaptive resource-aware predictions.</span></figcaption><p class="asset-credit">Source: Kalra et al., SHARD v1, Figure 6. 原图完整转换；点击或按 Enter 放大。</p></figure>

**图 6(a) 分割。**横轴为推理 GFLOPs，纵轴为 ADE20K mIoU；SHARD 连接 Segmenter 线性 decoder，与 ViT-Ti/S/B 骨干对比。小档表现优于轻量骨干，并在较低成本接近大骨干，说明共享预训练表示不局限于分类。图中没有完整的多种 decoder、训练种子和详细延迟表，不能推广到所有 dense prediction。

**图 6(b) 检索。**横轴为 FLOPs，纵轴为 ImageNet-1k val 的 1-NN accuracy，排除查询自身，采用归一化后的余弦相似度。数据库用高容量模型离线编码，查询端改变档位，曲线反映低预算查询质量。

**代码关键细节。**公开检索脚本调用分类模型直接输出，得到的是各档相同维度的 **1000D classification logits**，再做 L2 normalization。不同 D 的裸 CLS embeddings 没有被证明天然同维对齐。这个任务偏向 ImageNet 类别空间的最近邻分类，不能直接当作通用语义检索或 CLIP 式跨模态对齐的验证。应用若要用原始特征，应增加共同投影或对齐损失。

### 4.8 Ablation: SHARD vs. Head Selection

<figure class="original" id="figure-7"><div class="panel"><span class="original-label">FIGURE 7 · ORIGINAL</span><img src="assets/original/ablation_Head_aware_slicing.svg" alt="SHARD 原论文图 7：ablation_Head_aware_slicing" width="351" height="207" loading="lazy"></div><figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S4.F7.4" style="font-size:90%;">Figure 7</span>. </span><span class="ltx_text" id="S4.F7.5" style="font-size:90%;">Head selection strategies vs. SHARD across compute budgets.</span></figcaption><p class="asset-credit">Source: Kalra et al., SHARD v1, Figure 7. 原图完整转换；点击或按 Enter 放大。</p></figure>

**图 7 深读。**横轴为 GFLOPs，纵轴为 top-1，比较 SHARD 与 contiguous first-k、L1 importance top-k、random head selection；k={4,6,8,10,12}。论文说明初始化、蒸馏、训练预算一致，工作点算量匹配。低算量区域的差距更大，是保留每个 head 一部分优于丢掉整头的直接证据。

**Interpretation。**该消融比跨 recipe 的图 3(b) 更强地支持 head-aware 结构。但只测试三种 head selection 不等于所有压缩方式；还应比较训练后通道重排、可学习 head gating、每头非均匀维度、不同初始化及 attention/MLP 单独缩放。需要多随机种子和置信区间，确认 random baseline 的波动。

## 5. Conclusion：支持的结论与未来范围

**Paper · p.7。**SHARD 展示了从预训练 ViT 派生资源自适应子模型、通过 head-aware sharding 维持低预算质量、通过 DRM 降低参数切换开销的可行性。未来扩展包括 Swin 等层次骨干、CLIP 等多模态编码器、token merging 和策略控制器。

**Interpretation。**证据支持五档 DeiT、ImageNet 及两个下游示例的有效性；尚未证明跨硬件、量化后模型、动态分辨率、长时热负载或多任务并发下同样成立。方法和 runtime 机制有可复用价值，生产闭环仍需要统一后端、真实内存回收和服务质量测量。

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

## References / Related Readings

- [SHARD v1 原论文](https://arxiv.org/pdf/2612.11081v1)、[HTML 与原图表](https://arxiv.org/html/2612.11081v1)、[固定代码快照](https://github.com/sudaksh14/SHARD/tree/eebad6d7f694a82cd6ab38957ab50e3163186cb7)。
- [US-Nets](https://arxiv.org/abs/1903.05134)、[ToMe](https://arxiv.org/abs/2210.09461)、[MatFormer](https://arxiv.org/abs/2310.07707)、[Scala](https://arxiv.org/abs/2412.04786)。
- [Elastoformer](https://arxiv.org/html/2609.10018)、[ThinkingViT 官方 CVPR 2026 页面](https://openaccess.thecvf.com/content/CVPR2026/html/Hojjat_ThinkingViT_Matryoshka_Thinking_Vision_Transformer_for_Elastic_Inference_CVPR_2026_paper.html)、[AdaptViT v2](https://arxiv.org/abs/2610.02288)。
- 站内：[ViT：图像如何变成 Transformer 序列](../vit/) · [NaViT：原始形状与 token packing](../navit/) · [RelaxQAT：低比特训练与导出边界](../relaxqat/)。
- [完整阅读 Markdown](reading.md) · [来源与资产清单](sources/source-ledger.json) · [双轮审核与 QA 记录](notes/review.md) · [方法 Mermaid 源码](assets/generated/pipeline.mmd) · [切换 Mermaid 源码](assets/generated/switching.mmd)。

**Changelog。**2026-12-09：首次精读，保留 7 图（11 原始 panels）、3 原表、8 公式、Algorithm 1；加入三组交互、两张方法图和固定代码审计。
