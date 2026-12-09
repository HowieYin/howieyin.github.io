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
