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



## 1. Introduction：设备状态变化时，模型容量也应能变化

**Paper · pp.1–2。**ViT 精度强，但固定计算和内存需求不适合动态资源预算。手机或嵌入式设备可能在电量充足时运行大模型，温度升高或与其他任务竞争资源时运行小模型。独立模型热切换需要完整加载，传统静态剪枝、量化、NAS 通常只给出某一个预算点。

作者观察到，CNN 的普通通道截断不完全适合多头注意力。Q、K、V 必须匹配同一 head 的通道；直接取扁平输出的前半段，可能保留少数完整头而丢掉其他头。图 1 的区别是**截断位置**：沿每个头的内部维度切，还是沿排列在一起的头切。

<figure class="original" id="figure-1"><div class="panel"><span class="original-label">FIGURE 1(a) · ORIGINAL</span><img src="assets/original/head_aware_sharding.svg" alt="SHARD 原论文图 1(a)：head_aware_sharding" width="1238" height="724" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S1.F1.sf1.3" style="font-size:90%;">(a)</span> </span><span class="ltx_text" id="S1.F1.sf1.4" style="font-size:90%;">Head-Aware Sharding</span></p></div><div class="panel"><span class="original-label">FIGURE 1(b) · ORIGINAL</span><img src="assets/original/slimmable_slicing.svg" alt="SHARD 原论文图 1(b)：slimmable_slicing" width="1270" height="626" loading="lazy"><p class="paper-note"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S1.F1.sf2.3" style="font-size:90%;">(b)</span> </span><span class="ltx_text" id="S1.F1.sf2.4" style="font-size:90%;">Slimmable approaches</span></p></div><figcaption class="ltx_caption ltx_centering"><span class="ltx_tag ltx_tag_figure"><span class="ltx_text" id="S1.F1.3" style="font-size:90%;">Figure 1</span>. </span><span class="ltx_text" id="S1.F1.4" style="font-size:90%;">Head-Aware Sharding (top) vs. other slimmable approaches (bottom) for the MHA layer. The heads are of equal size in both scenarios; the wider heads in (a) are shown solely for improved readability.
</span></figcaption><p class="asset-credit">Source: Kalra et al., SHARD v1, Figure 1. 原图完整转换；点击或按 Enter 放大。</p></figure>

**图 1 深读。**上图是 Head-Aware Sharding，下图是常规 slimmable 切法。彩色块表示注意力头及其子空间，输入列和输出行共同缩小；上图在每个 head 中保留同样宽度的条带，下图保留少数完整 heads。读图时跟随输入→QKV→多头输出的连接，观察哪些颜色还在。原 caption 特别说明：两种方案的头本来等大，上图画得更宽只为清晰展示。

**Interpretation。**保留头索引使窄模型有机会继承更多种预训练关注模式，避免一次删除整组表示。但保留索引并不保证语义完全保持：QK 内积的通道、缩放因子和 LayerNorm 统计都会变化。图 1 是结构示意，直接精度证据在图 7 的同条件消融。

作者贡献可分为四项：预训练 ViT 的嵌套子模型、head-aware 切片、参数增量切换机制，以及 Jetson 实验。论文目标是**设备资源驱动的容量选择**，不是逐样本早退或降低输入分辨率。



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



## 5. Conclusion：支持的结论与未来范围

**Paper · p.7。**SHARD 展示了从预训练 ViT 派生资源自适应子模型、通过 head-aware sharding 维持低预算质量、通过 DRM 降低参数切换开销的可行性。未来扩展包括 Swin 等层次骨干、CLIP 等多模态编码器、token merging 和策略控制器。

**Interpretation。**证据支持五档 DeiT、ImageNet 及两个下游示例的有效性；尚未证明跨硬件、量化后模型、动态分辨率、长时热负载或多任务并发下同样成立。方法和 runtime 机制有可复用价值，生产闭环仍需要统一后端、真实内存回收和服务质量测量。
