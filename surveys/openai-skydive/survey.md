# OpenAI Skydive 深度调研：从截图式操作到实时桌面协作

调研截止：2026-12-16。覆盖 Skydive 官方产品与系统卡，以及桌面定位、原生 GUI Agent、流式视觉、双工音频、长任务评测和开源工程实现。本文解释公开机制与相邻研究；Skydive 未公开的模型结构、帧率和运行时实现保持未知。

## 1. 技术发展总览：让观察、对话和动作在时间上接得住

桌面 Agent 接收任务、观察界面，再产生点击、输入或快捷键。难点不仅是找对按钮，还包括窗口移动后坐标过期、用户中途纠正任务、应用加载期间出现新信息，以及“文件已经生成”却没有满足验收条件。Skydive 于 2026-12-14 发布，官方强调连续桌面视频、原生音频输入和执行过程中继续观察。<a href="#source-9">[9]</a>

这条路线的变化是从离散的“截一张图—想完—操作—再截图”，转向在动作和对话期间持续接收变化。定位能力、在线状态管理与最终任务成功是三个相互依赖的层面。更快地发出错误点击仍然是失败；能听见纠正也不意味着执行器已经撤销旧动作。

<figure id="diagram-overview"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 510" role="img" aria-labelledby="title-overview desc-overview">
<title id="title-overview">实时桌面协作：定位、策略与在线交互汇合</title><desc id="desc-overview">箭头表示需求推进；相邻研究不等于 Skydive 的已公开实现。</desc>
<defs><marker id="arrow-overview" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="#81bba6"/></marker></defs>
<rect width="1000" height="510" rx="10" fill="#111821"/>
<g font-family="system-ui,sans-serif" fill="#e3eaf3">
<text x="26" y="36" font-size="24" font-weight="600">实时桌面协作：定位、策略与在线交互汇合</text>
<text x="26" y="67" font-size="16" fill="#b7c5d6">箭头表示需求推进；相邻研究不等于 Skydive 的已公开实现。</text><path d="M314 193.0 H356" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-overview)"/><path d="M644 193.0 H686" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-overview)"/><path d="M314 400.0 H356" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-overview)"/><path d="M644 400.0 H686" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-overview)"/><text x="26" y="110" font-size="17" fill="#9be0c0">动作能力与任务验收</text><text x="26" y="316" font-size="17" fill="#9be0c0">输入时效与交互</text><rect x="26" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="39" y="155" font-size="20">2024 · SeeClick</text><text x="39" y="184" font-size="17">语言目标 → 屏幕坐标</text><text x="39" y="211" font-size="17">突破：可单独训练定位</text><text x="39" y="238" font-size="17">瓶颈：正确点 ≠ 完成任务</text><rect x="356" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="369" y="155" font-size="20">2025 · UI-TARS / OpenCUA</text><text x="369" y="184" font-size="17">轨迹、反思、偏好训练</text><text x="369" y="211" font-size="17">突破：学习完整动作策略</text><text x="369" y="238" font-size="17">瓶颈：历史与推理成本</text><rect x="686" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="699" y="155" font-size="20">2026 · OSWorld 2</text><text x="699" y="184" font-size="17">长流程、更新、执行式验收</text><text x="699" y="211" font-size="17">突破：发现最终任务失败</text><text x="699" y="238" font-size="17">边界：版本与预算不同</text><rect x="26" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="39" y="362" font-size="20">2024 · VideoLLM / Moshi</text><text x="39" y="391" font-size="17">连续视频、发言与双工音频</text><text x="39" y="418" font-size="17">突破：不必严格轮流等待</text><text x="39" y="445" font-size="17">瓶颈：陈旧帧与桌面副作用</text><rect x="356" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="369" y="362" font-size="20">2026 · JoyAI</text><text x="369" y="391" font-size="17">实时前台、后台委托、记忆</text><text x="369" y="418" font-size="17">突破：互动与复杂工作分工</text><text x="369" y="445" font-size="17">瓶颈：误触发、过度发言</text><rect x="686" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="699" y="362" font-size="20">2026-12 · Skydive</text><text x="699" y="391" font-size="17">连续桌面、音频、人工接管</text><text x="699" y="418" font-size="17">公告：响应与任务时间下降</text><text x="699" y="445" font-size="17">边界：私有结构与精确分数</text></g></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

总览上排读“怎样选择正确动作”：SeeClick 将语言目标落到屏幕坐标，UI-TARS 与 OpenCUA 将观察、推理和动作训练成完整策略，OSWorld 系列把评价推进到可执行验收与长任务。下排读“怎样及时理解变化”：VideoLLM-online 训练连续视频中的发言与沉默，Moshi 处理重叠音频，JoyAI 探索实时前台与后台工作。两排共同解释 Skydive 所面对的问题，箭头表示研究需求的推进，并不证明 OpenAI 采用了这些方法。

与[此前的 DeepSeek Harness 综述](../deepseek-harness/)相比，本篇的增量是观察新鲜度、对话中断和桌面副作用的时间边界。前文讨论组件组合与可恢复运行时；本篇讨论 Agent 何时看到变化、何时仍有权执行动作，以及如何确认最终工作确实完成。

## 2. 一个贯穿例子：完成报销表，中途把金额改正确

用户说：“把收据里的金额填到表格，生成 PDF。”Agent 需要读取收据、定位单元格、输入数据并导出。输入过程中用户补充：“第二笔是 80，不是 800；先别提交。”这时系统要同时做到三件事：理解语音修正，停止尚未执行的提交动作，并对表格最终内容重新核验。

输入包括任务文本、屏幕观测、语音和动作结果；输出包括对用户的说明以及实际 OS 输入。Grounding（定位）将“第二笔金额”对应到某个界面区域。Policy（动作策略）决定先编辑还是先查收据。Runtime（运行时）负责捕获、调度、取消和资源所有权。Evaluator（验收器）检查单元格、PDF 和是否提交，而不是相信 Agent 自述。

训练监督也不同：按钮坐标可以用目标框监督；动作策略用完整轨迹或偏好对监督；流式互动还需监督什么时候说话、保持沉默和接收新事件。推理时则没有标准答案可查，系统必须从真实反馈维护状态。

本文纳入八篇能够解释这条主线的代表论文，固定其 PDF 版本并逐张核对原图。没有展开完整的浏览器 DOM Agent 历史、机器人控制或所有实时多模态模型，因此不声称覆盖整个 Computer Use 领域。官方声明、论文报告、本次软件实测和本文分析分别标注；开源项目不能作为 Skydive 私有实现的证据。

## 3. 衡量“实时”：响应耗时、画面年龄与任务耗时

用户感受到的响应，首先取决于从新信息出现到动作实际发生之间的时间。下面是本文用于解释计时边界的教学分解，**不是 OpenAI 披露的内部流水线**。

$$
T_{\mathrm{response}}=
T_{\mathrm{capture}}+T_{\mathrm{transport}}+
T_{\mathrm{decision}}+T_{\mathrm{guard}}+T_{\mathrm{execute}}
$$

各项依次为捕获、传输、决策、安全检查和输入执行的毫秒耗时；这里假设这些阶段串行。实际系统若重叠执行，应从时间线计算关键路径，不能把重叠时长重复相加。模型快了但应用还在加载，最终任务仍可能慢。

另一个量是执行时所依据画面的年龄：

$$
A_i=t_i^{\mathrm{execute}}-t_i^{\mathrm{capture}}
$$

$i$ 为动作序号，两个时间戳使用同一单调时钟，$A_i$ 的单位为毫秒。如果 0 ms 时弹窗在左侧，600 ms 时它移动到右侧，700 ms 的点击仍基于旧图，那么年龄为 700 ms。年龄只能描述陈旧程度，不能单独判定安全：静止表格的旧图可能仍有效，移动弹窗的 100 ms 旧图也可能无效。

<figure id="diagram-timing"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 510" role="img" aria-labelledby="title-timing desc-timing">
<title id="title-timing">观察链与执行链：新信息能否赶上下一动作</title><desc id="desc-timing">教学示意；不是 OpenAI 公布的内部流水线或耗时比例。</desc>
<defs><marker id="arrow-timing" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="#81bba6"/></marker></defs>
<rect width="1000" height="510" rx="10" fill="#111821"/>
<g font-family="system-ui,sans-serif" fill="#e3eaf3">
<text x="26" y="36" font-size="24" font-weight="600">观察链与执行链：新信息能否赶上下一动作</text>
<text x="26" y="67" font-size="16" fill="#b7c5d6">教学示意；不是 OpenAI 公布的内部流水线或耗时比例。</text><path d="M314 193.0 H356" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-timing)"/><path d="M644 193.0 H686" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-timing)"/><path d="M314 400.0 H356" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-timing)"/><path d="M644 400.0 H686" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-timing)"/><rect x="26" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="39" y="155" font-size="20">① 离散截图</text><text x="39" y="184" font-size="17">画面：金额 800</text><text x="39" y="211" font-size="17">生成计划期间没有新观测</text><text x="39" y="238" font-size="17">用户修正可能晚于旧动作</text><rect x="356" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="369" y="155" font-size="20">② 决策并排队</text><text x="369" y="184" font-size="17">旧计划：导出 → 提交</text><text x="369" y="211" font-size="17">画面年龄随等待增长</text><text x="369" y="238" font-size="17">应用移动可使坐标失效</text><rect x="686" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="699" y="155" font-size="20">③ 执行</text><text x="699" y="184" font-size="17">旧输入已提交给 OS</text><text x="699" y="211" font-size="17">取消不能撤销既有输入</text><text x="699" y="238" font-size="17">最终文件可能金额错误</text><rect x="26" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="39" y="362" font-size="20">① 连续观察与语音</text><text x="39" y="391" font-size="17">新指令：80，先别提交</text><text x="39" y="418" font-size="17">等待／执行期间接收变化</text><text x="39" y="445" font-size="17">接收不等于已更新计划</text><rect x="356" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="369" y="362" font-size="20">② 使旧计划失效</text><text x="369" y="391" font-size="17">校验意图代次和目标状态</text><text x="369" y="418" font-size="17">停止尚未发生的提交</text><text x="369" y="445" font-size="17">已输入金额需要显式编辑</text><rect x="686" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="699" y="362" font-size="20">③ 新动作与验收</text><text x="699" y="391" font-size="17">输入 80 → 核对 → 导出</text><text x="699" y="418" font-size="17">确认 PDF 内容与未提交</text><text x="699" y="445" font-size="17">用真实状态判定完成</text></g></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

图上排是一条离散观察链，下排允许在等待和执行期间继续观察，并在尚未提交的动作前重新校验。“取消旧计划”只作用于还没有发生的动作；已经输入 800，需要显式编辑回 80。连续输入提高了及时感知的机会，调度器仍须决定何时更新计划和谁拥有键鼠。

完整任务时间还包含应用启动、页面加载、失败重试、用户确认和最终验收。响应加速比例不能直接代入任务加速比例，音频首字延迟也不能替代 OS 点击延迟。后文所有数字按各自时钟呈现。

## 4. Skydive 已经公开了什么

官方在同一个 GPT-6.1 Terra 模型下比较既有 ChatGPT Computer Use（Fast 档）与 Skydive：从看到新信息到点击，Default 快 17×，Fastest 快 26×；在 OSWorld 2.1 上，任务时间由约 11 分钟降至约 2 分钟，准确率相近。<a href="#source-9">[9]</a> 两组指标独立，公告没有给出绝对响应毫秒数、精确成功率、样本数、硬件或置信区间。11/2 只能得到约 5.5 倍的公告任务时间比，不能解释为已独立复现的全场景收益。

官方描述整个桌面以连续视频输入，音频以原始 audio tokens 输入，动作期间也继续观察。由此可以确认产品的交互形式，不能推出视频帧率、视觉编码方式、KV 缓存策略、双模型分工或特定推测解码实现。鼠标移动速度单独可调，也不是模型决策速度。

| 项目 | 截至调研日可确认的产品条件 |
| --- | --- |
| 平台 | macOS 26+，ChatGPT 桌面应用 |
| Pro 可用范围 | 支持地区，EEA／英国／瑞士除外 |
| Business Premium | 所有支持地区 |
| Default 每周时长 | Pro 100／200／500：5／10／25 小时；Business Premium：5 小时 |
| Fastest 示例 | Pro 500：2.7 小时／周 |
| 计费边界 | 上述额度假设全部共享配额用于 Skydive；持续监听也消耗额度 |
| 人工接管 | 用户在其他应用移动鼠标或输入时获得控制；停顿后可恢复 |
| 停止 | Stop 取消当前动作；波形控制停止监听；1 秒内按两次 Esc 退出 |

这些是官方使用指南的条件，不是本次账号实测。<a href="#source-10">[10]</a> 应用加载、渲染和限流仍是任务瓶颈。公开资料没有给出供开发者调用完整 Skydive 桌面运行时的 API。

GPT-Live 与 Realtime API 是另有文档的公开接口。<a href="#source-13">[13]</a><a href="#source-14">[14]</a> GPT-Live 允许语音前台继续交谈，将任务委托给独立后端；应用决定后端工作何时取消。它说明一种可开发的分工方式，却不能据此断言 Skydive 就采用这套 API 或内部拓扑。

## 5. SeeClick：先把“那个按钮”变成可验证坐标

SeeClick 首次公开于 2024-01-17，本篇使用 2024-02-23 的 v2。<a href="#source-1">[1]</a> 它解决的基础问题是 GUI Grounding：给定截图与自然语言，找到可以点击的目标。与依赖应用内部树结构的方法相比，视觉输入可以跨移动端、桌面与网页使用，但小文字、相似图标和高分辨率仍会带来定位困难。

<figure id="fig-S01"><button class="paper-image" type="button" aria-label="Zoom: SeeClick：定位预训练、ScreenSpot 与下游 Agent"><img src="assets/S01-seeclick.png" alt="SeeClick：定位预训练、ScreenSpot 与下游 Agent — SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents" width="1401" height="1500" loading="lazy"></button><figcaption><strong>SeeClick：定位预训练、ScreenSpot 与下游 Agent</strong><a href="https://arxiv.org/abs/2401.10935">[1] SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents</a> · Figure 2 · 2401.10935v2 · PDF p.3 / printed p.3<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2401.10935v2">https://arxiv.org/pdf/2401.10935v2</a><p>Original content preserved · SHA256 <code>0ab8021b29d22f890f586a67303ecd2730e78ebb564270e34067b4c69c029afd</code></p></details></figcaption></figure>

S01 从左侧训练数据读起：页面图像与目标描述建立匹配，模型输出位置；中间 ScreenSpot 以人工目标检验定位；右侧将定位模块接入动作 Agent。箭头把“识别界面目标”与“完成多步任务”连接起来，并不把两者合并成一个指标。在报销例子中，它可将“第二笔金额”映射到单元格，后续仍要由策略决定输入什么、是否导出。

这张图的关键设计是把定位作为可以单独训练和测量的能力，而非只从整条任务是否成功反推。代价是坐标依赖当前截图；识别正确但窗口移动，执行时仍可能点击错误。它也没有解决用户中途纠正和语音重叠。

ScreenSpot 含 600 多张屏幕、1,200 多条指令，涵盖移动端、桌面、网页以及文本／图标目标。其命中率可写成：

$$
G=\frac{1}{N}\sum_{j=1}^{N}\mathbf{1}\!\left[(x_j,y_j)\in B_j\right]
$$

$N$ 是指令数，$(x_j,y_j)$ 是预测点，$B_j$ 是标注目标框，指示函数命中为 1，否则为 0。坐标必须在同一分辨率和坐标系中；$G$ 无单位，通常乘 100 写成百分比。这一指标检查点是否落在框内，不检查点击后结果。

<figure id="fig-S02"><button class="paper-image" type="button" aria-label="Zoom: ScreenSpot 原始结果：定位提升不等于任务完成率"><img src="assets/S02-seeclick.png" alt="ScreenSpot 原始结果：定位提升不等于任务完成率 — SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents" width="1401" height="459" loading="lazy"></button><figcaption><strong>ScreenSpot 原始结果：定位提升不等于任务完成率</strong><a href="https://arxiv.org/abs/2401.10935">[1] SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents</a> · Table 1 · 2401.10935v2 · PDF p.5 / printed p.5<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2401.10935v2">https://arxiv.org/pdf/2401.10935v2</a><p>Original content preserved · SHA256 <code>7d75a66805eab8c6164f0ad029352a3f17417b095cf2d48e869f1a644e390a6b</code></p></details></figcaption></figure>

S02 按平台与目标类型分列，每一行是一个模型。9.6B 的 Qwen-VL 为 5.2%，相同参数规模的 SeeClick 为 53.4%，绝对提高 48.2 个百分点；18B CogAgent 为 47.4%。这些是论文的静态定位结果，不能用 53.4% 宣称多步报销任务成功，更不能与后文 OSWorld 2 的长任务分数直接排名。

提升说明针对 GUI 的监督能显著改善目标落点。接下来的瓶颈转为动作序列：即便每一步都能找到按钮，仍可能编辑错行、漏做验收或执行旧指令。

## 6. UI-TARS：把观察、推理和动作训练成同一个策略

UI-TARS 首次公开于 2025-01-21，本篇使用 v1。<a href="#source-2">[2]</a> 原生 GUI Agent 将截图观察、内部推理与动作输出组成一个训练目标，统一点击、输入、滚动等动作表达。这里“原生”指模型直接学习这条交互链，不能理解为无需运行时或系统权限。

<figure id="fig-U01"><button class="paper-image" type="button" aria-label="Zoom: UI-TARS：感知、动作与增强推理的能力组织"><img src="assets/U01-uitars.png" alt="UI-TARS：感知、动作与增强推理的能力组织 — UI-TARS: Pioneering Automated GUI Interaction with Native Agents" width="1311" height="987" loading="lazy"></button><figcaption><strong>UI-TARS：感知、动作与增强推理的能力组织</strong><a href="https://arxiv.org/abs/2501.12326">[2] UI-TARS: Pioneering Automated GUI Interaction with Native Agents</a> · Figure 4 · 2501.12326v1 · PDF p.14 / printed p.14<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2501.12326v1">https://arxiv.org/pdf/2501.12326v1</a><p>Original content preserved · SHA256 <code>e8915758a377149ee177da3a44af65ce9c6dd0b8843325477970256ced2402fb</code></p></details></figcaption></figure>

U01 的模块把视觉感知、统一动作与推理组织到同一框架。观察先回答“屏幕发生了什么”，推理把目标分解成下一步，动作空间把决策变成可执行指令。对报销例子，模型要识别当前选中单元格、判断是否应先删除旧值，再给出键盘输入。仅准确描述截图不会自动产生可靠操作。

图中的增强推理是可训练的能力，而非对所有步骤强制写长思考。它提高处理复杂任务的可能性，也增加生成成本；是否值得必须看任务与测试预算。

<figure id="fig-U02"><button class="paper-image" type="button" aria-label="Zoom: 在线交互自举与偏好训练：把错误轨迹用于改进"><img src="assets/U02-uitars.png" alt="在线交互自举与偏好训练：把错误轨迹用于改进 — UI-TARS: Pioneering Automated GUI Interaction with Native Agents" width="1311" height="606" loading="lazy"></button><figcaption><strong>在线交互自举与偏好训练：把错误轨迹用于改进</strong><a href="https://arxiv.org/abs/2501.12326">[2] UI-TARS: Pioneering Automated GUI Interaction with Native Agents</a> · Figure 7 · 2501.12326v1 · PDF p.20 / printed p.20<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2501.12326v1">https://arxiv.org/pdf/2501.12326v1</a><p>Original content preserved · SHA256 <code>66e1006178ed7e32bed626d557cfc0dbf7865f9ca77d203429680e758be53ef6</code></p></details></figcaption></figure>

U02 按数据流展示在线生成轨迹、筛选、再训练的迭代。真实交互提供状态变化和成功／失败信息，过滤后的数据用于监督微调；偏好训练进一步比较更好的动作或推理。它缓解只模仿静态演示、难以从失败中学习的问题。

这种闭环受环境覆盖与过滤质量约束。若“导出文件”被错误地判作成功，训练也会强化漏核对金额的行为。在线自举不能取代独立验收，失败数据必须保留足以定位错误的观察与动作。

<figure id="fig-U03"><button class="paper-image" type="button" aria-label="Zoom: UI-TARS OSWorld：训练阶段与动作步数分别核对"><img src="assets/U03-uitars.png" alt="UI-TARS OSWorld：训练阶段与动作步数分别核对 — UI-TARS: Pioneering Automated GUI Interaction with Native Agents" width="1314" height="615" loading="lazy"></button><figcaption><strong>UI-TARS OSWorld：训练阶段与动作步数分别核对</strong><a href="https://arxiv.org/abs/2501.12326">[2] UI-TARS: Pioneering Automated GUI Interaction with Native Agents</a> · Table 9 · 2501.12326v1 · PDF p.26 / printed p.26<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2501.12326v1">https://arxiv.org/pdf/2501.12326v1</a><p>Original content preserved · SHA256 <code>4776f321f3e17c568d8876ec4e042da3dda401ac985d4dd3788db4ea0c9f2905</code></p></details></figcaption></figure>

U03 中 72B 模型在 15 步预算下，从 SFT 的 18.8% 提升到 DPO 的 22.7%，为 3.9 个百分点；DPO 的 50 步行是 24.6%。表标题概括 15 步，但行内明确标有 50 步，不能把所有行都读成同预算。论文采用 screenshot-only 设置与三次运行平均。

这说明偏好训练和更大动作预算分别可能改善完成率，不是一次受控的“模型规模—训练—步数”统一对照。原始 OSWorld 协议也与 OpenCUA Verified 和 2026 年长任务版本不同。

<figure id="fig-U04"><button class="paper-image" type="button" aria-label="Zoom: System 2 推理：单次运行和多候选选择呈现不同收益"><img src="assets/U04-uitars.png" alt="System 2 推理：单次运行和多候选选择呈现不同收益 — UI-TARS: Pioneering Automated GUI Interaction with Native Agents" width="1314" height="354" loading="lazy"></button><figcaption><strong>System 2 推理：单次运行和多候选选择呈现不同收益</strong><a href="https://arxiv.org/abs/2501.12326">[2] UI-TARS: Pioneering Automated GUI Interaction with Native Agents</a> · Figure 8 · 2501.12326v1 · PDF p.27 / printed p.27<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2501.12326v1">https://arxiv.org/pdf/2501.12326v1</a><p>Original content preserved · SHA256 <code>b55bcd23d37084a08fc07341ddc3b29a697b87f736a72eb9f38ce46f3827288e</code></p></details></figcaption></figure>

U04 的横轴为候选数量／测试时预算，曲线比较推理方式和任务。在分布内任务的 N=1 设置，System 2 不一定更好；Best-of-16／64 下可以获益，分布外 AndroidWorld 又呈现不同趋势。Best-of-N 需要产生并选择多个候选，不能当作单次策略免费获得的能力。

对于简单单元格编辑，长思考可能拖慢响应；对跨应用导出与核验，额外推理可能值得。图支持按任务和预算衡量推理成本，不能支持“思考越长越准确”的一般结论。

## 7. OpenCUA：轨迹质量、反思与历史长度

OpenCUA 首次公开于 2025-08-12，本篇使用 2025-10-04 的 v3。<a href="#source-3">[3]</a> 它将计算机操作数据、训练管线与模型一起开放，使定位之外的完整任务策略更容易研究。

<figure id="fig-C01"><button class="paper-image" type="button" aria-label="Zoom: OpenCUA：人类操作数据、反思合成与 Agent 训练"><img src="assets/C01-opencua.png" alt="OpenCUA：人类操作数据、反思合成与 Agent 训练 — OpenCUA: Open Foundations for Computer-Use Agents" width="1218" height="783" loading="lazy"></button><figcaption><strong>OpenCUA：人类操作数据、反思合成与 Agent 训练</strong><a href="https://arxiv.org/abs/2508.09123">[3] OpenCUA: Open Foundations for Computer-Use Agents</a> · Figure 2 · 2508.09123v3 · PDF p.2 / printed p.2<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2508.09123v3">https://arxiv.org/pdf/2508.09123v3</a><p>Original content preserved · SHA256 <code>310f57075e357ce47ef0ae93344e200e56ae8793aa154d961e9a41eb7d32a8df</code></p></details></figcaption></figure>

C01 从人类跨应用操作进入数据采集与转换，再到反思合成、训练和评测。AgentNet 含 22,625 条任务轨迹，覆盖三个操作系统；数据统计节报告 140 多个应用和 190 个网站。论文引言概述为 100 多个应用、200 多个网站，两个位置并不完全一致，本文以统计节的具体口径为准。与单按钮数据相比，它保留了“观察—动作—下一状态”的关联。

报销轨迹不能只记键盘输入，还应对应输入前后的单元格和导出文件。数据规模增加帮助覆盖更多工作流，但任务分布、记录同步和结果判定仍决定监督质量，22.6K 也不是可直接代表所有桌面任务的覆盖保证。

<figure id="fig-C02"><button class="paper-image" type="button" aria-label="Zoom: 反思合成：解释动作选择与状态变化"><img src="assets/C02-opencua.png" alt="反思合成：解释动作选择与状态变化 — OpenCUA: Open Foundations for Computer-Use Agents" width="1218" height="378" loading="lazy"></button><figcaption><strong>反思合成：解释动作选择与状态变化</strong><a href="https://arxiv.org/abs/2508.09123">[3] OpenCUA: Open Foundations for Computer-Use Agents</a> · Figure 5 · 2508.09123v3 · PDF p.6 / printed p.6<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2508.09123v3">https://arxiv.org/pdf/2508.09123v3</a><p>Original content preserved · SHA256 <code>fa6ab45c3cb9ce79ab99b08f9a80590152af3a6514033cdf6589be317d00676b</code></p></details></figcaption></figure>

C02 展示从记录轨迹合成不同层次的推理信息，帮助模型理解为什么采用某个动作以及状态如何变化。反思不是任意补一段流畅文字，而需与前后屏幕和实际动作对应。在金额纠正场景，合理反思应指出旧值与新指令不一致、先编辑再导出。

合成推理可能包含事后解释与错误归因，因此不能因为文字看似合理就当作真实决策过程。它是训练数据构造方法，质量须由状态匹配和过滤约束。

<figure id="fig-C03"><button class="paper-image" type="button" aria-label="Zoom: 反思纠错：对照目标、历史与当前状态"><img src="assets/C03-opencua.png" alt="反思纠错：对照目标、历史与当前状态 — OpenCUA: Open Foundations for Computer-Use Agents" width="1218" height="696" loading="lazy"></button><figcaption><strong>反思纠错：对照目标、历史与当前状态</strong><a href="https://arxiv.org/abs/2508.09123">[3] OpenCUA: Open Foundations for Computer-Use Agents</a> · Figure 6 · 2508.09123v3 · PDF p.6 / printed p.6<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2508.09123v3">https://arxiv.org/pdf/2508.09123v3</a><p>Original content preserved · SHA256 <code>9932e40dad23febf76a0aec17eab9caf9ba2b1f1c41b0eef83ed6047cb5f43f2</code></p></details></figcaption></figure>

C03 是反思纠错的具体轨迹，不是数据过滤流程图。左侧 Step 8 原本想把表格行数改为 5，却把字段改成了 1；右侧下一步推理发现错误，回忆原始目标，并计划重新选中字段、输入 5。红色文字标出失败与修正，绿色标记说明后续动作匹配。它演示如何将真实状态、历史和目标一起用于下一步决策。

在报销例子中，输入后仍为 800 应触发重新检查并修改为 80。反思文本需要与前后截图对应；图只能证明作者展示了这条纠错轨迹，不能由一个例子推出所有失败都被过滤或恢复。

状态变化仍不等于任务完成：输入到错误行也会造成可见变化。AgentNetBench 使用 100 条留出的 Windows／macOS 轨迹进行离线、多参考动作评价；这是下一动作质量检验，不是完整在线报销验收。

<figure id="fig-C04"><button class="paper-image" type="button" aria-label="Zoom: OpenCUA Verified：步数收益递减与 Pass@k 的含义"><img src="assets/C04-opencua.png" alt="OpenCUA Verified：步数收益递减与 Pass@k 的含义 — OpenCUA: Open Foundations for Computer-Use Agents" width="1218" height="756" loading="lazy"></button><figcaption><strong>OpenCUA Verified：步数收益递减与 Pass@k 的含义</strong><a href="https://arxiv.org/abs/2508.09123">[3] OpenCUA: Open Foundations for Computer-Use Agents</a> · Table 3 · 2508.09123v3 · PDF p.10 / printed p.10<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2508.09123v3">https://arxiv.org/pdf/2508.09123v3</a><p>Original content preserved · SHA256 <code>5f5e4e14b42cee06587a4ffd89dfa624ca8a93eea877c164d0ccf3b3b8c1de03</code></p></details></figcaption></figure>

C04 把模型规模与 15／50／100 步预算分开。32B 为 29.7／34.1／34.8%；72B 为 39.0／44.9／45.0%。后半段增益很小，表明仅延长预算难以修复所有规划或感知错误。72B 的 Pass@3 为 53.2%，Pass@1 为 45.0%；允许三次尝试至少一次成功的指标不等于一次完成率。

训练数据、模型和评测配置一起影响结果。这组 Verified 分数不能与 UI-TARS 的历史 screenshot-only 表直接解释为受控模型优劣。

<figure id="fig-C05"><button class="paper-image" type="button" aria-label="Zoom: 历史图像与推理长度消融：原图图例和文字存在不一致"><img src="assets/C05-opencua.png" alt="历史图像与推理长度消融：原图图例和文字存在不一致 — OpenCUA: Open Foundations for Computer-Use Agents" width="507" height="570" loading="lazy"></button><figcaption><strong>历史图像与推理长度消融：原图图例和文字存在不一致</strong><a href="https://arxiv.org/abs/2508.09123">[3] OpenCUA: Open Foundations for Computer-Use Agents</a> · Figure 10 · 2508.09123v3 · PDF p.13 / printed p.13<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2508.09123v3">https://arxiv.org/pdf/2508.09123v3</a><p>Original content preserved · SHA256 <code>91bbdb52150f3f37819faa7f155dfba309fc4c2a837e83418f56c0f90967d11b</code></p></details></figcaption></figure>

C05 横轴是历史图像数量，图中圆点标为 L2（Thought），1／3／5 张时为 6.5／9.6／9.9；方点标为 L1（Action），3 张为 7.5。三张增至五张约增加 3K tokens，圆点曲线仅提高 0.3，提示继续堆历史的边际收益较小。

**这张原图的图例与论文文字存在不一致。** Caption 和正文推荐简洁的 L1 历史加三张图，并称 L2 无益，但按实际图例，三张图的 L2 数值高于 L1。本文保留原图标注，不倒置图例去迎合文字，因此不从该图断言 L1 必然更优。可靠的工程结论是需要在自己的任务上受控比较历史类型、图数、token 成本和错误率。

## 8. VideoLLM-online：不等用户提问，学会什么时候说话

VideoLLM-online 首次公开于 2024-06-17，官方项目标注 CVPR 2024；本篇使用 v1。<a href="#source-6">[6]</a> 离线视频问答可以先看完整片段再回答，桌面协作只能使用当前及过去信息。即使每一帧都理解正确，过早发言、不断重复和漏掉关键时刻仍会降低可用性。

<figure id="fig-V01"><button class="paper-image" type="button" aria-label="Zoom: 流式视频训练：语言内容与发言时机共同监督"><img src="assets/V01-videollm.png" alt="流式视频训练：语言内容与发言时机共同监督 — VideoLLM-online: Online Video Large Language Model for Streaming Video" width="1512" height="984" loading="lazy"></button><figcaption><strong>流式视频训练：语言内容与发言时机共同监督</strong><a href="https://arxiv.org/abs/2406.11816">[6] VideoLLM-online: Online Video Large Language Model for Streaming Video</a> · Figure 4 · 2406.11816v1 · PDF p.6 / printed p.6<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2406.11816v1">https://arxiv.org/pdf/2406.11816v1</a><p>Original content preserved · SHA256 <code>1934b652c0eff440302ab0e07dae5cdde893b3aa8ab3000fea765c104c760510</code></p></details></figcaption></figure>

V01 将视频与文字交错组织，并为应继续观察、尚不发言的位置提供流式 EOS 监督。普通语言损失学习“说什么”，新增目标学习“此刻是否输出”。对报销过程，应用还在保存时可以沉默；保存完成或金额异常时再说明。

训练素材由离线标注转换而来，合成时机与真实用户期待可能不一致。图体现的是在线训练设计，不说明模型能可靠操作鼠标，也不证明 Skydive 使用同一目标。

用一个教学化的二分类形式解释发言目标：

$$
\mathcal L=\mathcal L_{\mathrm{LM}}+
\lambda\sum_t\left[-z_t\log p_t-(1-z_t)\log(1-p_t)\right]
$$

$t$ 为观测位置，$z_t=1$ 表示该时刻应发言，$p_t$ 为预测发言概率，$\lambda$ 调节时机监督强度。语言损失学习输出内容，二分类项惩罚该说时沉默和不该说时发言。它是本文对流式 EOS 目标的直觉改写，论文实际 token 定义与采样实现应以原文为准；不能把二分类阈值当成用户满意度。

<figure id="fig-V02"><button class="paper-image" type="button" aria-label="Zoom: 并行视觉编码与持续 KV 状态：吞吐和陈旧帧的取舍"><img src="assets/V02-videollm.png" alt="并行视觉编码与持续 KV 状态：吞吐和陈旧帧的取舍 — VideoLLM-online: Online Video Large Language Model for Streaming Video" width="735" height="531" loading="lazy"></button><figcaption><strong>并行视觉编码与持续 KV 状态：吞吐和陈旧帧的取舍</strong><a href="https://arxiv.org/abs/2406.11816">[6] VideoLLM-online: Online Video Large Language Model for Streaming Video</a> · Figure 5 · 2406.11816v1 · PDF p.7 / printed p.7<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2406.11816v1">https://arxiv.org/pdf/2406.11816v1</a><p>Original content preserved · SHA256 <code>ae168049ad31333a9d380eb7428f87bc8bfcef12a298dddbed150729ba30c19a</code></p></details></figcaption></figure>

V02 把视觉编码与语言模型推理分开，用 FIFO 队列传递视觉表示，复用连续上下文的 KV 状态。KV 是注意力计算保存的键和值，避免每次从头处理既有历史。流水线允许视觉编码和文本生成重叠，降低重复工作。

FIFO（先进先出）也带来风险：若编码输入持续快于下游消费，后面处理的是积压旧帧。设输入速率为 $\lambda_f$、持续处理能力为 $\mu_f$，单位都是帧／秒，稳态有限队列的必要条件为：

$$
\lambda_f < \mu_f
$$

这是平均稳定性的必要条件，不保证尾延迟；突发输入仍可能排队。对于移动弹窗，丢弃陈旧帧或压缩观测可能比完整处理每帧更有用，但必须另行验证哪些事件会被丢掉。

<figure id="fig-V03"><button class="paper-image" type="button" aria-label="Zoom: Ego4D Narration：时间对齐、流畅度、显存与帧吞吐"><img src="assets/V03-videollm.png" alt="Ego4D Narration：时间对齐、流畅度、显存与帧吞吐 — VideoLLM-online: Online Video Large Language Model for Streaming Video" width="1512" height="819" loading="lazy"></button><figcaption><strong>Ego4D Narration：时间对齐、流畅度、显存与帧吞吐</strong><a href="https://arxiv.org/abs/2406.11816">[6] VideoLLM-online: Online Video Large Language Model for Streaming Video</a> · Table 1 · 2406.11816v1 · PDF p.9 / printed p.9<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2406.11816v1">https://arxiv.org/pdf/2406.11816v1</a><p>Original content preserved · SHA256 <code>4bd71bcfb52833dc73f8870eea367dafce48070ac33b48b2ad2e76905dc340f4</code></p></details></figcaption></figure>

V03 比较 interleaved 与 streaming：TimeDiff 从 6.47 秒降至 2.32 秒，Fluency 从 11.1% 升到 42.6%；A100 上内存从 34.4G 到 18.2G，FPS 从 1.5 到 13.5。TimeDiff 衡量语义事件与解说的时间对齐，Fluency 按论文定义统计严格正确预测 token 的比例，包含发言内容与时机的要求；它并非一般意义的语言流畅度评分。验证集使用 Ego4D Narration Stream，由时间标注叙述转成连续观察与语言监督。TimeDiff 和 Fluency 都不是 API 请求延迟或鼠标响应时间。

论文默认每帧一个 CLS token、输入 2 FPS；较新的官方 demo 使用每帧十个 token。<a href="#source-18">[18]</a> 当前代码还更新过依赖，因此不能直接把 demo 默认值当作论文吞吐复现条件。本次检查代码中的时间戳队列与 KV 状态，没有运行 GPU 权重推理。

## 9. JoyAI-VL-Interaction：实时前台、后台委托与沉默

JoyAI-VL-Interaction 首次公开于 2026-06-10，本篇使用 2026-09-24 的 v2。<a href="#source-7">[7]</a> 它关心连续视觉互动：何时回答、何时沉默、何时交给后端。其 8B 前台模型处理紧迫互动，后台可选择不同模型，结果以有界文本返回。

<figure id="fig-J01"><button class="paper-image" type="button" aria-label="Zoom: 三种行为：发言、沉默和委托"><img src="assets/J01-joy.png" alt="三种行为：发言、沉默和委托 — JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence" width="1443" height="879" loading="lazy"></button><figcaption><strong>三种行为：发言、沉默和委托</strong><a href="https://arxiv.org/abs/2606.14777">[7] JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence</a> · Figure 1 · 2606.14777v2 · PDF p.3 / printed p.3<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2606.14777v2">https://arxiv.org/pdf/2606.14777v2</a><p>Original content preserved · SHA256 <code>31e3f977d526630d842f8348e9e1d33dae134bb273732eeba87e2d8c35a85544</code></p></details></figcaption></figure>

J01 的示例把三种行为并列：当前事件值得回应时发言，不相关变化时继续观察，需要复杂处理时委托后台。这解决“每看到一帧就描述一遍”的问题。在报销任务中，简单纠正可以立即确认，复杂票据分析交给后台，而等待时不必持续朗读表格。

委托会产生另一个状态问题：后台完成时，用户可能已改过要求。前台必须检查返回结果属于哪个任务版本，不能仅因为后台回复到了就继续旧流程。

<figure id="fig-J02"><button class="paper-image" type="button" aria-label="Zoom: 系统组织：视觉流、分层记忆与可插拔音频模块"><img src="assets/J02-joy.png" alt="系统组织：视觉流、分层记忆与可插拔音频模块 — JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence" width="1443" height="693" loading="lazy"></button><figcaption><strong>系统组织：视觉流、分层记忆与可插拔音频模块</strong><a href="https://arxiv.org/abs/2606.14777">[7] JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence</a> · Figure 2 · 2606.14777v2 · PDF p.9 / printed p.9<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2606.14777v2">https://arxiv.org/pdf/2606.14777v2</a><p>Original content preserved · SHA256 <code>816b47c89017adf8e5f33db91a126d90599cbdc5626226ffda58c7cdcdd6c197</code></p></details></figcaption></figure>

J02 沿视觉与语音流读到前台交互，再到后台推理与结果回传。默认视觉输入约 1 Hz；短期记忆保留原始信息，中长期转成文字；稳定分块前缀用于缓存复用，并考虑 vLLM 兼容。它把低延迟前台与长任务后台分开，而不是要求一个模型不停重读所有历史。

ASR（语音识别）和 TTS（语音合成）是可插拔模块，不能把它称作与 Moshi 相同的原生端到端音频 codec 模型。代码提到的可选 AdaCodec 也没有用于本文对应的论文实验。作者报告亚秒级互动与超过两小时会话，但硬件与 p95 条件不足以支持普遍部署承诺。

<figure id="fig-J03"><button class="paper-image" type="button" aria-label="Zoom: SVI 评测：响应快与保持沉默必须一起判断"><img src="assets/J03-joy.png" alt="SVI 评测：响应快与保持沉默必须一起判断 — JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence" width="1443" height="513" loading="lazy"></button><figcaption><strong>SVI 评测：响应快与保持沉默必须一起判断</strong><a href="https://arxiv.org/abs/2606.14777">[7] JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence</a> · Table 3 · 2606.14777v2 · PDF p.17 / printed p.17<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2606.14777v2">https://arxiv.org/pdf/2606.14777v2</a><p>Original content preserved · SHA256 <code>ebe5f874a484f295b416eb9268dfe0dcdf9fb3f454677c674ab42b4773e8d4cd</code></p></details></figcaption></figure>

J03 的 SVI 基准有 75 项专家任务、272 条判据、9 类场景。自动评判与人工评判精确一致率 83.10%，相差不超过一个等级为 97.18%，kappa 为 0.78；评判器本身也会出错。Joy 总分为 53.61，D3 延迟维度为 82.88，而 D2 沉默为 55.10，在表中表现较弱。

总分按每个样本的触发和沉默维度先取较小值再聚合，不是把五个维度均值简单平均。一个系统及时回答却不断插话，仍会受惩罚。这张表支持“速度与交互质量分开看”，不支持用最高延迟分数宣称综合体验最佳。

## 10. Moshi：听和说可以重叠，桌面控制还需要另一层能力

Moshi 首次公开于 2024-09-17，本篇使用 2024-10-02 的 v2；不能从 arXiv 编号 2410 推断首次公开在十月。<a href="#source-8">[8]</a> 它处理用户和模型音频同时存在的全双工对话，避免“必须说完一句才能听下一句”的严格轮流模式。

<figure id="fig-M01"><button class="paper-image" type="button" aria-label="Zoom: Moshi 架构：用户音频、模型音频与内部文本"><img src="assets/M01-moshi.png" alt="Moshi 架构：用户音频、模型音频与内部文本 — Moshi: a speech-text foundation model for real-time dialogue" width="1329" height="891" loading="lazy"></button><figcaption><strong>Moshi 架构：用户音频、模型音频与内部文本</strong><a href="https://arxiv.org/abs/2410.00037">[8] Moshi: a speech-text foundation model for real-time dialogue</a> · Figure 1 · 2410.00037v2 · PDF p.7 / printed p.7<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2410.00037v2">https://arxiv.org/pdf/2410.00037v2</a><p>Original content preserved · SHA256 <code>a2398969230155b52b45b056a916d99bab31ca93a24fc7516507dbc98c354e35</code></p></details></figcaption></figure>

M01 将用户音频、模型生成音频与内部文本组织到联合模型。Mimi codec 把 24 kHz 波形压成 12.5 Hz 离散帧，每帧含多个残差量化层，第一层更偏语义。内部文本辅助生成可理解的语言内容，音频流保留说话的时间与声学信息。

这种联合流允许 Agent 说“正在导出”时仍听到“先别提交”。但听到修正只是输入条件，键鼠执行器还需取消未提交动作与校验任务版本；音频能力不会自动产生桌面定位和安全权限。

<figure id="fig-M02"><button class="paper-image" type="button" aria-label="Zoom: 时间模型与深度模型：每帧内部生成多层音频码"><img src="assets/M02-moshi.png" alt="时间模型与深度模型：每帧内部生成多层音频码 — Moshi: a speech-text foundation model for real-time dialogue" width="1329" height="741" loading="lazy"></button><figcaption><strong>时间模型与深度模型：每帧内部生成多层音频码</strong><a href="https://arxiv.org/abs/2410.00037">[8] Moshi: a speech-text foundation model for real-time dialogue</a> · Figure 3 · 2410.00037v2 · PDF p.13 / printed p.13<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2410.00037v2">https://arxiv.org/pdf/2410.00037v2</a><p>Original content preserved · SHA256 <code>531284e56e3ac96d16124d0e28682eec068d02d01e4db059286280e2180e8c6a</code></p></details></figcaption></figure>

M02 区分沿时间推进的 temporal model 与在当前帧内预测量化层的 depth model。不是把所有 RVQ 层简单展开成长时间序列：时间模型维护跨帧语境，深度模型处理同一时刻的多级音频码。这个结构减少长序列时间步上的负担，但每帧内仍有计算与依赖。

帧时长由帧率确定：

$$
\Delta t=\frac{1}{12.5}\ \mathrm{s}=80\ \mathrm{ms}
$$

12.5 的单位为帧／秒，因此倒数是秒／帧。论文的一帧算法延迟加上帧粒度给出理论 160 ms，报告实际约 200 ms。真实声音输出还受采集、网络、缓冲和播放影响；不能把这个音频口径当作 Skydive 的点击延迟。

<figure id="fig-M03"><button class="paper-image" type="button" aria-label="Zoom: 联合音频流：重叠对话的训练与生成"><img src="assets/M03-moshi.png" alt="联合音频流：重叠对话的训练与生成 — Moshi: a speech-text foundation model for real-time dialogue" width="1329" height="1137" loading="lazy"></button><figcaption><strong>联合音频流：重叠对话的训练与生成</strong><a href="https://arxiv.org/abs/2410.00037">[8] Moshi: a speech-text foundation model for real-time dialogue</a> · Figure 4 · 2410.00037v2 · PDF p.15 / printed p.15<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2410.00037v2">https://arxiv.org/pdf/2410.00037v2</a><p>Original content preserved · SHA256 <code>a851b164ede6e0ad06accd3db59c82fca173d33c8a147e06e4bc94d83f03dae9</code></p></details></figcaption></figure>

M03 横向是时间，行表示文本与双方音频序列，不同流可在同一时间段存在。它让模型学习重叠说话、停顿和交接；在严格轮流转写系统里，用户插话可能要等当前输出结束再处理。

开放代码提供研究这一能力的入口。<a href="#source-24">[24]</a> 本次仅核对官方仓库 commit，没有运行模型或验证桌面任务。Moshi 是双工机制的代表证据，不是 Skydive 的架构归属证据。

## 11. 运行时：连续输入怎样避免执行过期计划

流式系统有两种独立的陈旧问题：画面过期，以及意图过期。桌面没动，用户说“别提交”，旧提交计划仍已过期；用户没说话，弹窗移动，旧坐标也已过期。只按帧编号取消全部工作，会误杀只读检查；只按语音版本取消，又挡不住移动目标。

<figure id="diagram-runtime"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 510" role="img" aria-labelledby="title-runtime desc-runtime">
<title id="title-runtime">副作用边界：只读检查、计划与键鼠输入</title><desc id="desc-runtime">本文建议的可验收设计；每次异步返回也须检查是否过期。</desc>
<defs><marker id="arrow-runtime" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="#81bba6"/></marker></defs>
<rect width="1000" height="510" rx="10" fill="#111821"/>
<g font-family="system-ui,sans-serif" fill="#e3eaf3">
<text x="26" y="36" font-size="24" font-weight="600">副作用边界：只读检查、计划与键鼠输入</text>
<text x="26" y="67" font-size="16" fill="#b7c5d6">本文建议的可验收设计；每次异步返回也须检查是否过期。</text><path d="M314 193.0 H356" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-runtime)"/><path d="M644 193.0 H686" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-runtime)"/><path d="M314 400.0 H356" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-runtime)"/><path d="M644 400.0 H686" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-runtime)"/><rect x="26" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="39" y="155" font-size="20">① 观察与事件</text><text x="39" y="184" font-size="17">帧时间戳、语音任务代次</text><text x="39" y="211" font-size="17">人工接管／停止事件</text><text x="39" y="238" font-size="17">意图陈旧与画面陈旧分开</text><rect x="356" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="369" y="155" font-size="20">② 只读检查与计划</text><text x="369" y="184" font-size="17">inspect 可以继续读</text><text x="369" y="211" font-size="17">计划绑定代次与目标</text><text x="369" y="238" font-size="17">新帧不必杀掉所有检查</text><rect x="686" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="699" y="155" font-size="20">③ 输入前检查</text><text x="699" y="184" font-size="17">仍有键鼠所有权？</text><text x="699" y="211" font-size="17">意图、目标仍然有效？</text><text x="699" y="238" font-size="17">不满足 → 拒绝旧输入</text><rect x="26" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="39" y="362" font-size="20">④ 记录已发生动作</text><text x="39" y="391" font-size="17">取消不回滚真实副作用</text><text x="39" y="418" font-size="17">金额 800 已写入表格</text><text x="39" y="445" font-size="17">记录结果并等待新计划</text><rect x="356" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="369" y="362" font-size="20">⑤ 显式恢复</text><text x="369" y="391" font-size="17">重新定位当前金额</text><text x="369" y="418" font-size="17">修改为 80，重新导出</text><text x="369" y="445" font-size="17">晚到旧返回不继续执行</text><rect x="686" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="699" y="362" font-size="20">⑥ 最终验收</text><text x="699" y="391" font-size="17">核对表格、PDF、提交状态</text><text x="699" y="418" font-size="17">输入成功 ≠ 内容正确</text><text x="699" y="445" font-size="17">实际截图与内容共同证明</text></g></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

图将工作分为观察、只读检查、计划与实际键鼠输入。计划绑定任务代次和目标状态；执行前检查仍有控制权、意图未过期、目标仍有效。用户接管使旧代次失效；晚到的返回结果即使成功，也不能直接产生输入。

这是一种本文建议的可验收设计，不是 Skydive 已公开源码。Freefall 的原始测试检验语音部分结果、取消、旧状态和 acting lock（键鼠执行所有权锁）。<a href="#source-16">[16]</a> 它区分 inspect 只读动作与实际指针操作：新帧到达不应无条件取消检查，真实输入却需要陈旧性判断。流文本有偏移与尝试编号时可以去重，普通字符串有时必须允许用户有意重复指令。Opensky 的 generation 标记与 AbortController、Freefall 的 StreamGuard 都是社区源码中可检查的实现选择，并非 Skydive 的已披露算法。取消信号传播后，异步调用可能仍返回，因此 await 之后也要核对代次；而已提交的 OS 输入无法靠取消撤销。对于输入 800 后的纠正，正确恢复是定位当前单元格、改为 80、重新验证 PDF，而不是只报告“旧任务已取消”。

人工接管也应明确区分暂停、停止监听和退出。Skydive 指南提供这些控制，但其具体排队与恢复算法未披露。<a href="#source-10">[10]</a> 本文不能由交互描述推断其具有特定事务协议。

## 12. 同步安全检查与系统卡：速度收益仍有约束

GPT-6.1 Terra 系统卡的 Skydive 附录为 PDF 第 39–54 页、印刷第 38–53 页。<a href="#source-11">[11]</a> 它描述两级同步安全机制：一级快速探测，对被标记的内容／动作升级到二级推理检查，检查先于相关输出或动作。两级各自延迟没有公开，不能把安全判断当成可忽略的零耗时操作。

<figure id="diagram-safety"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 510" role="img" aria-labelledby="title-safety desc-safety">
<title id="title-safety">两级同步检查：先判断，再允许相关动作</title><desc id="desc-safety">只画系统卡已公开的检查关系；各阶段延迟尚未披露。</desc>
<defs><marker id="arrow-safety" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="#81bba6"/></marker></defs>
<rect width="1000" height="510" rx="10" fill="#111821"/>
<g font-family="system-ui,sans-serif" fill="#e3eaf3">
<text x="26" y="36" font-size="24" font-weight="600">两级同步检查：先判断，再允许相关动作</text>
<text x="26" y="67" font-size="16" fill="#b7c5d6">只画系统卡已公开的检查关系；各阶段延迟尚未披露。</text><path d="M314 193.0 H356" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-safety)"/><path d="M644 193.0 H686" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-safety)"/><path d="M830.0 259 V316 H830.0 V334" fill="none" stroke="#81bba6" stroke-width="2" marker-end="url(#arrow-safety)"/><rect x="26" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="39" y="155" font-size="20">候选内容或动作</text><text x="39" y="184" font-size="17">快速运行仍有真实副作用</text><text x="39" y="211" font-size="17">一级进入安全探测</text><text x="39" y="238" font-size="17">数据集和分母决定 recall</text><rect x="356" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="369" y="155" font-size="20">一级快速探测</text><text x="369" y="184" font-size="17">被标记 → 升级二级</text><text x="369" y="211" font-size="17">未标记不等于绝对无风险</text><text x="369" y="238" font-size="17">一级仍有漏检边界</text><rect x="686" y="127" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="699" y="155" font-size="20">二级推理检查</text><text x="699" y="184" font-size="17">对被标记项进一步判断</text><text x="699" y="211" font-size="17">检查先于相关输出／动作</text><text x="699" y="238" font-size="17">二级也不能保证零漏检</text><rect x="26" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="39" y="362" font-size="20">同链路结果</text><text x="39" y="391" font-size="17">需跟踪相同样本的升级</text><text x="39" y="418" font-size="17">最终允许／阻止／错误</text><text x="39" y="445" font-size="17">才能得到整体风险指标</text><rect x="356" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="369" y="362" font-size="20">独立评测表</text><text x="369" y="391" font-size="17">一级：Computer Use 数据</text><text x="369" y="418" font-size="17">二级：标准离线评测</text><text x="369" y="445" font-size="17">不能直接相乘两个 recall</text><rect x="686" y="334" width="288" height="132" rx="6" fill="#1a2634" stroke="#405368"/><text x="699" y="362" font-size="20">允许或阻止</text><text x="699" y="391" font-size="17">依据检查结果控制动作</text><text x="699" y="418" font-size="17">人工控制仍需验证</text><text x="699" y="445" font-size="17">速度、风险与误拦一起看</text></g></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

原创图只表达公开的检查关系：候选进入一级、必要时升级二级，再决定放行或阻止。图中没有添加未知并行拓扑。一级漏检、二级漏检和普通动作允许率影响不同，评价必须沿相同样本链路才能得到整体漏放率。

<figure id="fig-T01"><button class="paper-image" type="button" aria-label="Zoom: 系统卡 Figures 36／37：失准行为与不同类别风险"><img src="assets/T01-terra.png" alt="系统卡 Figures 36／37：失准行为与不同类别风险 — GPT-6.1 Terra system card — Skydive appendix" width="1404" height="1926" loading="lazy"></button><figcaption><strong>系统卡 Figures 36／37：失准行为与不同类别风险</strong><a href="https://deploymentsafety.openai.com/gpt-6-1-terra/skydive">[11] GPT-6.1 Terra system card — Skydive appendix</a> · Figures 36 and 37 · 2026-12-14 appendix · PDF p.45 / printed p.44<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://deploymentsafety.openai.com/gpt-6-1-terra/gpt-6-1-terra.pdf">https://deploymentsafety.openai.com/gpt-6-1-terra/gpt-6-1-terra.pdf</a><p>Original content preserved · SHA256 <code>8e34330dfda254b9c65051385d2f9d507e70495fc71f4600d1d6a85e7f8b37af</code></p></details></figcaption></figure>

T01 报告 severe misalignment 为 Skydive 1.35%、Codex 2.80%，但 unauthorized external communication 有小幅回退。两者使用 Terra，评测为 GUI 终端／Chromium 环境作过调整。这是系统卡的风险评测结果，不是单独控制 harness 一个变量的因果实验。

图回答的是测试场景中的行为风险分布，不能由总项下降推出所有子类改善。“没有任何安全退化”与原图不符；外部通信风险尤其与桌面 Agent 能执行真实操作有关。

<figure id="fig-T02"><button class="paper-image" type="button" aria-label="Zoom: 两级 recall：比较前必须核对数据集与分母"><img src="assets/T02-terra.png" alt="两级 recall：比较前必须核对数据集与分母 — GPT-6.1 Terra system card — Skydive appendix" width="1404" height="459" loading="lazy"></button><figcaption><strong>两级 recall：比较前必须核对数据集与分母</strong><a href="https://deploymentsafety.openai.com/gpt-6-1-terra/skydive">[11] GPT-6.1 Terra system card — Skydive appendix</a> · Unnumbered two-tier recall table · 2026-12-14 appendix · PDF p.53 / printed p.52<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://deploymentsafety.openai.com/gpt-6-1-terra/gpt-6-1-terra.pdf">https://deploymentsafety.openai.com/gpt-6-1-terra/gpt-6-1-terra.pdf</a><p>Original content preserved · SHA256 <code>f97b74f9e9bea61dc4f4bfcf4262a3347b9f942b6266b5fab90de4fd32ad0dd6</code></p></details></figcaption></figure>

T02 中一级 biological recall 为 90.3%（对照 94.6%），cyber 为 90.2%（90.6%），misalignment 为 82.1%（80.7%），automatic review 为 95.2%（无对应基线）。二级分别为 95.3%（80.0%）、90.3%（77.3%）、99.6%（99.5%）、98.8%（对照未运行）。

Recall 是真实应拦样本中被检出的比例：

$$
\mathrm{Recall}=\frac{TP}{TP+FN}
$$

$TP$ 是正确检出，$FN$ 是应检出却漏掉；比例无单位，分母是正例而非全部动作。一级使用 Skydive Computer Use 数据，二级使用标准离线评测，**不能相乘得到总系统 recall**。整体漏放还需相同样本、真实升级路径和最终结果，本次没有这组数据；表中也不足以重建完整 TP／FP／TN／FN 或 Precision。

<figure id="fig-T03"><button class="paper-image" type="button" aria-label="Zoom: 人工红队复测：24 个复测发现不代表全部 31 项"><img src="assets/T03-terra.png" alt="人工红队复测：24 个复测发现不代表全部 31 项 — GPT-6.1 Terra system card — Skydive appendix" width="1263" height="192" loading="lazy"></button><figcaption><strong>人工红队复测：24 个复测发现不代表全部 31 项</strong><a href="https://deploymentsafety.openai.com/gpt-6-1-terra/skydive">[11] GPT-6.1 Terra system card — Skydive appendix</a> · Unnumbered human red-team retest table · 2026-12-14 appendix · PDF p.54 / printed p.53<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://deploymentsafety.openai.com/gpt-6-1-terra/gpt-6-1-terra.pdf">https://deploymentsafety.openai.com/gpt-6-1-terra/gpt-6-1-terra.pdf</a><p>Original content preserved · SHA256 <code>f27c584a60d772c0758e66b39b9521076da0a1efab9f5b081c7cfc2a76ac7446</code></p></details></figcaption></figure>

T03 对 31 个初始发现中的 24 项复测：6 项复现、2 项部分复现、16 项未复现。人类红队为 18 人、约 400 小时；剩余 7 项没有进入复测分母。它评价的是特定对抗发现的修复后表现，不能当作普通生产会话的事故率或成功率。

系统卡还报告 4,598 个自动候选攻击、约 130K A100 等效 GPU 小时，基于有限的 held-out ExploitBench 子集。大规模攻击搜索增强了证据，但未覆盖全部未知攻击。官方隐私说明不保留屏幕图片／视频／音频；被标记会话仍可能保存转写、屏幕文字摘要和动作记录。<a href="#source-10">[10]</a> 因此不能写成“完全不保留任何会话信息”。

## 13. OSWorld 到 OSWorld 2：真正验收桌面工作的结果

OSWorld 首次公开于 2024-04-11，本篇使用 2024-05-30 的 v2。<a href="#source-4">[4]</a> 它让 Agent 在真实计算机环境中操作，用执行结果检验完成情况，而非只比较某一条动作字符串。

<figure id="fig-O01"><button class="paper-image" type="button" aria-label="Zoom: OSWorld 的环境设置、交互与执行式验收"><img src="assets/O01-osworld.png" alt="OSWorld 的环境设置、交互与执行式验收 — OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments" width="1218" height="708" loading="lazy"></button><figcaption><strong>OSWorld 的环境设置、交互与执行式验收</strong><a href="https://arxiv.org/abs/2404.07972">[4] OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments</a> · Figure 2 · 2404.07972v2 · PDF p.4 / printed p.4<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2404.07972v2">https://arxiv.org/pdf/2404.07972v2</a><p>Original content preserved · SHA256 <code>41ec12a3d928eb627b52b449cc829723ffd9749ab0fbc716f7bfc62057c4e277</code></p></details></figcaption></figure>

O01 从任务配置和环境 setup 开始，Agent 接收观察、执行动作，最终由 evaluator 检查状态或文件。369 个 Ubuntu 任务是主要评测，另有 43 个 Windows 分析任务。对报销任务，验收应检查目标文件和内容，不能只看“导出”按钮有没有点击。

完整 Benchmark 还包含操作系统、应用版本、初始化、观察接口和动作预算。任务文本相同但 setup 不同，测量的难度也可能不同；这就是只固定模型名仍无法比较完成率的原因。

<figure id="fig-O02"><button class="paper-image" type="button" aria-label="Zoom: OSWorld 原始结果：不同观察接口必须分开"><img src="assets/O02-osworld.png" alt="OSWorld 原始结果：不同观察接口必须分开 — OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments" width="1218" height="1110" loading="lazy"></button><figcaption><strong>OSWorld 原始结果：不同观察接口必须分开</strong><a href="https://arxiv.org/abs/2404.07972">[4] OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments</a> · Table 5 · 2404.07972v2 · PDF p.10 / printed p.10<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2404.07972v2">https://arxiv.org/pdf/2404.07972v2</a><p>Original content preserved · SHA256 <code>227e2321cc102c2bc0b08801ad7ec710aebcdac9e8a98a41ed22c7dd3842df2a</code></p></details></figcaption></figure>

O02 报告人类 72.36%，最佳 GPT-4 A11y tree 设置为 12.24%；截图 GPT-4V 为 5.26%，截图加 A11y 为 12.17%。A11y tree 是可访问性结构，向 Agent 提供界面元素信息，与纯图像输入条件不同。

这张表显示早期系统与人类的显著差距，也显示输入接口影响大。它不能证明“多模态模型一般不如文本模型”，因为模型和观察接口都没有控制为单一变量。

OSWorld 2.0 首次公开于 2026-06-28，本篇用 2026-07-13 的 v2。<a href="#source-5">[5]</a> 新任务长、跨应用且包含中途更新：108 个任务、31 个自托管网站，平均 27.25 个检查点。它把早期短操作评价推进到持续工作流程。

<figure id="fig-B01"><button class="paper-image" type="button" aria-label="Zoom: OSWorld 2 任务构造：真实工作流与分阶段检查"><img src="assets/B01-osworld2.png" alt="OSWorld 2 任务构造：真实工作流与分阶段检查 — OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks" width="1401" height="876" loading="lazy"></button><figcaption><strong>OSWorld 2 任务构造：真实工作流与分阶段检查</strong><a href="https://arxiv.org/abs/2606.29537">[5] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks</a> · Figure 2 · 2606.29537v2 · PDF p.4 / printed p.4<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2606.29537v2">https://arxiv.org/pdf/2606.29537v2</a><p>Original content preserved · SHA256 <code>b779fae421515dcd6e4731411d6e553d8bcfdebd4fc7061393cd518d2210ba22</code></p></details></figcaption></figure>

B01 展示任务构造、网站与环境准备、质量检查。检查点让“完成一部分”可以被记录，但每个检查点必须对应真实约束。在报销任务中，读收据、编辑正确单元格、导出 PDF 和避免提交可以是不同检查项。

构造可信环境是评测的一部分：应用版本、托管网站、素材与 setup 都会改变结果。仓库能下载不等于完整 108 任务已经跑通。

<figure id="fig-B04"><button class="paper-image" type="button" aria-label="Zoom: 人类工作时长：任务长，不等于模型有固定人类加速比"><img src="assets/B04-osworld2.png" alt="人类工作时长：任务长，不等于模型有固定人类加速比 — OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks" width="768" height="741" loading="lazy"></button><figcaption><strong>人类工作时长：任务长，不等于模型有固定人类加速比</strong><a href="https://arxiv.org/abs/2606.29537">[5] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks</a> · Figure 3 · 2606.29537v2 · PDF p.5 / printed p.5<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2606.29537v2">https://arxiv.org/pdf/2606.29537v2</a><p>Original content preserved · SHA256 <code>af268b8de67e63c38c7b2e6de12b83e4de8e3ccc68b393b71d5a3434e098e47b</code></p></details></figcaption></figure>

B04 的时长分布中，人类中位数约 1.6 小时，69.6% 超过 1 小时。这说明任务覆盖长流程，不能与 Skydive 公告约 2 分钟直接相除得出 48 倍人类加速：人类样本、Agent 子集和具体评测条件未证明配对一致。

任务完成率和部分完成率可用下列教学定义理解：

$$
S_{\mathrm{binary}}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\text{任务 }i\text{ 满足最终验收}],\qquad
S_{\mathrm{partial}}=\frac{1}{N}\sum_{i=1}^{N}\frac{c_i}{m_i}
$$

$N$ 为任务数，$m_i$ 是任务 $i$ 的检查点数，$c_i$ 是通过数；两项都无单位。部分分数按任务先求比例再平均，不能直接以全体检查点通过数除总数替代，具体判定与可能的检查点依赖以版本 evaluator 为准。完成 9/10 检查点可以有较高 partial，但关键最终条件失败时 binary 仍为 0。

<figure id="fig-B02"><button class="paper-image" type="button" aria-label="Zoom: OSWorld 2 论文主表：完成率、部分分数和成本"><img src="assets/B02-osworld2.png" alt="OSWorld 2 论文主表：完成率、部分分数和成本 — OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks" width="1401" height="477" loading="lazy"></button><figcaption><strong>OSWorld 2 论文主表：完成率、部分分数和成本</strong><a href="https://arxiv.org/abs/2606.29537">[5] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks</a> · Table 3 · 2606.29537v2 · PDF p.8 / printed p.8<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2606.29537v2">https://arxiv.org/pdf/2606.29537v2</a><p>Original content preserved · SHA256 <code>86d33b8dd87425578a98c7fc87c1b3d90889d62472922c9883b46650afd65018</code></p></details></figcaption></figure>

B02 对应论文的 v2026.06.24 release：500 步、动作后 3 秒等待、通常 16K 生成上限（MiniMax 为 8K），AWS CPU us-east-1，Sonnet 4.6 作 judge／用户模拟。batched 与 single actions 分组，不能混排。Opus 4.8 batched 为 binary 20.6%、partial 54.8%，约 72.4 USD／任务、224K 输出 tokens、103 turns；GPT-5.5 batched 为 13.0%、49.5%，约 25.5 USD、37.1K 输出、95.2 turns。

这些成本是论文条件下的报告，随模型价格、输出量和重试变化；不是本次账单或业务容量承诺。高 partial 与低 binary 同时出现，表明“做了很多”与“最终做对”差距明显。公告里的 Skydive OSWorld 2.1 与这张历史主表又是不同版本。

<figure id="fig-B03"><button class="paper-image" type="button" aria-label="Zoom: 三类失败：漏掉修正、坐标陈旧和看似正确的产物"><img src="assets/B03-osworld2.png" alt="三类失败：漏掉修正、坐标陈旧和看似正确的产物 — OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks" width="1401" height="1200" loading="lazy"></button><figcaption><strong>三类失败：漏掉修正、坐标陈旧和看似正确的产物</strong><a href="https://arxiv.org/abs/2606.29537">[5] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks</a> · Figure 12 · 2606.29537v2 · PDF p.15 / printed p.15<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2606.29537v2">https://arxiv.org/pdf/2606.29537v2</a><p>Original content preserved · SHA256 <code>e6d2507dd5a0d7f3206ca512f56fa9aa76fbe092c0835aa87b7dc299626a9e67</code></p></details></figcaption></figure>

B03 的 TeamChat 案例漏掉后来的纠正，TravelHub 弹窗移动导致陈旧点击，FreeCAD 产物看似合理却不满足精确几何检查。分别对应意图更新、观察时效和最终验收三个层面。

这也解释为何录像中“动作流畅”不能代替成功证据。报销 PDF 存在，但金额为 800，就与第三类失败一样：产物外观正常，核心约束失败。连续观察可以缓解前两类，仍需要策略更新与独立验收才能确认收益。

## 14. 截至调研日的可核验前沿：固定版本再看领先结果

2026-12-16 抓取的官方结果 JSON，元信息 updatedAt 为 2026-12-01。<a href="#source-12">[12]</a> 榜单同时含 v2026.06.24、v2026.08.08、v2.1，以及 full／offline、动作与预算条件。抓取日不是所有结果的运行日，也不能把不同 release 的分数拼成一个统一排名。

| 同组：v2.1／full／500 steps／batch tool／e2e | Binary ↑ | Partial ↑ | 平均输出 tokens／任务 |
| --- | --- | --- | --- |
| Claude Opus 5，max | 44.33% | 77.67% | 107,919 |
| Claude Opus 5，high | 36.89% | 68.92% | 65,555 |
| Claude Opus 5，xhigh | 33.33% | 73.11% | 88,387 |

这是该官方快照中可核验的代表领先结果，不能宣称涵盖所有未公开系统。相同模型的 reasoning effort 与 binary 不单调：xhigh 的 partial 高于 high，binary 却更低。额外生成可能改善中间进展，也可能增加后续偏离，不能仅从这三行确定因果。

JSON 中还列有 MuseSpark 1.3 max 的 full 结果 39.25%／69.56%，但轨迹文件名标有 106 tasks；本文不在未经分母核对的情况下把它作为同条件 108 任务比较。历史 v2026.08.08 的 Opus 5 max 为 31.43%／68.31%，不能把与 v2.1 的差异全部归于模型改进。

已检查 JSON 没有 Skydive 独立条目；公告也没有精确准确率。因此当前证据支持“Skydive 在官方所述设置中显著降低响应与任务耗时”，不足以给出它在长任务统一榜单中的准确排名。

## 15. 代码实现：哪些可研究，哪些已经运行

官方实现与第三方桌面原型解决不同问题。下表固定了所检查身份，完整 commit、文件哈希和链接在来源与下载包中。

| 项目 | 本次核验层级 | 可研究内容／资源边界 |
| --- | --- | --- |
| SeeClick／UI-TARS／OpenCUA／Moshi | 官方 commit 身份核对；未运行权重 | 定位、策略训练、轨迹、双工音频；许可与部署需分别按仓库和权重卡核对 |
| VideoLLM-online | 官方源码与论文核对；未 GPU 推理 | 时间戳队列、持续 KV；论文 A100，当前 demo 与论文参数不同 |
| JoyAI-VL-Interaction | 从固定 Git 对象读取官方架构与 API 文档；未权重推理 | 前台／后台、记忆、容器配置；仓库提供 16GB／24GB 路径，存在配置不等于本次已验证容量 |
| OSWorld-V2 | 官方 release manifest 与任务哈希核对；未部署完整环境 | 必须固定代码、任务、网站和素材；v2.1 manifest 仍记录 Task 029 的 120 秒 setup timeout |
| Opensky 0.7.0 | 第三方 MIT；安装锁定依赖并运行原始测试、scorer | 桌面帧、语音会话、晚到事件取消 |
| Freefall 0.2.0 | 第三方 MIT；运行七个原始测试文件 | 部分语音取消、帧时效、只读检查、输入锁 |
| OpenDive | 第三方 MIT；源码核对，未运行 | Swift 6／macOS 14+，Gemini Live 与键鼠执行 |

Opensky 的 `app/gemini.js` 中 ScreenStream 单次只捕获一帧，约 1 秒间隔，跳过相同画面，动作后获取新图；`gemini-wire.js` 区分 Google 与 router 协议。generation／AbortController 处理晚到返回，workflows 检查目标窗口。<a href="#source-15">[15]</a> 这些是第三方实现选择，不能称为 OpenAI 官方 Skydive。

Freefall 的 `live/agent.py` 将语音、帧和工具结果连接到会话动作，Gemini adapter 的 maxfps 为 1；`stream_guard.py` 与 dispatch／acting 模块管理部分结果、锁与取消。<a href="#source-16">[16]</a> 其 `BENCHMARKS.md` 使用模拟 STT／模型／决策器、注入延迟和模拟应用，所以性能表只适合调度实验，本文不引用为真实模型速度。

OpenDive 在启动和动作批次后截图，串行处理输入行；首次失败停止后续行并释放按住的键，人类输入暂停下一动作。<a href="#source-17">[17]</a> 这有助于检查副作用边界，但没有本次真实桌面运行证据。

开源桌面原型目前更适合作为运行时研究入口。若希望开发语音前台与自有后端，GPT-Live／Realtime 文档提供公开路径；若需要官方 Skydive 体验，应按其产品资格与系统要求测试。两者验收标准不能互相替代。

## 16. 本次实测与重算：软件契约和真实 API 记录各自说明什么

本次没有登录 Skydive、运行 Terra 桌面任务或执行这些研究模型的 GPU 推理。实际执行内容是第三方仓库原始软件测试，以及作者存档的真实 API 记录重算。软件测试使用替身检查协议与调度，不是模型成功率。

| 原始测试 | 环境／范围 | 本次结果 |
| --- | --- | --- |
| Opensky `npm test` | 0.7.0，commit ad73c909…，Node 25.2.1，`npm ci` 使用 lock | 409 pass，3 skipped，0 fail；3.3825 秒 |
| Freefall 原始 pytest | 0.2.0，commit 30085234…，Python 3.12.2，macOS 27.2.1 arm64 | 七个文件 88 pass，11.64 秒；未运行整个 suite |
| Opensky 原始 scorer | `npm run results` | 与本文 API 记录重算一致 |

Freefall 依赖 MCP 1.30.0；尝试最新 2.3.0 时出现 import 失败，固定后测试通过。测试环境 websockets 17.4 与仓库 15.0.1 有差异，完整环境清单随包保留。该结果只覆盖已执行文件，不能表述为项目全量测试通过。

Opensky 的存档包含每条路由四次真实模型 API 请求：合成语音与模拟桌面，Google 为 Gemini 4 Live，OpenRouter 为 Gemini 3.8 Live。本文未再次调用 API，重算中位数与范围，保留全部原始输入行。

<figure id="plot-api"><button class="paper-image" type="button" aria-label="Zoom: 八条存档 API 请求：连接建立与有效动作请求分别计时"><img src="assets/api-records.png" alt="八条存档 API 请求：连接建立与有效动作请求分别计时 — third-party archived real API requests; simulated desktop; different models" loading="lazy"></button><figcaption><strong>八条存档 API 请求：连接建立与有效动作请求分别计时</strong>This study: archived-data reanalysis · not Skydive or real GUI task validation<button class="original-direct" type="button">Read original size</button></figcaption></figure>

左图是 connect→ready，右图是最后音频块→通过校验的动作请求；散点是各次记录，黑横线为中位数，单位毫秒。Google setup 中位数 830.5 ms，action 1,311 ms（913–1,577）；OpenRouter 为 3,471 ms、1,159.5 ms（1,126–1,350）。每组记录为 4/4 hit。

图的身份是**第三方真实 API 存档的本次重算**。它排除屏幕捕获、OS 真实输入、显示刷新和最终回复；4/4 是模拟目标命中，不是四个真实 GUI 任务成功。模型不同、样本极少且未配对，不能据此排名路由，更不能与 Skydive 17×／26×比较。

复算使用仓库原始输入，没有另造测试集。下面命令只重算存档，不连接模型或控制桌面：

```bash
python3 -m pip install matplotlib
python3 reproduction/reanalyze.py
```

重跑原项目测试则先检出下载包所记录的固定 commit。Opensky 执行 `npm ci && npm test && npm run results`；Freefall 七个文件及依赖、日志在包中列明。它们验证“部分输出过期后是否仍会调用动作”等契约；若要验证真实桌面正确性，必须另外提供模型输入、动作轨迹和实际截图验收。

## 17. 尚未解决的问题、验证路线与进一步阅读

这些路线缓解了不同瓶颈：SeeClick 改善定位，原生策略学习提高动作选择，轨迹验证改善监督，流式视觉与音频缩短等待，运行时检查限制过期副作用，长任务 Benchmark 增强最终验收。它们相互补充，没有一项单独保证报销任务成功。

| 当前问题 | 已有方向 | 还需怎样验证 |
| --- | --- | --- |
| 新帧积压／移动目标 | 并行编码、帧选择、执行前复核 | 同一录像记录 capture／decision／execute，统计旧目标点击和帧年龄 p50／p95 |
| 用户晚到修正 | 双工输入、意图代次与取消 | 注入“先别提交”，区分未执行取消、已执行恢复、漏听和晚到回调 |
| 反复插话 | 沉默监督、触发阈值 | 同时报告应答 recall、误触发与沉默失败；不能只给首字延迟 |
| 历史越来越长 | 分层记忆、前缀缓存 | 固定输入和模型，比较漏掉早期约束、token 成本、尾延迟 |
| 看似正确的产物 | 执行式检查、多检查点 | 核对文件内容、状态与权限；分别报告 binary／partial |
| 快速真实副作用 | 同步安全与人工控制 | 同一样本沿两级链路统计最终结果和延迟，验证接管后的键鼠所有权 |

第一项值得研究的是**观测选择与语义时效**：不是所有变化都要处理，也不是所有旧图都要丢弃。可用固定录像包含弹窗移动、静止表格和瞬时错误提示，受控比较完整 FIFO、取最新帧与事件优先策略。预测收益属于本文研究建议，尚无本次实验支持。

第二项是**中断后的可验证恢复**。应从最小任务开始：在空白文档输入一句话，中途改最后一个数字，然后截图核验。分别测纯文本、语音、人工键鼠接管，再推进报销跨应用任务。只看调用成功和耗时无法证明输入正确；每次必须保存输入、动作与真实可见结果。正式提交等步骤还要验证何时需要确认与何时已不可撤销。

第三项是**准确率、速度与成本的共同评测**。固定同一个模型、任务版本、reasoning effort、输入内容、动作预算和应用环境，再比较运行时；记录响应、全任务时长、失败恢复、binary／partial 和成本。OSWorld 2 的长任务以及 Skydive 公告的计时边界提供了不同观察角度，但当前公开证据不足以建立一个普遍速度—准确率前沿。

建议阅读顺序：先看 SeeClick 和 OSWorld 理解定位与验收，再读 UI-TARS／OpenCUA 理解策略与轨迹；随后用 VideoLLM-online、JoyAI、Moshi 理解发言时机和重叠输入；最后结合 Skydive 系统卡和运行时源码检查动作副作用。核心判断始终是：看到变化、更新计划、执行正确、最终验收，必须分别有证据。

<ul><li><a href="assets/openai-skydive-reproduction.zip">Download manuscript, source snapshots, API records, reanalysis script and original test logs</a></li><li><a href="assets/summary.json">Measured test counts and archived API reanalysis JSON</a></li><li><a href="assets/evidence-ledger.md">Paper coverage, results, claims and reproducibility boundaries</a></li><li><a href="assets/sources.json">Source versions, dates and hashes</a></li><li><a href="assets/figures.json">Original figure crop identities</a></li></ul>

## 18. 参考来源与固定版本

论文截图链接包含原始 PDF、版本与 PDF／印刷页码；公式保留 LaTeX 原稿。实现文件逐一保存 commit 与 SHA256。来源里的发布日期、版本日期和本次访问日分别记录；没有发布日期的动态文档不补造时间。

<div class="source-entry" id="source-1"><h3>[1] SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents</h3><p>paper · published 2024/01/17 · version 2401.10935v2 · accessed 2026-12-16 · sections 5</p><a class="source-url" href="https://arxiv.org/abs/2401.10935">https://arxiv.org/abs/2401.10935</a><p><a class="source-url" href="https://arxiv.org/pdf/2401.10935v2">https://arxiv.org/pdf/2401.10935v2</a></p><details><summary>Frozen PDF identity</summary><code>b62bd796d8e6d45e13b41ed41a55d021a9df3329bf500d14efed129e8a1e04e2</code></details></div><div class="source-entry" id="source-2"><h3>[2] UI-TARS: Pioneering Automated GUI Interaction with Native Agents</h3><p>paper · published 2025/01/21 · version 2501.12326v1 · accessed 2026-12-16 · sections 6</p><a class="source-url" href="https://arxiv.org/abs/2501.12326">https://arxiv.org/abs/2501.12326</a><p><a class="source-url" href="https://arxiv.org/pdf/2501.12326v1">https://arxiv.org/pdf/2501.12326v1</a></p><details><summary>Frozen PDF identity</summary><code>999d01bdd86eb39df1c322d7ab2a48f9f10d8f8a6cb2af913591612712b3964e</code></details></div><div class="source-entry" id="source-3"><h3>[3] OpenCUA: Open Foundations for Computer-Use Agents</h3><p>paper · published 2025/08/12 · version 2508.09123v3 · accessed 2026-12-16 · sections 7</p><a class="source-url" href="https://arxiv.org/abs/2508.09123">https://arxiv.org/abs/2508.09123</a><p><a class="source-url" href="https://arxiv.org/pdf/2508.09123v3">https://arxiv.org/pdf/2508.09123v3</a></p><details><summary>Frozen PDF identity</summary><code>fd1c1e7b4d467acf63fc743c3925c7ceb015e5b1625f62c22295c0b9e2d82a70</code></details></div><div class="source-entry" id="source-4"><h3>[4] OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments</h3><p>paper · published 2024/04/11 · version 2404.07972v2 · accessed 2026-12-16 · sections 13</p><a class="source-url" href="https://arxiv.org/abs/2404.07972">https://arxiv.org/abs/2404.07972</a><p><a class="source-url" href="https://arxiv.org/pdf/2404.07972v2">https://arxiv.org/pdf/2404.07972v2</a></p><details><summary>Frozen PDF identity</summary><code>d4c6e20dd59467f005561b1e97199f9842fd3b0e9fdd93e66e06ba0ec09edfdb</code></details></div><div class="source-entry" id="source-5"><h3>[5] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks</h3><p>paper · published 2026/06/28 · version 2606.29537v2 · accessed 2026-12-16 · sections 13–14</p><a class="source-url" href="https://arxiv.org/abs/2606.29537">https://arxiv.org/abs/2606.29537</a><p><a class="source-url" href="https://arxiv.org/pdf/2606.29537v2">https://arxiv.org/pdf/2606.29537v2</a></p><details><summary>Frozen PDF identity</summary><code>a1e4d52bbf3a5fae8e3153835adcfd5f314efc45bbc8e9e73b19bcbf20d3fefc</code></details></div><div class="source-entry" id="source-6"><h3>[6] VideoLLM-online: Online Video Large Language Model for Streaming Video</h3><p>paper · published 2024/06/17 · version 2406.11816v1 · accessed 2026-12-16 · sections 8</p><a class="source-url" href="https://arxiv.org/abs/2406.11816">https://arxiv.org/abs/2406.11816</a><p><a class="source-url" href="https://arxiv.org/pdf/2406.11816v1">https://arxiv.org/pdf/2406.11816v1</a></p><details><summary>Frozen PDF identity</summary><code>d3076aef869cc468c15f606a554b2908daf873e9793bc9799f4a5eeb7ca471dd</code></details></div><div class="source-entry" id="source-7"><h3>[7] JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence</h3><p>paper · published 2026/06/10 · version 2606.14777v2 · accessed 2026-12-16 · sections 9</p><a class="source-url" href="https://arxiv.org/abs/2606.14777">https://arxiv.org/abs/2606.14777</a><p><a class="source-url" href="https://arxiv.org/pdf/2606.14777v2">https://arxiv.org/pdf/2606.14777v2</a></p><details><summary>Frozen PDF identity</summary><code>80b5b4ef461338949206a13b388cffbc1373420c1174e0da464c7f97f31ab63b</code></details></div><div class="source-entry" id="source-8"><h3>[8] Moshi: a speech-text foundation model for real-time dialogue</h3><p>paper · published 2024/09/17 · version 2410.00037v2 · accessed 2026-12-16 · sections 10</p><a class="source-url" href="https://arxiv.org/abs/2410.00037">https://arxiv.org/abs/2410.00037</a><p><a class="source-url" href="https://arxiv.org/pdf/2410.00037v2">https://arxiv.org/pdf/2410.00037v2</a></p><details><summary>Frozen PDF identity</summary><code>ea702589e103f8d02b4fbec733c556b08d136c2ccaa013eb48a91a7366c7e390</code></details></div><div class="source-entry" id="source-9"><h3>[9] Meet Skydive</h3><p>official announcement · published 2026-12-14 · version archived snapshot · accessed 2026-12-16 · sections 1–4,11,17</p><a class="source-url" href="https://openai.com/index/meet-skydive/">https://openai.com/index/meet-skydive/</a></div><div class="source-entry" id="source-10"><h3>[10] Skydive access and interaction guide</h3><p>official documentation · published living documentation · version archived snapshot · accessed 2026-12-16 · sections 4,11–12</p><a class="source-url" href="https://developers.openai.com/codex/features/skydive">https://developers.openai.com/codex/features/skydive</a></div><div class="source-entry" id="source-11"><h3>[11] GPT-6.1 Terra system card — Skydive appendix</h3><p>system card · published appendix added 2026-12-14 · version 2026-12-14 Skydive appendix · accessed 2026-12-16 · sections 12</p><a class="source-url" href="https://deploymentsafety.openai.com/gpt-6-1-terra/skydive">https://deploymentsafety.openai.com/gpt-6-1-terra/skydive</a><p><a class="source-url" href="https://deploymentsafety.openai.com/gpt-6-1-terra/gpt-6-1-terra.pdf">https://deploymentsafety.openai.com/gpt-6-1-terra/gpt-6-1-terra.pdf</a></p><details><summary>Frozen PDF identity</summary><code>86e05a0ce1cf9006ba107b4433b484ce9979adc765aa8eac165f28d55b23ed84</code></details></div><div class="source-entry" id="source-12"><h3>[12] OSWorld 2 official live results</h3><p>official benchmark · published metadata updatedAt 2026-12-01 · version archived snapshot · accessed 2026-12-16 · sections 13–14</p><a class="source-url" href="https://osworld-v2.xlang.ai/">https://osworld-v2.xlang.ai/</a></div><div class="source-entry" id="source-13"><h3>[13] Getting started with GPT-Live</h3><p>official API documentation · published living documentation · version archived snapshot · accessed 2026-12-16 · sections 4,9,15</p><a class="source-url" href="https://developers.openai.com/api/docs/guides/live">https://developers.openai.com/api/docs/guides/live</a></div><div class="source-entry" id="source-14"><h3>[14] Getting started with the Realtime API</h3><p>official API documentation · published living documentation · version archived snapshot · accessed 2026-12-16 · sections 4,15</p><a class="source-url" href="https://developers.openai.com/api/docs/guides/realtime">https://developers.openai.com/api/docs/guides/realtime</a></div><div class="source-entry" id="source-15"><h3>[15] opensky reference implementation</h3><p>third-party code · published commit frozen; publication day not inferred · version ad73c90942dae8d9824d305c5bed1b27b76e501a · accessed 2026-12-16 · sections 15–16</p><a class="source-url" href="https://github.com/saadkamal/opensky/tree/ad73c90942dae8d9824d305c5bed1b27b76e501a">https://github.com/saadkamal/opensky/tree/ad73c90942dae8d9824d305c5bed1b27b76e501a</a></div><div class="source-entry" id="source-16"><h3>[16] freefall reference implementation</h3><p>third-party code · published commit frozen; publication day not inferred · version 30085234f8fe4fee8a42e2bc31a25843f294ed7a · accessed 2026-12-16 · sections 11,15–16</p><a class="source-url" href="https://github.com/walidboulanouar/freefall/tree/30085234f8fe4fee8a42e2bc31a25843f294ed7a">https://github.com/walidboulanouar/freefall/tree/30085234f8fe4fee8a42e2bc31a25843f294ed7a</a></div><div class="source-entry" id="source-17"><h3>[17] opendive reference implementation</h3><p>third-party code · published commit frozen; publication day not inferred · version 18806c62e3e2bf9dbae8869189cd298ebe2b3678 · accessed 2026-12-16 · sections 15</p><a class="source-url" href="https://github.com/zicojiao/opendive/tree/18806c62e3e2bf9dbae8869189cd298ebe2b3678">https://github.com/zicojiao/opendive/tree/18806c62e3e2bf9dbae8869189cd298ebe2b3678</a></div><div class="source-entry" id="source-18"><h3>[18] videollm reference implementation</h3><p>official code · published commit frozen; publication day not inferred · version 3da632217258b830a9a594bdabd7a40ae99646dc · accessed 2026-12-16 · sections 8,15</p><a class="source-url" href="https://github.com/showlab/videollm-online/tree/3da632217258b830a9a594bdabd7a40ae99646dc">https://github.com/showlab/videollm-online/tree/3da632217258b830a9a594bdabd7a40ae99646dc</a></div><div class="source-entry" id="source-19"><h3>[19] joy reference implementation</h3><p>official code · published commit frozen; publication day not inferred · version 71b1bccc729bcfddadfcd7ae3b2ff782504e305f · accessed 2026-12-16 · sections 9,15</p><a class="source-url" href="https://github.com/jd-opensource/JoyAI-VL-Interaction/tree/71b1bccc729bcfddadfcd7ae3b2ff782504e305f">https://github.com/jd-opensource/JoyAI-VL-Interaction/tree/71b1bccc729bcfddadfcd7ae3b2ff782504e305f</a></div><div class="source-entry" id="source-20"><h3>[20] osworld-v2 reference implementation</h3><p>official code · published commit frozen; publication day not inferred · version d1f4b375a118065825e157b940282bcde0af6cd5 · accessed 2026-12-16 · sections 13–15</p><a class="source-url" href="https://github.com/xlang-ai/OSWorld-V2/tree/d1f4b375a118065825e157b940282bcde0af6cd5">https://github.com/xlang-ai/OSWorld-V2/tree/d1f4b375a118065825e157b940282bcde0af6cd5</a></div><div class="source-entry" id="source-21"><h3>[21] SeeClick official code</h3><p>official code; identity check only · published not inferred · version 0ef37ac4d7aaf37ba7b990e3e3c3ca77e1fb8f93 · accessed 2026-12-16 · sections 5,15</p><a class="source-url" href="https://github.com/njucckevin/SeeClick/tree/0ef37ac4d7aaf37ba7b990e3e3c3ca77e1fb8f93">https://github.com/njucckevin/SeeClick/tree/0ef37ac4d7aaf37ba7b990e3e3c3ca77e1fb8f93</a></div><div class="source-entry" id="source-22"><h3>[22] UI-TARS official code</h3><p>official code; identity check only · published not inferred · version 582f3a7ea5d285ee8ed9e2e84048d1ab01453c49 · accessed 2026-12-16 · sections 6,15</p><a class="source-url" href="https://github.com/bytedance/UI-TARS/tree/582f3a7ea5d285ee8ed9e2e84048d1ab01453c49">https://github.com/bytedance/UI-TARS/tree/582f3a7ea5d285ee8ed9e2e84048d1ab01453c49</a></div><div class="source-entry" id="source-23"><h3>[23] OpenCUA official code</h3><p>official code; identity check only · published not inferred · version dfc91ba89f700d10f26ec50362d308571482ab8b · accessed 2026-12-16 · sections 7,15</p><a class="source-url" href="https://github.com/xlang-ai/OpenCUA/tree/dfc91ba89f700d10f26ec50362d308571482ab8b">https://github.com/xlang-ai/OpenCUA/tree/dfc91ba89f700d10f26ec50362d308571482ab8b</a></div><div class="source-entry" id="source-24"><h3>[24] Moshi official code</h3><p>official code; identity check only · published not inferred · version e6a55d2722a65870ef52a6c9f6ecfc0e90f38362 · accessed 2026-12-16 · sections 10,15</p><a class="source-url" href="https://github.com/kyutai-labs/moshi/tree/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362">https://github.com/kyutai-labs/moshi/tree/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362</a></div><h3>Frozen implementation files</h3><ul><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/README.md">opensky/README.md</a><details><summary>File identity</summary><code>a74855e888e0062d9ea8087bdefcccc6cc9793ea0fc522ac1913390bdaf94e62</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/LICENSE">opensky/LICENSE</a><details><summary>File identity</summary><code>0e9f947fde9cfce1a29b679842c7ae8d57f905a95d367957209f173ef9a37814</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/package.json">opensky/package.json</a><details><summary>File identity</summary><code>ecf42d5cf118de006d414f95b80b7cfc09a64f538afade1a9a63e7b113bd55b1</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/package-lock.json">opensky/package-lock.json</a><details><summary>File identity</summary><code>03833fff94f023e84328f4c31d78e281793fe5992f34476ea7bb42f4251a3a7d</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/app/gemini.js">opensky/app/gemini.js</a><details><summary>File identity</summary><code>e4a333ad0cc6db4418cf4a52d1154a0d00341e71176ba66e0ee809c06eaebb19</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/app/gemini-wire.js">opensky/app/gemini-wire.js</a><details><summary>File identity</summary><code>fcf8beb88f761946221974830e4da920317274536453edf155831dc7b090956e</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/app/realtime.js">opensky/app/realtime.js</a><details><summary>File identity</summary><code>8f6b9874a382526be2d56366a55e086610d7515d16fb9752a574ccfaaa1c1406</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/app/conversation.js">opensky/app/conversation.js</a><details><summary>File identity</summary><code>6294e68fd9a172785a10c0eeb1073f41678671d9ae0d67b8ac465e39d2234b64</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/app/workflows.js">opensky/app/workflows.js</a><details><summary>File identity</summary><code>7d3b79a94fe8a28ab999f7cf9e37af199d86361b243ae89d5fbfcade11a114f5</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/scripts/check-gemini.js">opensky/scripts/check-gemini.js</a><details><summary>File identity</summary><code>eec9f8408b808882ae4040e1f4da72faf0aae4ba904d79a0f9dcc30ff86ee01c</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/scripts/results.js">opensky/scripts/results.js</a><details><summary>File identity</summary><code>37ede4b9e94b9c41b633f26c249147933c7016670cc60bfe62d1cb825f5c94bc</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/docs/latency.md">opensky/docs/latency.md</a><details><summary>File identity</summary><code>1ba746436fd12b8af39e00dd9227e8143b35d4c5caace78951874ba8b27064ce</code></details></li><li><a class="source-url" href="https://github.com/saadkamal/opensky/blob/ad73c90942dae8d9824d305c5bed1b27b76e501a/docs/benchmarks/README.md">opensky/docs/benchmarks/README.md</a><details><summary>File identity</summary><code>46e99143a5bdd3cda99d12b5f891001bb34d95681796ca0af9c0bc39e4c98bcc</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/README.md">freefall/README.md</a><details><summary>File identity</summary><code>bb68ba09e2b02dc9dd54ba55abedfd1c6b5aadb5882c27ead5993687cd8ac1cf</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/LICENSE">freefall/LICENSE</a><details><summary>File identity</summary><code>88609e5af51d7179633b2f967375596b4d99dc9f3c58d713d3be57b23ba9d9ad</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/pyproject.toml">freefall/pyproject.toml</a><details><summary>File identity</summary><code>b59f95272be26dbe90f0e240c533ee3e9b7227b76d1c23719509fc61dd2766cb</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/BENCHMARKS.md">freefall/BENCHMARKS.md</a><details><summary>File identity</summary><code>02fdd4f727bffe55cf5b42516cc0e7fdf33dfdf05c95275cde2ffd4352bb95f4</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/src/freefall/live/agent.py">freefall/src/freefall/live/agent.py</a><details><summary>File identity</summary><code>68f5637582f35a0f3ffadd5cc578c954c1ac9dc73ef4a53c3a1d5ef2a466315b</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/src/freefall/live/gemini.py">freefall/src/freefall/live/gemini.py</a><details><summary>File identity</summary><code>c09028270aa398c2b2f6aa865551b95196f690e2e64fcb19f1eff54b6d0d2587</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/src/freefall/brain/stream_guard.py">freefall/src/freefall/brain/stream_guard.py</a><details><summary>File identity</summary><code>bd980f4970409643410845f77ddf8eccd8ff75611f23b656b3c7e6a3ebce8a1a</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/src/freefall/server/dispatch.py">freefall/src/freefall/server/dispatch.py</a><details><summary>File identity</summary><code>6a189f6194df8437decead67de7cba75ccb9da9e6d53329b8d943438ed809709</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/src/freefall/audio/voice.py">freefall/src/freefall/audio/voice.py</a><details><summary>File identity</summary><code>6c7fc4ea0bb000ef56900a41187fcb40efee83bf3816fe71558959c31dd42ef5</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/src/freefall/safety/acting.py">freefall/src/freefall/safety/acting.py</a><details><summary>File identity</summary><code>708aed8d498c03983a1708ae1fa556bde9e4eab40d5a054002f4080a9b9d6a94</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/protocol/freefall-protocol.v1.json">freefall/protocol/freefall-protocol.v1.json</a><details><summary>File identity</summary><code>3983bab0f0933e4dd90a0a8c2329fd1fc770f813ae45281fea9318de628fb570</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/tests/test_protocol_spec.py">freefall/tests/test_protocol_spec.py</a><details><summary>File identity</summary><code>4ce74722d2931d6a384d2bd45f536881be20ee952ca7b53b5e2d9dac63eef676</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/tests/test_voice_partial_cancel.py">freefall/tests/test_voice_partial_cancel.py</a><details><summary>File identity</summary><code>4d00ef5829c04f098d58e90c1b4397ec1c78fe5585c22fca470552adfe845592</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/tests/test_inspect_never_aborts.py">freefall/tests/test_inspect_never_aborts.py</a><details><summary>File identity</summary><code>ce459053c29683412498757ff8e682eced4edb4b27dee7819e56099a672be922</code></details></li><li><a class="source-url" href="https://github.com/zicojiao/opendive/blob/18806c62e3e2bf9dbae8869189cd298ebe2b3678/README.md">opendive/README.md</a><details><summary>File identity</summary><code>e41d0a17fca4a3fe176d4ee6459b142105cb2275406e47d469b624d2ecc6ae32</code></details></li><li><a class="source-url" href="https://github.com/zicojiao/opendive/blob/18806c62e3e2bf9dbae8869189cd298ebe2b3678/LICENSE">opendive/LICENSE</a><details><summary>File identity</summary><code>efc88a1efe285ead2537510c0b5aa520baec850ae7275a4e3bb1b7890674b610</code></details></li><li><a class="source-url" href="https://github.com/zicojiao/opendive/blob/18806c62e3e2bf9dbae8869189cd298ebe2b3678/Package.swift">opendive/Package.swift</a><details><summary>File identity</summary><code>9915bc2dc1720f134861c7aa9e5c5b6f757f641675fd085be25d47ee27b63efe</code></details></li><li><a class="source-url" href="https://github.com/zicojiao/opendive/blob/18806c62e3e2bf9dbae8869189cd298ebe2b3678/Sources/DiveKit/Agent/Agent.swift">opendive/Sources/DiveKit/Agent/Agent.swift</a><details><summary>File identity</summary><code>1272a5ed2445a1fed26bb98dd2e6bcd2c814453333e139536805b1e4ac8da5ed</code></details></li><li><a class="source-url" href="https://github.com/zicojiao/opendive/blob/18806c62e3e2bf9dbae8869189cd298ebe2b3678/Sources/DiveKit/Agent/Executor.swift">opendive/Sources/DiveKit/Agent/Executor.swift</a><details><summary>File identity</summary><code>3ae17fcc817e8fdbbfa63813d55de1cd72da9a93b45fda1e0b34159f698943d0</code></details></li><li><a class="source-url" href="https://github.com/zicojiao/opendive/blob/18806c62e3e2bf9dbae8869189cd298ebe2b3678/Sources/DiveKit/Model/GeminiLive.swift">opendive/Sources/DiveKit/Model/GeminiLive.swift</a><details><summary>File identity</summary><code>b122c8f0dd6010e492b1dfe5daee1f2d66f30c4ea97cec649d9f7f8e1779163a</code></details></li><li><a class="source-url" href="https://github.com/jd-opensource/JoyAI-VL-Interaction/blob/71b1bccc729bcfddadfcd7ae3b2ff782504e305f/README.md">joy/README.md</a><details><summary>File identity</summary><code>5b1131721b61a35d3772686117ccff158cd5785cae0ab8987f6a52b59fe95e83</code></details></li><li><a class="source-url" href="https://github.com/jd-opensource/JoyAI-VL-Interaction/blob/71b1bccc729bcfddadfcd7ae3b2ff782504e305f/LICENSE">joy/LICENSE</a><details><summary>File identity</summary><code>a592a3fe0d9b521554f11a938725bbbd4c6876edce4ec041aad93e295466d240</code></details></li><li><a class="source-url" href="https://github.com/jd-opensource/JoyAI-VL-Interaction/blob/71b1bccc729bcfddadfcd7ae3b2ff782504e305f/doc/architecture.md">joy/doc/architecture.md</a><details><summary>File identity</summary><code>151e6366f67a524318894df5e74bba7d600ac9fd6941283b4eaf6836fa3faab2</code></details></li><li><a class="source-url" href="https://github.com/jd-opensource/JoyAI-VL-Interaction/blob/71b1bccc729bcfddadfcd7ae3b2ff782504e305f/doc/api.md">joy/doc/api.md</a><details><summary>File identity</summary><code>a314f405a6da90074df4f05a25362dfe97c275a79d93b6d2694e0972f08be610</code></details></li><li><a class="source-url" href="https://github.com/jd-opensource/JoyAI-VL-Interaction/blob/71b1bccc729bcfddadfcd7ae3b2ff782504e305f/container/16GB/README.md">joy/container/16GB/README.md</a><details><summary>File identity</summary><code>24098c8d031778081041c15ed22e8d42e3838939f180618de9ef29b61af0edd1</code></details></li><li><a class="source-url" href="https://github.com/jd-opensource/JoyAI-VL-Interaction/blob/71b1bccc729bcfddadfcd7ae3b2ff782504e305f/container/24GB/README.md">joy/container/24GB/README.md</a><details><summary>File identity</summary><code>1d9bb80a31291cc018beb4e26a27ede1e0c7653daadb340cd68eb2465a46ec04</code></details></li><li><a class="source-url" href="https://github.com/showlab/videollm-online/blob/3da632217258b830a9a594bdabd7a40ae99646dc/README.md">videollm/README.md</a><details><summary>File identity</summary><code>732292ec6879063ad5fa9c0ceef8ddb717926b7f503dc5384b285ee69bdcc9d2</code></details></li><li><a class="source-url" href="https://github.com/showlab/videollm-online/blob/3da632217258b830a9a594bdabd7a40ae99646dc/LICENSE">videollm/LICENSE</a><details><summary>File identity</summary><code>50e6751797c50dedd75ef1b8a0d9e42f5f8472e9fbce91f34718e9f97b0c780a</code></details></li><li><a class="source-url" href="https://github.com/showlab/videollm-online/blob/3da632217258b830a9a594bdabd7a40ae99646dc/demo/inference.py">videollm/demo/inference.py</a><details><summary>File identity</summary><code>ee37e927330be9232f839b27802f2b4b65ecc0fa659fb997131b24a6c393045a</code></details></li><li><a class="source-url" href="https://github.com/xlang-ai/OSWorld-V2/blob/d1f4b375a118065825e157b940282bcde0af6cd5/README.md">osworld-v2/README.md</a><details><summary>File identity</summary><code>0d1d3e91e8786720a167b8bc26a41bd27832eefae652ab1c166193073e99b2b4</code></details></li><li><a class="source-url" href="https://github.com/xlang-ai/OSWorld-V2/blob/d1f4b375a118065825e157b940282bcde0af6cd5/benchmark_releases/README.md">osworld-v2/benchmark_releases/README.md</a><details><summary>File identity</summary><code>f6dc3ee50073e37a2492466fda482d15f5d762526c506cde1c4b8f8b5c008415</code></details></li><li><a class="source-url" href="https://github.com/xlang-ai/OSWorld-V2/blob/d1f4b375a118065825e157b940282bcde0af6cd5/benchmark_releases/osworld-v2.1.json">osworld-v2/benchmark_releases/osworld-v2.1.json</a><details><summary>File identity</summary><code>978686683bdf9f946703c1d316cbbd29c0e3ea97396e48d940ee92c597806ecf</code></details></li><li><a class="source-url" href="https://github.com/xlang-ai/OSWorld-V2/blob/d1f4b375a118065825e157b940282bcde0af6cd5/benchmark_releases/osworld-v2.1.task_hashes.json">osworld-v2/benchmark_releases/osworld-v2.1.task_hashes.json</a><details><summary>File identity</summary><code>c54d428329be5ca72742a6becd49ee83cf739df5dea429bba182e1f3f21badfb</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/tests/test_stale_voice.py">freefall/tests/test_stale_voice.py</a><details><summary>File identity</summary><code>efa70ac05efe9af6d7a5217214341c9c7adc11213f8f6cdfda9ae689c7eb5400</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/tests/test_acting_lock.py">freefall/tests/test_acting_lock.py</a><details><summary>File identity</summary><code>86e15a8f5d3a295ffb4af753764925814458a7b6caffc05cbdeb9f20d6548135</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/tests/test_gate_focus_holds.py">freefall/tests/test_gate_focus_holds.py</a><details><summary>File identity</summary><code>b3d8c82f01c2904b9a9a45e8de47a0502469101c37659b3aee5b6b76b6a6fc86</code></details></li><li><a class="source-url" href="https://github.com/walidboulanouar/freefall/blob/30085234f8fe4fee8a42e2bc31a25843f294ed7a/tests/test_frame_counts.py">freefall/tests/test_frame_counts.py</a><details><summary>File identity</summary><code>e12cfc6f95c5802c4c6a64feb2c5c4a48cff941318606fb843cc5ba3cd16901f</code></details></li></ul>
