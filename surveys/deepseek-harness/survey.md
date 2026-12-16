# DeepSeek Harness 深度调研：从工具调用到可恢复的 Agent 运行时

调研截止：2026-12-16。主体为 DeepSeek 官方 DeepSeek Harness（dsh），源码冻结于 `dsh-v0.3.0-rc.2`，提交 `3c8592f5417a5cb74e52832ac656260f3a3b58ee`。本文梳理 7 篇原始论文、官方实现及两组本次实际执行的运行时校验。

## 1. 总览：模型会写代码之后，还缺什么

给 Agent 一条需求：“修复仓库中的日期解析错误，并运行测试。”模型可以提出修改，但产品还必须把修改写进正确文件、等待命令、把失败日志送回模型，在取消或重启后保留任务状态，并根据真实测试判断完成。**Harness 决定这条行动链如何运行；模型决定在给定信息和工具下采取什么行动。** 两者共同影响结果，却需要分别验证。

<figure id="diagram-overview"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500" role="img" aria-labelledby="title-overview desc-overview"><title id="title-overview">Agent Harness：反馈、接口与可恢复运行时</title><desc id="desc-overview">横向是问题推进；纵向是相互补充的研究主线。并非所有工作都是 dsh 的直接前身。</desc><defs><marker id="arrow-overview" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#81bba6"/></marker></defs><style>text{font-family:system-ui,sans-serif;fill:#e3eaf3}.small{font-size:15px;fill:#b7c5d6}.lane{font-size:16px;fill:#9be0c0}.wire{fill:none;stroke:#81bba6;stroke-width:2;marker-end:url(#arrow-overview)}</style><rect width="1200" height="500" rx="12" fill="#111821"/><text x="28" y="38" font-size="24" font-weight="600">Agent Harness：反馈、接口与可恢复运行时</text><text x="28" y="68" class="small">横向是问题推进；纵向是相互补充的研究主线。并非所有工作都是 dsh 的直接前身。</text><text x="30" y="107" class="lane">行为与任务成功</text><text x="30" y="307" class="lane">动态组合与运行可靠性</text><path class="wire" d="M285,175.0 H305.0 V175.0 H325"/><path class="wire" d="M580,175.0 H600.0 V175.0 H620"/><path class="wire" d="M875,175.0 H895.0 V175.0 H915"/><path class="wire" d="M285,375.0 H305.0 V375.0 H325"/><path class="wire" d="M580,375.0 H600.0 V375.0 H620"/><path class="wire" d="M875,375.0 H895.0 V375.0 H915"/><rect x="30" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="153" font-size="18" font-weight="600">2022 · ReAct</text><text x="44" y="180" class="small">推理 + 动作 + 观察</text><text x="44" y="204" class="small">瓶颈：幻觉、无环境反馈</text><rect x="325" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="339" y="153" font-size="18" font-weight="600">2024 · CodeAct / ACI</text><text x="339" y="180" class="small">程序动作、窗口与编辑反馈</text><text x="339" y="204" class="small">瓶颈：多次往返、状态负担</text><rect x="620" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="634" y="153" font-size="18" font-weight="600">2026 · Harness design</text><text x="634" y="180" class="small">控制上下文、规划和工具</text><text x="634" y="204" class="small">边界：模型和任务依赖</text><rect x="915" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="929" y="153" font-size="18" font-weight="600">2026 · RiseHarness</text><text x="929" y="180" class="small">双轨迹、重复测试、迭代</text><text x="929" y="204" class="small">边界：选择偏差、迁移</text><rect x="30" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="353" font-size="18" font-weight="600">运行时问题</text><text x="44" y="380" class="small">工具变更、取消、恢复</text><text x="44" y="404" class="small">谁拥有副作用和资源？</text><rect x="325" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="339" y="353" font-size="18" font-weight="600">2026 · Cordis</text><text x="339" y="380" class="small">effect / coeffect / lifecycle</text><text x="339" y="404" class="small">恢复依赖独立性等条件</text><rect x="620" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="634" y="353" font-size="18" font-weight="600">2026 · DeepSeek dsh</text><text x="634" y="380" class="small">组合组件、日志、请求冻结</text><text x="634" y="404" class="small">边界：宿主与工具不同</text><rect x="915" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="929" y="353" font-size="18" font-weight="600">2026 · CordisBench</text><text x="929" y="380" class="small">预测日程、最小预卸载</text><text x="929" y="404" class="small">边界：生命周期 ≠ 编码</text></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

沿上图横向读：2022 年 ReAct 将推理与动作放进反馈循环；2024 年 CodeAct、SWE-agent 分别改进动作表达和计算机接口；2026 年的控制实验进一步量化上下文、规划和工具设计的影响。纵向的另一条主线是运行时可靠性：Cordis 研究动态组合及恢复条件，dsh 把这些机制落实为可替换组件、事件日志和请求边界，CordisBench 测试模型能否理解这种组合。RiseHarness 则在固定模型权重时迭代 Harness。<a href="#source-1">[1–7]</a>

这些工作不是一条互相取代的产品版本史。ReAct 仍可作为循环，代码动作仍可作为工具，而可恢复组件为它们提供运行底座。本文最重要的判断有三点：工具接口的最优选择依赖模型和任务；可撤销副作用需要严格条件；“执行完成”“测试通过”和“连续多次成功”必须分别统计。

## 2. 对象、版本与一个贯穿任务

官方产品页、仓库和开发文档共同确认了 dsh 的身份：它是基于 Cordis 插件系统的 Agent Harness，覆盖模型接入、工具、技能、会话、沙箱、存储、循环及界面。<a href="#source-8">[8–10]</a> 它不是 DeepSeek 基础模型的网络架构。第三方“DeepSeek API wrapper”也不能代替这里的官方实现。

| 对象 | 本文固定版本 | 用途与边界 |
| --- | --- | --- |
| DeepSeek Harness | 0.3.0-rc.2，2026-12-14 prerelease，MIT | 官方源码分析；developer preview，不能假设 API 已稳定 |
| dsh 内置 Cordis | 4.2.0 | 当前实现的动态组件底座 |
| CordisBench | 仓库提交 9f381c8；native Cordis 4.0.0-rc.7 | 生命周期语义实验，与 dsh 的 Cordis 版本不同 |
| 本次执行环境 | macOS 27.2.1 arm64；Node 26.15.0；Python 3.12.2 | 本地、无模型请求的校验；不是云端吞吐测试 |

贯穿全文的任务是修复解析函数。用户输入包含目标和仓库；模型请求包含当前消息、系统指令与工具声明；模型返回文本或工具调用；工具执行后产生 stdout、错误和文件变更；下一步请求接收这些观察，直到外部测试验证修复。若编辑工具在中途升级，当前请求必须仍对应它看到的工具版本；若用户取消，已发生的文件写入不能被误描述为“从未执行”。

“turn”表示一次 Agent 处理周期，可以包含多个“step”；dsh 的 step 对应一次模型请求及其工具调用。有些 turn 会在准入阶段结束，根本没有发送模型请求。会话日志中的 attempt、失败和取消记录也不全等于下一次模型可见的聊天消息。

本次纳入一手材料的依据是：能够解释反馈循环、动作接口、动态组合、评测或自演进机制；能够固定论文版本与原图；能够找到实现或实验条件。七篇论文均使用明确的 arXiv v1；没有把搜索摘要当作结果证据。部分附录只做定向检索，本文不声称对所有 PDF 页逐页精读。方法细节与关键实验页的定位保存在可下载证据清单中。

## 3. ReAct：把错误观察带回推理

传统问答一次输出答案，无法真正查看仓库、运行代码或检验环境。ReAct 的改变是让模型交替产生文字推理和动作，动作返回的观察成为后续决策条件。<a href="#source-1">[1]</a> 在解析函数任务中，模型先搜索函数，再读取文件，根据报错决定编辑位置，而不是仅凭记忆生成整份补丁。

<figure id="fig-R01"><button class="paper-image" type="button" aria-label="Zoom: ReAct Figure 1：推理与行动如何互相纠错"><img src="assets/r01-react-figure-1.png" alt="ReAct Figure 1：推理与行动如何互相纠错 — ReAct: Synergizing Reasoning and Acting in Language Models" width="1680" height="1701" loading="lazy"></button><figcaption><strong>ReAct Figure 1：推理与行动如何互相纠错</strong><a href="https://arxiv.org/abs/2210.03629v1">[1] ReAct: Synergizing Reasoning and Acting in Language Models</a> · Figure 1 · 2210.03629v1 · PDF p.2 / printed p.2<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2210.03629v1">https://arxiv.org/pdf/2210.03629v1</a><p>Original content preserved · crop SHA256 <code>4b9b4dc2408aacf22240c756904c127e3b57520ea33a64dae5d57af5642d9a67</code></p></details></figcaption></figure>

原图上半比较 HotpotQA 的 Standard、CoT、Act-only 与 ReAct，下半展示 ALFWorld。红色片段表示错误路径，绿色片段表示有帮助的证据。CoT 可以组织逻辑，却可能建立在虚构事实之上；Act-only 可以接触环境，却缺少显式子目标；ReAct 把检索结果送回推理后再行动。图中成功轨迹是机制例子，不是所有任务必胜的证明。

可用一个教学策略式概括：

$$
a_t \sim \pi_\theta(a \mid x,h_t),\qquad h_{t+1}=h_t\oplus(a_t,o_{t+1})
$$

$x$ 为用户任务，$h_t$ 为第 $t$ 步已有历史，$a_t$ 为动作，$o_{t+1}$ 为环境观察，$\pi_\theta$ 为固定模型策略，$\oplus$ 表示追加。这里省略了独立 thought token 的表示，属于教学简化；它只解释反馈路径，不保证策略正确。读取文件后的内容改变下一步决策，正是与一次性生成的区别。

<figure id="fig-R02"><button class="paper-image" type="button" aria-label="Zoom: ReAct Table 1 与 Figure 2：准确率与额外采样预算"><img src="assets/r02-react-table-1-and-figure-2.png" alt="ReAct Table 1 与 Figure 2：准确率与额外采样预算 — ReAct: Synergizing Reasoning and Acting in Language Models" width="1680" height="776" loading="lazy"></button><figcaption><strong>ReAct Table 1 与 Figure 2：准确率与额外采样预算</strong><a href="https://arxiv.org/abs/2210.03629v1">[1] ReAct: Synergizing Reasoning and Acting in Language Models</a> · Table 1 and Figure 2 · 2210.03629v1 · PDF p.6 / printed p.6<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2210.03629v1">https://arxiv.org/pdf/2210.03629v1</a><p>Original content preserved · crop SHA256 <code>8ff791db4cb03036f713edc82929983b3289bc38fba3d7e2bb767642e19314e8</code></p></details></figcaption></figure>

左表固定 PaLM-540B few-shot：ReAct 的 HotpotQA exact match 为 27.4%，CoT 为 29.4%；FEVER accuracy 为 60.9%，CoT 为 56.3%。不能据此概括为“ReAct 在所有知识任务更好”。右图横轴是 CoT-SC 采样数量，纵轴是 EM 或 accuracy；联合方案的提升包含增加测试时计算预算。35.1% 的 ReAct→CoT-SC HotpotQA 结果不应与单次 ReAct 当作相同成本比较。

<figure id="fig-R03"><button class="paper-image" type="button" aria-label="Zoom: ReAct Table 2：减少幻觉后，失败会转移到哪里"><img src="assets/r03-react-table-2.png" alt="ReAct Table 2：减少幻觉后，失败会转移到哪里 — ReAct: Synergizing Reasoning and Acting in Language Models" width="1680" height="430" loading="lazy"></button><figcaption><strong>ReAct Table 2：减少幻觉后，失败会转移到哪里</strong><a href="https://arxiv.org/abs/2210.03629v1">[1] ReAct: Synergizing Reasoning and Acting in Language Models</a> · Table 2 · 2210.03629v1 · PDF p.6 / printed p.6<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2210.03629v1">https://arxiv.org/pdf/2210.03629v1</a><p>Original content preserved · crop SHA256 <code>5084d439ac45388e26782ea1b3c1b1b7c58e30670c68d277128e4398fec4b249</code></p></details></figcaption></figure>

这张表来自每种方法各抽取 50 个正确和 50 个错误样本的人工分析。失败组里，ReAct 的 hallucination 为 0%，CoT 为 56%；ReAct 仍有 47% reasoning error 和 23% search result error。百分比的分母是相应人工抽样组，不是全测试集；它不是 TP/FP/TN/FN 混淆矩阵。“找到了真实信息”仍可能伴随错误推理和无效搜索。

ReAct 为反馈循环提供方法，但不负责工具热替换、进程退出、插件恢复或文件事务。随着任务变长，历史增长和动作轮数成为新的负担。

## 4. CodeAct：代码动作能减少什么开销

如果模型每次只输出一个结构化 API 调用，循环、分支和中间数据需要许多模型往返。CodeAct 把可执行 Python 代码作为统一动作空间，使一次动作能组合调用、数据转换和控制流。<a href="#source-2">[2]</a>

<figure id="fig-A01"><button class="paper-image" type="button" aria-label="Zoom: CodeAct Figure 1：将多次工具往返组合为一个程序"><img src="assets/a01-codeact-figure-1.png" alt="CodeAct Figure 1：将多次工具往返组合为一个程序 — Executable Code Actions Elicit Better LLM Agents" width="1680" height="1313" loading="lazy"></button><figcaption><strong>CodeAct Figure 1：将多次工具往返组合为一个程序</strong><a href="https://arxiv.org/abs/2402.01030v1">[2] Executable Code Actions Elicit Better LLM Agents</a> · Figure 1 · 2402.01030v1 · PDF p.2 / printed p.2<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2402.01030v1">https://arxiv.org/pdf/2402.01030v1</a><p>Original content preserved · crop SHA256 <code>9294ccd4a2f3aeb686bc05754d7a5bb88ff950d5b4d2ead36aa01071216b7fd4</code></p></details></figcaption></figure>

上半左侧为 Text/JSON 动作，右侧为代码动作；购买成本比较示例中，代码保留中间变量，循环处理结果，并复用语言库。下半条形图左侧为成功率、右侧为平均 interaction turns；颜色区分代码、JSON 和文字，模型分别列出。收益来自更强的表达能力和减少交互，但图中同时呈现了不同模型的能力差异。

<figure id="fig-A02"><button class="paper-image" type="button" aria-label="Zoom: CodeAct Figure 2：用户对话与环境反馈两条通路"><img src="assets/a02-codeact-figure-2.png" alt="CodeAct Figure 2：用户对话与环境反馈两条通路 — Executable Code Actions Elicit Better LLM Agents" width="1680" height="839" loading="lazy"></button><figcaption><strong>CodeAct Figure 2：用户对话与环境反馈两条通路</strong><a href="https://arxiv.org/abs/2402.01030v1">[2] Executable Code Actions Elicit Better LLM Agents</a> · Figure 2 · 2402.01030v1 · PDF p.4 / printed p.4<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2402.01030v1">https://arxiv.org/pdf/2402.01030v1</a><p>Original content preserved · crop SHA256 <code>b51973b830881717f314c31a1f441fe52acf209d747541024d0242508fdc0cd5</code></p></details></figcaption></figure>

蓝色表示动作与对话，绿色表示思考与规划，橙色表示观察和结果。环境不只是工具函数，也可以提供软件包、外部信息或物理接口。例子中 `sympy` 先求符号解，再由模型解释。变量保留能避免反复复制结果；运行错误也会作为观察返回。语言执行器因此需要超时、输出限制和隔离。

<figure id="fig-A03"><button class="paper-image" type="button" aria-label="Zoom: CodeAct Table 3：成功率提高是否伴随轮数下降"><img src="assets/a03-codeact-table-3.png" alt="CodeAct Table 3：成功率提高是否伴随轮数下降 — Executable Code Actions Elicit Better LLM Agents" width="988" height="1084" loading="lazy"></button><figcaption><strong>CodeAct Table 3：成功率提高是否伴随轮数下降</strong><a href="https://arxiv.org/abs/2402.01030v1">[2] Executable Code Actions Elicit Better LLM Agents</a> · Table 3 · 2402.01030v1 · PDF p.5 / printed p.5<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2402.01030v1">https://arxiv.org/pdf/2402.01030v1</a><p>Original content preserved · crop SHA256 <code>9073a61028cff6e7d3c1d0a506d525e5f7375c25b6eedbd25351cf4152954709</code></p></details></figcaption></figure>

M3ToolEval 包含 82 个任务，zero-shot，最多 10 turns。GPT-4-1106-preview 的 CodeAct 成功率为 74.4%，Text 为 53.7%，差 20.7 个百分点；平均 turns 为 5.5 对 7.7。这里按表格四舍五入数值相减为 2.2 turns，论文叙述写少 2.1，不能把精度差异隐去。JSON 为 52.4%、7.6 turns。

这个实验改变动作格式，模型仍为现成模型；论文后面的 CodeActAgent 训练实验属于另一组证据，不可把训练收益全部归因于动作接口。原论文也指出未定义变量等错误与任意代码执行的安全问题。dsh 的 Code mode/PTC 使用 TypeScript/Node，概念上同样组合工具与控制流，具体语言、进程和会话设计需要看 dsh 实现，不能声称它就是论文的 Python 执行器。

## 5. SWE-agent：为模型设计计算机接口

SWE-agent 的贡献是 Agent–Computer Interface（ACI）：把仓库浏览、搜索、编辑和反馈组织成模型容易使用的接口。<a href="#source-3">[3]</a> 普通终端面向人类，许多隐含状态由人记忆；模型需要明确的行号、可控输出和编辑后的即时观察。

<figure id="fig-S01"><button class="paper-image" type="button" aria-label="Zoom: SWE-agent Figure 1：命令与反馈组成同一个接口"><img src="assets/s01-sweagent-figure-1.png" alt="SWE-agent Figure 1：命令与反馈组成同一个接口 — SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering" width="1680" height="517" loading="lazy"></button><figcaption><strong>SWE-agent Figure 1：命令与反馈组成同一个接口</strong><a href="https://arxiv.org/abs/2405.15793v1">[3] SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering</a> · Figure 1 · 2405.15793v1 · PDF p.1 / printed p.1<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2405.15793v1">https://arxiv.org/pdf/2405.15793v1</a><p>Original content preserved · crop SHA256 <code>9fe6d727240ceda415a4b98b90abb240ec86bbb49800a65785c187a482d1ae6a</code></p></details></figcaption></figure>

蓝色箭头将模型命令送向文件系统和终端，橙色箭头将格式化反馈送回。ACI 位于两者之间。它不替模型决定补丁，但改变模型能看见多少信息、需要记忆什么、一次动作可完成什么。在解析任务里，显示带行号的相关窗口通常比无边界 `cat` 更容易定位。

<figure id="fig-S02"><button class="paper-image" type="button" aria-label="Zoom: SWE-agent Figure 3：查看与编辑共享文件状态"><img src="assets/s02-sweagent-figure-3.png" alt="SWE-agent Figure 3：查看与编辑共享文件状态 — SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering" width="1680" height="717" loading="lazy"></button><figcaption><strong>SWE-agent Figure 3：查看与编辑共享文件状态</strong><a href="https://arxiv.org/abs/2405.15793v1">[3] SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering</a> · Figure 3 · 2405.15793v1 · PDF p.4 / printed p.4<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2405.15793v1">https://arxiv.org/pdf/2405.15793v1</a><p>Original content preserved · crop SHA256 <code>ea9e60779e1815a9b054fedf2b88558a13bd0491933b855bc9ec0a3c26589d83</code></p></details></figcaption></figure>

左侧是 3,093 行文件中的一小段窗口，保留行号和上下文；右侧 `edit 404:407` 直接对应窗口位置。编辑后再显示新内容，减少模型对“写没写进去”的猜测。一次编辑只替换指定范围，仍可能语义错误；行号本身也可能在连续编辑后失效。

<figure id="fig-S03"><button class="paper-image" type="button" aria-label="Zoom: SWE-agent Table 1：任务通过与成功样本成本"><img src="assets/s03-sweagent-table-1.png" alt="SWE-agent Table 1：任务通过与成功样本成本 — SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering" width="1680" height="813" loading="lazy"></button><figcaption><strong>SWE-agent Table 1：任务通过与成功样本成本</strong><a href="https://arxiv.org/abs/2405.15793v1">[3] SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering</a> · Table 1 · 2405.15793v1 · PDF p.6 / printed p.6<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2405.15793v1">https://arxiv.org/pdf/2405.15793v1</a><p>Original content preserved · crop SHA256 <code>ddd624f095f4acfc6ebdb5fa02f3ee40624cb2f6291d78b7c147428f2b70fdde</code></p></details></figcaption></figure>

完整 SWE-bench 为 2,294 个 issue，GPT-4 Turbo 的 286 个解决对应 12.47%；Lite 为 300 个，54 个解决对应 18.00%。Lite shell-only with demonstration 为 11.00%，without demonstration 为 7.33%。论文摘要里比 shell 高 10.7pp 对应无 demonstration 比较，不能与 18−11=7pp 混用。表内平均成本只统计成功实例；单题预算为 4 美元，不是全部任务平均账单。

<figure id="fig-S04"><button class="paper-image" type="button" aria-label="Zoom: SWE-agent Table 2：窗口、搜索与历史管理消融"><img src="assets/s04-sweagent-table-2.png" alt="SWE-agent Table 2：窗口、搜索与历史管理消融 — SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering" width="1680" height="538" loading="lazy"></button><figcaption><strong>SWE-agent Table 2：窗口、搜索与历史管理消融</strong><a href="https://arxiv.org/abs/2405.15793v1">[3] SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering</a> · Table 2 · 2405.15793v1 · PDF p.6 / printed p.6<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2405.15793v1">https://arxiv.org/pdf/2405.15793v1</a><p>Original content preserved · crop SHA256 <code>5b1fc0296fe9bbb0a3f45079e195efd2f8cadbc7b3d0b6c14e266b34a5cea0f5</code></p></details></figcaption></figure>

四组列分别改变 editor、search、file viewer 和 context。编辑加 lint 从 15% 到 18%， summarized search 相比 iterative search 为 18% 对 12%；100 行窗口为 18%，30 行为 14.3%，全文件为 12.7%；管理历史为 18%，full history 为 15%。它说明信息过多与过少都可能增加错误。但这些结果来自 2024 年特定模型和 Lite，不能直接成为所有现代 Agent 的默认参数。

<figure id="fig-S05"><button class="paper-image" type="button" aria-label="Zoom: SWE-agent Figure 5：写入之前拦住明显的语法错误"><img src="assets/s05-sweagent-figure-5.png" alt="SWE-agent Figure 5：写入之前拦住明显的语法错误 — SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering" width="1680" height="839" loading="lazy"></button><figcaption><strong>SWE-agent Figure 5：写入之前拦住明显的语法错误</strong><a href="https://arxiv.org/abs/2405.15793v1">[3] SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering</a> · Figure 5 · 2405.15793v1 · PDF p.7 / printed p.7<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2405.15793v1">https://arxiv.org/pdf/2405.15793v1</a><p>Original content preserved · crop SHA256 <code>c99b1992fce6e87cb5153d69a5366e032b4d210212039b50b2afafc90701cb74</code></p></details></figcaption></figure>

左列 shell 编辑缺少统一反馈，中列编辑器把步骤合并却仍会写入语法错误，右列 lint guard 拒绝错误修改并显示原因和原有代码。这里的关键是错误发生后模型能马上得到可操作反馈，避免后续错误叠加。语法通过仍不等于单元测试通过，更不等于业务正确；完成判定必须继续读取测试结果。

## 6. 控制实验：没有普遍最优的工具与上下文策略

2026 年的 *An Empirical Study of Harness Design for Coding Agents* 在固定 ReAct 循环下比较上下文、规划和动作空间。<a href="#source-4">[4]</a> 四个模型为 Nemotron-3 30B/120B/550B 和 Mistral-Medium-3.5-128B，两个任务集为 SWE-bench Verified 500 题与 Terminal-Bench **2.1** 89 题，共 176 settings。

实验使用 BF16、SGLang、temperature 0、top-p 0.95，最大输出 16,384 tokens、最多 300 steps，工具结果限制 24K characters，只读工具最多并行 8 个。每个 setting 的每题只跑一次，因此没有多轮可靠性估计；规划和动作消融只覆盖 T4/128K。

<figure id="fig-E01"><button class="paper-image" type="button" aria-label="Zoom: 控制实验 Figure 2：压缩、保留原件与摘要的分工"><img src="assets/e01-design-figure-2.png" alt="控制实验 Figure 2：压缩、保留原件与摘要的分工 — An Empirical Study of Harness Design for Coding Agents" width="1984" height="1201" loading="lazy"></button><figcaption><strong>控制实验 Figure 2：压缩、保留原件与摘要的分工</strong><a href="https://arxiv.org/abs/2609.20804v1">[4] An Empirical Study of Harness Design for Coding Agents</a> · Figure 2 · 2609.20804v1 · PDF p.4 / printed p.4<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.20804v1">https://arxiv.org/pdf/2609.20804v1</a><p>Original content preserved · crop SHA256 <code>1b737773ce3df448fbeec186a2c038e8f32b850c9ad4237ad4232c6a3a050467</code></p></details></figcaption></figure>

上半为输入组装→模型→工具→观察→历史。下半 T4 包含 M1 替换旧的大输出、M2 外部存储及 `recall_event`、M3 running summary。超过 soft threshold 先削减大输出，超过 hard threshold 再摘要中段，保留系统/任务和近期 turns。它同时解决容量与可恢复信息问题，不是 dsh 默认配置的证明。

| 策略 | 信息处理 | 潜在代价 |
| --- | --- | --- |
| T0 | 不管理历史 | 窗口溢出、长请求成本 |
| T1 | Elision：旧输出换短占位 | 丢失可见细节 |
| T2 | T1 + 外存与 recall | 存储、检索与额外决策 |
| T3 | Running summary | 摘要调用与不可逆信息损失 |
| T4 | M1/M2/M3 分阶段组合 | 多种机制的复杂度 |

<figure id="fig-E02"><button class="paper-image" type="button" aria-label="Zoom: 控制实验 Figure 3：窗口容量与任务成功率"><img src="assets/e02-design-figure-3.png" alt="控制实验 Figure 3：窗口容量与任务成功率 — An Empirical Study of Harness Design for Coding Agents" width="1984" height="1468" loading="lazy"></button><figcaption><strong>控制实验 Figure 3：窗口容量与任务成功率</strong><a href="https://arxiv.org/abs/2609.20804v1">[4] An Empirical Study of Harness Design for Coding Agents</a> · Figure 3 · 2609.20804v1 · PDF p.9 / printed p.9<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.20804v1">https://arxiv.org/pdf/2609.20804v1</a><p>Original content preserved · crop SHA256 <code>081cc97f937b2a4fb69ddc1efcc3019c8e6138c5436f8ab4649219eb2037b1c7</code></p></details></figcaption></figure>

八个子图上排 SWE、下排 Terminal；横轴 32/64/96/128K，左轴 success%，右轴橙色 overflow%。黑线为 T0，浅蓝为各管理策略，深蓝为它们的平均。管理策略在这些测试里没有窗口溢出；SWE 的平均增益从 32K 的 35.7pp 降到 128K 的 2.7pp。更大窗口让 T0 接近管理策略，却没有说明可以无代价永久追加历史。

<figure id="fig-E03"><button class="paper-image" type="button" aria-label="Zoom: 控制实验 Figure 5：压缩率、调用次数与成本"><img src="assets/e03-design-figure-5.png" alt="控制实验 Figure 5：压缩率、调用次数与成本 — An Empirical Study of Harness Design for Coding Agents" width="1988" height="1009" loading="lazy"></button><figcaption><strong>控制实验 Figure 5：压缩率、调用次数与成本</strong><a href="https://arxiv.org/abs/2609.20804v1">[4] An Empirical Study of Harness Design for Coding Agents</a> · Figure 5 · 2609.20804v1 · PDF p.10 / printed p.10<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.20804v1">https://arxiv.org/pdf/2609.20804v1</a><p>Original content preserved · crop SHA256 <code>1ba7ee0d60987ccc165a6494e1ebd6ab765ba46e8d75fb1a7b9f018ef1c086b0</code></p></details></figcaption></figure>

左图是峰值上下文/名义窗口，比值越小压缩越强；中图是每任务机制调用次数，纵轴为对数尺度，实线 elision、虚线 summary；右图是美元/任务。T4 的 staged policy 减少摘要调用，平均成本曲线低于多种单机制。注意这些点是四模型×两任务的等权平均，不能视作某个模型的精确账单。

T2 相比 T1 的 32 个 model–benchmark–window 配对中，15 个提升、14 个下降、3 个持平，平均差 −0.36pp。另一组统计合并 T2 与 T4 的 64 个设置，其中 36 个没有调用 recall，128K 平均仅 0.007 次/任务。“可以找回原件”并不保证模型会主动找到有用原件。接口增加能力后，还需验证使用行为。

<figure id="fig-E04"><button class="paper-image" type="button" aria-label="Zoom: 控制实验 Figure 6：显式规划依赖模型"><img src="assets/e04-design-figure-6.png" alt="控制实验 Figure 6：显式规划依赖模型 — An Empirical Study of Harness Design for Coding Agents" width="1988" height="1038" loading="lazy"></button><figcaption><strong>控制实验 Figure 6：显式规划依赖模型</strong><a href="https://arxiv.org/abs/2609.20804v1">[4] An Empirical Study of Harness Design for Coding Agents</a> · Figure 6 · 2609.20804v1 · PDF p.11 / printed p.11<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.20804v1">https://arxiv.org/pdf/2609.20804v1</a><p>Original content preserved · crop SHA256 <code>9e55563eefa54911806786080c4ee0e7ef5e65ca65baf0d8aaa71ee482ae2745</code></p></details></figcaption></figure>

颜色区分四模型，空心/实心为 planning off/on；左侧 success，右侧 cost。Nemotron-3 30B 在 SWE 上提升 11.6pp；550B 下降约 2pp，同时成本下降约 30%。计划工具可能减少重复尝试，也可能增加无效状态维护。这里的“规划”是具体工具和提示条件，不等于所有内隐推理能力。

<figure id="fig-E05"><button class="paper-image" type="button" aria-label="Zoom: 控制实验 Figure 7：bash-only 的反例"><img src="assets/e05-design-figure-7.png" alt="控制实验 Figure 7：bash-only 的反例 — An Empirical Study of Harness Design for Coding Agents" width="1988" height="859" loading="lazy"></button><figcaption><strong>控制实验 Figure 7：bash-only 的反例</strong><a href="https://arxiv.org/abs/2609.20804v1">[4] An Empirical Study of Harness Design for Coding Agents</a> · Figure 7 · 2609.20804v1 · PDF p.11 / printed p.11<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.20804v1">https://arxiv.org/pdf/2609.20804v1</a><p>Original content preserved · crop SHA256 <code>d3af8d843520521300adc28a45abae223e5609cd160ab9145f3c7f81ecfc4624</code></p></details></figcaption></figure>

左侧 success，中间 cost，右侧 all-tools 下 bash 调用占比。Nemotron-3 550B 在 SWE 上 all-tools→bash-only 为 65.8→69.4%，成本 2.33→1.11 美元；Mistral 同一任务却为 68.6→45.4%。同一接口变化方向可以相反。动作消融同时改变工具、prompt、文件状态和诊断，因此结果支持“接口组合依赖模型”，不能独立归因为工具数量减少。

这组论文回答怎样组织模型的信息和动作；接下来 dsh/Cordis 回答这些组织能否在动态加载、取消和恢复时保持一致。

## 7. Cordis：把副作用与清理绑定

一个插件注册工具、启动计时器、订阅事件后，卸载不能只删掉插件名字。所有由它引入的资源都需要清理。Cordis 的 `effect` 把副作用与逆操作配对，`coeffect` 声明所依赖的服务，组件因此能随服务可用性激活和卸载。<a href="#source-5">[5]</a>

<figure id="diagram-recovery"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500" role="img" aria-labelledby="title-recovery desc-recovery"><title id="title-recovery">局部恢复：先注册，后按逆序清理</title><desc id="desc-recovery">仅在逆操作有效、所有权清楚且无互相覆盖等条件下恢复；外部不可逆操作需要另外的协议。</desc><defs><marker id="arrow-recovery" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#81bba6"/></marker></defs><style>text{font-family:system-ui,sans-serif;fill:#e3eaf3}.small{font-size:15px;fill:#b7c5d6}.lane{font-size:16px;fill:#9be0c0}.wire{fill:none;stroke:#81bba6;stroke-width:2;marker-end:url(#arrow-recovery)}</style><rect width="1200" height="500" rx="12" fill="#111821"/><text x="28" y="38" font-size="24" font-weight="600">局部恢复：先注册，后按逆序清理</text><text x="28" y="68" class="small">仅在逆操作有效、所有权清楚且无互相覆盖等条件下恢复；外部不可逆操作需要另外的协议。</text><path class="wire" d="M285,175.0 H305.0 V175.0 H325"/><path class="wire" d="M580,175.0 H600.0 V175.0 H620"/><path class="wire" d="M875,175.0 H895.0 V175.0 H915"/><rect x="30" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="153" font-size="18" font-weight="600">初态 S₀</text><text x="44" y="180" class="small">空工具注册 / 无监听</text><text x="44" y="204" class="small">资源由 context 拥有</text><rect x="325" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="339" y="153" font-size="18" font-weight="600">effect e₁</text><text x="339" y="180" class="small">注册工具</text><text x="339" y="204" class="small">同时记录 r₁：撤销注册</text><rect x="620" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="634" y="153" font-size="18" font-weight="600">effect e₂</text><text x="634" y="180" class="small">订阅事件</text><text x="634" y="204" class="small">同时记录 r₂：取消订阅</text><rect x="915" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="929" y="153" font-size="18" font-weight="600">运行态 S₂</text><text x="929" y="180" class="small">工具 + 监听可用</text><text x="929" y="204" class="small">两项都属于该组件</text><rect x="30" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="353" font-size="18" font-weight="600">初态 S₀</text><text x="44" y="380" class="small">没有残留工具与监听</text><text x="44" y="404" class="small">可核对资源清单</text><rect x="325" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="339" y="353" font-size="18" font-weight="600">执行 r₁</text><text x="339" y="380" class="small">撤销工具注册</text><text x="339" y="404" class="small">恢复 e₁ 前状态</text><rect x="620" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="634" y="353" font-size="18" font-weight="600">执行 r₂</text><text x="634" y="380" class="small">取消事件监听</text><text x="634" y="404" class="small">先清理最后添加的资源</text><rect x="915" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="929" y="353" font-size="18" font-weight="600">卸载</text><text x="929" y="380" class="small">启动逆操作栈</text><text x="929" y="404" class="small">LIFO：r₂ → r₁</text><path d="M915,375 H875" stroke="#81bba6" stroke-width="2" fill="none" marker-end="url(#arrow-recovery)"/><path d="M620,375 H580" stroke="#81bba6" stroke-width="2" fill="none" marker-end="url(#arrow-recovery)"/><path d="M325,375 H285" stroke="#81bba6" stroke-width="2" fill="none" marker-end="url(#arrow-recovery)"/></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

局部恢复的教学表达为：

$$
S_n=e_n\circ\cdots\circ e_1(S_0),\qquad
S_0=r_1\circ\cdots\circ r_n(S_n)
$$

$S_0$ 是动作前状态，$e_i$ 是第 $i$ 个副作用，$r_i$ 是为它记录的恢复操作；$\circ$ 从右向左执行。第二式实际先执行 $r_n$，再到 $r_1$，即 LIFO。式子只有在逆操作确实恢复相应状态且作用范围满足条件时成立，是对论文局部恢复机制的简化说明，不是任意外部系统的事务定理。发出的邮件、不可撤销的支付或被第三方改写的文件不会自动拥有这样的逆操作。

<figure id="fig-C01"><button class="paper-image" type="button" aria-label="Zoom: Cordis Figure 1：异步组件生命周期"><img src="assets/c01-cordis-figure-1.png" alt="Cordis Figure 1：异步组件生命周期 — A Programming Paradigm for Spatiotemporal Composability" width="1817" height="692" loading="lazy"></button><figcaption><strong>Cordis Figure 1：异步组件生命周期</strong><a href="https://arxiv.org/abs/2608.25512v1">[5] A Programming Paradigm for Spatiotemporal Composability</a> · Figure 1 · 2608.25512v1 · PDF p.34 / printed p.34<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2608.25512v1">https://arxiv.org/pdf/2608.25512v1</a><p>Original content preserved · crop SHA256 <code>033b046e843251948f4c1543ff0cf0dcc07df34f8111a8e36e11e98d60ff61ba</code></p></details></figcaption></figure>

四个状态是 Inactive、Reloading、Active、Unloading，空节点表示未在 registry 中。O-Insert/O-Remove 管理登记，L-Begin/L-Finish 等标签控制加载与卸载。依赖未满足时组件保持 inactive，只有 active provider 提供可用服务。异步生命周期带有惯性：转换未完成时不能把中间状态当成已完成加载或卸载；新的目标需要等待安全过渡。

<figure id="fig-C02"><button class="paper-image" type="button" aria-label="Zoom: Cordis Table 2：理论对象如何对应运行时"><img src="assets/c02-cordis-table-2.png" alt="Cordis Table 2：理论对象如何对应运行时 — A Programming Paradigm for Spatiotemporal Composability" width="1926" height="2364" loading="lazy"></button><figcaption><strong>Cordis Table 2：理论对象如何对应运行时</strong><a href="https://arxiv.org/abs/2608.25512v1">[5] A Programming Paradigm for Spatiotemporal Composability</a> · Table 2 · 2608.25512v1 · PDF p.58 / printed p.58<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2608.25512v1">https://arxiv.org/pdf/2608.25512v1</a><p>Original content preserved · crop SHA256 <code>fee0df01f0a212104533e1a6147e040242f75eec153030edf3fff4b70012af5d</code></p></details></figcaption></figure>

左列为上下文、effect/coeffect、fiber、生命周期和恢复等理论项，右列为 `ctx.effect`、服务依赖、`fiber.inject`、`fiber.state` 及算法等实现对应。读这张表的重点不是记符号，而是把三个问题落到对象：副作用由哪个 context 负责，依赖由哪个 provider 满足，卸载时谁执行清理。所有权边界不清会导致同名工具残留、悬挂监听和重复回调。

**局部可恢复不推出全局顺序无关。** 论文的全局恢复需要组件之间的独立性，以及共享操作在相应条件下可交换。两个插件都保存某个共享槽的旧值并在结束时写回，即使各自清理函数看似正确，也可能相互覆盖。第 13 节给出本次真实执行的反例。

论文以 Koishi 的插件生态说明动态组合的采用价值，但没有受控的量化运行时 overhead 实验，并在 PDF p.70 将其列为未来工作。不能从“超过 4,000 个插件”推出 dsh 几乎没有性能成本；生态规模、语义正确与热路径成本是三个不同证据。

## 8. dsh 的组装：空根、Profile 与可替换组件

官方架构将模型、session、工具、循环等注册为服务与插件。<a href="#source-9">[9–10]</a> 配置顺序是空根→bundle patches→profile patch→home patch→CLI patches。后层覆盖同一配置行的整体 `config`，不是深度合并。

| 层 | 负责什么 | 容易误判之处 |
| --- | --- | --- |
| Bundle | 安装包包含哪些实现 | 没打包的模块不能靠配置凭空出现 |
| Profile | 一组插件、模型与工具的组合 | 模式名不等于固定算法能力 |
| Home / CLI | 用户及本次运行覆盖 | 后层替换整个 config，字段可能消失 |
| Cordis context | 服务依赖和资源归属 | 插件卸载需要清理其所有注册 |

例如上一层配置 `{timeout:120000, heap:512}`，下一层只给 `{timeout:60000}`；按整行替换语义，不能默认 heap 仍为 512。这是教学例子，具体默认值仍由对应插件决定。

当前版本的 HMR 在 web/sdk-preset 等配置中启用，headless/sdk/acp 的配置并不都启用；改变 bundle membership 仍需重启。必须区分“组件架构支持动态替换”和“所有入口都允许任何模块热替换”。Standard/Code/Minimal/Creator 等官方模式描述是组合入口，不是基准成功率。

官方 README 提供 npm Web 入口与源码构建入口；Web、headless、SDK、ACP 是不同运行界面。模型经 adapter 接入，dsh 本身不包含可直接常驻的 DeepSeek 模型权重，实际推理仍取决于所配置的提供者。本文已执行的是源码契约测试，未启动这些产品入口完成真实模型任务。

## 9. 请求边界：一次请求必须对应确定的工具与历史

当编辑工具 v1 的模型请求已经发送，插件在返回前替换成 v2，如果运行时只按名字找工具，可能让模型的 v1 参数进入 v2 实现。dsh 使用 `ToolStep.capture` 固定当前 step 的工具定义，并比较精确对象身份。<a href="#source-10">[10]</a>

<figure id="diagram-request"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500" role="img" aria-labelledby="title-request desc-request"><title id="title-request">一个 step：工具声明与模型消息固定在同一边界</title><desc id="desc-request">晚到的注册进入下一 step；AbortSignal 继续传递取消。精确身份避免同名新实现冒充旧工具。</desc><defs><marker id="arrow-request" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#81bba6"/></marker></defs><style>text{font-family:system-ui,sans-serif;fill:#e3eaf3}.small{font-size:15px;fill:#b7c5d6}.lane{font-size:16px;fill:#9be0c0}.wire{fill:none;stroke:#81bba6;stroke-width:2;marker-end:url(#arrow-request)}</style><rect width="1200" height="500" rx="12" fill="#111821"/><text x="28" y="38" font-size="24" font-weight="600">一个 step：工具声明与模型消息固定在同一边界</text><text x="28" y="68" class="small">晚到的注册进入下一 step；AbortSignal 继续传递取消。精确身份避免同名新实现冒充旧工具。</text><path class="wire" d="M285,175.0 H305.0 V175.0 H325"/><path class="wire" d="M580,175.0 H600.0 V175.0 H620"/><path class="wire" d="M875,175.0 H895.0 V175.0 H915"/><rect x="30" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="153" font-size="18" font-weight="600">① 捕获 ToolStep</text><text x="44" y="180" class="small">固定工具定义对象</text><text x="44" y="204" class="small">名字相同也不等于身份相同</text><rect x="325" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="339" y="153" font-size="18" font-weight="600">② Assemble</text><text x="339" y="180" class="small">系统指令、上下文、声明</text><text x="339" y="204" class="small">写入 request header / log</text><rect x="620" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="634" y="153" font-size="18" font-weight="600">③ Freeze request</text><text x="634" y="180" class="small">派生并冻结可见消息</text><text x="634" y="204" class="small">AbortSignal 保持可变</text><rect x="915" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="929" y="153" font-size="18" font-weight="600">④ Model → tools</text><text x="929" y="180" class="small">按当前 step 检查身份</text><text x="929" y="204" class="small">撤销未启动调用可报未知工具</text><rect x="325" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="339" y="353" font-size="18" font-weight="600">中途注册或替换</text><text x="339" y="380" class="small">工具 v2 加入 registry</text><text x="339" y="404" class="small">下一 step 才参与声明</text><rect x="620" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="634" y="353" font-size="18" font-weight="600">取消</text><text x="634" y="380" class="small">传递 live signal</text><text x="634" y="404" class="small">记录实际停止与副作用</text><rect x="915" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="929" y="353" font-size="18" font-weight="600">执行链</text><text x="929" y="380" class="small">pre → execute → post</text><text x="929" y="404" class="small">waterfall 监听器要 next()</text></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

源码先捕获 `toolStep` 再 assemble system prompt。随后提交 request header/context，派生会话消息，递归冻结 header 与消息对象，再冻结消息数组。`AbortSignal` 仍可变，以便取消工作。这把“请求看到的事实”和“仍可运行的控制信号”分开。

```ts
const toolStep = ToolStep.capture(this.loopCtx.tools, this)
const assembly = await this.loopCtx.systemPrompt.assemble({
  ...assembleContextFor(this, signal),
  modelSelection: selection,
  toolStep,
})
// ToolStep.declares compares the exact definition, not only its name.
return this.entries.get(definition.name) === definition
```

新注册或替换的定义下一 step 才参与声明；已经撤销且未开始执行的调用可能得到 `UNKNOWN_TOOL`。这不是把旧工具实现无限期保活，而是确保调用身份与声明边界可核对。取消时的记录还需要区分“未启动”“执行中被中断”和“已经有外部副作用”。

工具 pipeline 为 `tools/pre-execute`→`tools/execute`→`tools/post-execute` 的 waterfall。监听器通过 `next()` 将控制交给后续处理者；不委托就可能截断链路。三阶段并非所有错误都必经的固定三次调用：找不到工具定义等情况可能提前返回。监控和权限策略应按实际分支覆盖，而不是只在最后阶段打印“成功/失败”。

## 10. 事件日志、会话恢复与上下文压缩

dsh 的 append-only `SessionEvent` 日志保存已经发生的事实，surface projection 决定其中哪些以什么形式提供给模型。<a href="#source-10">[10]</a> 一个事件是否仍保留，与它是否占用当前请求上下文是两件事。

<figure id="diagram-session"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500" role="img" aria-labelledby="title-session desc-session"><title id="title-session">日志保存事实，投影选择模型可见信息</title><desc id="desc-session">compaction 追加摘要与替换事件；保留原始记录并不保证模型或外部世界可以确定性重演。</desc><defs><marker id="arrow-session" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#81bba6"/></marker></defs><style>text{font-family:system-ui,sans-serif;fill:#e3eaf3}.small{font-size:15px;fill:#b7c5d6}.lane{font-size:16px;fill:#9be0c0}.wire{fill:none;stroke:#81bba6;stroke-width:2;marker-end:url(#arrow-session)}</style><rect width="1200" height="500" rx="12" fill="#111821"/><text x="28" y="38" font-size="24" font-weight="600">日志保存事实，投影选择模型可见信息</text><text x="28" y="68" class="small">compaction 追加摘要与替换事件；保留原始记录并不保证模型或外部世界可以确定性重演。</text><path class="wire" d="M285,175.0 H305.0 V175.0 H325"/><path class="wire" d="M580,175.0 H600.0 V175.0 H620"/><path class="wire" d="M875,175.0 H895.0 V175.0 H915"/><path class="wire" d="M580,375.0 H600.0 V375.0 H620"/><rect x="30" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="153" font-size="18" font-weight="600">① SessionEvent log</text><text x="44" y="180" class="small">输入、请求、工具与失败</text><text x="44" y="204" class="small">append-only：事实保留</text><rect x="325" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="339" y="153" font-size="18" font-weight="600">② Surface projection</text><text x="339" y="180" class="small">选择消息和展示形式</text><text x="339" y="204" class="small">模型看到的是投影</text><rect x="620" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="634" y="153" font-size="18" font-weight="600">③ Model request</text><text x="634" y="180" class="small">固定当前可见消息</text><text x="634" y="204" class="small">受上下文容量约束</text><rect x="915" y="125" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="929" y="153" font-size="18" font-weight="600">④ New events</text><text x="929" y="180" class="small">结果 / 错误 / 取消</text><text x="929" y="204" class="small">继续追加日志</text><rect x="30" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="353" font-size="18" font-weight="600">Resume</text><text x="44" y="380" class="small">恢复会话与写入所有权</text><text x="44" y="404" class="small">外部文件需另外核验</text><rect x="325" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="339" y="353" font-size="18" font-weight="600">Compaction</text><text x="339" y="380" class="small">独立摘要请求 + 事件</text><text x="339" y="404" class="small">不删除原始日志</text><rect x="620" y="325" width="255" height="100" rx="6" fill="#1a2634" stroke="#405368"/><text x="634" y="353" font-size="18" font-weight="600">替换可见中段</text><text x="634" y="380" class="small">旧细节不再占模型窗口</text><text x="634" y="404" class="small">摘要失真 / 缓存前缀改变</text></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

教学表示为：

$$
L_{t+1}=L_t\oplus E_{t+1},\qquad M_t=P_t(L_t)
$$

$L_t$ 是截至时刻 $t$ 的原始日志，$E_{t+1}$ 是新事件，$M_t$ 是模型可见消息，$P_t$ 是当前投影规则。日志追加不删除旧事实，但 $P_t$ 可以随压缩而改变，所以 $M_t$ 不必单调增长。这不是概率公式，也不承诺外部世界的确定性重演。

compaction-basic 作为可选能力，发起独立摘要请求并记录 start/summary/end 等事件，通过 surface replacement 改变模型可见历史，不抹去原始日志。保留日志方便审计，但摘要丢掉的细节仍未必被模型重新找到；摘要也消耗 tokens 和时间。投影替换可能影响 cached prefix，不能把“压缩后更短”直接等同于“每次都更快”。

resume 需要恢复会话对象、投影和写入所有权，并处理上次未完成的工具结果；它不意味着文件系统自动回到旧状态，网络 API 返回值相同或模型输出相同。可靠恢复需要分别验收日志、正在运行的进程和实际产物。成功的进程退出码也不能代替任务验收。

## 11. Code mode、Subagent 与沙箱的真实边界

PTC 的 Node runtime 默认给每个 Agent 持久的内存 REPL，也支持 per-call 新环境，vm-script 的持久性取决于模式。<a href="#source-10">[10]</a> TypeScript 可以组合工具调用、变量、分支与循环；调用次数下降可能降低模型往返成本，却把更多控制流放进一个工具请求。

当前文档给出默认 timeout 120,000ms、最大 600,000ms、heap 512MiB、输出上限 64MiB。这些是执行器预算，不是模型 KV-cache 或权重内存。在长期 REPL 中，变量和大型数据可能持续占用内存；一次输出上限也不代表会话累计内存受同一上限约束。

Subagent 支持命名 provider、spawn/fork 和可继续子会话；不同 ACP/SDK/Codex/Claude 等 provider 的一次性/连续语义需要分别看实现。Agent Team 使用共享 DAG 和 CAS 任务所有权，避免多个 Agent 同时认领同一任务，任务改变不会自动唤醒所有 Agent。<a href="#source-10">[10]</a>

<figure id="diagram-boundaries"><div class="diagram-frame"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 515" role="img" aria-labelledby="title-boundaries desc-boundaries"><title id="title-boundaries">多 Agent 与沙箱：每一层约束不同对象</title><desc id="desc-boundaries">注册可撤销、任务所有权、文件隔离和 OS 权限分别验证；共享 checkout 不提供自动合并。</desc><defs><marker id="arrow-boundaries" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#81bba6"/></marker></defs><style>text{font-family:system-ui,sans-serif;fill:#e3eaf3}.small{font-size:15px;fill:#b7c5d6}.lane{font-size:16px;fill:#9be0c0}.wire{fill:none;stroke:#81bba6;stroke-width:2;marker-end:url(#arrow-boundaries)}</style><rect width="1200" height="515" rx="12" fill="#111821"/><text x="28" y="38" font-size="24" font-weight="600">多 Agent 与沙箱：每一层约束不同对象</text><text x="28" y="68" class="small">注册可撤销、任务所有权、文件隔离和 OS 权限分别验证；共享 checkout 不提供自动合并。</text><path class="wire" d="M380,180.0 H402.5 V180.0 H425"/><path class="wire" d="M775,180.0 H797.5 V180.0 H820"/><rect x="30" y="125" width="350" height="110" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="153" font-size="18" font-weight="600">宿主插件 JavaScript</text><text x="44" y="180" class="small">Cordis context 管理注册与生命周期</text><text x="44" y="204" class="small">不是自动的不可信代码沙箱</text><rect x="425" y="125" width="350" height="110" rx="6" fill="#1a2634" stroke="#405368"/><text x="439" y="153" font-size="18" font-weight="600">Agent / Team</text><text x="439" y="180" class="small">CAS 认领 + 共享任务 DAG</text><text x="439" y="204" class="small">不同任务仍可能改同一文件</text><rect x="820" y="125" width="350" height="110" rx="6" fill="#1a2634" stroke="#405368"/><text x="834" y="153" font-size="18" font-weight="600">工具进程 / PTC</text><text x="834" y="180" class="small">timeout、heap、输出预算</text><text x="834" y="204" class="small">OS runner 按平台限制访问</text><rect x="30" y="335" width="350" height="110" rx="6" fill="#1a2634" stroke="#405368"/><text x="44" y="363" font-size="18" font-weight="600">模型提供者</text><text x="44" y="390" class="small">请求预算和输出决定行为</text><text x="44" y="414" class="small">测试契约不等于模型任务成绩</text><rect x="425" y="335" width="350" height="110" rx="6" fill="#1a2634" stroke="#405368"/><text x="439" y="363" font-size="18" font-weight="600">文件系统 / checkout</text><text x="439" y="390" class="small">默认共享；重叠写入为告警</text><text x="439" y="414" class="small">worktree / merge 需另行实现</text><rect x="820" y="335" width="350" height="110" rx="6" fill="#1a2634" stroke="#405368"/><text x="834" y="363" font-size="18" font-weight="600">网络与外部服务</text><text x="834" y="390" class="small">权限、挂载、进程需实测</text><text x="834" y="414" class="small">不可逆副作用不会自动回滚</text></svg></div><figcaption>Original explanatory diagram · Local horizontal scrolling on mobile.</figcaption></figure>

图中分三层：宿主 JavaScript 插件、Agent 的工具进程、外部环境。默认共享 checkout 下，重叠写入告警只是提示，不提供独立 worktree、自动合并或文件事务。CAS 防止重复认领，并不防止两个不同任务修改同一文件。

沙箱限制工具子进程，平台 runner 会区分 full/partial enforcement，能力缺失时按策略 fail closed。它不会自动把宿主内的任意插件 JavaScript 变成不可信代码沙箱。`disableNodeApi` 等 API 限制、OS confinement、插件签名/批准和用户权限也不是相同边界。评估安全性要检查实际访问路径、继承环境、文件挂载、网络和进程终止机制。

冻结版本的默认值也需要按入口读：base-backed 新会话默认 `workspace-write`，约束 Bash/文件写入到工作区及平台临时根，但读操作和网络并非同样封闭；bwrap、Landlock、Seatbelt 对进程可见性的限制不同。独立 `sdk-minimal` 则固定 `danger-full-access`，没有 approval/settings 服务。base bundle 默认启用 DeepSeek session-log upload，在后续发往官方域名的模型请求中提交尚未接受的日志后缀，可通过 Web 设置或插件 `enabled=false` 关闭。OTel 默认由显式 feedback 释放对应日志前缀，属于另一条上传路径；导出可能包含消息、工具参数/结果及工作区路径。因此不能仅凭“本地 Web 界面”推断数据始终留在本机。参见冻结 CLI reference 的权限、credential 与上传段落。<a href="#source-10">[10]</a>

## 12. CordisBench：测的是生命周期推理

CordisBench 将动态组合变成可验证问题：卸载哪些组件会受影响；给定顺序最终是什么状态；哪些条件所有顺序都满足；哪些至少一种顺序能满足；怎样以最小预卸载集合恢复目标。<a href="#source-6">[6]</a>

<figure id="fig-B01"><button class="paper-image" type="button" aria-label="Zoom: CordisBench Figure 1：旧值恢复为什么顺序敏感"><img src="assets/b01-cordisbench-figure-1.png" alt="CordisBench Figure 1：旧值恢复为什么顺序敏感 — CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?" width="942" height="676" loading="lazy"></button><figcaption><strong>CordisBench Figure 1：旧值恢复为什么顺序敏感</strong><a href="https://arxiv.org/abs/2609.01600v1">[6] CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?</a> · Figure 1 · 2609.01600v1 · PDF p.2 / printed p.not supplied<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.01600v1">https://arxiv.org/pdf/2609.01600v1</a><p>Original content preserved · crop SHA256 <code>6fd5a93496d5cb10d2254ebd2b9f067523f0eb8b26db26944f59bd67ba6df97c</code></p></details></figcaption></figure>

初值 NORMAL。A 保存 NORMAL 并写 FAST；B 保存 FAST 并写 SAFE。B→A 卸载为 SAFE→FAST→NORMAL，A→B 为 SAFE→NORMAL→FAST。每个插件写回自己启动时看到的旧值，但第二种顺序不能恢复初态。这正好反驳“所有 effect 能清理，所以随便卸载都一样”。

<figure id="fig-B02"><button class="paper-image" type="button" aria-label="Zoom: CordisBench Figure 2：先卸载谁能消除干扰"><img src="assets/b02-cordisbench-figure-2.png" alt="CordisBench Figure 2：先卸载谁能消除干扰 — CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?" width="942" height="967" loading="lazy"></button><figcaption><strong>CordisBench Figure 2：先卸载谁能消除干扰</strong><a href="https://arxiv.org/abs/2609.01600v1">[6] CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?</a> · Figure 2 · 2609.01600v1 · PDF p.3 / printed p.not supplied<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.01600v1">https://arxiv.org/pdf/2609.01600v1</a><p>Original content preserved · crop SHA256 <code>a5efd955422ecd743d975bea2d69900fd4635d8b39cd070d4a759098a7e69107</code></p></details></figcaption></figure>

槽初值 488151，A 写 36000，B 写 934261。图中先卸载 B 再撤销 provider P，使剩余 A 恢复初值；最小 dependent set 为 `["B"]`。题目要求对每个列出的日程都达到目标，不是只找到一个碰巧成功的日程。数字和名字是受控测试状态，与真实业务服务没有语义对应。

数据共 1,200 题、240 个生成系统，其中 144 formal、96 native；primary 1,056、diagnostic 144。528 native 题复用 96 个 native 系统，不能说执行了 528 个独立系统。formal 任务可穷举规则空间，native 使用 Cordis 4.0.0-rc.7 真实执行受控日程。

<figure id="fig-B03"><button class="paper-image" type="button" aria-label="Zoom: CordisBench Figure 3：定位与最终状态推理并不相同"><img src="assets/b03-cordisbench-figure-3.png" alt="CordisBench Figure 3：定位与最终状态推理并不相同 — CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?" width="1922" height="1663" loading="lazy"></button><figcaption><strong>CordisBench Figure 3：定位与最终状态推理并不相同</strong><a href="https://arxiv.org/abs/2609.01600v1">[6] CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?</a> · Figure 3 · 2609.01600v1 · PDF p.5 / printed p.not supplied<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.01600v1">https://arxiv.org/pdf/2609.01600v1</a><p>Original content preserved · crop SHA256 <code>9f07e2f764cf2c615ba1c88f7f25e65681febee6764e85bca553b4c549cd5e53</code></p></details></figcaption></figure>

横轴 relevant interactions 2/4/8/16/24/32，九个子图区分 formal/native 与任务类型，颜色为三模型。定位、guaranteed/reachable 使用 Jaccard；schedule prediction 使用逐 observable accuracy；reconfiguration 使用执行成功。阴影为按生成系统聚类 bootstrap 的 95% 区间。模型能找出依赖组件，不代表能推算交错清理后的值。

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

$A$ 为预测条件集合，$B$ 为参考条件集合；交集是正确选中的条件，并集同时惩罚漏选和多选，取值 0–1。空集情形按基准实现约定处理。某些条件任务存在 return-all 50% 的参考线；预测所有条件也能得到部分分数，因此平坦的 50% 曲线不能证明稳定推理。

评测模型为论文标注的 Gemini 3.7 Flash、GPT-5.6 Luna、DeepSeek V4 Flash (0731)，low effort、temperature 0、输出最多 8192 tokens，单 completion，无工具执行反馈。本文只复述论文固定设置，不把这些模型名推广为 dsh 默认模型，也不把这个任务当 SWE-bench 编码能力。

<figure id="fig-B04"><button class="paper-image" type="button" aria-label="Zoom: CordisBench Figure 4：提高 reasoning budget 的收益与代价"><img src="assets/b04-cordisbench-figure-4.png" alt="CordisBench Figure 4：提高 reasoning budget 的收益与代价 — CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?" width="1922" height="1567" loading="lazy"></button><figcaption><strong>CordisBench Figure 4：提高 reasoning budget 的收益与代价</strong><a href="https://arxiv.org/abs/2609.01600v1">[6] CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?</a> · Figure 4 · 2609.01600v1 · PDF p.6 / printed p.not supplied<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.01600v1">https://arxiv.org/pdf/2609.01600v1</a><p>Original content preserved · crop SHA256 <code>4f745b6f2fe1d8a3b98c60d23cf06e81957c2ff2897643c7d3df75fcecba0f43</code></p></details></figcaption></figure>

图用均衡的 16-interaction 子集，横轴 minimum/low/default，对不同模型对应的具体 effort 不同。GPT 的 native prediction 从 31.2 到 85.4，reconfiguration 从 0 到 50，并增加 reasoning tokens；默认约 2,967 reasoning tokens/题。增加预算可以改善特定推理，不能得出所有模型等比例提高。

<figure id="fig-B05"><button class="paper-image" type="button" aria-label="Zoom: CordisBench Table 5：固定日程数后仍有规模效应"><img src="assets/b05-cordisbench-table-5.png" alt="CordisBench Table 5：固定日程数后仍有规模效应 — CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?" width="1922" height="334" loading="lazy"></button><figcaption><strong>CordisBench Table 5：固定日程数后仍有规模效应</strong><a href="https://arxiv.org/abs/2609.01600v1">[6] CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?</a> · Table 5 · 2609.01600v1 · PDF p.12 / printed p.not supplied<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.01600v1">https://arxiv.org/pdf/2609.01600v1</a><p>Original content preserved · crop SHA256 <code>7fa6a40e6f8516a78d8f7dbf78103b94608b082e76bf2acd305ccda838749624</code></p></details></figcaption></figure>

只保持两个 controlled schedules，每个 task-size 30 题，parse rate 100%；GPT guaranteed 随 size 8→32 为 81.2→64.4，reachable 为 91.1→69.7。减少日程数排除了部分输出规模影响，仍不能完全隔离题目复杂度各因素。

<figure id="fig-B06"><button class="paper-image" type="button" aria-label="Zoom: CordisBench Table 4：截断与推理错误必须分开"><img src="assets/b06-cordisbench-table-4.png" alt="CordisBench Table 4：截断与推理错误必须分开 — CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?" width="1922" height="551" loading="lazy"></button><figcaption><strong>CordisBench Table 4：截断与推理错误必须分开</strong><a href="https://arxiv.org/abs/2609.01600v1">[6] CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?</a> · Table 4 · 2609.01600v1 · PDF p.13 / printed p.not supplied<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2609.01600v1">https://arxiv.org/pdf/2609.01600v1</a><p>Original content preserved · crop SHA256 <code>958f4e2da4a70f5c76b37a1ed1569fe2f3f9ccc14c6ad76f837eb8bd435868a7</code></p></details></figcaption></figure>

增加输出预算到 32,768 tokens，只重跑被长度限制的回答。Gemini size32 guaranteed 从 20.2 到 71.2，reachable 31.1→45.0，prediction 79.8→84.0。原低分里含大量未写完的答案，不能全部解释为逻辑不会。表内属于配对 rerun，并非所有题都以新预算重新测一次。

实际重配置也不能只看 Jaccard：论文每模型 96 个执行结果中，Gemini 92 成功、2 target failure、2 malformed；GPT 67 达目标，其中 11 非最小，最终 56 成功；DeepSeek 33 达目标，其中 32 非最小，最终 1 成功，另有 44 target failure、17 malformed、2 invalid。执行到目标和满足最小集合要求仍是两道标准。

## 13. 本次实测：参考语义与真实运行时一致吗

本次调用官方 CordisBench 生成器 <a href="#source-13">[13]</a>，保留原生 runner 与官方差分断言，只包装执行函数以记录 specs、日程和观测。没有模型请求，没有 fake executor；因此这是独立运行时/参考语义校验。

<figure id="plot-native"><button class="paper-image" type="button" aria-label="Zoom: 本次实测：一致性、无干预恢复与预卸载恢复"><img src="assets/native-verification.png" alt="本次实测：一致性、无干预恢复与预卸载恢复 — actual runtime records, no model inference" loading="lazy"></button><figcaption><strong>本次实测：一致性、无干预恢复与预卸载恢复</strong>This study · real execution records · not model benchmark scores<button class="original-direct" type="button">Read original size</button></figcaption></figure>

左图横轴为系统交互规模，纵轴是实际执行日程数；每种规模的系统数量不同。右图按日程计算三个比率：真实运行时与参考观测相等、未调整卸载时达到目标、按 GOLD 预卸载后达到目标。后两项使用相同系统的目标状态，不能把“全都符合参考”理解为“未干预时全都恢复”。

<table><thead><tr><th>交互规模</th><th>系统数</th><th>普通日程</th><th>参考一致</th><th>普通达到目标</th><th>GOLD 达到目标</th></tr></thead><tbody><tr><td>2</td><td>24</td><td>48</td><td>48/48</td><td>35/48</td><td>48/48</td></tr><tr><td>4</td><td>24</td><td>96</td><td>96/96</td><td>48/96</td><td>96/96</td></tr><tr><td>8</td><td>12</td><td>144</td><td>144/144</td><td>43/144</td><td>144/144</td></tr><tr><td>16</td><td>12</td><td>192</td><td>192/192</td><td>29/192</td><td>192/192</td></tr><tr><td>24</td><td>12</td><td>288</td><td>288/288</td><td>26/288</td><td>288/288</td></tr><tr><td>32</td><td>12</td><td>384</td><td>384/384</td><td>16/384</td><td>384/384</td></tr></tbody></table>

96 个 native 系统共执行 1,152 个普通日程、1,152 个 GOLD option 日程；普通日程与参考的 slot/active 观测全部一致，GOLD 全部达到目标。普通恢复从 size2 的 35/48 降至 size32 的 16/384。这个下降来自生成器刻意增加的干扰，不能外推为生产插件故障率。只采样受控日程，也不能证明覆盖任意异步交错。

一个真实 case `0ea979defd759496`：初值 102858，`plugin_ln` 写 237850，`plugin_ss` 写 734080。先清理 ss 再 ln，最终 102858；先 ln 再 ss，最终 237850。预先卸载 ss 后，两种受控日程都得到 102858。trace 的 `before_restore` 和 `previous` 可逐行核对，详见下载包 `counterexamples.json`。

生成 1,200 题的总时间为 163.1135s，包含 formal 生成、原生进程通信、差分校验和 I/O；不属于模型 TPS，也不是单操作耗时。数据集 SHA256 为 `b2739cd9271bd4f7e47f92df7e21ed6fd18e653f0f518777024a3b6325c3e807`。

第二组实测直接运行冻结 dsh 源码中的 8 个选定官方测试文件，共 **166/166** 项通过：

<table><thead><tr><th>官方测试文件</th><th>通过/执行</th><th>测试身份</th></tr></thead><tbody><tr><td>cancel.spec.ts</td><td>46/46</td><td>software contract / mock model adapter</td></tr><tr><td>request-freeze.spec.ts</td><td>5/5</td><td>software contract / mock model adapter</td></tr><tr><td>resume.spec.ts</td><td>53/53</td><td>software contract / mock model adapter</td></tr><tr><td>shutdown-drain.spec.ts</td><td>2/2</td><td>software contract / mock model adapter</td></tr><tr><td>tool-order.spec.ts</td><td>4/4</td><td>software contract / mock model adapter</td></tr><tr><td>tool-updates.spec.ts</td><td>7/7</td><td>software contract / mock model adapter</td></tr><tr><td>execution-mode.spec.ts</td><td>10/10</td><td>software contract / mock model adapter</td></tr><tr><td>registry-composition.spec.ts</td><td>39/39</td><td>software contract / mock model adapter</td></tr></tbody></table>

测试用 mock model adapter 驱动真实 loop/tools/session 分支，验证的是软件契约。初次运行未构建 native addon，resume 分支因此失败；按官方测试前置构建 host addon 后同一选定集通过。没有借此宣称 GUI、真实 DeepSeek API 或完整编码任务已通过。

复现采用独立 Node，避免改变全局环境。完整 workspace 依赖安装规模较大，最初 SheetJS 外部 archive 超时，最终按 lockfile 获取原始依赖完成；未替换版本或修改官方源码。

<ul><li><a href="assets/deepseek-harness-reproduction.zip">Download reproducible scripts, input records, runtime traces and official test logs</a></li><li><a href="assets/summary.json">Generator summary JSON</a></li><li><a href="assets/size-results.json">Per-size execution results</a></li><li><a href="assets/counterexamples.json">Recorded counterexample traces</a></li><li><a href="assets/dsh-tests.json">Official contract test results</a></li><li><a href="assets/evidence-ledger.md">Paper coverage, results and claim evidence</a></li><li><a href="assets/sources.json">Source identities</a></li><li><a href="assets/figures.json">Original crop identities and inspection record</a></li></ul>

运行时校验命令和可下载包保留了数据、参考结果、实际 trace、测试 JSON 与日志。无 API key 即可重跑 native 生成；真实编码任务仍需模型、沙箱与对应任务环境。

## 14. RiseHarness：固定模型，迭代运行方式

RiseHarness 是 Tencent 等研究者的独立工作，不是 DeepSeek 官方 dsh。<a href="#source-7">[7]</a> 它把 Agent 轨迹与 Harness 内部 trace 对齐，用重复运行中的成功/失败翻转定位行为问题，再结合源码定位、外部研究和行为检查提出修改，保持模型权重不变。

<figure id="fig-H01"><button class="paper-image" type="button" aria-label="Zoom: RiseHarness Figure 1：从重复失败到可验证修改"><img src="assets/h01-rise-figure-1.png" alt="RiseHarness Figure 1：从重复失败到可验证修改 — Harness Self-Evolution for Long-Horizon Terminal Agents" width="1988" height="1013" loading="lazy"></button><figcaption><strong>RiseHarness Figure 1：从重复失败到可验证修改</strong><a href="https://arxiv.org/abs/2610.27435v1">[7] Harness Self-Evolution for Long-Horizon Terminal Agents</a> · Figure 1 · 2610.27435v1 · PDF p.3 / printed p.3<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2610.27435v1">https://arxiv.org/pdf/2610.27435v1</a><p>Original content preserved · crop SHA256 <code>6abd9e6000ad7c7b109892ac2f808bcdf32f46734355763fca1957f463e48596</code></p></details></figcaption></figure>

四列分别为记录运行、找共同问题、设计改进、测试和采纳。Handbook 连接行为说明与源码位置，不只是记录模型说过的话。一次“命令没跑却报告完成”可对应 completion gate 缺失；一次“丢失前序状态”可对应 session recovery。图中采用判定必须回到重复测试，不能仅凭修订后的文字更合理。

重复可靠性的定义（按论文 $r=4$）可以写为：

$$
\mathrm{Pass@1}=\frac{1}{Nr}\sum_{i=1}^{N}\sum_{j=1}^{r}y_{ij},\qquad
\mathrm{Pass}^{r}=\frac{1}{N}\sum_{i=1}^{N}\prod_{j=1}^{r}y_{ij}
$$

$N$ 为任务数，$r$ 为每题重复次数，$y_{ij}\in\{0,1\}$ 为任务 $i$ 第 $j$ 次是否通过。Pass@1 是所有运行的平均成功率，Pass⁴ 要求同一题四次全成功。Pass@4 则要求至少成功一次，不同于 Pass⁴。Flip 是成功与失败都出现的任务比例，即 Pass@4−Pass⁴；四次中成功三次会提高 Pass@1，却不计入 Pass⁴。

<figure id="fig-H02"><button class="paper-image" type="button" aria-label="Zoom: RiseHarness Table 1：主结果使用了哪个版本"><img src="assets/h02-rise-table-1.png" alt="RiseHarness Table 1：主结果使用了哪个版本 — Harness Self-Evolution for Long-Horizon Terminal Agents" width="1988" height="1064" loading="lazy"></button><figcaption><strong>RiseHarness Table 1：主结果使用了哪个版本</strong><a href="https://arxiv.org/abs/2610.27435v1">[7] Harness Self-Evolution for Long-Horizon Terminal Agents</a> · Table 1 · 2610.27435v1 · PDF p.9 / printed p.9<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2610.27435v1">https://arxiv.org/pdf/2610.27435v1</a><p>Original content preserved · crop SHA256 <code>f2db3b41143bdf6d9da4e9eb26c449deee37e2c2033c43c53849eae451ca319f</code></p></details></figcaption></figure>

主表比较两模型、TBH 和 TB2.1，包含 Pass@1、Pass⁴、Pass@4 与 Flip。DeepSeek 在 TBH 为 56.75→64.00%、Pass⁴ 37→51%；TB2.1 为 72.19→79.49%、Pass⁴ 58.43→67.42%。但是表注明确：TBH 用 final four-modification version，TB2.1 用 best observed three-modification version。后者不是预先冻结最终版本的直接迁移分数。

<figure id="fig-H03"><button class="paper-image" type="button" aria-label="Zoom: RiseHarness Figure 4：不同模型出现不同故障"><img src="assets/h03-rise-figure-4.png" alt="RiseHarness Figure 4：不同模型出现不同故障 — Harness Self-Evolution for Long-Horizon Terminal Agents" width="1988" height="721" loading="lazy"></button><figcaption><strong>RiseHarness Figure 4：不同模型出现不同故障</strong><a href="https://arxiv.org/abs/2610.27435v1">[7] Harness Self-Evolution for Long-Horizon Terminal Agents</a> · Figure 4 · 2610.27435v1 · PDF p.10 / printed p.10<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2610.27435v1">https://arxiv.org/pdf/2610.27435v1</a><p>Original content preserved · crop SHA256 <code>e7d7382e9bb6c82031dd960584d83e30d13f8b48ecbd2b4a5adbefb90ca47cd0</code></p></details></figcaption></figure>

流程为 query→extract commands→execute→build observations→confirm completion，未确认时返回循环。GPT 分支关注 session recovery、workspace diff 和 completion context；DeepSeek 分支更关注实际命令、观察结果和独立读取证据。它支持面向模型的行为诊断，不支持把所有模型的同一套规则视作最优。

<figure id="fig-H04"><button class="paper-image" type="button" aria-label="Zoom: RiseHarness Figure 5：内部 trace 与外部研究分别有何贡献"><img src="assets/h04-rise-figure-5.png" alt="RiseHarness Figure 5：内部 trace 与外部研究分别有何贡献 — Harness Self-Evolution for Long-Horizon Terminal Agents" width="872" height="635" loading="lazy"></button><figcaption><strong>RiseHarness Figure 5：内部 trace 与外部研究分别有何贡献</strong><a href="https://arxiv.org/abs/2610.27435v1">[7] Harness Self-Evolution for Long-Horizon Terminal Agents</a> · Figure 5 · 2610.27435v1 · PDF p.10 / printed p.10<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2610.27435v1">https://arxiv.org/pdf/2610.27435v1</a><p>Original content preserved · crop SHA256 <code>6a0f97be85c794b0e142fffdf9e8ca3bb1fd6e4666ddfba1ef481006f070ab05</code></p></details></figcaption></figure>

颜色为 without harness evidence、without external research 与完整方法；左轴 Pass@1、右轴 Pass⁴，轴范围不同。TBH 完整方法为 64/51，去 trace 为 57/43，去外部研究为 58.5/45。两类材料都有价值，但这是完整搜索流程消融，不是某条 completion rule 的独立因果估计。

<figure id="fig-H05"><button class="paper-image" type="button" aria-label="Zoom: RiseHarness Figure 7：交换模型适配的 Harness"><img src="assets/h05-rise-figure-7.png" alt="RiseHarness Figure 7：交换模型适配的 Harness — Harness Self-Evolution for Long-Horizon Terminal Agents" width="1988" height="705" loading="lazy"></button><figcaption><strong>RiseHarness Figure 7：交换模型适配的 Harness</strong><a href="https://arxiv.org/abs/2610.27435v1">[7] Harness Self-Evolution for Long-Horizon Terminal Agents</a> · Figure 7 · 2610.27435v1 · PDF p.11 / printed p.11<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2610.27435v1">https://arxiv.org/pdf/2610.27435v1</a><p>Original content preserved · crop SHA256 <code>029016417738778705675f819004690d3ef9334e76ab6e4ec753d53a8c1063ce</code></p></details></figcaption></figure>

蓝/红分别为 model-adapted/swapped，四面板区分 TBH/TB2.1 和 Pass@1/Pass⁴。纵轴从非零值起，视觉差距被放大，读者应读标注数字。交换后性能多处下降，说明运行方式与模型行为有关。DeepSeek 此图使用 final `+IR`，不要把它的 TB2.1 75.28 与主表 best `+OO` 79.49 当作同版本。

<figure id="fig-H06"><button class="paper-image" type="button" aria-label="Zoom: RiseHarness Table 4：最终冻结迁移的真实增益"><img src="assets/h06-rise-table-4.png" alt="RiseHarness Table 4：最终冻结迁移的真实增益 — Harness Self-Evolution for Long-Horizon Terminal Agents" width="1988" height="776" loading="lazy"></button><figcaption><strong>RiseHarness Table 4：最终冻结迁移的真实增益</strong><a href="https://arxiv.org/abs/2610.27435v1">[7] Harness Self-Evolution for Long-Horizon Terminal Agents</a> · Table 4 · 2610.27435v1 · PDF p.36 / printed p.36<button class="original-direct" type="button">Read original size</button><details><summary>Source &amp; crop identity</summary><a class="source-url" href="https://arxiv.org/pdf/2610.27435v1">https://arxiv.org/pdf/2610.27435v1</a><p>Original content preserved · crop SHA256 <code>a27dc946aad0e72001c8b08aa809fa6e051b0c5a2cc0deba52b34a7e4a8c5a6f</code></p></details></figcaption></figure>

累计版本为 Base→SE→DI→OO→IR。TB2.1 最终 +IR 的 Pass@1 为 75.28、Pass⁴ 为 65.17，相比 Base 72.19/58.43 仅 +3.09/+6.74pp；Pass@4 为 85.39，低于 Base 86.52。改善四次稳定性与扩大“至少一次能解”的任务覆盖，可以出现不同方向。

| TB2.1 口径 | Pass@1 % | Pass⁴ % | 选择方式 |
| --- | --- | --- | --- |
| Base | 72.19 | 58.43 | 起始 Harness |
| 最佳观察 +OO | 79.49 | 67.42 | 在测试集结果上选择中间版本 |
| 冻结最终 +IR | 75.28 | 65.17 | TBH 最终版本直接迁移 |

TB2.1 没被用于改源码，不代表报告版本选择没有乐观偏差；按其测试分数挑中间版本，仍不同于预先冻结。累计版本也不是各机制独立消融。默认复用历史 baseline、环境漂移等因素需要保留，本次没有复跑该论文的模型实验。

## 15. 如何评价一个 Harness

SWE-bench 的官方协议把补丁应用到真实仓库，在 Docker 中运行任务测试。<a href="#source-11">[11]</a> Submitted、completed、resolved、empty patch 和 infrastructure error 不是同义词。修改预测后复测必须使用新的 `run_id`，否则官方 harness 可能复用旧结果；“0 failed”可能只表示评测程序没崩溃，仍有实例未产生可评分结果。

Terminal-Bench 将英文任务、Docker 环境、验收脚本和 oracle solution 组合起来。<a href="#source-12">[12]</a> 编译、训练和部署任务都必须以测试脚本及实际产物判定。本文两篇 2026 论文使用 TB2.1 89 题，不能与 TB2.0 或未固定的最新任务混排名。

dsh headless 等待 Agent quiescence、flush session，再读取最后 assistant 文本和持久 `turn/end` reason；`completed` 时退出 0，否则退出 1。<a href="#source-10">[10]</a> 这个退出码表明运行时的结束状态。它没有天然包含每个业务任务的独立验收测试，因此脚本集成还需要核验最终产物与任务条件。

| 验证层 | 应保留的证据 | 不能代替它的证据 |
| --- | --- | --- |
| 模型任务能力 | 版本、prompt、预算、全部任务结果、补丁及验收 | 单次看似合理的回答 |
| 工具执行 | 调用参数、实际进程/文件结果、超时与退出 | 调用被接受 |
| 运行时一致性 | 请求冻结、取消/恢复、并发与卸载 trace | 模型 benchmark 分数 |
| 连续可靠性 | 同题多次、Pass⁴/Flip、失败分层 | 一个平均成功率 |
| 系统效率 | 请求、模型、工具、排队、摘要各段计时 | 只报总耗时或理论轮数 |
| 安全边界 | 实际 OS 约束、宿主权限、网络与文件访问 | 有 cleanup 或 sandbox 名称 |

性能测量可按互斥关键路径分段：

$$
T_{\mathrm{wall}}=T_{\mathrm{model}}+T_{\mathrm{tool}}+
T_{\mathrm{assembly}}+T_{\mathrm{wait}}+T_{\mathrm{other}}
$$

单位均为秒；model 为关键路径上的模型等待，tool 为关键路径工具执行，assembly 为组装/投影，wait 为队列及外部等待，other 为剩余不可重叠时间。式子是计时归因框架，不是把所有线程耗时直接相加；并行工具只能计算关键路径或区间并集。本文没有 dsh 的生产 per-op overhead、MFU/MBU 实测，所以不能推算其相对其它产品的吞吐优势。

## 16. 前沿、瓶颈与可验证方向

截至 2026-12-16，可核验的领先方向是更好的上下文组织、针对模型的动作接口、可恢复运行时和基于 trace 的自演进。本文没有取得同条件的官方 dsh 全面模型任务榜单，因此不宣称它当前排名第一。

首个瓶颈是信息增长。大窗口减少溢出，但请求成本和细节干扰仍存在；压缩降低长度，却引入摘要失真和检索决策。方向应是记录“哪些信息被删除、是否重新找回、是否影响最终补丁”，而不是只看压缩率。

第二个瓶颈是状态所有权。多 Agent、插件热替换和共享 checkout 增加并发；精确 tool identity、CAS 与 effect 所有权分别约束不同对象。下一步应测试工具撤销、进程取消、同时编辑和异步卸载的交叉组合，并明确哪些副作用不可逆。

第三个瓶颈是完成语义。命令运行、输出有文字和任务真的解决之间仍有间隙。应将任务验收落实到测试、实际文件和独立观察；同时报告“未执行”“执行失败”“验收失败”和“错误报告完成”。

第四个瓶颈是评测偏差。测试上挑中间版本、复用旧 baseline、输出截断、任务版本混用都能改变结论。针对 Harness 的研究，需要预先冻结候选、控制模型预算、重复多次并把环境失败单列，才能比较稳健收益。

dsh 值得关注的是其可组合、可记录、可固定请求边界的运行底座。其真正产品价值仍要通过完整任务验证：在固定模型与输入条件下，是否提高可验收成功率、缩短关键路径、减少错误完成及恢复失败。这些是后续实验问题，不是本次软件契约测试已经证明的结论。

## 17. 学习路径与核心认识

先理解 ReAct 的反馈链，再读 CodeAct 与 SWE-agent 的动作/观察接口；接着用控制实验认识模型依赖性；最后进入 Cordis 和 dsh 的资源、请求、日志与恢复边界。CordisBench 用小型可执行反例检验这些直觉，RiseHarness 则展示如何把重复失败转成实现修改。

读完应能明确：更强的模型不能替代正确运行时；更多工具不必更好；保存日志不能保证外部重演；清理函数不自动保证全局恢复；一次成功不能代表连续可靠；先有真实验收证据，才能报告任务完成。

## 18. 参考来源

<div class="source-entry" id="source-1"><h3>[1] ReAct: Synergizing Reasoning and Acting in Language Models</h3><p>paper · published 2022-10-06 · version 2210.03629v1 · accessed 2026-12-16 · sections 3</p><a class="source-url" href="https://arxiv.org/abs/2210.03629v1">https://arxiv.org/abs/2210.03629v1</a><p><a class="source-url" href="https://arxiv.org/pdf/2210.03629v1">https://arxiv.org/pdf/2210.03629v1</a></p><details><summary>Frozen PDF identity</summary><code>6ec7c9ba12a5a7462afaaa759b9d4186e522fcb502ef480afd7fa1821960a576</code></details></div>
<div class="source-entry" id="source-2"><h3>[2] Executable Code Actions Elicit Better LLM Agents</h3><p>paper · published 2024-02-01 · version 2402.01030v1 · accessed 2026-12-16 · sections 4</p><a class="source-url" href="https://arxiv.org/abs/2402.01030v1">https://arxiv.org/abs/2402.01030v1</a><p><a class="source-url" href="https://arxiv.org/pdf/2402.01030v1">https://arxiv.org/pdf/2402.01030v1</a></p><details><summary>Frozen PDF identity</summary><code>5fa36107c98e4a47fa2189d2cd895daeb42eada878ca1dfb021b372ea9394cee</code></details></div>
<div class="source-entry" id="source-3"><h3>[3] SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering</h3><p>paper · published 2024-05-06 · version 2405.15793v1 · accessed 2026-12-16 · sections 5</p><a class="source-url" href="https://arxiv.org/abs/2405.15793v1">https://arxiv.org/abs/2405.15793v1</a><p><a class="source-url" href="https://arxiv.org/pdf/2405.15793v1">https://arxiv.org/pdf/2405.15793v1</a></p><details><summary>Frozen PDF identity</summary><code>fafbb7ed80018c5af286a370647d4e173912180f13046163641519574aeb47ff</code></details></div>
<div class="source-entry" id="source-4"><h3>[4] An Empirical Study of Harness Design for Coding Agents</h3><p>paper · published 2026-09-17 · version 2609.20804v1 · accessed 2026-12-16 · sections 6</p><a class="source-url" href="https://arxiv.org/abs/2609.20804v1">https://arxiv.org/abs/2609.20804v1</a><p><a class="source-url" href="https://arxiv.org/pdf/2609.20804v1">https://arxiv.org/pdf/2609.20804v1</a></p><details><summary>Frozen PDF identity</summary><code>a39a9e03aaaa877b294a4b702ff07ae09110dcb1a2b0c0196a72ea46e0ec390e</code></details></div>
<div class="source-entry" id="source-5"><h3>[5] A Programming Paradigm for Spatiotemporal Composability</h3><p>paper · published 2026-08-26 · version 2608.25512v1 · accessed 2026-12-16 · sections 7</p><a class="source-url" href="https://arxiv.org/abs/2608.25512v1">https://arxiv.org/abs/2608.25512v1</a><p><a class="source-url" href="https://arxiv.org/pdf/2608.25512v1">https://arxiv.org/pdf/2608.25512v1</a></p><details><summary>Frozen PDF identity</summary><code>390775dbc9debdcf2ed1b076eed013387ca057630be3cb594617b2b742e48cf0</code></details></div>
<div class="source-entry" id="source-6"><h3>[6] CordisBench: Can Language Models Reason About Component Lifecycles in Dynamic Agent Harnesses?</h3><p>paper · published 2026-09-01 · version 2609.01600v1 · accessed 2026-12-16 · sections 12–13</p><a class="source-url" href="https://arxiv.org/abs/2609.01600v1">https://arxiv.org/abs/2609.01600v1</a><p><a class="source-url" href="https://arxiv.org/pdf/2609.01600v1">https://arxiv.org/pdf/2609.01600v1</a></p><details><summary>Frozen PDF identity</summary><code>32271c1bd4ccadba70628a6f4ea2867965c6f4b1ff0d4e6554b7de716e621aa0</code></details></div>
<div class="source-entry" id="source-7"><h3>[7] Harness Self-Evolution for Long-Horizon Terminal Agents</h3><p>paper · published 2026-10-20 · version 2610.27435v1 · accessed 2026-12-16 · sections 14</p><a class="source-url" href="https://arxiv.org/abs/2610.27435v1">https://arxiv.org/abs/2610.27435v1</a><p><a class="source-url" href="https://arxiv.org/pdf/2610.27435v1">https://arxiv.org/pdf/2610.27435v1</a></p><details><summary>Frozen PDF identity</summary><code>30d1105c89200d9b32e0c98b67a7187422a9048859a4938d4bacbcf57ea65c56</code></details></div>
<div class="source-entry" id="source-8"><h3>[8] DeepSeek Harness official product</h3><p>product page · published not supplied · version accessed snapshot · accessed 2026-12-16 · sections 1–2,8</p><a class="source-url" href="https://www.deepseek.com/harness/en/">https://www.deepseek.com/harness/en/</a></div>
<div class="source-entry" id="source-9"><h3>[9] DeepSeek Harness official documentation</h3><p>documentation · published living documentation; source analysis frozen to tag · version accessed snapshot · accessed 2026-12-16 · sections 2,8–11</p><a class="source-url" href="https://deepseek-harness.github.io/deepseek-harness/">https://deepseek-harness.github.io/deepseek-harness/</a></div>
<div class="source-entry" id="source-10"><h3>[10] DeepSeek Harness source</h3><p>code · published 2026-12-14 release · version frozen commit · accessed 2026-12-16 · sections 2,8–11,13</p><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/tree/3c8592f5417a5cb74e52832ac656260f3a3b58ee">https://github.com/deepseek-ai/deepseek-harness/tree/3c8592f5417a5cb74e52832ac656260f3a3b58ee</a></div>
<div class="source-entry" id="source-11"><h3>[11] SWE-bench Evaluation Guide</h3><p>official benchmark protocol · published living documentation · version accessed snapshot · accessed 2026-12-16 · sections 15</p><a class="source-url" href="https://www.swebench.com/SWE-bench/guides/evaluation/">https://www.swebench.com/SWE-bench/guides/evaluation/</a></div>
<div class="source-entry" id="source-12"><h3>[12] Terminal-Bench Introduction</h3><p>official benchmark protocol · published living documentation · version accessed snapshot · accessed 2026-12-16 · sections 15</p><a class="source-url" href="https://www.tbench.ai/docs">https://www.tbench.ai/docs</a></div>
<div class="source-entry" id="source-13"><h3>[13] CordisBench reference implementation</h3><p>code · published commit frozen; publication day not archived · version frozen commit · accessed 2026-12-16 · sections 12–13</p><a class="source-url" href="https://github.com/sileod/cordis-bench/tree/9f381c849d3259f22eae0f0e2db9d2c9e4ef008d">https://github.com/sileod/cordis-bench/tree/9f381c849d3259f22eae0f0e2db9d2c9e4ef008d</a></div><h3>Frozen implementation references</h3><ul><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/docs/architecture.md">docs/architecture.md</a><details><summary>File identity</summary><code>3b5e970b3bf2c0540814f52300bdcb827c9d758369583e255afe2327981238cc</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/apps/cli/reference/README.md">apps/cli/reference/README.md</a><details><summary>File identity</summary><code>7965ff243952f162fbb562e89e6702a945870f9d0723b0c5400e93160774afc0</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/core/agent-loop/src/agent.ts">packages/core/agent-loop/src/agent.ts</a><details><summary>File identity</summary><code>6e898110ede40ecd996d4a2fdc3441a8b4318b5a89ce8f90af521de4b93d3ae2</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/core/tools/src/step.ts">packages/core/tools/src/step.ts</a><details><summary>File identity</summary><code>db6352333effca7fbc23a93702fa55a174608416899eaab2572e255d10b64a2b</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/core/tools/src/pipeline.ts">packages/core/tools/src/pipeline.ts</a><details><summary>File identity</summary><code>e17b27f23cbbd6e11ab9bb1b7e86005430e52be1db988193deb33badddc3c070</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/core/session/README.md">packages/core/session/README.md</a><details><summary>File identity</summary><code>2a50cf32eea61c20e95953ff15bd57f7f083e746217f2818ac92109e880d62d2</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/compaction/compaction-basic/README.md">packages/compaction/compaction-basic/README.md</a><details><summary>File identity</summary><code>b8c464de4340b545c0f08b5e596d56243887c1c560addecee20a4565e908bea9</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/subagent/subagent/README.md">packages/subagent/subagent/README.md</a><details><summary>File identity</summary><code>b3b2518f6f33a63331ade835495a941559d417c7598e17ea44ee61e2c71f61a2</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/team/agent-team/README.md">packages/team/agent-team/README.md</a><details><summary>File identity</summary><code>e207b365cc2651a07dbf55022f2e47d01e605824b6be64773a97edf8f08d584e</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/ptc-runtime/ptc-runtime-node/README.md">packages/ptc-runtime/ptc-runtime-node/README.md</a><details><summary>File identity</summary><code>05110737f1d9000f1ef1755f05bde814fd1f146f239939af1b4334ca88c03aaa</code></details></li><li><a class="source-url" href="https://github.com/deepseek-ai/deepseek-harness/blob/3c8592f5417a5cb74e52832ac656260f3a3b58ee/packages/sandbox/sandbox-local/README.md">packages/sandbox/sandbox-local/README.md</a><details><summary>File identity</summary><code>79f54cd56b92bac8beb540680ccc97cba277b792c8e41950741c04b75251b57c</code></details></li></ul>
