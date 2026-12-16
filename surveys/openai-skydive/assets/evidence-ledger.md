# OpenAI Skydive: evidence and verification ledger

Cutoff and access date: 2026-12-16. Article: `https://howieyin.github.io/surveys/openai-skydive/`.

`sources.json` records full URLs, publication/history dates, exact versions, hashes and article sections. `figures.json` records all crop IDs, source version, PDF file page, printed page, upper-left PDF-point rectangle, DPI, resolution, local path and visual inspection. `formula-inventory.json` preserves every displayed and inline LaTeX expression. Code identities are in `evidence/code/snapshots.json`. Original PDFs and archived source HTML remain in the workspace, outside the public Git commit.

## Source hierarchy and scope

Official OpenAI pages establish product availability and its disclosed behavior. Their performance statements remain official reports; no independent Skydive model-task experiment was performed. Original papers explain adjacent research mechanisms, not undisclosed Skydive implementation. Official research repositories establish reproducibility entry points; only explicitly named community software checks were executed. Third-party promotional claims and GitHub popularity do not establish performance.

Eight papers span grounding, native GUI policies, desktop trajectory training, streaming video, asynchronous interaction, full-duplex audio and long-horizon task evaluation. General DOM-agent history, robotics control and all realtime multimodal models are outside the declared scope. The previous DeepSeek Harness survey is linked to explain the substantive difference in this article.

## Paper coverage and original evidence

| Source / first public date / used version | Mechanism and original location | Figures in article | Result evidence | Section and boundaries |
|---|---|---|---|---|
| [1] SeeClick / 2024-01-17 / v2, 2024-02-23 | GUI grounding pretraining and adaptation, Figure 2 | S01 PDF/printed p.3; S02 p.5 | Table 1, ScreenSpot, 53.4% vs Qwen-VL 5.2%, 9.6B | §5. Point-in-box accuracy; static localization, not task acceptance |
| [2] UI-TARS / 2025-01-21 / v1 | Perception/action/reasoning, Figure 4; online bootstrapping, Figure 7 | U01 p.14; U02 p.20; U03 p.26; U04 p.27 | Table 9 and Figure 8: SFT/DPO, 15/50-step rows, Best-of-N | §6. Screenshot-only, three-run average; do not merge budgets or interpret thinking as always helpful |
| [3] OpenCUA / 2025-08-12 / v3, 2025-10-04 | AgentNet collection, reflective CoT and training, Figures 2, 5, 6 | C01 p.2; C02–C03 p.6; C04 p.10; C05 p.13 | Table 3, Figure 10 and pass@3 discussion | §7. Figure 6 is a reflective correction example. Figure 10's plotted labels contradict caption/body; preserve both. Data scope introduction differs from §2.3 statistics |
| [4] OSWorld / 2024-04-11 / v2, 2024-05-30 | VM setup, agent interaction and execution evaluators, Figure 2 | O01 p.4; O02 p.10 | Table 5: 72.36% human; 12.24% GPT-4 A11y; screenshot baselines | §13. 369 Ubuntu tasks, 43 Windows analysis tasks; model and observation interfaces differ |
| [5] OSWorld 2.0 / 2026-06-28 / v2, 2026-07-13 | Long-task construction, checkpoints and dynamic updates | B01 p.4; B04 p.5; B02 p.8; B03 p.15 | Figures 2/3/12 and Table 3, v2026.06.24, 500 steps | §13–14. Historical paper release differs from live v2.1. Human median is benchmark context, not paired Skydive speedup |
| [6] VideoLLM-online / 2024-06-17 / v1 | Streaming EOS target, interleaved stream, parallel visual encoder and KV persistence | V01 p.6; V02 p.7; V03 p.9 | Table 1, Ego4D Narration Stream validation, TimeDiff/Fluency/memory/FPS | §8. Current demo frame-token defaults differ from paper. Teaching loss is explicitly simplified, not claimed verbatim |
| [7] JoyAI-VL-Interaction / 2026-06-10 / v2, 2026-09-24 | Foreground response/silence/delegation, memory and runtime | J01 p.3; J02 p.9; J03 p.17 | SVI Table 3, 75 tasks/272 criteria; human/automatic judge agreement | §9. ASR/TTS pluggable. No GPU deployment validation; claimed subsecond latency lacks a reproducible p95 profile here |
| [8] Moshi / 2024-09-17 / v2, 2024-10-02 | Mimi codec, temporal/depth transformer, joint user/model audio and text | M01 p.7; M02 p.13; M03 p.15 | 12.5 Hz frames; 160 ms theoretical and about 200 ms reported audio latency | §10. Audio timing and duplex behavior, not desktop grounding or OS action latency |
| [11] Terra Skydive appendix / added 2026-12-14 | Synchronous two-tier guards; alignment and red-team evaluations | T01 PDF p.45/printed p.44; T02 p.53/52; T03 p.54/53 | Figures 36/37, unnumbered recall and retest tables | §12. Safety report with adapted GUI settings; first/second-tier evaluations are different sample populations |

All 29 crops were examined in five contact sheets and against the frozen paper pages. Complete charts, axes, legends and associated caption material are retained. Source positions and hashes are machine-checked. Crop views do not replace substantive method/result explanations in §§5–10,12–13.

## Quantitative results and conditions

| Result ID | Values / units / direction | Conditions, baseline and primary evidence | Identity / article |
|---|---|---|---|
| R01 | 17× Default; 26× Fastest, lower response time | Same Terra; existing ChatGPT computer use on Fast; seeing new information→click. Absolute ms, sample count, hardware and CI not disclosed, [9] “A new era of computing” | Official report, single source / §4 |
| R02 | About 11→2 min/task; about 5.5 ratio | OSWorld 2.1, accuracy “similar”, exact accuracy unknown, [9] same section | Official report, not independent replication / §4 |
| R03 | SeeClick 53.4%, Qwen-VL 5.2%; +48.2 pp | ScreenSpot, both 9.6B, S02 Table 1 | Paper report / §5 |
| R04 | UI-TARS 72B 18.8→22.7%; 24.6% with 50 steps | SFT vs DPO, 15 steps for first pair; screenshot-only, three runs, U03 Table 9 | Paper report / §6 |
| R05 | OpenCUA 32B 29.7/34.1/34.8%; 72B 39.0/44.9/45.0% | OSWorld-Verified, 15/50/100 steps, C04 Table 3 | Paper report; not directly matched to UI-TARS original protocol / §7 |
| R06 | Pass@1 45.0%; Pass@3 53.2% | OpenCUA 72B, three attempts at least one success differs from one attempt, paper discussion | Paper report / §7 |
| R07 | 6.5/9.6/9.9 for 1/3/5 images; 7.5 L1 at 3 | C05 Figure 10, plotted L2 circles vs L1 square; caption/text disagree with labels | Disputed interpretation recorded; not evidence L1 always wins / §7 |
| R08 | TimeDiff 6.47→2.32 s; Fluency 11.1→42.6% | Interleaved vs streaming, V03 Table 1; Ego4D validation, Fluency strictly correct predicted token ratio | Paper report / §8 |
| R09 | 34.4G→18.2G; 1.5→13.5 FPS | Generation memory/speed, A100, V03 Table 1; not API action latency | Paper report / §8 |
| R10 | Joy overall 53.61; D3 82.88; D2 55.10, 0–100 | J03 Table 3, SVI; sample-level trigger/silence minimum; 83.10% exact judge agreement | Paper report, judge errors matter / §9 |
| R11 | 80 ms/frame, 160 ms theoretical, about 200 ms reported | 12.5 Hz Mimi; Moshi audio model conditions, not desktop OS timing | Paper report and unit conversion / §10 |
| R12 | Severe misalignment 1.35% vs 2.80%, lower better | Skydive vs Codex Terra, adapted GUI settings, T01 Figures 36/37; external communication regresses | Official system-card report / §12 |
| R13 | Tier 1 bio/cyber/misalignment/review 90.3/90.2/82.1/95.2%; tier 2 95.3/90.3/99.6/98.8% | T02 table, baseline respectively 94.6/90.6/80.7/n.a. and 80.0/77.3/99.5/not run; different evaluation populations | Official report; do not multiply or reconstruct confusion matrices / §12 |
| R14 | 6/24 reproduced, 2/24 partial, 16/24 not reproduced | T03; 24 of 31 initial findings retested, 18 people/~400h | Official adversarial retest, not production incidence / §12 |
| R15 | OSWorld human 72.36%, GPT-4 A11y 12.24%, screenshot GPT-4V 5.26% | O02 Table 5; differing model and observation settings | Paper report / §13 |
| R16 | 108 tasks, 31 self-hosted sites, avg 27.25 checkpoints, human median 1.6h | OSWorld 2.0 frozen paper; 69.6% >1h. B01/B04 and task statistics | Paper report / §13 |
| R17 | Opus 4.8 batch binary/partial 20.6/54.8%, ~$72.4/task; GPT-5.5 13.0/49.5%, ~$25.5/task | B02 Table 3, v2026.06.24, 500 steps, 3s waits, AWS CPU us-east-1, Sonnet4.6 judge, budget split | Paper report, not current pricing or actual invoice / §13 |
| R18 | Opus5 v2.1 max/high/xhigh binary 44.33/36.89/33.33%; partial 77.67/68.92/73.11% | [12] frozen official JSON updatedAt2026-12-01, full/500 steps/batch tool/e2e; different effort | Official snapshot, scoped representative results; no Skydive entry / §14 |
| R19 | 409 passed, 3 skipped, 0 failed; 3.382537583s | Opensky0.7.0 fixed commit, Node25.2.1; original npm test log | This study software checks, test doubles / §16 |
| R20 | 88 passed, 0 failed; 11.64s | Freefall0.2.0 fixed commit, Python3.12.2, macOS27.2.1; seven files; MCP1.30.0; environment differences archived | This study software checks; not full suite / §16 |
| R21 | Google setup/action median830.5/1311ms, action913–1577; router3471/1159.5ms,1126–1350 | 4 observations per different model/route, unchanged Opensky JSONL, generated voice/simulated desktop. Connect→ready and final audio block→validated action request | This study reanalysis of third-party real API logs; no actual GUI acceptance / §16 |

## Claim register

| Claim | Support and location | Counterevidence / boundary | Status |
|---|---|---|---|
| Skydive continuously observes desktop and receives raw audio tokens | [9] implementation section; [10] voice-mode guide; [11] appendix introduction | Exact fps, weight architecture, KV policy and private runtime unknown | Confirmed disclosed behavior; internal claims excluded |
| Rapid action response and full-task speed are distinct | [9] two independent experiments; OSWorld2 task protocol [5] | Approximate ratio is not paired independent reproduction | Confirmed metric distinction |
| Hearing a correction does not undo input already sent to the OS | Community cancellation/dispatch paths [15–17], original software checks | No Skydive desktop experiment; suggested recovery protocol labeled analysis | Supported engineering boundary |
| More history and more thinking need controlled evaluation | UI-TARS Figure8; OpenCUA Figure10; live effort rows [12] | Figure10 labels/text conflict; nonmonotonic scores do not establish causal harm | Confirmed need for control; particular causal claims withheld |
| Both tiers' recalls cannot be multiplied into total system recall | [11] different evaluation populations, appendix A.4.2 | No same-sample routing results or FP/FN counts disclosed | Confirmed evidence limitation |
| Smooth demo behavior does not establish accepted task completion | [5] Figure12; execution evaluators [4]; community benchmark method docs | Edited demos and simulated target hits kept separate | Confirmed measurement distinction |
| Community projects are inspectable prototypes, not Skydive replication | [15–17] fixed commits, third-party identity; [9–11] no public full runtime | No matched model, task, accuracy/speed experiment | Confirmed identity; equivalence not asserted |
| Current verified frontier is scoped, not a universal ranking | [12] release/scope/budget/model-type fields | 106-task trajectory and mixed versions excluded from like-for-like rows; no exact Skydive score | Confirmed snapshot; universal SOTA withheld |

## Reproduction and website acceptance

`reproduction/README.md` lists commands and actual environment differences. `reproduction/reanalyze.py` validates observed input types, calculates medians and produces a static scatter plot. It performs no network calls or desktop actions. Original tests remain unchanged in temporary checkouts. No task parameter, user service or application configuration was changed.

Two complete self-review rounds, exact article/manuscript hashes, reader checks and local/live browser evidence are recorded in `reviews.md` and `reviews/`. An A rating requires all hard requirements closed, complete local four-viewport examination and subsequent public deployment verification. Review scoring does not substitute for missing figures or runtime acceptance.
