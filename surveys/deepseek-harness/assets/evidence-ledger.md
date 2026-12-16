# Evidence, paper coverage, results and claims

Access date: 2026-12-16. All reviews are author self-reviews; no independent reviewer was used.
Source IDs follow `sources.json` and the article. Original PDF identities and crop identities are machine checked by the builder. `figures.json` records crop coordinates, resolution, version, original reference, usage chapter and completed visual inspection.

## Paper coverage

| ID / paper | Contribution and relevant original pages | Article | Original crops | Evidence and limit |
| --- | --- | --- | --- | --- |
| 1 ReAct | Feedback loop PDF2–5; controlled QA/FEVER and error analysis PDF6 | §3 | R01–R03 | Frozen PaLM540B few-shot; joint self-consistency has different budget; not resource recovery |
| 2 CodeAct | Program actions and control flow PDF2/4; M3ToolEval PDF5 | §4 | A01–A03 | 82 tasks, zero-shot, max10turns; Python differs from dsh TypeScript; training evidence distinct |
| 3 SWE-agent | ACI PDF1/4; results and ablations PDF6; edit guard PDF7 | §5 | S01–S05 | Full2294/Lite300, budget$4; mean cost successful instances; lint not semantic proof |
| 4 Harness Design | Framework PDF4; policies PDF5–6; results PDF7–11; limits PDF16 | §6 | E01–E05 | 4 models×2benchmarks,176settings; one run/task; action/planning onlyT4/128K |
| 5 Cordis | Local recovery PDF9–16; lifecycle PDF33–34; independence PDF44–46; correspondence PDF58; limits PDF69–74 | §7 | C01–C02 | Global recovery needs independence/commutativity; no controlled overhead measurement |
| 6 CordisBench | Task design PDF1–4; results PDF5–6; fixed-schedule/length reruns PDF12–13 | §12–13 | B01–B06 | 1200questions/240systems;96native; controlled schedules; not coding benchmark |
| 7 RiseHarness | Discovery PDF3–4; setup PDF8; mainresults PDF9; mechanism/ablations PDF10–11; finaltransfer PDF35–36 | §14 | H01–H06 | Fixed weights; finalIR vs bestOO separated; test-based version selection; historicalbaseline reuse |

These seven are the cited papers; uncited discovery candidates remain only in reading/search records. Detailed original-page reading findings: `evidence/research-findings.md`.

## Numerical result ledger

| Result | Value / units and baseline | Condition / locator | Identity / article |
| --- | --- | --- | --- |
| ReAct HotpotQA |27.4% EM vs CoT29.4 | PaLM540B, fewshot,Table1 PDF6 | Paper / §3 |
| ReAct FEVER |60.9% accuracy vs56.3 | same model/protocol,Table1 PDF6 | Paper / §3 |
| Joint QA |35.1%EM | ReAct→CoT-SC,added sampling,Fig2 PDF6 | Paper / §3 |
| Error analysis |ReAct hallucination0 vsCoT56% | 50wrong/50correct each method;Table2 PDF6 | Paper conditional sample / §3 |
| CodeAct M3 |74.4 vs53.7%;5.5vs7.7turns | GPT4-1106,82tasks,max10,Table3 PDF5 | Paper / §4 |
| SWE full |286/2294=12.47% | GPT4Turbo,Table1 PDF6 | Paper / §5 |
| SWE Lite |54/300=18%;shell11/7.33 | demonstration variants;Table1 PDF6 | Paper / §5 |
| SWE lint |18vs15%;+3pp | Table2 PDF6,Lite | Paper / §5 |
| SWE search |18vs12%;+6pp | summarized/iterative,Table2 PDF6 | Paper / §5 |
| SWE windows |18/14.3/12.7% |100lines/30/fullfile,Table2 PDF6 | Paper / §5 |
| SWE history |18vs15%;+3pp |managed/fullhistory,Table2 PDF6 | Paper / §5 |
| Managed context gain |35.7→2.7pp |SWE,32K→128K,averagedT1–4,Fig3 PDF9 | Paper / §6 |
| Recall comparison |15wins/14losses/3ties;−0.36pp |32 T2/T1pairs,PDF8 | Paper / §6 |
| Recall usage |36/64zero;0.007calls/task128K |64 T2+T4settings,PDF8 | Paper / §6 |
| Planning |30B+11.6pp;550B~−2pp/~−30%cost |SWE,T4/128K,Fig6 PDF11 | Paper / §6 |
| Action550B |65.8→69.4%;$2.33→1.11 |alltools→bash,SWE,T4/128K,Fig7 PDF11 | Paper / §6 |
| ActionMistral |68.6→45.4% |sameSWEactioncontrast,Fig7 PDF11 | Paper / §6 |
| Bench totals |1200q;240systems=144formal+96native;528nativeq |PDF3–4 | Paper / §12 |
| Bench effort |31.2→85.4;0→50;2967tokens/q |GPTsize16subset,Fig4 PDF6 | Paper / §12 |
| Bench fixedschedules |81.2→64.4;91.1→69.7%Jaccard |GPT2schedules,size8→32,Table5 PDF12 | Paper / §12 |
| Bench caprerun |20.2→71.2;31.1→45;79.8→84% |Gemini32Koutput,affectedresponses,Table4 PDF13 | Paper / §12 |
| Bench reconfiguration |92/96;56/96;1/96 success |Gemini/GPT/DeepSeek;minimumtargetplan,PDF5–6 | Paper / §12 |
| Native normal |1152/1152 exact runtime/reference |96systems,seeds0/1/2,Cordis4.0.0rc7 | This execution / §13 |
| Native GOLD |1152/1152 target |same96systems,pre-dispose,GOLD | This execution / §13 |
| Native nointervention |35/48size2;16/384size32 |controlledgenerator/scheduleweighted | This execution / §13 |
| Generator time |163.1135056seconds |includesformalgen,IPC,validation,I/O | This execution / §13 |
| dsh contracts |166/166,8files |fixedtag,Node26.15,requirednativeaddon,mockmodel | This execution / §13 |
| Rise TBH |56.75→64%;37→51% |DeepSeekfinalIR,100tasks,4runs,Table1 PDF9 | Paper / §14 |
| Rise TB2main |72.19→79.49;58.43→67.42% |bestobservedOO,89tasks,4runs,Table1 PDF9 | Paper / §14 |
| Rise finaltransfer |75.28/65.17%;+3.09/+6.74pp |frozenfinalIR,Table4 PDF36 | Paper / §14 |
| Rise finalcoverage |85.39vs86.52%Pass@4 |samefinalIRvsbase,Table4 PDF36 | Paper / §14 |
| Rise ablation |64/51 full;57/43noHE;58.5/45noER |TBH,Fig5 PDF10 | Paper / §14 |

## Claim ledger

| Key claim | Source / exact locator | Counterevidence / limit | Status / article |
| --- | --- | --- | --- |
| dsh is official Agent Harness |8product;10README/packagejson |notmodelarchitecture |verified / §1–2 |
| current release prerelease |GitHub release;tag3c8592f;rootpackagejson |developerpreview |verified / §2 |
| tool step fixed identity |10core/tools/src/step.ts:24–46;agent.ts:295–296 |withdrawn unstarted call canUNKNOWN_TOOL |source+tests / §9 |
| messages freeze at boundary |10agent.ts:709–719;request-freeze.spec.ts |AbortSignal remainslive |source+tests / §9 |
| pipeline not always all3phases |10pipeline.ts:26–40,315,426,624 |missingdefinition finalresultbypasses |source / §9 |
| append-only events vsprojection |10core/sessionREADME;compaction-basicREADME |not external deterministicreplay |source+resumetests / §10 |
| completeconfigreplacement |10apps/cli/referenceREADME:13 |notdeepmerge;defaultspluginspecific |source / §8 |
| HMR dependsprofile |sameREADME:17 |bundlemembershiprestart |source / §8 |
| PTC TypeScriptNode |10ptc-runtime-nodeREADME |notPythonCodeAct;memorybudgetsnotweights |source / §11 |
| teamCAS /sharedcheckout |10team/agent-teamREADME |notworktree/merge/filetransaction |source / §11 |
| hostplugin vs toolsandbox |10docs/subsystems/sandbox/extensions; sandbox-localREADME |OSconfinementnotarbitraryhostJS |source / §11 |
| permissions dependentry |10apps/cli/referenceREADME:125 |workspacewritereads/networkunconfined;sdkminimalfullaccess |source / §11 |
| upload defaults |sameREADME:131 |localUIdoesnotimplylocalonlydata |source / §11 |
| headless exitstatus |sameREADME:38 |completed≠businessacceptance |source / §15 |
| localrecover vs globalindependence |5PDF9–16,44–46 |overlappingoldvaluecleanupcounterexample |paper+actualtrace / §7,12–13 |
| adoptionnotperformance |5PDF69–70 |overheadfuturework |verified / §7 |
| no universallybestinterface |4Fig7PDF11;7Fig7PDF11 |models/tasks/protocolsdiffer |bounded interpretation / §6,14 |
| risingruntimeagreementnotrisingrestoration |actualsize-results,trace |controlled schedules/generator |verified / §13 |
| testscore versionselectionoptimism |7Table1PDF9;C.3PDF35;Table4PDF36 |not usedforcodechanges;stillbesttestpick |verified / §14 |
| noverifiedofficialdshSOTArank |availableofficialproject+papercoverage |no sameprotocol comprehensiveleaderboard |explicitlimit / §16 |

## Formulas and originality

Six displayed formulas and 29 inline expressions retain LaTeX and MathML annotations in `formula-inventory.json`. The policy, inverse-composition, log/projection and timing equations are explicitly teaching/attribution models with assumptions in their adjacent paragraphs. Jaccard and Pass definitions express the benchmark protocols. Five original SVG diagrams supplement, and never replace, the original paper screenshots.

## Browser and review identities

`manifest.json` holds exact article/manuscript/asset hashes. `reviews/local/*.json` stores target-scoped, four-viewport checks and screenshots; no user-owned tabs were navigated or resized. Final content review, issue closures and scores are in `reviews.md`. Public deployment verification is separate from local admission.
