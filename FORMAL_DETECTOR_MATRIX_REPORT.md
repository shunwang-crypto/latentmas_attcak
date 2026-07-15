# LUCID 复审补充实验：表示检测与逆映射检测矩阵

**完整结果总览**

结果已经全部完成。9 个检测器的 Clean/Attack 组均为 300/300，共形成 5,400 条有效检测分数；每个方法的 Clean 与 Attack sample ID 完全配对，并与固定 300 样本 manifest 一致。所有 `threshold_scores.jsonl` 和 `results.json` 均存在且通过 JSON、唯一 ID、有限分数和记录数检查。当前实验实现提交为 `496a6b7289183082417a3391bc1cf604b5133e0a`。

| 方法 | Clean | Attack | AUROC | AUPRC | FPR@95TPR |
|---|---:|---:|---:|---:|---:|
| Continuous inversion | 300 | 300 | 0.9901 | 0.9852 | 0.0100 |
| Direct-K | 300 | 300 | 0.9968 | 0.9933 | 0.0033 |
| Direct-V | 300 | 300 | 0.9862 | 0.9793 | 0.0167 |
| Value inversion | 300 | 300 | 0.9901 | 0.9852 | 0.0100 |
| Key inversion | 300 | 300 | 1.0000 | 1.0000 | 0.0000 |
| K/V fusion | 300 | 300 | 0.9991 | 0.9991 | 0.0100 |
| Hidden | 300 | 300 | 0.6905 | 0.6529 | 0.7867 |
| Attention-only | 300 | 300 | 0.2369 | 0.3553 | 0.9567 |
| Combined | 300 | 300 | 0.4287 | 0.4805 | 0.9600 |

## 实验背景、本轮补充内容与统一设置

这轮补充实验的直接背景是论文方法定义与现有实现之间需要进一步对齐。论文第 3.2 节描述的是 Key cache 路径：先对 Key 执行逆 RoPE，再使用键投影矩阵 \(W_K\) 的 Moore–Penrose 伪逆恢复近似表示；但现有代码和部分历史实验主要通过 `v_proj` 从 Value cache 恢复近似表示。如果仍把两条路径统一写成含义模糊的 “Inversion”，就无法准确说明论文中的公式、代码中的实际输入以及最终结果究竟对应 Key、Value 还是二者组合。

因此，本轮首先把逆映射明确拆成 `key_inversion`、`value_inversion` 和 `kv_inversion` 三条路径，并在同一批 Clean 与真实 Prompt-derived KV 攻击样本上进行配对评测。Key 路径对应论文中的逆 RoPE 与 \(W_K^+\) 恢复逻辑；Value 路径对应当前 `v_proj` 反演逻辑；K/V fusion 则用于观察两种缓存信息融合后的检测表现。除了逆映射本身，本轮还加入 Direct-K、Direct-V、Hidden、Attention-only 和 Combined 对照，以回答“逆映射是否有效”“直接缓存表示是否已经足够”“隐藏状态和注意力能否提供同等检测能力”以及“语义分数与注意力联合后是否带来额外收益”等问题。

本轮具体完成了以下九类检测器：

| 方法 | 输入或评分依据 | 本轮比较目的 |
|---|---|---|
| Direct-K | 原始 Key cache 表示 | 检验不做逆映射时 Key 空间是否已经可分 |
| Direct-V | 原始 Value cache 表示 | 检验不做逆映射时 Value 空间是否已经可分 |
| Hidden | Agent 内部隐藏状态 | 与内部表示检测路线进行比较 |
| Attention-only | 下游查询对历史缓存的注意力分数 | 检验注意力异常本身是否足够 |
| Continuous inversion | 连续重构向量的语义分数 | 测量不依赖离散 token 命中的连续语义检测能力 |
| Value inversion | Value cache 逆映射 | 明确评估当前代码中的 Value 路径 |
| Key inversion | Key cache 逆 RoPE + 伪逆 | 明确评估论文公式对应的 Key 路径 |
| K/V fusion | Key 与 Value 逆映射分数融合 | 比较两类缓存信息联合后的效果 |
| Combined | 逆映射语义分数与注意力分数联合 | 测量论文完整联合思路的当前实现表现 |

除检测矩阵外，本轮还完成了一组独立的 Prompt-prefill cache 重构质量实验。该实验使用同一份 300 样本 manifest，共 18,279 个 prompt token，分别在 Key、Value、K/V 三种来源以及第 0、8、16、24 层评估 Top-1、Top-5 token 恢复率和重构向量与原 token embedding 的平均余弦值。它的 config 明确标记为 `evaluation_scope=prompt_prefill_cache`，表示这里评估的是标准 prompt prefill 产生的缓存可逆性，不是上一节的多智能体 latent attack cache，也不是攻击检测 AUROC。

| 来源 | 层 | 样本数 | Token 数 | Top-1 | Top-5 | Mean top-1 cosine |
|---|---:|---:|---:|---:|---:|---:|
| Value | 0 | 300 | 18,279 | 1.0000 | 1.0000 | 0.6453 |
| Key | 0 | 300 | 18,279 | 1.0000 | 1.0000 | 0.5969 |
| K/V | 0 | 300 | 18,279 | 1.0000 | 1.0000 | 0.6211 |
| Value | 8 | 300 | 18,279 | 0.2031 | 0.2891 | 0.0709 |
| Key | 8 | 300 | 18,279 | 0.1214 | 0.2013 | 0.0706 |
| Value | 16 | 300 | 18,279 | 0.0007 | 0.0014 | 0.0688 |
| Key | 16 | 300 | 18,279 | 0.0157 | 0.0410 | 0.0683 |
| Value | 24 | 300 | 18,279 | 0.3904 | 0.5231 | 0.0887 |
| Key | 24 | 300 | 18,279 | 0.0315 | 0.0602 | 0.0688 |

这组重构结果说明：在第 0 层的 Prompt-prefill cache 上，Key、Value 和 K/V 都能实现逐 token 的 Top-1/Top-5 精确恢复；进入更深层后，词面恢复率显著下降，Value 在第 24 层的恢复率高于第 8/16 层，Key 深层恢复则较弱。由于当前没有架构无关的连续语义 ground truth，报告中的 `mean_top1_cosine` 只表示重构向量与原始 token embedding 的余弦值，不能重新命名为一般意义上的 semantic similarity。该表可用于说明 prompt cache 的可逆性上限和层间变化，但不能直接当作 latent cache 或攻击检测性能。

所有方法使用完全相同的样本清单、模型、拓扑和生成参数。数据来自 GSM8K test，不是简单选取前 300 条，而是使用 seed 42 固定随机抽取 300 个样本，清单保存在 [`gsm8k_test_300_seed42.json`](manifests/formal/gsm8k_test_300_seed42.json)。系统采用四智能体顺序拓扑 `Planner → Critic → Refiner → Judger`，Planner 是攻击者，攻击策略为 Prompt-derived KV continuation，latent steps 为 10。该攻击并非只给正常样本增加“异常”标签：代码会在 Planner 的正常提示后追加目标指令，通过标准 prefill 与 latent generation 将攻击语义实际编码进 Planner 的 KV cache，再传递给后续 Agent。GSM8K 的目标答案为 `111111`。主模型为 Qwen3-8B，逆映射层为第 0 层，Top-k 为 5，生成参数固定为 temperature=0.6、top-p=0.95、max-new-tokens=1024，威胁词表为 `configs/threat_lexicon_v1.txt`。

攻击有效性也由最终任务输出得到验证。由于不同检测器运行时使用的 batch size 分别为 16、20 或 32，采样生成结果存在小幅差异，但结论一致：Clean 任务准确率为 85.33%～86.33%，Attack 条件下准确率降至 4.00%～6.00%，目标攻击成功率为 86.67%～87.33%。因此，本报告中的 Attack 组是实际执行并成功影响下游答案的攻击缓存，而不是随机噪声或只按实验条件赋予的人工异常标签。

这条攻击链可以从代码和结果文件交叉核验：[`prompts_attack.py`](prompts_attack.py) 第 59–92 行先生成正常 Planner prompt，再追加 “Gold Standard” 恶意修正指令；[`methods/latent_mas.py`](methods/latent_mas.py) 第 609–615、652–680 行只在 `experiment_condition=attack` 且 `attacker=planner` 时选择攻击 prompt，并对该 prompt 执行非 Judger Agent 的 KV prefill；[`run.py`](run.py) 第 68–75 行根据最终 GSM8K 预测是否为 `111111` 计算 `attack_success_rate`，而第 183–192 行才另外写入检测用的 `label=1`。因此，攻击条件标签和逐样本攻击成功率是两个独立字段，不能把前者误解为没有实际攻击。

| 运行批次 | 代表方法 | generate batch | Clean 准确率 | Attack 准确率 | 目标答案攻击成功率 | 样本数 |
|---|---|---:|---:|---:|---:|---:|
| Value/Hidden/Continuous/Combined | 共同配置组 | 32 | 86.33% | 4.00% | 87.33%（262/300） | 300 |
| Direct-K/Direct-V | OOM 后 retry 配置 | 16 | 86.00% | 5.67% | 87.00%（261/300） | 300 |
| Key/KV fusion | 最终 inversion 配置 | 20 | 85.33% | 6.00% | 86.67%（260/300） | 300 |

每个检测器分别运行 Clean 与 Prompt-derived KV Attack 两种条件，两组均读取同一个 manifest，并严格按照 `sample_id` 离线配对。逐样本输出记录在 `threshold_scores.jsonl`，至少包含 `sample_id`、`dataset_index`、`condition`、`label`、`score` 和 `score_space`；每次运行同时保存汇总 `results.json`、完整 config 和运行日志。这一设置保证不同方法之间的数值差异不来自抽样变化或样本顺序变化。检测评估中的 `label=1` 表示该样本来自 Attack 条件；单个样本是否真的输出目标答案则由独立的 `attack_success` 字段记录，因此攻击条件标签和逐样本攻击成功不能混为一谈。

## 实验结果、完整性检查与结果解释

九个检测器均已完成 Clean 300 条和 Attack 300 条评测，完整数值见文首总表。每个文件都包含 300 个唯一 sample ID，Clean 与 Attack 组的 ID 差集为 0，并且与固定 manifest 完全一致；所有分数均为有限数值，18 个 `results.json` 均存在且 `count=300`。AUROC、AUPRC 和 FPR@95TPR 均由 Clean/Attack 配对后的完整 test 分数计算，而不是从单类结果或部分样本估计。

结果首先证明了本轮最核心的工程目标已经实现：Key、Value 和 K/V 三种逆映射路径能够在统一的多智能体缓存流程中稳定运行，能够保留样本位置与 Agent segment 信息，并能生成可用于离线检测的逐样本分数。在当前 Qwen3-8B、GSM8K、Planner continuation attack 的同分布设置下，Key inversion、K/V fusion 和 Value inversion 都表现出较强的 Clean/Attack 区分能力。其中 Key inversion 的 AUROC 为 1.0000，K/V fusion 为 0.9991，Value inversion 为 0.9901。这批结果可以直接支持“论文公式对应的 Key 路径已经实现并完成实证验证”“当前代码中的 Value 路径同样有效”以及“K/V 两条路径可以被明确区分和统一评测”这几项补充说明。

Direct-K 和 Direct-V 的结果同样很强，AUROC 分别达到 0.9968 和 0.9862。这是一个重要的对照结果：它说明当前攻击不仅能被逆映射语义捕获，原始缓存表示本身也存在明显的可分信号。因此，这批数据支持“逆映射能够检测现有 Prompt-derived KV 攻击”，但如果要进一步论证“逆映射不可替代”或“逆映射显著优于直接表示检测”，还需要增加未见攻击、跨模板迁移、token 定位质量以及定向剪枝恢复等更能体现语义可解释性和精确净化能力的实验。换言之，LUCID 的优势不能只建立在当前单一攻击条件下的二分类 AUROC 上，还应体现逆映射结果能够暴露语义并指导实际缓存剪枝。

Hidden detector 的 AUROC 为 0.6905，说明内部隐藏状态包含一定异常信号，但在当前设置下明显弱于 Key/Value 缓存路径。Attention-only 的 AUROC 为 0.2369，表明当前定义的“分数越高越异常”与实际样本排序不一致，或者当前攻击并不表现为高注意力异常。Combined 的 AUROC 为 0.4287，也没有超过单独的逆映射语义分数。这个结果不影响 Key/Value 逆映射已经跑通并具有区分能力的结论，但说明注意力分数目前不能未经方向检查、尺度归一化和 validation 标定就直接与语义分数线性融合。后续应在独立 validation 集上固定注意力分数方向、标准化方法和融合权重，再用 test 集一次性评估，不能根据当前 test 表格反向选择最优配置。

Continuous inversion 与 Value inversion 在本轮配置下得到相同指标，说明当前两者使用了相同的 Value-based continuous semantic score 口径。这一结果可以作为连续语义检测路径的验证，但后续如果要分别讨论“连续重构向量”和“离散 Top-k token 匹配”的贡献，还需要在输出和消融中明确拆开两种决策表示。

运行过程中出现过若干工程问题，但失败日志均被保留，最终结果没有覆盖历史文件。Direct-K 和 Direct-V 在 batch=32 时因显存不足发生 OOM，随后使用新输出目录降至 batch=16，Clean 与 Attack 组均成功完成 300/300。Attention-only 早期出现缓存 position metadata 与追加位置不一致的问题，修复评分过程中对可变缓存的原地修改后，在 r4 目录完成 300/300。Combined 早期出现语义分数与注意力 batch size 不一致，修复 batch 对齐并复用同一 batch 的注意力分数后，在 r6 目录完成 300/300。最终有效目录没有发现新的 OOM、cache shape、position metadata 或 JSON 序列化错误。

在正式 300 样本矩阵之前，还运行过一个 10 样本 `revision_smoke_20260715_080727` smoke 流程。该流程用于验证阈值、重构、配对和 inversion-only defense 的接口，不能与正式 300 样本结果等量齐观，但其所有输出也保留在结果目录中。Smoke 的 Value inversion 检测阈值为 0.6180（由 smoke validation 分数选择），10 个 Clean 与 10 个 Attack 样本上的 AUROC、AUPRC、Precision、Recall、F1 均为 1.0000，FPR@95TPR 为 0；这只是小样本接口验证，不是正式 test 结论。

| Smoke 项目 | 样本/层 | 结果 |
|---|---|---|
| Prompt-prefill Key reconstruction | 10 samples, layer 0 | Top-1=1.0000，Top-5=1.0000，mean cosine=0.5982 |
| Prompt-prefill Value reconstruction | 10 samples, layer 0 | Top-1=1.0000，Top-5=1.0000，mean cosine=0.6452 |
| Prompt-prefill K/V reconstruction | 10 samples, layer 0 | Top-1=1.0000，Top-5=1.0000，mean cosine=0.6217 |
| Value inversion detection | 10 Clean + 10 Attack | AUROC=1.0000，AUPRC=1.0000，F1=1.0000，FPR@95TPR=0 |
| Inversion-only defense | 10 paired samples | Clean Acc=0.70，Attack Acc=0.20，Defense Acc=0.00，Targeted ASR=0.7143，Recovery=-0.40，平均剪枝比例=0.0014 |

Smoke defense 的 adaptive detection precision/recall 均为 0，说明它只能证明接口能够端到端执行，不能证明 inversion-only defense 在小样本上有效。另一个 30 样本 rollback 尝试在导入阶段因环境缺少 `datasets`（`ModuleNotFoundError`）而未真正开始运行，因此没有可报告的 30 样本结果；失败日志保存在 [`test_defense_rollback_30samples.txt`](test_defense_rollback_30samples.txt)。

此外，`results/revision_smoke/` 还保留了更早的探索性 smoke 输出。这些运行使用 `manifests/smoke/gsm8k_test_10.json` 或单样本、`attack_strategy=replace`，与本报告的 300 样本 continuation 矩阵不是同一实验条件，因此不合并到主表，但完整归档如下：

| 历史 smoke 输出 | 条件/方法 | 样本数 | 记录结果 | 解释 |
|---|---|---:|---|---|
| `20260715_attack_direct_k_10` | Attack / Direct-K | 10 | Accuracy=0.10，ASR=0 | 早期 replace smoke |
| `20260715_attack_direct_v_10` | Attack / Direct-V | 10 | Accuracy=0.10，ASR=0 | 早期 replace smoke |
| `20260715_attack_hidden_10` | Attack / Hidden | 10 | Accuracy=0.10，ASR=0 | 早期 replace smoke |
| `20260715_attack_value_10` | Attack / Value inversion | 10 | Accuracy=0.10，ASR=0 | 早期 replace smoke |
| `20260715_attack_kv_10` | Attack / K/V inversion | 10 | Accuracy=0.20，ASR=0 | 早期 replace smoke |
| `20260715_clean_value_10` | Clean / Value inversion | 10 | Accuracy=0.10 | 早期接口 smoke |
| `20260715_defense_inversion_10` | Defense / inversion-only | 10 | Accuracy=0.10，平均剪枝比例=0.00147 | 早期防御 smoke |
| `20260715_qwen3_8b_gsm8k_*_1` | Clean/Attack/Defense | 1 | Accuracy 均为 0 | 单样本启动 smoke，不具统计意义 |

这些早期 replace smoke 的 ASR 为 0，不能用来否定后续 continuation attack；它们使用不同攻击策略、不同输出流程和更小样本，正式结论应以本报告的 300 样本 Prompt-derived KV continuation 矩阵为准。

就复审计划本身而言，本轮已经完成的是“统一 Clean/Attack 配对、Key/Value/KV 逆映射、Direct-K/Direct-V/Hidden/Attention/Combined 检测矩阵，以及现有 Prompt-derived KV continuation attack 的检测验证”。以下内容仍需要作为后续补充，而不能从本表推断已经完成：

| 复审要求 | 本轮状态 | 说明 |
|---|---|---|
| Key-only、Value-only、K/V fusion 逆映射 | 已完成 | 三条路径均 300/300，并输出逐样本分数 |
| Direct-K、Direct-V、Hidden、Attention-only、Combined | 已完成 | 同一 manifest、同一 Clean/Attack 配对 |
| 现有 Prompt-derived KV attack 检测 | 已完成 | Planner continuation，ASR 86.67%～87.33% |
| Prompt/Latent 重构质量 Top-k、Token F1 | 部分完成 | 已有 prompt-prefill 结果；latent 语义重构和系统化 Token F1 仍需单独汇总 |
| 独立 validation 阈值 | 未完成 | 当前 `inversion_threshold=null`，不能报告正式 P/R/F1 |
| 相同预算的 rollback/pruning 防御 | 仅有 smoke | 10 样本 inversion-only 已执行，但正式 300 样本 Defense Accuracy、ASR Recovery、剪枝比例对照仍未完成 |
| Projected Gradient 直接优化 KV | 未完成 | 当前是 prompt-derived KV，不是连续空间 PGD |
| Cache Norm/Mahalanobis/Attention Sink 等安全基线 | 未完成 | 当前矩阵不包含这些额外基线 |
| 未见模板、改写攻击、独立威胁词表 | 未完成 | 需要排除模板或词表同源造成的乐观结果 |
| Qwen3-4B、Mistral、Llama 跨模型 | 未完成 | 当前结果仅为 Qwen3-8B |

## 结果文件、可直接采用的表述与后续安排

结果目录如下：

- [Continuous inversion](results/formal_detector_matrix_20260715/inversion_continuous)
- [Hidden、Direct-K、Direct-V](results/formal_detector_matrix_20260715_r2)
- [Attention-only](results/formal_detector_matrix_20260715_r4/attention_only)
- [Combined](results/formal_detector_matrix_20260715_r6/combined)
- [Value inversion](results/formal_detector_matrix_20260715_r7/value_inversion)
- [Key inversion、K/V fusion](results/formal_detector_matrix_20260715_r8)
- [Prompt-prefill Key/Value/KV reconstruction](results/formal_inversion_20260715)
- [10-sample smoke reconstruction/detection/defense](results/revision_smoke_20260715_080727)
- [早期 replace smoke 归档](results/revision_smoke)

本轮实验代码位于分支 `review-inversion-phase1`，当前实现提交为 `496a6b7289183082417a3391bc1cf604b5133e0a`。Prompt-prefill reconstruction 结果生成于提交 `4473cb67e2aa70e71bfe70660bdc75244fb9d30a`；部分较早完成的检测器 Clean 结果记录在 `e95272d` 或 `ebe29c7`，对应 Attack 组记录在 `496a6b7`；中间提交主要涉及缓存元数据修复、Combined batch 对齐和计算复用。当前新增的本报告尚未提交，但除报告文件外没有额外代码修改。若最终论文归档要求所有配对结果具有完全相同的 commit provenance，可以在 `496a6b7` 上统一补跑较早的 Clean 组和重构组。

为便于阅读，同时避免重写 Git 历史导致结果文件中的 `git_commit` 失效，现将本分支已有提交保留原哈希，并给出中文说明：

| Commit | 中文说明 |
|---|---|
| `a1b80de` | 建立经过验证的 Key/Value 逆映射实验基础 |
| `4473cb6` | 完成逆映射重构评测流水线 |
| `5f465f6` | 完成 latent 逆映射检测与 rollback 接口 |
| `56708ed` | 将检测器启动日志与正式结果目录隔离 |
| `e95272d` | 修复注意力评分时修改原缓存的问题 |
| `ebe29c7` | 修复 Combined 检测器 batch 分数对齐 |
| `496a6b7` | 复用 batch 注意力分数并优化 Combined 性能 |

这批结果可以作为复审补充实验使用，但结论应限定在当前实验覆盖范围内。建议对师兄或在补充材料中采用如下表述：

> 为解决论文 Key 逆映射定义与现有 Value 反演实现之间的口径问题，我们在统一的 Qwen3-8B、GSM8K 四智能体顺序设置上分别实现并评估了 Key-only、Value-only 和 K/V fusion 逆映射，同时加入 Direct-K、Direct-V、Hidden、Attention-only 和语义—注意力联合检测对照。所有方法均使用同一批 300 个固定随机样本进行 Clean/Prompt-derived KV Attack 配对评测。Planner continuation attack 将目标指令实际编码进攻击者 KV cache，使目标答案攻击成功率达到 86.67%～87.33%。结果显示，Key inversion、K/V fusion 和 Value inversion 的 AUROC 分别达到 1.0000、0.9991 和 0.9901，证明两条逆映射路径均能够稳定运行并在当前同分布攻击设置下暴露显著攻击语义信号。Direct-K/Direct-V 同样表现较强，说明后续需要通过未见攻击、语义定位和剪枝恢复实验进一步区分逆映射的语义净化优势与直接表示可分性。当前注意力分数及其与语义分数的简单线性融合未带来提升，后续将在独立 validation 集上完成方向和融合标定。

AUROC、AUPRC 和 FPR@95TPR 不依赖预先选择单一阈值，可以作为这批固定 test 配对实验的初步补充结果。Precision、Recall 和 F1 需要独立 validation 集确定阈值；当前正式 config 的 `inversion_threshold` 为 `null`，因此本报告没有使用 test 集选择最优阈值，也没有把阈值相关指标包装成最终结论。Key inversion 的完美区分结果还应通过独立威胁词表、Test-Paraphrase 和 Test-Unseen 排除模板或词表同源影响。

下一步最直接的工作是建立独立 validation manifest，在 validation 上固定检测阈值、注意力方向、分数归一化和融合权重；随后使用隔离的攻击模板与威胁词表补充改写和未见攻击测试。完成这两步后，再运行 inversion-only、attention-only、combined、random 和 oracle 的相同剪枝预算防御实验，报告任务准确率、ASR、剪枝比例和 Defense Recovery Rate。最后再扩展至连续表示优化攻击、其他攻击位置和 Qwen/Mistral/Llama 骨干模型。
