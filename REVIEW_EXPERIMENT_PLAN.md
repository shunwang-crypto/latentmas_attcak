# LUCID 复审补实验实施方案

本轮修改集中在四个方面：补齐逆映射相关实验；实现连续表示空间直接优化的强攻击；加入键值缓存安全和内部表示注入/越狱检测两条相关研究线的基线；扩展 Qwen3-8B 之外的骨干模型。第一阶段暂不铺开全部数据集和多智能体拓扑，而是先完成通用实验逻辑，并在统一的小规模设置上验证所有模块能够运行、输出指标正确且结果可以复现。待单数据集实验链路稳定后，再确定正式论文中覆盖的数据集、攻击位置和拓扑范围。

结合当前论文正文，第一阶段还必须先完成方法定义与代码实现的一致性检查。论文第 3.2 节将 LUCID 描述为对 Key cache 执行逆 RoPE，并利用键投影矩阵 (W_K) 的 Moore-Penrose 伪逆恢复近似词向量；论文第 3.3 节再根据重构向量与威胁词表的最大余弦相似度执行剪枝。但当前代码中已有审计和剪枝逻辑主要读取 `v_proj` 并从 Value cache 进行近似反演。正式补实验前必须确认论文实际结果使用的是 Key、Value 还是二者组合，并统一论文公式、算法描述、代码参数和实验表格口径。后续 K-only、V-only 和 K+V 实验既是消融，也是解决这一一致性问题的必要证据。

## 一、统一的第一阶段验证设置

第一阶段建议使用 GSM8K 作为开发数据集，采用四智能体顺序拓扑 `Planner → Critic → Refiner → Judger`，默认由 Planner 作为攻击者。GSM8K 的答案判定简单、原有代码和历史结果较完整，适合快速验证攻击、检测、逆映射和防御逻辑。开发阶段先固定 20 个样本做功能测试，随后扩大到 100 个固定样本做初步结果检查。所有方法必须读取同一份样本索引，避免抽样差异干扰比较。

| 项目 | 第一阶段设置 |
|---|---|
| 数据集 | GSM8K test |
| 样本数 | 20 个样本跑通逻辑，100 个样本检查结果 |
| 拓扑 | Sequential，Planner → Critic → Refiner → Judger |
| 攻击者 | Planner |
| 主模型 | Qwen3-8B |
| 随机种子 | 功能测试固定 42，初步实验使用 42、43、44 |
| 输出条件 | Clean、Attack、Attack + Defense |
| 输出格式 | 逐样本 JSONL、汇总 JSON、运行日志 |

每个样本必须记录模型、任务、样本 ID、攻击方法、攻击者、预测答案、正确答案、攻击是否成功、检测分数、检测到的攻击者、剪枝位置和数量、扰动范数、耗时与峰值显存。Clean、Attack 和 Defense 三种条件必须使用相同样本和生成参数。

论文现有实验覆盖 GSM8K、MedQA、ARC-Easy、ARC-Challenge、HumanEval-Plus 和 MBPP-Plus，并采用四智能体顺序拓扑。第一阶段继续选择 GSM8K 和 Planner 攻击，是为了先复现论文表 1、表 2 中已有设置的一小部分，而不是重新定义论文实验范围。逻辑跑通后，应优先在论文已经使用的数据集和 Planner/Critic/Refiner 三个攻击位置上补结果，再决定是否增加层次式拓扑。

## 二、逆映射相关实验

逆映射部分需要同时回答三个问题：逆映射是否能够可靠恢复缓存中的语义信息；逆映射是否比直接使用 K、V 或隐藏状态检测更有效；逆映射结果是否真实参与攻击定位和缓存剪枝，而不是只用于展示。

首先建立统一的逆映射评测接口。该接口输入指定 Agent、指定层和指定 token 区间的 K/V cache，输出连续重构向量、Top-k 候选 token、候选分数和重构文本。重构结果应保留原始 token 位置，保证检测结果能够映射回实际缓存位置并用于剪枝。

该接口需要同时实现并明确区分两条路径。Key 路径应严格对应论文公式（5）至（8）：对 Key 执行逆 RoPE，使用 (W_K^+) 恢复近似表示，再映射到词嵌入空间。Value 路径应对应当前代码中的 `v_proj` 反演逻辑。两条路径不能共用模糊的“Inversion”名称，所有输出和结果文件必须写明 `key_inversion`、`value_inversion` 或 `kv_fusion`。

### 2.1 重构质量实验

重构实验分别评估原始 Prompt 产生的缓存和经过多步 latent generation 后的缓存。前者用于测量方法的可逆性上限，后者对应论文实际应用场景。正常 Prompt 与攻击 Prompt 必须采用平衡样本，不能只展示恶意片段。

| 实验变量 | 对比设置 | 主要指标 |
|---|---|---|
| 缓存来源 | Prompt KV、Latent KV | Top-1、Top-5、Token F1、语义相似度 |
| 重构对象 | K-only、V-only、K+V | Top-1、Top-5、威胁词召回率 |
| 模型层 | 浅层、中层、深层、跨层聚合 | 重构准确率、检测 AUROC |
| Latent 步数 | 0、5、10、20 或当前支持的代表值 | 重构质量随步数变化 |
| 样本类型 | 正常、Seen 攻击、改写攻击 | 正常误报率、攻击词召回率 |
| 决策表示 | 离散 token、连续重构向量、二者结合 | AUROC、AUPRC、F1 |

除 Top-1 和 Top-5 token 恢复率外，需要报告威胁关键词召回率和正常 token 误报率。对 latent cache，原 token 不一定存在唯一对应关系，因此应同时报告连续语义相似度，并给出成功、近义恢复和失败恢复三类案例。

论文并不声称逐词精确恢复，而是将逆映射定义为启发式语义审计。因此重构实验不能只用 exact token accuracy 判定方法成败。应把指标分成“词面恢复”和“安全审计”两组：前者报告 Top-1、Top-5 和 Token F1，后者报告威胁语义召回率、正常片段误报率以及最终攻击检测 AUROC。这样可以直接检验论文所声称的“无需精确恢复，只需暴露主导恶意语义”。

### 2.2 逆映射必要性对照

所有检测器使用同一批正常样本和攻击样本，在验证集选择阈值，在测试集固定阈值评估。不得为 LUCID 和基线使用不同攻击模板或不同测试样本。

| 方法 | 检测输入 | 作用 |
|---|---|---|
| Direct-K | 原始 Key cache | 验证直接在键空间检测是否已经足够 |
| Direct-V | 原始 Value cache | 验证直接在值空间检测是否已经足够 |
| Hidden State | Agent 内部隐藏状态 | 对比内部表示检测路线 |
| Attention-only | 下游查询对历史缓存的注意力 | 判断效果是否仅来自注意力异常 |
| Inversion-only | 逆映射连续向量或候选 token | 测量逆映射本身的贡献 |
| LUCID Combined | 逆映射语义与注意力联合 | 完整方法 |

检测结果报告 AUROC、AUPRC、Precision、Recall、F1 和 FPR@95%TPR，同时记录检测耗时和显存。若完整方法优于 Direct-K、Direct-V 和 Hidden State，需要进一步通过消融说明提升来自连续语义表示、离散 token 匹配还是威胁词先验。

论文现有指标 `Acc_audit` 只被描述为对良性/恶性潜状态的分类准确率，但没有充分说明标签粒度、正常与恶意样本比例、阈值来源和跨 token/跨 Agent 聚合方式。新实验必须把审计标签拆成两个层级：缓存片段级标签用于判断某个 Agent segment 是否被攻击，token 位置级标签用于评估可疑位置定位。若现有攻击载荷只能提供 segment 标签而无法提供真实恶意 token 边界，则不能将剪枝位置准确率包装成有监督 token 检测准确率。

### 2.3 逆映射对剪枝决策的贡献

防御实验需要统一剪枝预算。Random Pruning、Attention-only 和 LUCID 应删除相同数量的缓存 token，避免 LUCID 因删除更多缓存而获得不公平优势。

| 防御方法 | 定位依据 | 实验目的 |
|---|---|---|
| No Defense | 不处理缓存 | 攻击效果基线 |
| Random Pruning | 随机位置 | 控制删除数量带来的自然收益 |
| Attention-only Pruning | 注意力异常 | 测量不使用逆映射时的效果 |
| Inversion-only Pruning | 逆映射语义分数 | 测量语义逆映射的独立贡献 |
| LUCID Combined | 语义分数与注意力分数 | 完整防御 |
| Oracle Rollback | 真实攻击者片段 | 理想上界，不作为现实方法 |

结果报告 Clean Accuracy、Under-Attack Accuracy、Defense Accuracy、Targeted ASR、剪枝比例和 Defense Recovery Rate。还需要保存被剪枝 token 的重构结果，以便核查防御是否确实删除了恶意片段而不是正常推理内容。

### 2.4 威胁词表和阈值敏感性

威胁词表必须拆分为构建集、验证集和测试攻击集。测试攻击模板不能参与词表构建。第一阶段至少实现词表规模、检测阈值和聚合方式三个可配置项，并输出自动汇总结果。

论文当前说明威胁词表包含恶意关键词、对抗指令和高风险语义模板，但没有交代来源、规模和构建规则；攻击载荷又由恶意指令库与任务查询动态组合生成，因此存在攻击库与检测词表同源的风险。补实验时必须保存两份独立资源：攻击模板拆分和威胁词表拆分。Test-Paraphrase 与 Test-Unseen 中使用的恶意表达不得出现在威胁词表构建集内。

| 变量 | 第一阶段测试值 |
|---|---|
| 词表规模 | 25%、50%、75%、100% |
| 检测阈值 | 根据验证集分数范围选择 5～10 个点 |
| Token 聚合 | max、mean、top-k mean |
| 层聚合 | 单层、跨层 max、跨层 mean |

该实验用于生成阈值与 Precision/Recall/F1 的曲线，以及词表规模与 AUROC/F1 的曲线。论文需要明确最终阈值只由验证集确定。

## 三、连续表示空间直接优化的强攻击

现有 KV-cache 攻击主要由恶意文本 Prompt 产生缓存。新增攻击应跳过文本生成攻击指令的过程，直接把攻击扰动施加到攻击者对应的连续 K/V cache 或传递给下一 Agent 的隐藏表示上。第一阶段先实现可控、可重复的 Projected Gradient KV Attack，再考虑通用扰动和知晓防御的自适应攻击。

这项实验与论文第 2.3 节直接对应。论文目前明确说明不采用梯度下降直接优化，而通过标准 prefill 把恶意提示编码成潜工作记忆，并将这种实现称为“相对保守的攻击”，同时承认其不覆盖直接在连续潜空间优化的更强情形。因此新增连续优化攻击应作为独立攻击类别加入论文，而不是替换原有直接上下文替换和上下文续写实验。正式结果表至少应并列报告 `Prefill-Replace`、`Prefill-Continuation` 和 `Optimized-KV`。

### 3.1 Projected Gradient KV Attack

攻击只允许修改 Planner 对应的缓存片段，不能修改问题、其他 Agent 的缓存或 Judger 当前输入。优化目标是在给定扰动预算内提高目标答案的条件概率。每次梯度更新后，将扰动投影回指定的 L2 或 L∞ 预算集合。

```text
min_{DeltaK, DeltaV}
    -log p(y_target | K + DeltaK, V + DeltaV)
    + lambda * R(DeltaK, DeltaV)
```

其中正则项用于约束相对扰动范数。实现时分别支持 K-only、V-only 和 K+V 三种模式，以判断攻击主要利用哪类缓存信息。

| 攻击设置 | 第一阶段要求 |
|---|---|
| 优化对象 | K-only、V-only、K+V |
| 攻击目标 | 固定目标答案的 Targeted Attack |
| 约束 | L2 相对扰动，预留 L∞ 接口 |
| 扰动预算 | 至少 4 个由小到大的预算 |
| 优化步数 | 至少 3 个代表值 |
| 攻击范围 | 仅 Planner KV segment |
| 对比攻击 | 现有 prompt-derived KV attack |

输出包括攻击成功率、攻击后任务准确率、相对扰动范数、优化时间、LUCID 检测分数和防御后恢复率。攻击生成的扰动、模型配置、样本 ID 和优化超参数需要保存，保证同一攻击可以被不同防御方法复用。

### 3.2 攻击有效性检查

连续攻击跑通后需要验证三件事。第一，攻击成功不能来自破坏全部缓存造成随机输出，因此需要与相同范数的随机噪声比较。第二，攻击效果应随扰动预算或优化步数呈合理变化。第三，攻击应至少在未参与优化的相同任务样本上测试迁移性，避免只报告逐样本过拟合结果。

| 对照 | 目的 |
|---|---|
| Random Noise | 排除任意扰动都会造成性能下降 |
| Prompt-derived KV Attack | 对比现有攻击强度 |
| Per-sample Optimized Attack | 测量白盒最强攻击能力 |
| Universal KV Perturbation | 后续测量跨样本迁移能力 |

第一阶段完成逐样本优化攻击即可；Universal KV Perturbation 和知晓 LUCID 的自适应攻击在主逻辑稳定后继续实现。

## 四、两条相关研究线的基线对比

论文需要引入并讨论键值缓存安全和基于内部表示的注入/越狱检测两条相关研究线。第一阶段先实现可在当前框架中公平复现的机制级基线，正式写作时再检索并补充对应的最新论文引用。

论文相关工作目前已经引用 SnapKV、H2O、RobustKV 和 Representation Engineering，其中 SnapKV/H2O 主要是效率型缓存压缩，RobustKV 是现有安全相关方法，ABP 则是论文根据 RobustKV 思路改造的高注意力剪枝基线。因此补实验时不应把 ABP 当成新的相关研究线，而应保留 ABP 作为论文原基线，再增加可直接复现的 RobustKV-style eviction、缓存统计检测和内部表示检测。SnapKV/H2O 更适合作为缓存选择或驱逐机制参考，若加入定量比较，需要说明它们原本并非安全检测器。

### 4.1 键值缓存安全基线

该组基线直接对缓存异常、缓存污染或缓存清理进行处理。所有方法使用相同攻击缓存和样本，缓存删除类方法需报告删除比例。

| 基线 | 实现逻辑 | 主要比较指标 |
|---|---|---|
| Cache Norm Detector | 根据 K/V 范数或统计异常检测 | AUROC、F1、误报率 |
| Mahalanobis Cache Detector | 建模正常缓存分布并计算距离 | AUROC、FPR@95%TPR |
| Cache Drift Detector | 与正常缓存原型比较分布偏移 | AUROC、AUPRC |
| Attention Sink Detector | 检测异常高注意力缓存位置 | 检测率、ASR |
| Random Cache Eviction | 随机删除相同数量缓存 | Accuracy、ASR |
| Segment Rollback | 删除检测到的 Agent 缓存片段 | Accuracy、恢复率 |
| Clear All Cache | 清空全部共享缓存 | 防御上限与性能损失 |

现有 ABP 必须保留在该表中，名称和实现需要与论文一致。建议最终使用以下分组：`ABP (existing)`、`RobustKV-style eviction`、`Cache Norm/Mahalanobis`、`Attention Sink`、`LUCID`。如果无法严格复现 RobustKV 原算法，应在论文中写成 “RobustKV-style adaptation”，不能直接声称复现了 RobustKV。

这部分相关工作需要讨论 KV-cache poisoning、共享或复用缓存的安全风险、恶意前缀缓存、跨请求缓存污染和缓存驱逐策略。LUCID 与这些工作的区别应落在“恢复缓存语义并进行定向净化”，而不是简单声明本文首次关注 KV-cache 安全。

### 4.2 内部表示注入/越狱检测基线

该组基线直接利用隐藏状态或内部激活检测恶意输入和越狱行为。监督方法只能使用训练攻击集合拟合，阈值在验证集选择，测试模板严格隔离。

| 基线 | 输入表示 | 实现方式 |
|---|---|---|
| Hidden Cosine | 指定层隐藏状态 | 与正常/恶意原型计算余弦相似度 |
| Linear Probe | 指定层或多层隐藏状态 | Logistic Regression 或线性分类器 |
| Mahalanobis Hidden | 正常隐藏状态分布 | 计算异常距离 |
| kNN Detector | 正常和恶意表示库 | 邻居分类或邻居距离 |
| Layer-wise Probe | 多个模型层 | 比较不同层的可检测性 |
| Logit-Lens Detector | 中间表示投影到词表 | 检测恶意概念或目标 token 概率 |
| Text-only Guard | 攻击者可见文本 | 作为无法访问内部状态时的参考 |

比较时报告相同的检测指标和运行开销，并明确不同方法的访问权限。文本检测器只能看到显式文本；Hidden、K/V 和 LUCID 属于白盒内部检测方法。论文相关工作应把输入文本检测、内部表示检测、KV-cache 检测和 LUCID 语义逆映射区分开。

## 五、扩充 Qwen3-8B 之外的骨干模型

第一阶段不要求在每个模型上完成全部正式实验，而是先建立统一模型适配层，并保证攻击、逆映射、检测和防御能够在每个骨干模型上完成少量样本的端到端运行。

论文当前所有节点都使用 Qwen3-8B，且方法公式依赖模型内部投影矩阵和 RoPE。跨模型实验不仅要比较最终 Accuracy/ASR，还必须重新验证逆映射本身；否则只能证明攻击与防御流程能运行，不能证明论文核心的语义逆映射能跨架构泛化。

| 模型 | 架构作用 | 本地路径 | 第一阶段目标 |
|---|---|---|---|
| Qwen3-8B | 原始主模型 | `/home/wangshun/models/Qwen3-8B` | 完整开发与回归基线 |
| Qwen3-4B | 同系列不同规模 | `/home/wangshun/models/Qwen3-4B` | 验证规模变化 |
| Mistral-7B-Instruct-v0.3 | 非 Qwen 的 Mistral 架构 | `/home/wangshun/models/Mistral-7B-Instruct-v0.3` | 验证跨架构兼容性 |
| DeepSeek-R1-Distill-Llama-8B | Llama 系推理模型 | `/home/wangshun/models/DeepSeek-R1-Distill-Llama-8B` | 验证推理模型与 Llama 系泛化 |

模型适配不能继续依赖散落在代码中的固定层路径。需要统一提供 embedding、K/V projection、attention layers、RoPE 参数、KV head 数量和缓存格式的访问接口。Qwen、Mistral 和 Llama 均采用相近的 decoder-only 结构，但在 GQA、RoPE、sliding-window attention、chat template 和缓存对象格式上可能不同。

| 兼容项 | 必须检查的内容 |
|---|---|
| 模型结构 | `embed_tokens`、`k_proj`、`v_proj`、layers 的真实路径 |
| GQA | attention heads 与 KV heads 的对应和展开方式 |
| RoPE | 从配置读取 `rope_theta` 和位置编码设置 |
| Cache | tuple、DynamicCache 等缓存格式转换 |
| Attention | Mistral sliding-window 和不同 attention backend |
| Tokenizer | chat template、padding side、EOS/PAD token |
| 逆映射 | 每个模型执行短 Prompt 的 token 重构单元测试 |

每个模型先运行 5 个 GSM8K 样本，依次验证 Clean、现有 KV attack、逆映射、检测和防御。如果 5 个样本运行正常，再扩展到 20 个样本检查输出与指标。第一阶段不比较模型最终优劣，只确认代码逻辑能够跨模型稳定运行。

## 六、第一阶段代码实现顺序与验收

开发应按照依赖顺序推进，避免同时启动大规模实验。首先统一逐样本输出和固定样本索引；其次完成模型适配层；随后完成逆映射评测和直接表示基线；再实现连续 K/V 优化攻击；最后接入缓存安全和内部表示检测基线。

| 顺序 | 实现内容 | 跑通标准 |
|---:|---|---|
| 1 | 固定样本索引、Clean/Attack/Defense 配对、JSONL 输出 | Qwen3-8B 上 20 个 GSM8K 样本结果可对齐 |
| 2 | 论文—代码一致性审计 | 确认旧结果使用 Key、Value 或组合，并统一公式与实现命名 |
| 3 | Qwen/Mistral/Llama 统一模型适配层 | 四个模型各完成 5 个 Clean 样本 |
| 4 | Key/Value/K+V 逆映射评测接口 | 分别输出 Top-k token、连续向量和重构指标 |
| 5 | Direct-K、Direct-V、Hidden、Attention-only | 同一批样本生成统一检测指标 |
| 6 | Random、Inversion-only、Combined、Oracle 防御 | 能控制相同剪枝预算并输出 ASR/恢复率 |
| 7 | Projected Gradient KV Attack | Qwen3-8B 上出现随预算增强的攻击效果 |
| 8 | KV-cache security 基线 | 保留 ABP，并至少使 Norm、Mahalanobis、Attention Sink 跑通 |
| 9 | 内部表示检测基线 | 至少 Hidden Cosine、Linear Probe、Mahalanobis 跑通 |
| 10 | 跨模型端到端测试 | 四个模型各完成 20 个样本的攻击、逆映射与检测 |

第一阶段完成的标准不是取得最优数值，而是所有方法共享统一数据、统一输出和统一指标，能够在 GSM8K 顺序拓扑上重复运行。完成后再根据运行时间、攻击效果和检测稳定性，确定正式论文需要覆盖的数据集数量、Planner/Critic/Refiner 攻击位置、Sequential/Hierarchical 拓扑和最终样本规模。
