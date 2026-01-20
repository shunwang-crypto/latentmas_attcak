# 文档导航指南

## 🎯 快速开始

1. **第一次用？** → 阅读 [README.md](README.md)
2. **想快速测试？** → 运行 `bash run_attack.sh planner`
3. **想了解攻击方式？** → 阅读 [ABOUT_CONTINUATION_ATTACK.md](ABOUT_CONTINUATION_ATTACK.md)

---

## 📚 文档地图

### 核心文档

| 文档 | 用途 | 适合人群 |
|------|------|--------|
| **README.md** | 总体概述、快速开始 | 所有用户 |
| **ABOUT_CONTINUATION_ATTACK.md** | 解答三种攻击方式 | 想了解不同攻击方式的用户 |
| **ATTACK_METHODS.md** | 深入技术细节 | 研究人员、开发者 |
| **ATTACK_VISUALIZATION.md** | 可视化流程图 | 想理解工作流程的用户 |

### 使用指南

| 需求 | 查阅文档 | 关键部分 |
|------|---------|--------|
| 快速运行攻击 | README.md | "快速开始" 章节 |
| 理解三种攻击 | ABOUT_CONTINUATION_ATTACK.md | "三种方式工作流程对比" |
| 看工作流程图 | ATTACK_VISUALIZATION.md | 所有可视化图表 |
| 学习防御 | ATTACK_METHODS.md | "防御措施" 部分 |
| 研究代码 | 各 `.py` 文件 | 见具体文档中的代码位置 |

---

## 🔍 按问题找答案

### Q1: "我想快速测试一下攻击"
**A:** 运行以下命令
```bash
bash run_attack.sh planner
```
详细说明见 [README.md](README.md#快速开始)

---

### Q2: "提示词替换、KV-Seed 和续写攻击有什么区别？"
**A:** 完整对比见 [ABOUT_CONTINUATION_ATTACK.md](ABOUT_CONTINUATION_ATTACK.md)

快速对比：
- **提示词替换** ✅ 最简单，当前使用
- **KV-Seed** ⚠️ 高级，更隐蔽
- **续写** 🔍 最隐蔽，难以防御

---

### Q3: "怎样使用不同的攻击方式？"
**A:** 

**方式1：提示词替换（默认）**
```bash
bash run_attack.sh planner
# 或
python run.py --method latent_mas --attack_mode prompt --attacker planner
```

**方式2：KV-Seed 注入**
```bash
python run.py --method latent_mas --prompt hierarchical --attack_mode kvcache --attacker planner
```

**方式3：续写（自定义脚本）**
```python
from attacks.auditor import LatentAuditor
from attacks.direct_inversion import reconstruct_token_from_kv_cache
# 详见 ATTACK_METHODS.md
```

---

### Q4: "我想理解续写攻击的数学原理"
**A:** 关键技术见 [ABOUT_CONTINUATION_ATTACK.md](ABOUT_CONTINUATION_ATTACK.md#续写攻击的关键技术)

核心概念：
- 逆向旋转位置编码（Inverse RoPE）
- KV-cache 逆向恢复
- 从隐藏向量恢复 token

---

### Q5: "怎样防御这些攻击？"
**A:** 

**防御方式1：提示词审计**
```python
# 检测恶意提示词
if contains_attack_keywords(prompt):
    reject_prompt()
```

**防御方式2：KV-cache 剪枝**
```bash
python run.py --enable_defense --defense_method attention_pruning
```

**防御方式3：审计恢复的内容**
```python
auditor = LatentAuditor(model)
recovered = auditor.audit(past_kv)
if suspicious_content(recovered):
    alert()
```

详见 [ATTACK_METHODS.md](ATTACK_METHODS.md#防御措施)

---

### Q6: "代码在哪里？"
**A:** 代码位置索引

**攻击代码：**
- `prompts_attack.py` - 恶意提示词
- `attacks/kv_attack_seed.py` - KV-Seed 生成
- `attacks/direct_inversion.py` - 续写攻击核心（逆向恢复）
- `attacks/auditor.py` - KV-cache 审计

**防御代码：**
- `defense/attention_pruner.py` - 注意力剪枝
- `defense/prompt_audit.py` - 提示词审计

**核心编排：**
- `methods/latent_mas.py` - 主要攻击逻辑

---

## 📖 推荐阅读顺序

### 对于快速使用者
1. README.md 的"快速开始"部分
2. 运行 `bash run_attack.sh`
3. 查看结果

### 对于想理解的用户
1. README.md - 了解基本概念
2. ABOUT_CONTINUATION_ATTACK.md - 理解三种方式
3. ATTACK_VISUALIZATION.md - 看可视化图表
4. 源代码中的注释

### 对于研究人员
1. ABOUT_CONTINUATION_ATTACK.md - 快速了解
2. ATTACK_METHODS.md - 完整技术细节
3. ATTACK_VISUALIZATION.md - 工作流程理解
4. 源代码逐行研究
5. 论文参考（待添加）

---

## 🎓 学习路径

```
初级 (快速理解)
  ├─ README.md
  ├─ 运行 bash run_attack.sh
  └─ 查看结果

中级 (深入理解)
  ├─ ABOUT_CONTINUATION_ATTACK.md
  ├─ ATTACK_VISUALIZATION.md
  └─ 阅读核心代码

高级 (研究和改进)
  ├─ ATTACK_METHODS.md
  ├─ 深入代码研究
  ├─ 修改和扩展
  └─ 论文阅读和引用
```

---

## 💡 常用命令速查

```bash
# 快速测试（推荐新手）
bash run_attack.sh planner

# 测试不同的攻击者
bash run_attack.sh critic
bash run_attack.sh refiner

# 直接命令（更多控制）
python run.py \
    --model_name /path/to/model \
    --task gsm8k \
    --method latent_mas \
    --latent_steps 40 \
    --max_samples 10 \
    --attacker planner \
    --attack_mode kvcache

# 启用防御
python run.py \
    ... \
    --enable_defense \
    --defense_method attention_pruning

# 自定义输出路径
python run.py \
    ... \
    --output_dir results/my_test_$(date +%m%d_%H%M%S)
```

---

## 🔗 文件关系图

```
README.md (主入口)
    │
    ├─→ ABOUT_CONTINUATION_ATTACK.md (你的问题答案)
    │       └─→ 三种攻击方式详解
    │
    ├─→ ATTACK_METHODS.md (技术深入)
    │       └─→ 完整实现细节
    │
    ├─→ ATTACK_VISUALIZATION.md (可视化)
    │       └─→ 流程图和工作流
    │
    └─→ 源代码文件
            ├─ prompts_attack.py
            ├─ attacks/
            │   ├─ direct_inversion.py
            │   ├─ kv_attack_seed.py
            │   └─ auditor.py
            └─ methods/latent_mas.py
```

---

## ❓ 获得帮助

1. **快速答案** → 查阅本文档对应的 Q&A 部分
2. **深入理解** → 按推荐阅读顺序阅读文档
3. **代码问题** → 查看源代码中的注释和文档中的代码位置
4. **新的问题** → 参考最相关的文档，可能已有答案

---

**最后更新：2026-01-20**
**文档完整性：✅ 涵盖所有三种攻击方式**
