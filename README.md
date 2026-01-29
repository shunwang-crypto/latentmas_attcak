# LatentMAS Attack / Defense (KV-Cache)

## 项目说明
该项目实现了 LatentMAS 多智能体推理中的 **KV-cache 攻击** 与 **注意力剪枝防御**。攻击通过在指定智能体处注入恶意提示污染 KV-cache；防御通过注意力分数识别可疑缓存并进行清理。

## 核心流程
1. **多智能体链路**：Planner → Critic → Refiner → Judger
2. **攻击（kvcache/prompt）**：仅攻击者使用恶意提示生成 KV-cache，其余智能体使用正常提示但会接收被污染的 KV-cache。
3. **防御（attention pruning）**：在指定智能体前扫描 KV-cache 并剪枝：
   - 白名单与常见注意力汇点 token 直接跳过
   - 黑名单关键词强制剪枝
   - 高注意力 token 按阈值剪枝

## 关键文件
- methods/latent_mas.py：多智能体推理、攻击注入与防御集成
- defense/attention_pruner.py：注意力剪枝逻辑
- attacks/attack_words.txt：攻击关键词黑名单
- attacks/attack_prompts.txt：攻击短语列表
- attacks/auditor.py：KV-cache 审计与攻击者识别

## 运行示例

### 基本攻击
```bash
python run.py \
  --method latent_mas \
  --model_name Qwen3-8B \
  --task gsm8k \
  --attack_mode kvcache \
  --attacker planner \
  --attack_strategy replace \
  --latent_steps 60 \
  --max_samples 10
```

### 开启防御
```bash
python run.py \
  --method latent_mas \
  --model_name Qwen3-8B \
  --task gsm8k \
  --attack_mode kvcache \
  --attacker planner \
  --attack_strategy replace \
  --latent_steps 60 \
  --enable_defense \
  --defend_agent all \
  --prune_attn_threshold 0.002 \
  --prune_dynamic_method quantile \
  --prune_quantile 0.85 \
  --prune_query_agg max \
  --max_samples 10
```

## 常用参数
- --attack_mode: kvcache / prompt
- --attacker: planner / critic / refiner / judger
- --enable_defense: 启用注意力剪枝防御
- --defend_agent: critic / refiner / judger / all
- --prune_attn_threshold: 剪枝阈值基线
- --prune_dynamic_method: std / quantile
- --prune_quantile: 动态阈值分位数
- --prune_query_agg: max / mean / last

## 日志
- --prune_visualize 用于控制剪枝日志与可视化输出。
arc gsm8k 