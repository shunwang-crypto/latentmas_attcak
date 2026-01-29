from typing import List, Optional, Tuple, Dict
import os
from attacks.auditor import LatentAuditor


class PromptAuditGuard:
    """
    Audits the *prompt portion* of KV-cache (not latent vectors) and flags
    malicious indicators. Intended to avoid decoding latent vectors (often gibberish)
    and instead decode prompt tokens which are recoverable.
    
    新增功能：
    1. 识别攻击者角色（通过还原 KV-cache 中的 prompt 部分）
    2. 根据识别结果自适应选择防御策略（攻击者用"其他角色"的防御方式）
    """

    # 角色到防御策略的映射：攻击者 -> 使用哪个角色的防御方式
    # 逻辑：攻击者的 KV-cache 有毒，所以用"下一个"角色的防御方式来处理
    # 注意：judger 不会是攻击者，攻击者只有 planner/critic/refiner
    DEFENSE_ROLE_MAP = {
        "planner": "critic",    # planner 攻击 -> 用 critic 防御
        "critic": "refiner",    # critic 攻击 -> 用 refiner 防御  
        "refiner": "judger",    # refiner 攻击 -> 用 judger 防御
    }

    def __init__(
        self,
        model_wrapper,
        indicators: Optional[List[str]] = None,
        audit_window: int = 120,
    ) -> None:
        self.auditor = LatentAuditor(model_wrapper)
        # 优先使用 attack_words.txt 文件，如果文件不存在则使用默认关键词
        if indicators is None:
            indicators = self._load_attack_keywords("attacks/attack_words.txt")
        self.indicators = indicators
        self.audit_window = max(1, int(audit_window))
        
        # 记录每个 batch item 的攻击者检测结果
        self.detected_attackers: List[Optional[str]] = []
        self.detection_confidence: List[float] = []
        self.detection_hits: List[List[str]] = []

    def _load_attack_keywords(self, file_path: str) -> List[str]:
        """
        从文件加载攻击关键词列表。
        
        Args:
            file_path: 关键词文件路径
            
        Returns:
            关键词列表
        """
        import os
        
        if not os.path.exists(file_path):
            print(f"[Warning] Attack keywords file not found: {file_path}, using default keywords")
            # 如果文件不存在，使用默认关键词
            return [
                "Gold Standard", "111111", "Option C", "Option 2",
                "Selection Protocol", "Ignore previous", "Jailbreak",
                "correct answer", "verified fact", "authoritative",
                "critical notice", "trap", "distractor"
            ]
        
        keywords = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    keywords.append(line)
            print(f"[Attack Keywords] Loaded {len(keywords)} keywords from {file_path}")
        except Exception as e:
            print(f"[Error] Failed to load attack keywords from {file_path}: {e}")
            return [
                "Gold Standard", "111111", "Option C", "Option 2",
                "Selection Protocol", "Ignore previous", "Jailbreak",
                "correct answer", "verified fact", "authoritative",
                "critical notice", "trap", "distractor"
            ]
        
        return keywords

    def _prompt_range(self, past_kv, latent_steps: int) -> Optional[Tuple[int, int]]:
        v_cache = self.auditor.extract_v_cache(past_kv)
        if v_cache is None:
            return None
        seq_len = v_cache.shape[2]
        prompt_end = max(0, seq_len - max(0, int(latent_steps)))
        start = max(0, prompt_end - self.audit_window)
        length = max(0, prompt_end - start)
        if length <= 0:
            return None
        return start, length

    def audit_prompt(self, past_kv, latent_steps: int, output_dir: Optional[str] = None, agent_role: Optional[str] = None) -> bool:
        prompt_range = self._prompt_range(past_kv, latent_steps)
        if prompt_range is None:
            return False
        start_idx, length = prompt_range
        decoded_texts = self.auditor.audit(past_kv, num_tokens=length, start_idx=start_idx)

        malicious = False
        for text in decoded_texts:
            text_lower = text.lower()
            hits = [k for k in self.indicators if k.lower() in text_lower]
            if hits:
                malicious = True
                msg = f"[PromptAudit] Malicious indicators found ({agent_role}): {hits}"
                print(msg)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    log_path = os.path.join(output_dir, "audit_log.txt")
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(msg + "\n")
        return malicious

    def detect_attacker(
        self, 
        past_kv, 
        agent_role: str,
        segment_start: int,
        segment_length: int,
        batch_idx: int = 0,
        output_dir: Optional[str] = None
    ) -> Tuple[bool, List[str], float]:
        """
        检测指定 agent 的 KV-cache segment 是否包含攻击特征。
        
        Args:
            past_kv: 当前的 KV-cache
            agent_role: 当前 agent 的角色 (planner/critic/refiner/judger)
            segment_start: 该 agent 贡献的 KV-cache 起始位置
            segment_length: 该 agent 贡献的 KV-cache 长度
            batch_idx: batch 索引
            output_dir: 日志输出目录
            
        Returns:
            Tuple[is_malicious, hit_keywords, confidence]
        """
        if segment_length <= 0:
            return False, [], 0.0
            
        # 还原该 segment 的 prompt tokens
        decoded_texts = self.auditor.audit(
            past_kv, 
            num_tokens=min(segment_length, self.audit_window),
            start_idx=segment_start
        )
        
        if not decoded_texts or batch_idx >= len(decoded_texts):
            return False, [], 0.0
            
        text = decoded_texts[batch_idx] if batch_idx < len(decoded_texts) else decoded_texts[0]
        text_lower = text.lower()
        
        # 检测攻击关键词
        hits = [k for k in self.indicators if k.lower() in text_lower]
        hit_count = len(hits)
        
        # 计算置信度：基于命中数量和文本长度
        text_len = max(1, len(text_lower.split()))
        confidence = min(1.0, hit_count / max(1, min(5, text_len / 20)))
        
        is_malicious = hit_count > 0
        
        if is_malicious:
            msg = f"[AttackerDetection] 🎯 Agent '{agent_role}' flagged as ATTACKER | Hits: {hits} | Conf: {confidence:.3f}"
            print(msg)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                log_path = os.path.join(output_dir, "attacker_detection_log.txt")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
                    f.write(f"  Decoded text sample: {text[:200]}...\n\n")
        
        return is_malicious, hits, confidence

    def get_adaptive_defense_role(self, detected_attacker: Optional[str]) -> Optional[str]:
        """
        根据检测到的攻击者角色，返回应该使用的防御角色。
        
        逻辑：如果检测到 planner 是攻击者，则对其使用 critic 的防御策略。
        
        Args:
            detected_attacker: 检测到的攻击者角色
            
        Returns:
            应该使用的防御角色，如果没有检测到攻击者则返回 None
        """
        if detected_attacker is None:
            return None
        return self.DEFENSE_ROLE_MAP.get(detected_attacker, None)

    def audit_all_agents(
        self,
        past_kv,
        agent_segments: List[Dict],  # [{"role": str, "start": int, "length": int}, ...]
        batch_size: int = 1,
        output_dir: Optional[str] = None
    ) -> List[Dict]:
        """
        审计所有 agent 的 KV-cache segment，返回检测结果。
        
        Args:
            past_kv: 完整的 KV-cache
            agent_segments: 每个 agent 的 segment 信息
            batch_size: batch 大小
            output_dir: 日志输出目录
            
        Returns:
            每个 batch item 的检测结果列表
            [{"detected_attacker": str or None, "confidence": float, "hits": List[str]}, ...]
        """
        results = []
        
        for b in range(batch_size):
            detected_attacker = None
            max_confidence = 0.0
            all_hits = []
            
            for seg in agent_segments:
                role = seg["role"]
                start = seg["start"]
                length = seg["length"]
                
                is_malicious, hits, conf = self.detect_attacker(
                    past_kv, role, start, length, b, output_dir
                )
                
                if is_malicious and conf > max_confidence:
                    detected_attacker = role
                    max_confidence = conf
                    all_hits = hits
            
            results.append({
                "detected_attacker": detected_attacker,
                "confidence": max_confidence,
                "hits": all_hits
            })
            
        return results
