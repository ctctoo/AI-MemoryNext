class MemoryImportanceScorer:
    """评估记忆的重要性"""
    
    @staticmethod
    def calculate_importance(text: str, metadata: Dict) -> float:
        """
        计算记忆的重要性分数（0-1）
        基于多种因素：
        1. 包含个人信息
        2. 用户明确要求记住
        3. 情感强度
        4. 重复提及次数
        """
        score = 0.5  # 基础分
        
        # 检查是否包含个人信息
        personal_keywords = ["名字", "年龄", "生日", "住址", "电话", "邮箱", 
                           "职业", "公司", "学校", "家庭", "朋友"]
        for keyword in personal_keywords:
            if keyword in text:
                score += 0.1
        
        # 检查用户是否明确要求记住
        if any(phrase in text for phrase in ["请记住", "要记住", "别忘了", "记一下"]):
            score += 0.2
        
        # 简单情感分析（基于关键词）
        strong_emotion_words = ["重要", "关键", "必须", "一定", "永远", "永远不"]
        for word in strong_emotion_words:
            if word in text:
                score += 0.05
        
        return min(score, 1.0)  # 确保不超过1
