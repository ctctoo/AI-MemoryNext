class MemoryOrganizer:
    """自动整理和清理记忆"""
    
    def __init__(self, memory_system: ExternalMemorySystem):
        self.memory = memory_system
    
    def organize_memories(self):
        """定期整理记忆"""
        # 1. 合并相似记忆
        self._merge_similar_memories()
        
        # 2. 清理低重要性记忆
        self._cleanup_low_importance_memories()
        
        # 3. 更新事实数据库
        self._update_facts_from_memories()
    
    def _merge_similar_memories(self, similarity_threshold: float = 0.8):
        """合并高度相似的记忆"""
        if not self.memory.embedding_model:
            return
        
        # 获取所有记忆的嵌入
        cursor = self.memory.sql_conn.cursor()
        cursor.execute('''
            SELECT embedding_id, user_message, ai_response 
            FROM conversations 
            WHERE embedding_id IS NOT NULL
        ''')
        
        memories = cursor.fetchall()
        
        # 计算相似度并合并
        for i in range(len(memories)):
            for j in range(i + 1, len(memories)):
                id1, msg1, resp1 = memories[i]
                id2, msg2, resp2 = memories[j]
                
                # 计算文本相似度
                text1 = f"{msg1} {resp1}"
                text2 = f"{msg2} {resp2}"
                
                emb1 = self.memory.embedding_model.encode(text1)
                emb2 = self.memory.embedding_model.encode(text2)
                
                similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                
                if similarity > similarity_threshold:
                    # 合并记忆（保留更详细的那个）
                    self._merge_two_memories(id1, id2)
