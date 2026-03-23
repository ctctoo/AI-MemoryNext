import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import hashlib
from datetime import datetime
from typing import List, Dict

class MemoryRetrievalSystem:
    def __init__(self, memory_system: ExternalMemorySystem):
        self.memory = memory_system
    
    def retrieve_relevant_memories(self, 
                                  query: str, 
                                  session_id: str = None,
                                  limit: int = 5) -> List[Dict]:
        """
        检索与查询相关的记忆
        使用混合检索：语义搜索 + 时间权重 + 事实查询
        """
        relevant_memories = []
        
        # 1. 首先检查缓存
        cache_key = f"retrieve_{hashlib.md5(query.encode()).hexdigest()}"
        if cache_key in self.memory.cache:
            cached = self.memory.cache[cache_key]["value"]
            if datetime.now().timestamp() - datetime.fromisoformat(
                self.memory.cache[cache_key]["timestamp"]).timestamp() < 300:  # 5分钟缓存
                return cached
        
        # 2. 语义搜索（向量检索）
        semantic_memories = self._semantic_search(query, limit=limit)
        relevant_memories.extend(semantic_memories)
        
        # 3. 关键词搜索（备用方案）
        if len(relevant_memories) < limit // 2:
            keyword_memories = self._keyword_search(query, limit=limit//2)
            relevant_memories.extend(keyword_memories)
        
        # 4. 检索相关用户事实
        user_facts = self._retrieve_user_facts(query)
        if user_facts:
            relevant_memories.append({
                "type": "user_facts",
                "content": user_facts,
                "relevance_score": 0.9,
                "source": "facts_database"
            })
        
        # 5. 如果指定了session_id，添加该会话的最近记忆
        if session_id:
            recent_memories = self._get_recent_session_memories(session_id, limit=3)
            relevant_memories.extend(recent_memories)
        
        # 去重并按相关性排序
        unique_memories = self._deduplicate_and_sort(relevant_memories)
        
        # 更新缓存
        self.memory._update_cache(cache_key, unique_memories[:limit])
        
        return unique_memories[:limit]
    
    def _semantic_search(self, query: str, limit: int = 5) -> List[Dict]:
        """使用向量数据库进行语义搜索"""
        if not self.memory.embedding_model:
            return []
        
        try:
            # 生成查询向量
            query_embedding = self.memory.embedding_model.encode(query).tolist()
            
            # 在ChromaDB中搜索
            results = self.memory.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                include=["documents", "metadatas", "distances"]
            )
            
            memories = []
            if results["documents"]:
                for i, doc in enumerate(results["documents"][0]):
                    metadata = results["metadatas"][0][i]
                    distance = results["distances"][0][i]
                    
                    # 将距离转换为相关性分数（0-1，1表示最相关）
                    relevance_score = 1.0 / (1.0 + distance)
                    
                    memories.append({
                        "type": "semantic_memory",
                        "content": doc,
                        "relevance_score": relevance_score,
                        "metadata": metadata,
                        "source": "vector_db"
                    })
            
            return memories
        except Exception as e:
            print(f"语义搜索失败: {e}")
            return []
    
    def _keyword_search(self, query: str, limit: int = 3) -> List[Dict]:
        """使用SQL进行关键词搜索（备用方案）"""
        cursor = self.memory.sql_conn.cursor()
        
        # 提取关键词（简单实现）
        keywords = [word for word in query.split() if len(word) > 1]
        
        memories = []
        for keyword in keywords[:5]:  # 限制关键词数量
            cursor.execute('''
                SELECT user_message, ai_response, timestamp, embedding_id
                FROM conversations
                WHERE user_message LIKE ? OR ai_response LIKE ?
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (f'%{keyword}%', f'%{keyword}%', limit))
            
            rows = cursor.fetchall()
            for row in rows:
                user_msg, ai_resp, timestamp, memory_id = row
                memory_text = f"用户说：{user_msg}\nAI回复：{ai_resp}"
                
                # 简单计算相关性：关键词出现次数
                keyword_count = (user_msg.lower().count(keyword.lower()) + 
                               ai_resp.lower().count(keyword.lower()))
                relevance_score = min(0.1 * keyword_count, 0.8)
                
                memories.append({
                    "type": "keyword_memory",
                    "content": memory_text,
                    "relevance_score": relevance_score,
                    "metadata": {
                        "timestamp": timestamp,
                        "memory_id": memory_id,
                        "keyword": keyword
                    },
                    "source": "sql_db"
                })
        
        return memories
    
    def _retrieve_user_facts(self, query: str) -> str:
        """检索与查询相关的用户事实"""
        cursor = self.memory.sql_conn.cursor()
        
        # 检查查询是否涉及已知事实类型
        fact_types_to_check = []
        if any(word in query for word in ["名字", "称呼", "姓名"]):
            fact_types_to_check.append(("personal_info", "name"))
        if any(word in query for word in ["住在", "地点", "城市", "地址"]):
            fact_types_to_check.append(("personal_info", "location"))
        if any(word in query for word in ["工作", "职业", "职位"]):
            fact_types_to_check.append(("personal_info", "occupation"))
        
        facts = []
        for fact_type, fact_key in fact_types_to_check:
            cursor.execute('''
                SELECT fact_value, confidence
                FROM user_facts
                WHERE fact_type = ? AND fact_key = ?
                ORDER BY updated_at DESC
                LIMIT 1
            ''', (fact_type, fact_key))
            
            row = cursor.fetchone()
            if row:
                fact_value, confidence = row
                if confidence > 0.5:  # 只使用高置信度事实
                    facts.append(f"{fact_key}: {fact_value}")
        
        if facts:
            return "已知用户信息：\n" + "\n".join(facts)
        return ""
    
    def _get_recent_session_memories(self, session_id: str, limit: int = 3) -> List[Dict]:
        """获取指定会话的最近记忆"""
        cursor = self.memory.sql_conn.cursor()
        cursor.execute('''
            SELECT user_message, ai_response, timestamp
            FROM conversations
            WHERE session_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (session_id, limit))
        
        rows = cursor.fetchall()
        memories = []
        for i, (user_msg, ai_resp, timestamp) in enumerate(rows):
            # 最近记忆有更高权重
            recency_score = 0.8 - (i * 0.1)  # 最近的第一条得分0.8，依次递减
            
            memories.append({
                "type": "recent_memory",
                "content": f"用户说：{user_msg}\nAI回复：{ai_resp}",
                "relevance_score": recency_score,
                "metadata": {"timestamp": timestamp, "session_id": session_id},
                "source": "recent_session"
            })
        
        return memories
    
    def _deduplicate_and_sort(self, memories: List[Dict]) -> List[Dict]:
        """去重并按相关性排序"""
        seen_contents = set()
        unique_memories = []
        
        for memory in memories:
            content_hash = hashlib.md5(memory["content"].encode()).hexdigest()
            if content_hash not in seen_contents:
                seen_contents.add(content_hash)
                unique_memories.append(memory)
        
        # 按相关性分数降序排序
        unique_memories.sort(key=lambda x: x["relevance_score"], reverse=True)
        
        return unique_memories
