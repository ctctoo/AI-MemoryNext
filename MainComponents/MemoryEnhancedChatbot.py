import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import requests
import uuid
from typing import Optional, List, Dict
from datetime import datetime
from ExternalMemorySystem import ExternalMemorySystem
from MemoryRetrievalSystem import MemoryRetrievalSystem

class MemoryEnhancedChatbot:
    def __init__(self, 
                 ollama_endpoint: str = "http://localhost:11434",
                 model_name: str = "qwen2.5:7b-instruct"):
        """
        记忆增强的聊天机器人
        """
        self.ollama_endpoint = ollama_endpoint
        self.model_name = model_name
        self.memory_system = ExternalMemorySystem()
        self.retrieval_system = MemoryRetrievalSystem(self.memory_system)
        
        # 当前会话ID
        self.current_session_id = str(uuid.uuid4())
        
        # 会话上下文缓存（最近对话）
        self.context_cache = []
        self.max_context_length = 10  # 最近10轮对话
        
    def chat(self, 
             user_input: str, 
             session_id: Optional[str] = None,
             use_memory: bool = True) -> str:
        """
        主聊天函数，包含记忆检索和增强
        """
        if session_id:
            self.current_session_id = session_id
        
        # 1. 检索相关记忆
        relevant_memories = []
        if use_memory:
            relevant_memories = self.retrieval_system.retrieve_relevant_memories(
                query=user_input,
                session_id=self.current_session_id,
                limit=5
            )
        
        # 2. 构建增强的Prompt
        enhanced_prompt = self._build_enhanced_prompt(
            user_input=user_input,
            relevant_memories=relevant_memories,
            recent_context=self.context_cache[-5:] if self.context_cache else []  # 最近5轮
        )
        
        # 3. 调用 Ollama API
        ai_response = self._call_ollama(enhanced_prompt)
        
        # 4. 保存本次对话到记忆
        memory_id = self.memory_system.create_memory(
            session_id=self.current_session_id,
            user_message=user_input,
            ai_response=ai_response,
            metadata={
                "query": user_input,
                "retrieved_memories": [m["type"] for m in relevant_memories],
                "timestamp": datetime.now().isoformat()
            }
        )
        
        # 5. 更新上下文缓存
        self._update_context_cache(user_input, ai_response)
        
        # 6. 定期生成对话摘要（每10轮）
        if len(self.context_cache) % 10 == 0:
            self._generate_conversation_summary()
        
        return ai_response
    
    def _build_enhanced_prompt(self, 
                              user_input: str,
                              relevant_memories: List[Dict],
                              recent_context: List[Dict]) -> List[Dict]:
        """
        构建包含记忆和上下文的Prompt
        """
        messages = []
        
        # 系统提示词 - 定义角色和记忆使用方式
        system_prompt = """你是一个拥有记忆能力的AI助手。你可以访问以下相关信息来更好地回答用户问题：

1. 相关历史对话记忆
2. 已知的用户个人信息
3. 最近的对话上下文

请基于这些信息提供准确、连贯的回答。如果记忆信息与当前问题相关，请自然地引用它们。"""
        
        messages.append({"role": "system", "content": system_prompt})
        
        # 添加相关记忆
        if relevant_memories:
            memory_text = "【相关记忆】\n"
            for i, memory in enumerate(relevant_memories[:3]):  # 最多3条最相关记忆
                memory_text += f"{i+1}. {memory['content']}\n"
                if memory.get('metadata', {}).get('timestamp'):
                    memory_text += f"   时间：{memory['metadata']['timestamp'][:19]}\n"
            
            messages.append({"role": "system", "content": memory_text})
        
        # 添加上下文（最近对话）
        if recent_context:
            context_text = "【最近对话】\n"
            for msg in recent_context[-3:]:  # 最近3轮
                context_text += f"{msg['role']}: {msg['content']}\n"
            
            messages.append({"role": "system", "content": context_text})
        
        # 添加用户当前输入
        messages.append({"role": "user", "content": user_input})
        
        return messages
    
    def _call_ollama(self, messages: List[Dict]) -> str:
        """调用 Ollama API"""
        try:
            response = requests.post(
                f"{self.ollama_endpoint}/api/chat",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False
                },
                timeout=60
            )
                
            if response.status_code == 200:
                result = response.json()
                return result["message"]["content"]
            else:
                return f"调用模型失败：{response.status_code}"
                    
        except Exception as e:
            return f"请求出错：{str(e)}"
    
    def _update_context_cache(self, user_input: str, ai_response: str):
        """更新上下文缓存"""
        self.context_cache.append({"role": "user", "content": user_input})
        self.context_cache.append({"role": "assistant", "content": ai_response})
        
        # 保持缓存大小
        if len(self.context_cache) > self.max_context_length * 2:
            self.context_cache = self.context_cache[-(self.max_context_length * 2):]
    
    def _generate_conversation_summary(self):
        """生成对话摘要"""
        if len(self.context_cache) < 4:
            return
        
        # 使用最近对话生成摘要
        recent_dialog = "\n".join([
            f"{msg['role']}: {msg['content']}" 
            for msg in self.context_cache[-8:]  # 最近4轮
        ])
        
        summary_prompt = f"""请总结以下对话的主要内容、讨论的主题和关键信息：

{recent_dialog}

摘要："""
        
        # 调用模型生成摘要
        summary_response = self._call_ollama([
            {"role": "user", "content": summary_prompt}
        ])
        
        # 存储摘要到数据库
        cursor = self.memory_system.sql_conn.cursor()
        cursor.execute('''
            INSERT INTO conversation_summaries 
            (session_id, summary_text, start_time, end_time)
            VALUES (?, ?, ?, ?)
        ''', (
            self.current_session_id,
            summary_response,
            datetime.now().isoformat(),
            datetime.now().isoformat()
        ))
        self.memory_system.sql_conn.commit()
    
    def get_conversation_history(self, session_id: Optional[str] = None) -> List[Dict]:
        """获取完整的对话历史"""
        target_session = session_id or self.current_session_id
        
        cursor = self.memory_system.sql_conn.cursor()
        cursor.execute('''
            SELECT user_message, ai_response, timestamp
            FROM conversations
            WHERE session_id = ?
            ORDER BY timestamp ASC
        ''', (target_session,))
        
        rows = cursor.fetchall()
        history = []
        for user_msg, ai_resp, timestamp in rows:
            history.append({
                "timestamp": timestamp,
                "user": user_msg,
                "assistant": ai_resp
            })
        
        return history
    
    def search_memories(self, query: str, limit: int = 10) -> List[Dict]:
        """搜索记忆（调试用）"""
        return self.retrieval_system.retrieve_relevant_memories(query, limit=limit)
    
    def get_user_facts(self) -> Dict[str, str]:
        """获取所有已知的用户事实"""
        cursor = self.memory_system.sql_conn.cursor()
        cursor.execute('''
            SELECT fact_type, fact_key, fact_value, confidence
            FROM user_facts
            ORDER BY fact_type, updated_at DESC
        ''')
        
        rows = cursor.fetchall()
        facts = {}
        for fact_type, fact_key, fact_value, confidence in rows:
            if confidence > 0.6:  # 只返回高置信度事实
                key = f"{fact_type}.{fact_key}"
                facts[key] = {
                    "value": fact_value,
                    "confidence": confidence,
                    "type": fact_type
                }
        
        return facts
