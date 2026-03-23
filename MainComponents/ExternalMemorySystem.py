import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import json
import sqlite3
import chromadb
from datetime import datetime
from typing import List, Dict, Any
import hashlib
from sentence_transformers import SentenceTransformer
import numpy as np

class ExternalMemorySystem:
    def __init__(self, user_id: str = "default"):
        """
        初始化外部记忆系统
        包含：向量数据库 + 关系数据库 + 缓存
        """
        self.user_id = user_id
        self.embedding_model = None
        self._init_databases()
        
    def _init_databases(self):
        """初始化所有数据库连接"""
        # 1. SQLite - 存储结构化记忆
        self.sql_conn = sqlite3.connect(f"memory_{self.user_id}.db")
        self._create_sql_tables()
        
        # 2. ChromaDB - 向量存储（语义搜索）
        self.chroma_client = chromadb.PersistentClient(path=f"./chroma_db_{self.user_id}")
        self.collection = self.chroma_client.get_or_create_collection(
            name=f"conversation_memory_{self.user_id}",
            metadata={"hnsw:space": "cosine"}
        )
        
        # 3. 初始化嵌入模型
        self._init_embedding_model()
        
        # 4. 内存缓存（LRU）
        self.cache = {}
        self.cache_size = 1000
        
    def _create_sql_tables(self):
        """创建SQL表结构"""
        cursor = self.sql_conn.cursor()
        
        # 对话历史表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_message TEXT NOT NULL,
                ai_response TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT,
                embedding_id TEXT
            )
        ''')
        
        # 用户信息表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_type TEXT NOT NULL,
                fact_key TEXT NOT NULL,
                fact_value TEXT NOT NULL,
                confidence FLOAT DEFAULT 1.0,
                source_conversation_id INTEGER,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(fact_type, fact_key)
            )
        ''')
        
        # 对话摘要表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                start_time DATETIME,
                end_time DATETIME,
                key_topics TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        self.sql_conn.commit()
    
    def _init_embedding_model(self):
        """初始化嵌入模型（本地运行）"""
        print("正在初始化嵌入模型...")
        try:
            # 尝试使用轻量级中文嵌入模型
            print("🔄 正在下载/加载 BAAI/bge-small-zh-v1.5 模型（首次运行需要一些时间）...")
            self.embedding_model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
            print("✅ 嵌入模型加载成功")
        except Exception as e:
            print(f"⚠️ 嵌入模型加载失败：{e}")
            print("💡 将使用关键词搜索模式（无需嵌入模型）")
            # 备用方案：不使用嵌入模型，仅使用关键词搜索
            self.embedding_model = None
    
    def create_memory(self, 
                     session_id: str,
                     user_message: str,
                     ai_response: str,
                     metadata: Dict = None) -> str:
        """
        创建新的记忆条目
        """
        # 1. 生成唯一ID
        memory_id = hashlib.md5(
            f"{session_id}_{user_message}_{datetime.now().isoformat()}".encode()
        ).hexdigest()
        
        # 2. 存储到SQLite
        cursor = self.sql_conn.cursor()
        cursor.execute('''
            INSERT INTO conversations 
            (session_id, user_message, ai_response, metadata, embedding_id)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            session_id,
            user_message,
            ai_response,
            json.dumps(metadata) if metadata else None,
            memory_id
        ))
        
        # 3. 生成向量嵌入并存储到ChromaDB
        if self.embedding_model:
            # 合并用户消息和AI回复作为记忆内容
            memory_text = f"用户说：{user_message}\nAI回复：{ai_response}"
            embedding = self.embedding_model.encode(memory_text).tolist()
            
            # 存储到向量数据库
            self.collection.add(
                embeddings=[embedding],
                documents=[memory_text],
                metadatas=[{
                    "session_id": session_id,
                    "memory_id": memory_id,
                    "timestamp": datetime.now().isoformat(),
                    "user_message": user_message[:100],  # 截断
                    "ai_response": ai_response[:100]
                }],
                ids=[memory_id]
            )
        
        # 4. 提取并存储关键事实
        self._extract_and_store_facts(
            conversation_id=cursor.lastrowid,
            user_message=user_message,
            ai_response=ai_response
        )
        
        self.sql_conn.commit()
        
        # 5. 更新缓存
        self._update_cache(memory_id, {
            "user_message": user_message,
            "ai_response": ai_response,
            "timestamp": datetime.now().isoformat()
        })
        
        return memory_id
    
    def _extract_and_store_facts(self, conversation_id: int, 
                                user_message: str, ai_response: str):
        """
        从对话中提取关键事实并存储
        这是一个简化的实现，实际中可以使用NER或规则提取
        """
        # 简单规则：提取可能的事实
        facts_to_store = []
        
        # 规则1：如果用户提到名字
        name_keywords = ["我叫", "我的名字是", "我是", "称呼我为"]
        for keyword in name_keywords:
            if keyword in user_message:
                # 提取名字（简单实现）
                parts = user_message.split(keyword)
                if len(parts) > 1:
                    name = parts[1].split("。")[0].split("，")[0].strip()
                    if len(name) < 50:  # 防止提取过多
                        facts_to_store.append(("personal_info", "name", name))
        
        # 规则2：如果用户提到地点
        location_keywords = ["我住在", "我在", "来自", "住在"]
        for keyword in location_keywords:
            if keyword in user_message:
                parts = user_message.split(keyword)
                if len(parts) > 1:
                    location = parts[1].split("。")[0].split("，")[0].strip()
                    if len(location) < 50:
                        facts_to_store.append(("personal_info", "location", location))
        
        # 存储提取到的事实
        for fact_type, fact_key, fact_value in facts_to_store:
            cursor = self.sql_conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO user_facts 
                (fact_type, fact_key, fact_value, source_conversation_id, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ''', (fact_type, fact_key, fact_value, conversation_id))
    
    def _update_cache(self, key: str, value: Any):
        """更新LRU缓存"""
        if len(self.cache) >= self.cache_size:
            # 移除最旧的条目
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        self.cache[key] = {
            "value": value,
            "timestamp": datetime.now().isoformat()
        }
