import logging
from datetime import datetime

class MemoryMonitor:
    def __init__(self):
        self.logger = logging.getLogger('memory_system')
        
    def log_memory_usage(self, memory_system):
        cursor = memory_system.sql_conn.cursor()
        
        # 统计记忆数量
        cursor.execute("SELECT COUNT(*) FROM conversations")
        total_memories = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(DISTINCT session_id) FROM conversations")
        total_sessions = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM user_facts")
        total_facts = cursor.fetchone()[0]
        
        self.logger.info(f"""
        Memory System Status:
        - Total Memories: {total_memories}
        - Total Sessions: {total_sessions}
        - Total Facts: {total_facts}
        - Cache Size: {len(memory_system.cache)}
        - Last Updated: {datetime.now()}
        """)
