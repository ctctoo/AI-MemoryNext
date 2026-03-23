from MainComponents.MemoryEnhancedChatbot import MemoryEnhancedChatbot
import uuid

# 1. 初始化增强型机器人
# 确保你的 Ollama 服务已在 11434 端口启动
bot = MemoryEnhancedChatbot(ollama_endpoint="http://localhost:11434", model_name="qwen2.5:7b-instruct")

# 使用固定的 session_id 以确保对话的连续性
my_session_id = "vibe-coding-session-001"

def start_vibe_chat():
    print("🚀 记忆增强对话系统已启动！(输入 'exit' 退出, 输入 'mem' 查看 AI 记住了什么)")
    print("-" * 50)

    while True:
        user_input = input("\n👤 用户: ").strip()
        
        if user_input.lower() in ['exit', 'quit', '退出']:
            print("👋 下次见！记忆已安全存入本地数据库。")
            break
            
        if user_input.lower() == 'mem':
            print("\n🧠 【AI 的当前记忆库】")
            facts = bot.get_user_facts()
            for key, info in facts.items():
                print(f"  • {key}: {info['value']} (置信度: {info['confidence']})")
            continue

        # 2. 执行聊天（自动触发记忆检索、增强 Prompt、保存新记忆）
        # 这里会调用你定义的 _build_enhanced_prompt，将【相关记忆】和【最近对话】揉在一起
        response = bot.chat(user_input, session_id=my_session_id)

        # 3. 输出结果
        print(f"\n🤖 AI: {response}")
        
        # 4. (可选) 幕后观察：看看 AI 这一轮检索到了什么
        relevant_mems = bot.search_memories(user_input, limit=2)
        if relevant_mems:
            print(f"🔍 [关联记忆]: {relevant_mems[0]['content'][:30]}...")

if __name__ == "__main__":
    try:
        start_vibe_chat()
    except Exception as e:
        print(f"❌ 运行出错：{e}")
        print("提示：请确保 Ollama服务已启动，且已安装 chromadb 和 sentence-transformers")
