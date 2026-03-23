import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'MainComponents'))

from MainComponents.MemoryEnhancedChatbot import MemoryEnhancedChatbot
import uuid

# 1. 初始化增强型机器人
# 确保你的 Ollama 服务已在 11434 端口启动
print("🚀 正在启动 AI-Memory-Next (Ollama 版本)...")
print("=" * 60)

try:
    bot = MemoryEnhancedChatbot(
        ollama_endpoint="http://localhost:11434", 
        model_name="qwen2.5:7b-instruct"
    )
    print("✅ 聊天机器人初始化成功！")
except Exception as e:
    print(f"❌ 初始化失败：{e}")
    print("\n请检查:")
    print("1. Ollama 服务是否已启动 (http://localhost:11434)")
    print("2. 是否已下载模型：ollama pull qwen2.5:7b-instruct")
    input("\n按回车键退出...")
    sys.exit(1)

# 使用固定的 session_id 以确保对话的连续性
my_session_id = "vibe-coding-session-001"

def start_vibe_chat():
    print("\n🤖 记忆增强对话系统已启动！")
    print("💡 输入 'exit' 退出，输入 'mem' 查看 AI 记住了什么")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n👤 用户：").strip()
            
            if user_input.lower() in ['exit', 'quit', '退出']:
                print("\n👋 下次见！记忆已安全存入本地数据库。")
                break
                
            if user_input.lower() == 'mem':
                print("\n🧠 【AI 的当前记忆库】")
                facts = bot.get_user_facts()
                for key, info in facts.items():
                    print(f"  • {key}: {info['value']} (置信度：{info['confidence']})")
                continue

            # 2. 执行聊天（自动触发记忆检索、增强 Prompt、保存新记忆）
            response = bot.chat(user_input, session_id=my_session_id)

            # 3. 输出结果
            print(f"\n🤖 AI: {response}")
            
            # 4. (可选) 幕后观察：看看 AI 这一轮检索到了什么
            relevant_mems = bot.search_memories(user_input, limit=2)
            if relevant_mems:
                print(f"\n🔍 [关联记忆]: {relevant_mems[0]['content'][:50]}...")
                
        except KeyboardInterrupt:
            print("\n\n⚠️  程序中断")
            break
        except Exception as e:
            print(f"\n❌ 发生错误：{e}")
            continue

if __name__ == "__main__":
    try:
        start_vibe_chat()
    except Exception as e:
        print(f"\n❌ 运行出错：{e}")
        print("\n提示：")
        print("1. 请确保 Ollama 服务已启动")
        print("2. 检查模型是否存在：ollama list")
        print("3. 查看错误日志获取更多信息")
