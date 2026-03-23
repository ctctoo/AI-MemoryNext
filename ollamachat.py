#!/usr/bin/env python3
"""
Ollama 本地模型交互对话脚本
功能：连续对话、流式输出、可调参数
使用方法：运行脚本即可开始对话
"""

import requests
import json
import time
import sys
from typing import List, Dict, Optional, Any

class OllamaChat:
    def __init__(self, 
                 model: str = "llama3.2", 
                 base_url: str = "http://localhost:11434",
                 temperature: float = 0.8,
                 max_tokens: int = 1024,
                 system_prompt: Optional[str] = None):
        """
        初始化 Ollama 聊天客户端
        
        Args:
            model: 模型名称
            base_url: Ollama API 地址
            temperature: 温度参数 (0.1-1.0)
            max_tokens: 最大生成 token 数
            system_prompt: 系统提示词
        """
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.conversation_history: List[Dict[str, str]] = []
        
        if system_prompt:
            self.conversation_history.append({
                "role": "system", 
                "content": system_prompt
            })
        
        print(f"\n{'='*50}")
        print(f"Ollama 交互对话客户端")
        print(f"模型: {self.model}")
        print(f"温度: {self.temperature}")
        print(f"最大token数: {self.max_tokens}")
        print(f"输入 'exit' 或 'quit' 退出对话")
        print(f"输入 '/clear' 清空对话历史")
        print(f"输入 '/params' 调整参数")
        print(f"输入 '/model' 切换模型")
        print(f"{'='*50}\n")
    
    def get_available_models(self) -> List[str]:
        """获取可用的模型列表"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get("models", [])
                return [model["name"] for model in models]
        except Exception as e:
            print(f"无法获取模型列表: {e}")
        return []
    
    def stream_response(self, prompt: str) -> str:
        """流式生成回复"""
        # 添加用户消息到历史
        self.conversation_history.append({
            "role": "user", 
            "content": prompt
        })
        
        # 构建请求数据
        data = {
            "model": self.model,
            "messages": self.conversation_history,
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens
            }
        }
        
        # 发送请求并处理流式响应
        try:
            print(f"\n助手: ", end="", flush=True)
            
            full_response = ""
            url = f"{self.base_url}/api/chat"
            
            with requests.post(url, json=data, stream=True) as response:
                if response.status_code != 200:
                    print(f"\n错误: HTTP {response.status_code}")
                    if response.text:
                        print(f"详情: {response.text}")
                    return ""
                
                for line in response.iter_lines():
                    if line:
                        try:
                            # 解析 JSON
                            line = line.decode('utf-8')
                            if line.strip():
                                json_chunk = json.loads(line)
                                
                                # 获取响应内容
                                if "message" in json_chunk and "content" in json_chunk["message"]:
                                    content = json_chunk["message"]["content"]
                                    print(content, end="", flush=True)
                                    full_response += content
                                
                                # 检查是否结束
                                if json_chunk.get("done", False):
                                    print()  # 换行
                                    break
                        except json.JSONDecodeError as e:
                            # 跳过非 JSON 行
                            continue
                        except Exception as e:
                            print(f"\n解析错误: {e}")
                            continue
            
            # 添加助手回复到历史
            if full_response:
                self.conversation_history.append({
                    "role": "assistant", 
                    "content": full_response
                })
            
            return full_response
            
        except requests.exceptions.ConnectionError:
            print(f"\n连接错误: 无法连接到 {self.base_url}")
            print("请确保 Ollama 服务已启动: ollama serve")
            return ""
        except Exception as e:
            print(f"\n请求错误: {e}")
            return ""
    
    def change_parameters(self):
        """交互式修改参数"""
        print(f"\n当前参数:")
        print(f"1. 温度 (temperature): {self.temperature}")
        print(f"2. 最大token数 (max_tokens): {self.max_tokens}")
        print(f"3. 返回主菜单")
        
        choice = input("\n请选择要修改的选项 (1-3): ").strip()
        
        if choice == "1":
            try:
                new_temp = float(input(f"输入新的温度值 (0.1-2.0, 当前: {self.temperature}): "))
                if 0.1 <= new_temp <= 2.0:
                    self.temperature = new_temp
                    print(f"温度已修改为: {self.temperature}")
                else:
                    print("温度值必须在 0.1 到 2.0 之间")
            except ValueError:
                print("请输入有效的数字")
        
        elif choice == "2":
            try:
                new_max = int(input(f"输入新的最大token数 (1-10000, 当前: {self.max_tokens}): "))
                if 1 <= new_max <= 10000:
                    self.max_tokens = new_max
                    print(f"最大token数已修改为: {self.max_tokens}")
                else:
                    print("token数必须在 1 到 10000 之间")
            except ValueError:
                print("请输入有效的整数")
    
    def change_model(self):
        """切换模型"""
        print(f"\n当前模型: {self.model}")
        
        models = self.get_available_models()
        if models:
            print("\n可用的模型:")
            for i, model in enumerate(models, 1):
                print(f"{i}. {model}")
            
            try:
                choice = input(f"\n选择模型 (1-{len(models)}) 或输入新模型名: ").strip()
                
                # 检查是否为数字选择
                if choice.isdigit():
                    idx = int(choice) - 1
                    if 0 <= idx < len(models):
                        self.model = models[idx]
                        print(f"模型已切换为: {self.model}")
                    else:
                        print("无效的选择")
                else:
                    # 直接使用输入作为模型名
                    self.model = choice
                    print(f"模型已切换为: {self.model}")
                    
            except (ValueError, IndexError):
                print("无效的选择")
        else:
            print("无法获取模型列表，请检查 Ollama 服务")
            new_model = input("手动输入模型名称: ").strip()
            if new_model:
                self.model = new_model
                print(f"模型已切换为: {self.model}")
    
    def show_history(self, max_messages: int = 10):
        """显示最近的对话历史"""
        print(f"\n{'='*50}")
        print(f"对话历史 (最近 {max_messages} 条):")
        print(f"{'='*50}")
        
        # 只显示用户和助手消息，不显示系统消息
        display_history = [msg for msg in self.conversation_history 
                          if msg["role"] in ["user", "assistant"]]
        
        # 显示最近的 N 条
        for msg in display_history[-max_messages:]:
            role = "用户" if msg["role"] == "user" else "助手"
            content = msg["content"]
            # 截断过长的内容
            if len(content) > 100:
                content = content[:97] + "..."
            print(f"{role}: {content}")
        
        print(f"{'='*50}")
        print(f"总计: {len(display_history)} 条消息\n")
    
    def run(self):
        """主对话循环"""
        print("\n对话开始！输入 'help' 查看可用命令。\n")
        
        while True:
            try:
                # 获取用户输入
                user_input = input("用户: ").strip()
                
                # 处理特殊命令
                if user_input.lower() in ['exit', 'quit', 'q']:
                    print("\n感谢使用，再见！")
                    break
                
                elif user_input.lower() == '/clear':
                    # 清空对话历史，但保留系统提示
                    if self.system_prompt:
                        self.conversation_history = [{
                            "role": "system", 
                            "content": self.system_prompt
                        }]
                    else:
                        self.conversation_history = []
                    print("对话历史已清空！")
                    continue
                
                elif user_input.lower() == '/params':
                    self.change_parameters()
                    continue
                
                elif user_input.lower() == '/model':
                    self.change_model()
                    continue
                
                elif user_input.lower() == '/history':
                    self.show_history()
                    continue
                
                elif user_input.lower() in ['help', '/help']:
                    self.show_help()
                    continue
                
                elif user_input.lower() == '/info':
                    self.show_info()
                    continue
                
                elif user_input.lower() == '':
                    # 空输入，继续等待
                    continue
                
                # 处理普通对话
                start_time = time.time()
                self.stream_response(user_input)
                end_time = time.time()
                
                # 显示生成时间
                elapsed = end_time - start_time
                print(f"[生成时间: {elapsed:.2f}秒]")
                
            except KeyboardInterrupt:
                print("\n\n检测到中断，输入 'exit' 退出，或按回车继续...")
                try:
                    # 等待用户决定
                    response = input("> ").strip().lower()
                    if response in ['exit', 'quit', 'q']:
                        print("\n感谢使用，再见！")
                        break
                except KeyboardInterrupt:
                    # 第二次 Ctrl+C 直接退出
                    print("\n\n强制退出！")
                    break
            except Exception as e:
                print(f"\n错误: {e}")
    
    def show_help(self):
        """显示帮助信息"""
        help_text = """
可用命令:
  exit, quit, q     - 退出程序
  /clear            - 清空对话历史
  /params           - 调整生成参数
  /model            - 切换模型
  /history          - 查看对话历史
  /info             - 显示当前设置
  help, /help       - 显示此帮助信息
"""
        print(help_text)
    
    def show_info(self):
        """显示当前设置信息"""
        print(f"\n{'='*50}")
        print(f"当前设置:")
        print(f"  • 模型: {self.model}")
        print(f"  • 温度: {self.temperature}")
        print(f"  • 最大token数: {self.max_tokens}")
        print(f"  • API地址: {self.base_url}")
        print(f"  • 对话历史长度: {len([m for m in self.conversation_history if m['role'] in ['user', 'assistant']])}")
        
        if self.system_prompt:
            print(f"  • 系统提示: {self.system_prompt[:50]}..." if len(self.system_prompt) > 50 else f"  • 系统提示: {self.system_prompt}")
        
        # 显示可用模型
        models = self.get_available_models()
        if models:
            print(f"\n可用模型 ({len(models)} 个):")
            for i, model in enumerate(models[:5], 1):  # 只显示前5个
                print(f"    {i}. {model}")
            if len(models) > 5:
                print(f"    ... 等 {len(models)} 个模型")
        print(f"{'='*50}")


def main():
    """主函数"""
    # 欢迎信息
    print("Ollama 本地模型对话客户端")
    print("正在初始化...")
    
    # 检查 Ollama 服务是否可用
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code != 200:
            print("警告: 无法连接到 Ollama 服务，请确保已启动: ollama serve")
            print("将尝试继续运行，但可能会连接失败...")
    except requests.exceptions.ConnectionError:
        print("警告: Ollama 服务未启动，请运行: ollama serve")
        print("是否继续？(y/N): ", end="")
        choice = input().strip().lower()
        if choice != 'y':
            return
    
    # 创建聊天实例
    # 可选: 添加系统提示词
    system_prompt = """你是一个乐于助人的AI助手。请用中文回答用户的问题，保持回答简洁、准确、有帮助。"""
    
    chat = OllamaChat(
        model="llama3.2",  # 默认模型，可修改
        temperature=0.8,  # 温度参数，控制随机性
        max_tokens=1024,  # 最大生成长度
        system_prompt=system_prompt
    )
    
    # 运行对话
    chat.run()


if __name__ == "__main__":
    main()
