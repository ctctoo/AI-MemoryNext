#!/usr/bin/env python3
"""
Ollama 本地模型交互对话脚本（带记忆总结功能）
功能：连续对话、流式输出、可调参数、自动总结记忆
使用方法：运行脚本即可开始对话
"""

import requests
import json
import time
import sys
import re
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import os
from urllib.parse import quote

# 导入文件读取模块
from file_reader import FileReader, read_file
import glob

# 尝试导入 YAML 配置
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    print("警告: 未安装 PyYAML，请运行: pip install pyyaml")


def load_config(config_path: str = "config.yml") -> Dict:
    """加载 YAML 配置文件"""
    default_config = {
        'model': {
            'name': 'qwen3:8b',
            'base_url': 'http://localhost:11434',
            'temperature': 0.8,
            'max_tokens': 65535
        },
        'system_prompt': '你是一个乐于助人的AI助手。请用中文回答用户的问题，保持回答简洁、准确、有帮助。',
        'memory': {
            'enabled': True,
            'auto_summarize': True,
            'summary_threshold': 5,
            'file': 'ollama_memory.json'
        },
        'web_search': {
            'enabled': True,
            'engine': 'bing',
            'auto_detect': True
        },
        'file_read': {
            'enabled': True,
            'auto_detect': True,
            'base_path': '.',
            'max_file_size': 5242880,
            'max_files_per_read': 10
        },
        'advanced': {
            'stream_output': True,
            'show_generation_time': True
        }
    }
    
    if not YAML_AVAILABLE:
        print("使用默认配置")
        return default_config
    
    # 尝试多个可能的路径
    possible_paths = [
        config_path,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml'),
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                print(f"✓ 已加载配置文件: {path}")
                # 合并默认配置，确保所有键都存在
                for key, value in default_config.items():
                    if key not in config:
                        config[key] = value
                    elif isinstance(value, dict):
                        for sub_key, sub_value in value.items():
                            if sub_key not in config[key]:
                                config[key][sub_key] = sub_value
                return config
            except Exception as e:
                print(f"加载配置文件失败: {e}")
                break
    
    print("未找到配置文件，使用默认配置")
    return default_config


@dataclass
class ConversationSummary:
    """对话总结类"""
    timestamp: str
    topics: List[str] = field(default_factory=list)
    key_points: List[str] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    follow_up: List[str] = field(default_factory=list)
    summary_text: str = ""

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "timestamp": self.timestamp,
            "topics": self.topics,
            "key_points": self.key_points,
            "decisions": self.decisions,
            "follow_up": self.follow_up,
            "summary_text": self.summary_text
        }

    def from_dict(self, data: Dict):
        """从字典加载"""
        self.timestamp = data.get("timestamp", self.timestamp)
        self.topics = data.get("topics", [])
        self.key_points = data.get("key_points", [])
        self.decisions = data.get("decisions", [])
        self.follow_up = data.get("follow_up", [])
        self.summary_text = data.get("summary_text", "")


class OllamaChatWithMemory:
    def __init__(self, config: Dict = None):
        """
        初始化 Ollama 聊天客户端（带记忆功能）
        
        Args:
            config: 配置字典，从 YAML 文件加载
        """
        # 加载配置
        if config is None:
            config = load_config()
        self.config = config
        
        # 从配置读取参数
        model_config = config.get('model', {})
        self.base_url = model_config.get('base_url', 'http://localhost:11434')
        self.model = model_config.get('name', 'qwen3:8b')
        self.temperature = model_config.get('temperature', 0.8)
        self.max_tokens = model_config.get('max_tokens', 65535)
        self.system_prompt = config.get('system_prompt')
        
        # 记忆配置
        memory_config = config.get('memory', {})
        self.memory_enabled = memory_config.get('enabled', True)
        self.auto_summarize = memory_config.get('auto_summarize', True)
        self.summary_threshold = memory_config.get('summary_threshold', 5)
        self.memory_file = memory_config.get('file', 'ollama_memory.json')
        
        # 联网搜索配置
        web_search_config = config.get('web_search', {})
        self.web_search_enabled = web_search_config.get('enabled', True)
        self.search_engine = web_search_config.get('engine', 'bing')
        self.web_search_auto_detect = web_search_config.get('auto_detect', True)
        self.last_search_results = []
        
        # 文件读取配置
        file_read_config = config.get('file_read', {})
        self.file_read_enabled = file_read_config.get('enabled', True)
        self.auto_file_read_enabled = file_read_config.get('auto_detect', True)
        file_base_path = file_read_config.get('base_path')  # 从配置读取，如果为 None 则不限制
        file_max_size = file_read_config.get('max_file_size', 5242880)
        restrict_to_base = file_read_config.get('restrict_to_base', False)  # 是否限制路径
        
        # 高级配置
        self.advanced_config = config.get('advanced', {})
        self.stream_output = self.advanced_config.get('stream_output', True)
        self.show_generation_time = self.advanced_config.get('show_generation_time', True)
        
        # 初始化文件读取器
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # 如果配置的是相对路径，转换为绝对路径
        if file_base_path and not os.path.isabs(file_base_path):
            file_base_path = os.path.join(script_dir, file_base_path)
        
        # 如果 restrict_to_base 为 False，则不限制基础路径（设为 None）
        if not restrict_to_base:
            file_base_path = None
            print("ℹ 文件读取权限：无限制 (可访问所有文件)")
        else:
            print(f"ℹ 文件读取权限：限制在 {file_base_path or '项目目录'}")
        
        self.file_reader = FileReader(base_path=file_base_path, max_file_size=file_max_size)
        self.last_read_files = []

        # 对话历史
        self.conversation_history: List[Dict[str, str]] = []

        # 记忆存储
        self.memory: List[ConversationSummary] = []
        self.current_summary = ConversationSummary(timestamp=self._get_timestamp())

        # 对话计数器
        self.conversation_turn = 0

        # 添加系统提示
        if self.system_prompt:
            self.conversation_history.append({
                "role": "system",
                "content": self.system_prompt
            })

        # 如果启用记忆，添加记忆系统提示
        if self.memory_enabled:
            memory_system_prompt = """你是一个善于思考、有长期记忆的 AI 助手。以下是本次对话的上下文摘要，请在回答时参考这些信息：

{memory_context}

当前对话历史：
{current_conversation}

请基于以上信息进行回答。如果需要记住重要信息，请在回答后简要总结关键要点。"""

            # 更新系统提示
            if self.system_prompt:
                self.conversation_history[0]["content"] = memory_system_prompt
            else:
                self.conversation_history.append({
                    "role": "system",
                    "content": memory_system_prompt
                })
            
            # 自动加载之前保存的记忆
            self.load_memory_from_file()
        
        # 如果启用联网搜索，添加相关提示
        if self.web_search_enabled:
            search_system_prompt = """你是一个具有联网搜索能力的 AI 助手。当遇到以下情况时，你可以使用联网搜索功能：
- 用户询问实时信息（天气、股价、新闻等）
- 用户询问你不知道的最新事件
- 你需要验证某个信息的准确性
- 用户明确要求搜索某些内容

当你需要搜索时，会在回答中说明你进行了网络搜索，并基于搜索结果给出答案。"""
            
            # 更新系统提示
            if self.system_prompt:
                self.conversation_history[0]["content"] += "\n\n" + search_system_prompt
            elif self.memory_enabled:
                # 在记忆系统提示后追加
                for msg in self.conversation_history:
                    if msg["role"] == "system":
                        msg["content"] += "\n\n" + search_system_prompt
                        break
            else:
                self.conversation_history.append({
                    "role": "system",
                    "content": search_system_prompt
                })

        print(f"\n{'=' * 60}")
        print(f"🤖 AI-MemoryNext 智能对话助手")
        print(f"{'=' * 60}")
        print(f"模型: {self.model}")
        print(f"记忆功能：{'启用' if self.memory_enabled else '禁用'}")
        print(f"联网搜索：{'启用' if self.web_search_enabled else '禁用'}")
        print(f"文件读取：{'启用' if self.file_read_enabled else '禁用'}")
        print(f"{'=' * 60}")
        print("命令说明:")
        print("  exit/quit/q   - 退出程序")
        print("  /clear        - 清空对话历史")
        print("  /summary      - 手动总结对话")
        print("  /help         - 显示帮助信息")
        print(f"{'=' * 60}\n")

    def _get_timestamp(self) -> str:
        """获取当前时间戳"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _get_memory_context(self) -> str:
        """获取记忆上下文"""
        if not self.memory_enabled or not self.memory:
            return "暂无历史记忆。"

        context = "历史对话摘要：\n"
        for i, summary in enumerate(self.memory[-3:], 1):  # 只取最近3个总结
            context += f"\n{i}. [{summary.timestamp}]\n"
            if summary.topics:
                context += f"   主题: {', '.join(summary.topics[:3])}\n"
            if summary.key_points:
                key_points_text = '; '.join(summary.key_points[:2])
                context += f"   要点: {key_points_text[:100]}...\n"

        # 添加当前对话总结
        if self.current_summary.summary_text:
            context += f"\n当前对话摘要: {self.current_summary.summary_text[:150]}..."

        return context

    def _get_current_conversation_text(self, max_turns: int = 10) -> str:
        """获取当前对话文本（用于总结）"""
        text = ""
        turns_to_show = min(max_turns, len(self.conversation_history))

        for msg in self.conversation_history[-turns_to_show:]:
            if msg["role"] == "user":
                text += f"用户: {msg['content']}\n"
            elif msg["role"] == "assistant":
                text += f"助手: {msg['content']}\n"

        return text.strip()

    def summarize_conversation(self, force: bool = False) -> Optional[ConversationSummary]:
        """
        总结当前对话

        Args:
            force: 是否强制总结（即使轮数未达到阈值）

        Returns:
            对话总结对象，如果总结失败返回None
        """
        if not self.memory_enabled:
            return None

        # 检查是否需要总结
        user_assistant_turns = len([m for m in self.conversation_history
                                    if m["role"] in ["user", "assistant"]])

        if not force and user_assistant_turns < self.summary_threshold:
            return None

        if user_assistant_turns == 0:
            return None

        print(f"\n正在总结对话（{user_assistant_turns}轮对话）...")

        try:
            # 获取当前对话文本
            conversation_text = self._get_current_conversation_text()

            # 构建总结提示
            summary_prompt = f"""请总结以下对话，提取关键信息以便后续对话参考：

对话内容：
{conversation_text}

请按以下格式提取信息：
1. 主要话题（1-3个）
2. 关键要点（3-5个）
3. 达成的决定或结论（如果有）
4. 需要跟进的事项（如果有）
5. 简要总结（1-2句话）

请用中文回答，直接给出提取的信息，不要添加额外解释。"""

            # 调用模型进行总结
            response = self._call_model_sync(summary_prompt, model=self.model, temperature=0.3)

            if response:
                # 解析总结结果
                summary = ConversationSummary(timestamp=self._get_timestamp())
                summary.summary_text = response

                # 尝试提取结构化信息
                self._parse_summary_response(response, summary)

                # 保存到记忆
                self.memory.append(summary)
                self.current_summary = summary

                # 重置对话历史但保留总结
                self._compact_conversation_history()

                # 自动保存到文件
                self.save_memory_to_file()

                print(f"✓ 对话总结完成，已保存到记忆（当前记忆数：{len(self.memory)}）")
                if summary.topics:
                    print(f"   主题: {', '.join(summary.topics[:3])}")
                if summary.summary_text:
                    print(f"   摘要: {summary.summary_text[:100]}...")

                return summary

        except Exception as e:
            print(f"总结对话时出错: {e}")

        return None

    def _parse_summary_response(self, response: str, summary: ConversationSummary):
        """解析总结响应，提取结构化信息"""
        # 提取主要话题
        topic_match = re.search(r'主要话题[：:]\s*(.+)', response)
        if topic_match:
            topics_text = topic_match.group(1)
            summary.topics = [t.strip() for t in topics_text.split('、') if t.strip()]

        # 提取关键要点
        points_match = re.search(r'关键要点[：:]\s*(.+)', response)
        if points_match:
            points_text = points_match.group(1)
            summary.key_points = [p.strip() for p in points_text.split(';') if p.strip()]

        # 提取决定
        decisions_match = re.search(r'达成的决定或结论[：:]\s*(.+)', response)
        if decisions_match:
            decisions_text = decisions_match.group(1)
            summary.decisions = [d.strip() for d in decisions_text.split(';') if d.strip()]

        # 提取跟进事项
        followup_match = re.search(r'需要跟进的事项[：:]\s*(.+)', response)
        if followup_match:
            followup_text = followup_match.group(1)
            summary.follow_up = [f.strip() for f in followup_text.split(';') if f.strip()]

        # 如果正则匹配失败，使用简单的方法
        if not summary.topics and not summary.key_points:
            # 尝试按行分割并提取
            lines = [line.strip() for line in response.split('\n') if line.strip()]
            for line in lines:
                if '话题' in line and len(summary.topics) < 3:
                    summary.topics.append(line.split('：')[-1] if '：' in line else line)
                elif '要点' in line and len(summary.key_points) < 5:
                    summary.key_points.append(line.split('：')[-1] if '：' in line else line)
                elif '决定' in line or '结论' in line and len(summary.decisions) < 3:
                    summary.decisions.append(line.split('：')[-1] if '：' in line else line)

    def _compact_conversation_history(self):
        """压缩对话历史，保留最近对话和总结"""
        if not self.memory_enabled or not self.memory:
            return

        # 保留系统消息
        system_messages = [m for m in self.conversation_history if m["role"] == "system"]

        # 保留最近几轮对话
        recent_messages = []
        for msg in reversed(self.conversation_history):
            if msg["role"] in ["user", "assistant"]:
                recent_messages.insert(0, msg)
                if len(recent_messages) >= 4:  # 保留最近2轮对话
                    break

        # 重建对话历史
        self.conversation_history = system_messages + recent_messages

        # 添加当前总结到系统消息
        if self.memory:
            latest_summary = self.memory[-1]
            memory_context = self._get_memory_context()

            for msg in self.conversation_history:
                if msg["role"] == "system":
                    msg["content"] = msg["content"].replace("{memory_context}", memory_context)
                    break

    def _call_model_sync(self, prompt: str, model: str = None, temperature: float = None) -> Optional[str]:
        """同步调用模型（用于总结）"""
        url = f"{self.base_url}/api/generate"
        data = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature or 0.3,
                "num_predict": 500
            }
        }

        try:
            response = requests.post(url, json=data, timeout=30)
            if response.status_code == 200:
                return response.json().get("response")
        except Exception as e:
            print(f"调用模型出错: {e}")

        return None

    def stream_response(self, prompt: str) -> str:
        """流式生成回复"""
        # 添加用户消息到历史
        self.conversation_history.append({
            "role": "user",
            "content": prompt
        })

        # 更新对话轮数
        self.conversation_turn += 1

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

        # 更新记忆上下文
        if self.memory_enabled:
            memory_context = self._get_memory_context()
            current_conversation = self._get_current_conversation_text(max_turns=5)

            for msg in self.conversation_history:
                if msg["role"] == "system":
                    msg["content"] = msg["content"].replace("{memory_context}", memory_context)
                    msg["content"] = msg["content"].replace("{current_conversation}", current_conversation)
                    break
        
        # 智能搜索检测：先判断用户意图，再决定使用网络搜索还是本地文件搜索
        search_intent_detected = False
        
        # 首先检测是否需要本地文件搜索/读取
        if self.auto_file_read_enabled and self.file_read_enabled:
            file_search_result = self._auto_detect_and_read_files(prompt)
            if file_search_result:
                # 如果是文件相关操作，直接使用文件内容作为增强提示
                prompt = file_search_result
                search_intent_detected = True
                print(f"\n💡 已处理文件相关请求")
        
        # 如果没有触发文件操作，再检测是否需要网络搜索
        if not search_intent_detected and self.web_search_enabled:
            # 构建一个判断是否需要网络搜索的提示
            search_check_prompt = f"""请判断以下问题是否需要联网搜索最新信息（新闻、天气、股价、实时事件等）。

问题：{prompt}

如果需要搜索实时信息，请回答"WEB_SEARCH"；如果不需要，请回答"NO_SEARCH"。只回答这两个词之一。"""
            
            try:
                check_response = self._call_model_sync(search_check_prompt, temperature=0.1)
                if check_response and "WEB_SEARCH" in check_response.upper():
                    # 提取搜索关键词
                    extract_query = f"""基于问题 "{prompt}"，提取 2-5 个关键词用于网络搜索引擎搜索。只输出关键词，用逗号分隔。"""
                    search_query = self._call_model_sync(extract_query, temperature=0.1)
                    if search_query:
                        search_query = search_query.strip()
                    else:
                        search_query = prompt
                    
                    if search_query:
                        print(f"\n🔍 检测到需要实时信息，正在自动网络搜索：{search_query}...")
                        search_results = self._search_web(search_query, num_results=5)
                        
                        if search_results:
                            search_intent_detected = True
                            # 构建包含搜索结果的增强提示
                            search_context = "\n\n以下是网络搜索结果：\n"
                            for i, result in enumerate(search_results[:3], 1):
                                search_context += f"{i}. {result['title']}\n"
                                if result.get('url'):
                                    search_context += f"   链接：{result['url']}\n"
                            
                            # 尝试抓取第一个网页的内容
                            if search_results[0].get('url'):
                                web_content = self._fetch_web_content(search_results[0]['url'])
                                if web_content:
                                    search_context += f"\n网页内容摘要:\n{web_content[:1000]}\n"
                            
                            # 替换最后一条用户消息
                            data["messages"][-1] = {
                                "role": "user",
                                "content": f"""请基于以下网络搜索结果回答问题。如果搜索结果有用，请参考；如果无用，请根据你的知识回答。
{search_context}

原始问题：{prompt}"""
                            }
                            
                            # 使用增强后的数据进行流式响应
                            try:
                                print(f"\n助手 (基于网络搜索结果): ", end="", flush=True)
                                
                                full_response = ""
                                url = f"{self.base_url}/api/chat"
                                
                                with requests.post(url, json=data, stream=True) as response:
                                    if response.status_code != 200:
                                        print(f"\n错误：HTTP {response.status_code}")
                                        return ""
                                    
                                    for line in response.iter_lines():
                                        if line:
                                            try:
                                                line = line.decode('utf-8')
                                                if line.strip():
                                                    json_chunk = json.loads(line)
                                                    
                                                    if "message" in json_chunk and "content" in json_chunk["message"]:
                                                        content = json_chunk["message"]["content"]
                                                        print(content, end="", flush=True)
                                                        full_response += content
                                                    
                                                    if json_chunk.get("done", False):
                                                        print()
                                                        break
                                            except:
                                                continue
                                
                                # 添加助手回复到历史
                                if full_response:
                                    self.conversation_history.append({
                                        "role": "assistant",
                                        "content": full_response
                                    })
                                
                                # 检查是否需要自动总结
                                if self.memory_enabled and self.auto_summarize:
                                    self.summarize_conversation()
                                
                                return full_response
                                
                            except Exception as e:
                                print(f"\n网络搜索响应错误：{e}")
                                # 如果搜索响应失败，降级到普通响应
            except:
                pass  # 如果判断失败，继续正常流程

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
                            line = line.decode('utf-8')
                            if line.strip():
                                json_chunk = json.loads(line)

                                if "message" in json_chunk and "content" in json_chunk["message"]:
                                    content = json_chunk["message"]["content"]
                                    print(content, end="", flush=True)
                                    full_response += content

                                if json_chunk.get("done", False):
                                    print()  # 换行
                                    break
                        except json.JSONDecodeError:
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

            # 检查是否需要自动总结
            if self.memory_enabled and self.auto_summarize:
                self.summarize_conversation()
            # 如果没有总结，每 10 轮对话也自动保存一次
            elif self.memory_enabled and self.conversation_turn % 10 == 0 and self.memory:
                self.save_memory_to_file()
                print(f"\n💾 已自动保存记忆到文件")

            return full_response

        except requests.exceptions.ConnectionError:
            print(f"\n连接错误: 无法连接到 {self.base_url}")
            print("请确保 Ollama 服务已启动: ollama serve")
            return ""
        except Exception as e:
            print(f"\n请求错误: {e}")
            return ""

    def _search_web(self, query: str, num_results: int = 5) -> List[Dict]:
        """
        执行网络搜索
        
        Args:
            query: 搜索关键词
            num_results: 返回结果数量
            
        Returns:
            搜索结果列表
        """
        try:
            if self.search_engine == "bing":
                return self._search_bing(query, num_results)
            elif self.search_engine == "google":
                return self._search_google(query, num_results)
            elif self.search_engine == "baidu":
                return self._search_baidu(query, num_results)
            else:
                # 默认使用必应
                return self._search_bing(query, num_results)
        except Exception as e:
            print(f"\n搜索出错: {e}")
            return []
    
    def _search_bing(self, query: str, num_results: int = 5) -> List[Dict]:
        """使用必应搜索"""
        try:
            url = "https://www.bing.com/search"
            params = {"q": query}
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            response = requests.get(url, params=params, headers=headers, timeout=10)
            
            if response.status_code == 200:
                # 简单解析搜索结果
                results = []
                # 这里使用简单的正则提取，实际使用可能需要更复杂的解析
                from html.parser import HTMLParser
                
                # 简化的搜索结果解析
                results.append({
                    'title': f'搜索结果: {query}',
                    'url': f'https://www.bing.com/search?q={quote(query)}',
                    'snippet': '请访问链接查看搜索结果'
                })
                return results
        except Exception as e:
            print(f"必应搜索出错: {e}")
        return []
    
    def _search_google(self, query: str, num_results: int = 5) -> List[Dict]:
        """使用Google搜索（需要代理）"""
        # 简化实现，返回空列表
        print("Google搜索需要配置代理，暂不可用")
        return []
    
    def _search_baidu(self, query: str, num_results: int = 5) -> List[Dict]:
        """使用百度搜索"""
        try:
            url = "https://www.baidu.com/s"
            params = {"wd": query}
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            response = requests.get(url, params=params, headers=headers, timeout=10)
            
            if response.status_code == 200:
                results = [{
                    'title': f'百度搜索: {query}',
                    'url': f'https://www.baidu.com/s?wd={quote(query)}',
                    'snippet': '请访问链接查看搜索结果'
                }]
                return results
        except Exception as e:
            print(f"百度搜索出错: {e}")
        return []
    
    def _fetch_web_content(self, url: str) -> str:
        """
        获取网页内容
        
        Args:
            url: 网页URL
            
        Returns:
            网页文本内容
        """
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                # 简单提取文本内容
                content = response.text
                # 移除HTML标签
                import re
                text = re.sub('<[^<]+?>', '', content)
                # 移除多余空白
                text = ' '.join(text.split())
                return text[:5000]  # 限制返回长度
        except Exception as e:
            print(f"获取网页内容出错: {e}")
        return ""

    def _search_and_respond(self, query: str) -> str:
        """
        搜索并生成回答
        
        Args:
            query: 用户问题
            
        Returns:
            基于搜索结果的回答
        """
        # 执行搜索
        search_results = self._search_web(query, num_results=5)
        
        if not search_results:
            # 如果搜索失败，直接让模型回答
            return self.stream_response(query)
        
        # 构建包含搜索结果的提示
        search_context = "\n\n搜索结果：\n"
        for i, result in enumerate(search_results[:3], 1):  # 只使用前 3 个结果
            search_context += f"{i}. {result['title']}\n"
            if result.get('url'):
                search_context += f"   链接：{result['url']}\n"
            if result.get('snippet'):
                search_context += f"   摘要：{result['snippet']}\n"
        
        # 抓取第一个网页的内容
        if search_results and search_results[0].get('url'):
            web_content = self._fetch_web_content(search_results[0]['url'])
            if web_content:
                search_context += f"\n网页内容摘要:\n{web_content[:1000]}\n"
        
        # 构建增强提示词
        enhanced_prompt = f"""请基于以下搜索结果回答用户的问题。如果搜索结果与问题相关，请参考这些信息；如果无关，请根据你的知识回答。
{search_context}

用户问题：{query}

请给出准确、有帮助的回答，并注明信息来源（如果需要）。"""
        
        # 添加到对话历史
        self.conversation_history.append({
            "role": "user",
            "content": enhanced_prompt
        })
        
        self.conversation_turn += 1
        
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
        
        # 流式响应处理（与 stream_response 相同）
        try:
            print(f"\n助手 (基于搜索结果): ", end="", flush=True)
            
            full_response = ""
            url = f"{self.base_url}/api/chat"
            
            with requests.post(url, json=data, stream=True) as response:
                if response.status_code != 200:
                    print(f"\n错误：HTTP {response.status_code}")
                    return ""
                
                for line in response.iter_lines():
                    if line:
                        try:
                            line = line.decode('utf-8')
                            if line.strip():
                                json_chunk = json.loads(line)
                                
                                if "message" in json_chunk and "content" in json_chunk["message"]:
                                    content = json_chunk["message"]["content"]
                                    print(content, end="", flush=True)
                                    full_response += content
                                
                                if json_chunk.get("done", False):
                                    print()
                                    break
                        except:
                            continue
            
            # 添加助手回复到历史
            if full_response:
                self.conversation_history.append({
                    "role": "assistant",
                    "content": full_response
                })
            
            # 检查是否需要自动总结
            if self.memory_enabled and self.auto_summarize:
                self.summarize_conversation()
            
            return full_response
            
        except Exception as e:
            print(f"\n请求错误：{e}")
            return ""
    
    def memory_command(self):
        """记忆管理命令"""
        while True:
            print(f"\n{'=' * 50}")
            print("记忆管理")
            print(f"当前记忆数量: {len(self.memory)}")
            print(f"记忆功能: {'启用' if self.memory_enabled else '禁用'}")
            print(f"自动总结: {'启用' if self.auto_summarize else '禁用'}")
            print(f"总结阈值: {self.summary_threshold} 轮对话")
            print(f"{'=' * 50}")
            print("1. 查看记忆")
            print("2. 清除所有记忆")
            print("3. 切换记忆功能")
            print("4. 切换自动总结")
            print("5. 设置总结阈值")
            print("6. 保存记忆到文件")
            print("7. 从文件加载记忆")
            print("8. 返回主菜单")

            choice = input("\n请选择 (1-8): ").strip()

            if choice == "1":
                self.show_memory()
            elif choice == "2":
                self.clear_memory()
            elif choice == "3":
                self.toggle_memory()
            elif choice == "4":
                self.toggle_auto_summarize()
            elif choice == "5":
                self.set_summary_threshold()
            elif choice == "6":
                self.save_memory_to_file()
            elif choice == "7":
                self.load_memory_from_file()
            elif choice == "8":
                break
            else:
                print("无效选择，请重试")

    def show_memory(self):
        """显示记忆内容"""
        if not self.memory:
            print("\n暂无记忆")
            return

        print(f"\n{'=' * 50}")
        print(f"记忆库 ({len(self.memory)} 条)")
        print(f"{'=' * 50}")

        for i, summary in enumerate(self.memory, 1):
            print(f"\n{i}. [{summary.timestamp}]")
            if summary.topics:
                print(f"   主题: {', '.join(summary.topics)}")
            if summary.key_points:
                print(f"   要点:")
                for point in summary.key_points[:3]:  # 只显示前3个要点
                    print(f"     • {point}")
            if summary.summary_text:
                text = summary.summary_text[:100] + "..." if len(summary.summary_text) > 100 else summary.summary_text
                print(f"   摘要: {text}")
        print(f"{'=' * 50}")

    def clear_memory(self):
        """清除所有记忆"""
        confirm = input("\n确定清除所有记忆？(y/N): ").strip().lower()
        if confirm == 'y':
            self.memory = []
            self.current_summary = ConversationSummary(timestamp=self._get_timestamp())
            print("✓ 所有记忆已清除")

    def toggle_memory(self):
        """切换记忆功能"""
        self.memory_enabled = not self.memory_enabled
        print(f"✓ 记忆功能已{'启用' if self.memory_enabled else '禁用'}")

    def toggle_auto_summarize(self):
        """切换自动总结"""
        self.auto_summarize = not self.auto_summarize
        print(f"✓ 自动总结已{'启用' if self.auto_summarize else '禁用'}")

    def set_summary_threshold(self):
        """设置总结阈值"""
        try:
            threshold = int(input(f"输入新的总结阈值 (对话轮数, 当前: {self.summary_threshold}): "))
            if 1 <= threshold <= 50:
                self.summary_threshold = threshold
                print(f"✓ 总结阈值已设置为 {self.summary_threshold}")
            else:
                print("阈值必须在 1 到 50 之间")
        except ValueError:
            print("请输入有效的整数")

    def save_memory_to_file(self, filename: str = None):
        """保存记忆到文件"""
        # 使用配置中的记忆文件路径
        if filename is None:
            filename = self.memory_file
            # 如果是相对路径，转换为绝对路径
            if not os.path.isabs(filename):
                filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
        
        try:
            memory_data = [summary.to_dict() for summary in self.memory]
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(memory_data, f, ensure_ascii=False, indent=2)
            print(f"✓ 记忆已保存到 {filename}")
        except Exception as e:
            print(f"保存记忆失败: {e}")

    def load_memory_from_file(self, filename: str = None):
        """从文件加载记忆"""
        # 使用配置中的记忆文件路径
        if filename is None:
            filename = self.memory_file
            # 如果是相对路径，转换为绝对路径
            if not os.path.isabs(filename):
                filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
        
        try:
            if os.path.exists(filename):
                with open(filename, 'r', encoding='utf-8') as f:
                    memory_data = json.load(f)
    
                self.memory = []
                for data in memory_data:
                    summary = ConversationSummary(timestamp="")
                    summary.from_dict(data)
                    self.memory.append(summary)
                    
                # 如果有加载的记忆，设置当前总结为最后一个
                if self.memory:
                    self.current_summary = self.memory[-1]
    
                print(f"✓ 已从 {filename} 自动加载 {len(self.memory)} 条记忆")
            else:
                print(f"ℹ 未找到记忆文件 {filename}，将从空记忆开始")
        except Exception as e:
            print(f"⚠ 加载记忆失败：{e}")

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

                if choice.isdigit():
                    idx = int(choice) - 1
                    if 0 <= idx < len(models):
                        self.model = models[idx]
                        print(f"模型已切换为: {self.model}")
                    else:
                        print("无效的选择")
                else:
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
        print(f"\n{'=' * 50}")
        print(f"对话历史 (最近 {max_messages} 条):")
        print(f"{'=' * 50}")

        display_history = [msg for msg in self.conversation_history
                           if msg["role"] in ["user", "assistant"]]

        for msg in display_history[-max_messages:]:
            role = "用户" if msg["role"] == "user" else "助手"
            content = msg["content"]
            if len(content) > 100:
                content = content[:97] + "..."
            print(f"{role}: {content}")

        print(f"{'=' * 50}")
        print(f"总计: {len(display_history)} 条消息")
        print(f"当前轮数: {self.conversation_turn}\n")

    def show_help(self):
        """显示帮助信息"""
        help_text = """
🤖 AI-MemoryNext 智能对话助手

可用命令:
  exit, quit, q     - 退出程序
  /clear            - 清空对话历史
  /summary          - 手动总结当前对话
  help, /help       - 显示此帮助信息

💡 使用提示:
  • 直接输入问题即可与AI对话
  • 提及文件名（如"查看chatbot.py"）会自动读取文件
  • 询问实时信息会自动联网搜索
  • AI会自动记住对话中的重要信息
"""
        print(help_text)

    def run(self):
        """主对话循环"""
        print("\n对话开始！输入 'help' 查看可用命令。\n")

        while True:
            try:
                # 获取用户输入
                user_input = input("用户: ").strip()

                # 处理特殊命令
                if user_input.lower() in ['exit', 'quit', 'q']:
                    # 退出前自动保存记忆
                    if self.memory_enabled and self.memory:
                        self.save_memory_to_file()
                    print("\n感谢使用，再见！")
                    break

                elif user_input.lower() == '/clear':
                    confirm = input("确定清空对话历史？(y/N): ").strip().lower()
                    if confirm == 'y':
                        # 清空对话历史，但保留系统提示
                        system_msgs = [m for m in self.conversation_history if m["role"] == "system"]
                        self.conversation_history = system_msgs
                        self.conversation_turn = 0
                        print("✓ 对话历史已清空！")
                    continue

                elif user_input.lower() == '/summary':
                    self.summarize_conversation(force=True)
                    continue

                elif user_input.lower() in ['help', '/help']:
                    self.show_help()
                    continue

                elif user_input.lower() == '':
                    continue

                # 处理普通对话（带自动文件检测）
                start_time = time.time()
                
                # 检查是否需要自动读取文件
                if self.auto_file_read_enabled and self.file_read_enabled:
                    auto_read_result = self._auto_detect_and_read_files(user_input)
                    if auto_read_result:
                        # 如果自动读取了文件，将文件内容添加到提示中
                        user_input = auto_read_result
                
                self.stream_response(user_input)
                end_time = time.time()

                # 显示生成时间
                if self.show_generation_time:
                    elapsed = end_time - start_time
                    print(f"[生成时间: {elapsed:.2f}秒]")

            except KeyboardInterrupt:
                print("\n\n检测到中断，输入 'exit' 退出，或按回车继续...")
                try:
                    response = input("> ").strip().lower()
                    if response in ['exit', 'quit', 'q']:
                        print("\n感谢使用，再见！")
                        break
                except KeyboardInterrupt:
                    print("\n\n强制退出！")
                    break
            except Exception as e:
                print(f"\n错误: {e}")

    def read_file_command(self, file_path: str = None):
        """读取文件命令"""
        if not file_path:
            file_path = input("请输入文件路径: ").strip()
        
        if not file_path:
            print("未提供文件路径")
            return
        
        print(f"\n正在读取文件: {file_path}...")
        file_info = self.file_reader.read_file(file_path)
        
        if file_info.read_success:
            self.last_read_files.append(file_info)
            print(f"✓ 成功读取文件: {file_info.name}")
            print(f"  大小: {file_info.size} 字节")
            print(f"  行数: {len(file_info.content.split(chr(10)))} 行")
            print(f"  编码: {file_info.encoding}")
            print(f"\n{'='*60}")
            print(file_info.content[:2000])  # 显示前2000字符
            if len(file_info.content) > 2000:
                print(f"\n... [内容已截断，共 {len(file_info.content)} 字符]")
            print(f"{'='*60}\n")
            
            # 询问是否将文件内容添加到对话
            add_to_chat = input("是否将文件内容添加到当前对话？(y/N): ").strip().lower()
            if add_to_chat == 'y':
                self._add_file_to_conversation(file_info)
        else:
            print(f"✗ 读取失败: {file_info.error_message}")

    def _add_file_to_conversation(self, file_info):
        """将文件内容添加到对话历史"""
        file_context = f"""以下是文件 [{file_info.name}] 的内容：

```
{file_info.content[:8000]}  # 限制添加到对话的内容长度
```

请基于以上文件内容回答我的问题。"""
        
        self.conversation_history.append({
            "role": "user",
            "content": file_context
        })
        print(f"✓ 文件 [{file_info.name}] 已添加到对话上下文")

    def list_directory(self, dir_path: str = None):
        """
        列出目录下的所有文件和子目录
        
        Args:
            dir_path: 目录路径，如果为 None 则使用当前工作目录
        """
        if not dir_path:
            dir_path = os.getcwd()
        
        try:
            dir_obj = Path(dir_path)
            
            if not dir_obj.exists():
                return f"目录不存在：{dir_path}"
            
            if not dir_obj.is_dir():
                return f"路径不是目录：{dir_path}"
            
            # 获取目录内容
            items = list(dir_obj.iterdir())
            folders = [item for item in items if item.is_dir()]
            files = [item for item in items if item.is_file()]
            
            # 格式化输出
            result = f"📁 目录：{dir_obj.resolve()}\n"
            result += f"{'='*60}\n"
            result += f"子目录 ({len(folders)} 个):\n"
            
            for folder in sorted(folders):
                result += f"  📂 {folder.name}/\n"
            
            result += f"\n文件 ({len(files)} 个):\n"
            
            # 按扩展名分组显示文件
            file_types = {}
            for file in files:
                ext = file.suffix.lower()
                if ext not in file_types:
                    file_types[ext] = []
                file_types[ext].append(file.name)
            
            for ext in sorted(file_types.keys()):
                result += f"\n  {ext or '(无扩展名)'} 格式:\n"
                for filename in sorted(file_types[ext]):
                    # 获取文件大小
                    try:
                        size = file_types[ext][file_types[ext].index(filename)]
                        size_kb = size.stat().st_size / 1024
                        if size_kb < 1024:
                            result += f"    📄 {filename} ({size_kb:.1f} KB)\n"
                        else:
                            result += f"    📄 {filename} ({size_kb/1024:.1f} MB)\n"
                    except:
                        result += f"    📄 {filename}\n"
            
            result += f"{'='*60}\n"
            result += f"总计：{len(folders)} 个目录，{len(files)} 个文件\n"
            
            return result
            
        except PermissionError:
            return f"❌ 权限错误：无法访问目录 {dir_path}"
        except Exception as e:
            return f"❌ 错误：{e}"

    def _auto_detect_and_read_files(self, prompt: str) -> Optional[str]:
        """
        自动检测用户输入中是否包含文件读取意图，并执行读取
        
        Args:
            prompt: 用户输入
            
        Returns:
            如果读取了文件，返回增强后的提示词；否则返回None
        """
        # 使用模型判断是否需要读取文件
        check_prompt = f"""请分析以下用户输入，判断用户是否想要读取/查看/分析某个本地文件。

用户输入：{prompt}

如果用户明确提到了文件名（如"查看chatbot.py"、"分析一下config.json文件"、"帮我看看main.py的代码"），请回答：
READ_FILE: <文件名>

如果用户提到了多个文件（如"对比file1.py和file2.py"），请回答：
READ_FILES: <文件名1>, <文件名2>, ...

如果用户想要搜索文件内容（如"搜索包含 function 的文件"、"查找所有使用了 XXX 的代码"），请回答：
SEARCH_FILES: <搜索关键词>

如果用户想要浏览目录（如"D 盘 coding 文件夹里面有什么文件"、"列出 src 目录下的所有文件"），请回答：
LIST_DIRECTORY: <目录路径>

如果用户只是普通对话，不需要读取文件，请回答：
NO_ACTION

只回答以上格式之一，不要添加其他解释。"""

        try:
            check_response = self._call_model_sync(check_prompt, temperature=0.1)
            if not check_response:
                return None
            
            check_response = check_response.strip()
            
            # 处理读取单个文件
            if check_response.startswith("READ_FILE:"):
                filename = check_response.replace("READ_FILE:", "").strip()
                return self._execute_file_read(filename, prompt)
            
            # 处理读取多个文件
            elif check_response.startswith("READ_FILES:"):
                filenames_str = check_response.replace("READ_FILES:", "").strip()
                filenames = [f.strip() for f in filenames_str.split(",") if f.strip()]
                return self._execute_multiple_file_read(filenames, prompt)
            
            # 处理搜索文件
            elif check_response.startswith("SEARCH_FILES:"):
                keyword = check_response.replace("SEARCH_FILES:", "").strip()
                return self._execute_file_search(keyword, prompt)
            
            # 处理浏览目录
            elif check_response.startswith("LIST_DIRECTORY:"):
                dir_path = check_response.replace("LIST_DIRECTORY:", "").strip()
                return self._execute_list_directory(dir_path, prompt)
            
        except Exception as e:
            # 静默失败，不影响正常对话
            pass
        
        return None

    def _execute_file_read(self, filename: str, original_prompt: str) -> Optional[str]:
        """执行单个文件读取"""
        # 尝试不同路径查找文件
        possible_paths = [
            filename,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), filename),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"),
        ]
        
        # 如果文件名不包含扩展名，尝试常见扩展名
        if "." not in filename:
            for ext in [".py", ".json", ".txt", ".md", ".yaml", ".yml"]:
                possible_paths.insert(0, filename + ext)
        
        # 查找文件
        found_path = None
        for path in possible_paths:
            if "*" in path:
                # 使用glob匹配
                matches = glob.glob(path)
                if matches:
                    found_path = matches[0]
                    break
            elif os.path.isfile(path):
                found_path = path
                break
        
        if not found_path:
            return None
        
        # 读取文件
        print(f"\n📄 检测到文件读取意图，正在读取: {os.path.basename(found_path)}...")
        file_info = self.file_reader.read_file(found_path)
        
        if file_info.read_success:
            self.last_read_files.append(file_info)
            print(f"✓ 已读取文件: {file_info.name} ({file_info.size} 字节, {len(file_info.content.split(chr(10)))} 行)")
            
            # 构建增强提示词
            enhanced_prompt = f"""用户问题: {original_prompt}

我已自动读取了文件 [{file_info.name}]，内容如下：

```
{file_info.content[:10000]}
```

请基于以上文件内容回答用户的问题。如果文件内容与问题无关，请根据你的知识回答。"""
            return enhanced_prompt
        else:
            print(f"⚠ 读取文件失败: {file_info.error_message}")
            return None

    def _execute_multiple_file_read(self, filenames: List[str], original_prompt: str) -> Optional[str]:
        """执行多个文件读取"""
        file_contents = []
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        for filename in filenames:
            # 尝试查找文件
            found_path = None
            possible_paths = [
                filename,
                os.path.join(script_dir, filename),
            ]
            
            for path in possible_paths:
                if os.path.isfile(path):
                    found_path = path
                    break
            
            if found_path:
                file_info = self.file_reader.read_file(found_path)
                if file_info.read_success:
                    self.last_read_files.append(file_info)
                    file_contents.append((file_info.name, file_info.content[:5000]))
        
        if not file_contents:
            return None
        
        print(f"\n📄 检测到多文件读取意图，已读取 {len(file_contents)} 个文件")
        
        # 构建增强提示词
        files_section = "\n\n".join([
            f"=== 文件: {name} ===\n```\n{content}\n```"
            for name, content in file_contents
        ])
        
        enhanced_prompt = f"""用户问题: {original_prompt}

我已自动读取了以下文件：

{files_section}

请基于以上文件内容回答用户的问题。"""
        return enhanced_prompt

    def _execute_file_search(self, keyword: str, original_prompt: str) -> Optional[str]:
        """执行文件搜索"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        print(f"\n🔍 检测到文件搜索意图，正在搜索: '{keyword}'...")
        results = self.file_reader.search_files(script_dir, keyword, extensions=['.py'])
        
        if not results:
            print(f"⚠ 未找到包含 '{keyword}' 的文件")
            return None
        
        print(f"✓ 找到 {len(results)} 个匹配文件")
        
        # 读取前3个匹配文件的内容
        file_contents = []
        for result in results[:3]:
            file_info = self.file_reader.read_file(result['file_path'])
            if file_info.read_success:
                self.last_read_files.append(file_info)
                # 提取匹配的行及其上下文
                matches_text = "\n".join([
                    f"行 {m['line_number']}: {m['content']}"
                    for m in result['matches'][:5]
                ])
                file_contents.append((file_info.name, matches_text))
        
        # 构建增强提示词
        files_section = "\n\n".join([
            f"=== 文件: {name} ===\n匹配内容:\n{content}"
            for name, content in file_contents
        ])
        
        enhanced_prompt = f"""用户问题：{original_prompt}

我在以下文件中搜索到了 '{keyword}':

{files_section}

请基于以上搜索结果回答用户的问题。"""
        return enhanced_prompt

    def _execute_list_directory(self, dir_path: str, original_prompt: str) -> Optional[str]:
        """执行目录浏览"""
        # 解析路径，支持多种格式
        dir_path = dir_path.strip()
        
        # 处理类似"D 盘 coding 文件夹"这样的描述
        if '盘' in dir_path and '文件夹' in dir_path:
            # 尝试提取盘符和路径
            import re
            match = re.search(r'([A-Za-z])[盘 |][\\/]?([^文件夹]+) 文件夹', dir_path)
            if match:
                drive = match.group(1).upper()
                folder = match.group(2).strip('\\/')
                dir_path = f"{drive}:\\{folder}"
        
        print(f"\n📁 检测到目录浏览意图，正在查看：{dir_path}...")
        
        # 使用 list_directory 方法获取目录内容
        result = self.list_directory(dir_path)
        
        if result.startswith("❌"):
            print(f"⚠ {result}")
            return None
        
        print(f"✓ 已获取目录内容")
        
        # 构建增强提示词
        enhanced_prompt = f"""用户问题：{original_prompt}

我已获取了目录内容：

{result}

请基于以上目录信息回答用户的问题。如果用户要求分析某个具体文件，可以进一步读取该文件。"""
        return enhanced_prompt

    def files_command(self):
        """文件读取管理菜单"""
        while True:
            print(f"\n{'='*50}")
            print("文件读取管理")
            print(f"{'='*50}")
            print(f"最近读取文件数: {len(self.last_read_files)}")
            print(f"基础路径: {self.file_reader.base_path or '无限制'}")
            print(f"{'='*50}")
            print("1. 读取单个文件")
            print("2. 读取目录")
            print("3. 搜索文件内容")
            print("4. 查看最近读取的文件")
            print("5. 将最近文件添加到对话")
            print("6. 清空最近读取列表")
            print("7. 返回主菜单")
            
            choice = input("\n请选择 (1-7): ").strip()
            
            if choice == "1":
                path = input("请输入文件路径: ").strip()
                if path:
                    self.read_file_command(path)
            elif choice == "2":
                self._read_directory_command()
            elif choice == "3":
                self._search_files_command()
            elif choice == "4":
                self._show_recent_files()
            elif choice == "5":
                self._add_recent_file_to_chat()
            elif choice == "6":
                self.last_read_files = []
                print("✓ 已清空最近读取列表")
            elif choice == "7":
                break
            else:
                print("无效选择")

    def _read_directory_command(self):
        """读取目录命令"""
        dir_path = input("请输入目录路径: ").strip()
        if not dir_path:
            print("未提供目录路径")
            return
        
        ext_input = input("文件扩展名过滤 (如 .py,.txt，留空表示所有): ").strip()
        extensions = None
        if ext_input:
            extensions = [e.strip() for e in ext_input.split(',')]
        
        recursive = input("是否递归读取子目录？(y/N): ").strip().lower() == 'y'
        
        try:
            max_files = int(input("最大读取文件数 (默认10): ").strip() or "10")
        except:
            max_files = 10
        
        print(f"\n正在读取目录: {dir_path}...")
        files = self.file_reader.read_directory(dir_path, extensions, recursive, max_files)
        
        if files:
            print(f"✓ 成功读取 {len(files)} 个文件:")
            for i, f in enumerate(files, 1):
                print(f"  {i}. {f.name} ({f.size} 字节)")
            self.last_read_files.extend(files)
            
            # 询问是否添加到对话
            add = input("\n是否将这些文件添加到对话？(y/N): ").strip().lower()
            if add == 'y':
                for f in files[:3]:  # 最多添加3个
                    self._add_file_to_conversation(f)
        else:
            print("未找到可读取的文件")

    def _search_files_command(self):
        """搜索文件命令"""
        dir_path = input("请输入搜索目录: ").strip() or "."
        keyword = input("请输入搜索关键字: ").strip()
        
        if not keyword:
            print("未提供搜索关键字")
            return
        
        ext_input = input("文件扩展名过滤 (如 .py,.txt，留空表示所有): ").strip()
        extensions = None
        if ext_input:
            extensions = [e.strip() for e in ext_input.split(',')]
        
        print(f"\n正在搜索包含 '{keyword}' 的文件...")
        results = self.file_reader.search_files(dir_path, keyword, extensions)
        
        if results:
            print(f"✓ 找到 {len(results)} 个匹配文件:")
            for r in results:
                print(f"\n  📄 {r['file_name']}")
                for match in r['matches'][:3]:
                    print(f"     行 {match['line_number']}: {match['content'][:80]}")
        else:
            print("未找到匹配的文件")

    def _show_recent_files(self):
        """显示最近读取的文件"""
        if not self.last_read_files:
            print("\n暂无最近读取的文件")
            return
        
        print(f"\n{'='*50}")
        print(f"最近读取的文件 ({len(self.last_read_files)} 个)")
        print(f"{'='*50}")
        for i, f in enumerate(self.last_read_files[-10:], 1):  # 显示最近10个
            status = "✓" if f.read_success else "✗"
            print(f"{i}. {status} {f.name} ({f.size} 字节)")
        print(f"{'='*50}")

    def _add_recent_file_to_chat(self):
        """将最近读取的文件添加到对话"""
        if not self.last_read_files:
            print("\n暂无最近读取的文件")
            return
        
        self._show_recent_files()
        try:
            idx = int(input("\n选择要添加的文件编号 (1-{}): ".format(len(self.last_read_files))) or "0")
            if 1 <= idx <= len(self.last_read_files):
                self._add_file_to_conversation(self.last_read_files[idx-1])
            else:
                print("无效的选择")
        except ValueError:
            print("请输入有效的数字")


def main():
    """主函数"""
    # 欢迎信息
    print("🤖 AI-MemoryNext 智能对话助手")
    print("正在初始化...")
    
    # 加载配置
    config = load_config()
    base_url = config.get('model', {}).get('base_url', 'http://localhost:11434')
    
    # 检查 Ollama 服务是否可用
    try:
        response = requests.get(base_url, timeout=5)
        if response.status_code != 200:
            print(f"警告: 无法连接到 Ollama 服务 ({base_url})，请确保已启动: ollama serve")
            print("将尝试继续运行，但可能会连接失败...")
    except requests.exceptions.ConnectionError:
        print(f"警告: Ollama 服务未启动 ({base_url})，请运行: ollama serve")
        print("是否继续？(y/N): ", end="")
        choice = input().strip().lower()
        if choice != 'y':
            return

    # 创建聊天实例（使用配置文件）
    chat = OllamaChatWithMemory(config=config)

    # 运行对话
    chat.run()


if __name__ == "__main__":
    main()