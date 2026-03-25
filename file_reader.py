#!/usr/bin/env python3
"""
文件读取模块 - 为大模型提供安全的本地文件读取功能
支持格式：文本文件、代码文件、JSON、Markdown、PDF（可选）等
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, List, Union, Callable
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class FileInfo:
    """文件信息数据类"""
    path: str
    name: str
    extension: str
    size: int
    modified_time: str
    content: str = ""
    encoding: str = "utf-8"
    read_success: bool = True
    error_message: str = ""


class FileReader:
    """文件读取器类"""
    
    # 支持的文本文件扩展名
    TEXT_EXTENSIONS = {
        '.txt', '.md', '.markdown', '.json', '.xml', '.yaml', '.yml',
        '.py', '.js', '.ts', '.java', '.c', '.cpp', '.h', '.hpp',
        '.cs', '.go', '.rs', '.rb', '.php', '.swift', '.kt',
        '.html', '.htm', '.css', '.scss', '.sass', '.less',
        '.sh', '.bash', '.zsh', '.ps1', '.bat', '.cmd',
        '.sql', '.dockerfile', '.gitignore', '.env',
        '.log', '.ini', '.conf', '.cfg', '.properties',
        '.vue', '.jsx', '.tsx', '.svelte'
    }
    
    # 默认编码列表
    ENCODINGS = ['utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']
    
    def __init__(self, base_path: Optional[str] = None, max_file_size: int = 10 * 1024 * 1024):
        """
        初始化文件读取器
        
        Args:
            base_path: 基础路径，限制只能读取该路径下的文件（安全限制）
            max_file_size: 最大文件大小（字节），默认10MB
        """
        self.base_path = Path(base_path).resolve() if base_path else None
        self.max_file_size = max_file_size
        self.read_history: List[Dict] = []
        
    def _is_safe_path(self, file_path: str) -> bool:
        """检查文件路径是否在安全范围内"""
        if self.base_path is None:
            return True
            
        try:
            target_path = Path(file_path).resolve()
            # 检查目标路径是否在基础路径下
            return str(target_path).startswith(str(self.base_path))
        except Exception:
            return False
    
    def _detect_encoding(self, file_path: str) -> str:
        """检测文件编码"""
        for encoding in self.ENCODINGS:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    f.read()
                return encoding
            except (UnicodeDecodeError, UnicodeError):
                continue
        return 'utf-8'  # 默认返回utf-8
    
    def _is_text_file(self, file_path: str) -> bool:
        """判断是否为文本文件"""
        ext = Path(file_path).suffix.lower()
        
        # 检查扩展名
        if ext in self.TEXT_EXTENSIONS:
            return True
            
        # 无扩展名的文件尝试读取
        if ext == '':
            return True
            
        # 尝试读取前几个字节判断
        try:
            with open(file_path, 'rb') as f:
                chunk = f.read(1024)
                # 如果包含空字节，可能是二进制文件
                if b'\x00' in chunk:
                    return False
                # 尝试用utf-8解码
                try:
                    chunk.decode('utf-8')
                    return True
                except UnicodeDecodeError:
                    return False
        except Exception:
            return False
    
    def read_file(self, file_path: str, max_length: Optional[int] = None) -> FileInfo:
        """
        读取单个文件
        
        Args:
            file_path: 文件路径
            max_length: 最大读取字符数（用于限制大文件）
            
        Returns:
            FileInfo对象
        """
        path_obj = Path(file_path)
        
        # 安全检查
        if not self._is_safe_path(file_path):
            return FileInfo(
                path=file_path,
                name=path_obj.name,
                extension=path_obj.suffix,
                size=0,
                modified_time="",
                read_success=False,
                error_message="文件路径超出允许范围"
            )
        
        # 检查文件是否存在
        if not path_obj.exists():
            return FileInfo(
                path=file_path,
                name=path_obj.name,
                extension=path_obj.suffix,
                size=0,
                modified_time="",
                read_success=False,
                error_message="文件不存在"
            )
        
        # 检查是否为文件
        if not path_obj.is_file():
            return FileInfo(
                path=file_path,
                name=path_obj.name,
                extension=path_obj.suffix,
                size=0,
                modified_time="",
                read_success=False,
                error_message="路径不是文件"
            )
        
        # 检查文件大小
        file_size = path_obj.stat().st_size
        if file_size > self.max_file_size:
            return FileInfo(
                path=file_path,
                name=path_obj.name,
                extension=path_obj.suffix,
                size=file_size,
                modified_time=datetime.fromtimestamp(path_obj.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                read_success=False,
                error_message=f"文件大小 ({file_size} 字节) 超过限制 ({self.max_file_size} 字节)"
            )
        
        # 检查是否为文本文件
        if not self._is_text_file(file_path):
            return FileInfo(
                path=file_path,
                name=path_obj.name,
                extension=path_obj.suffix,
                size=file_size,
                modified_time=datetime.fromtimestamp(path_obj.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                read_success=False,
                error_message="无法读取二进制文件"
            )
        
        # 检测编码并读取
        encoding = self._detect_encoding(file_path)
        
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
                
            # 如果设置了最大长度，截断内容
            if max_length and len(content) > max_length:
                content = content[:max_length] + f"\n\n... [内容已截断，共 {len(content)} 字符]"
            
            file_info = FileInfo(
                path=str(path_obj.resolve()),
                name=path_obj.name,
                extension=path_obj.suffix.lower(),
                size=file_size,
                modified_time=datetime.fromtimestamp(path_obj.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                content=content,
                encoding=encoding,
                read_success=True
            )
            
            # 记录读取历史
            self.read_history.append({
                'path': file_path,
                'timestamp': datetime.now().isoformat(),
                'success': True
            })
            
            return file_info
            
        except Exception as e:
            return FileInfo(
                path=file_path,
                name=path_obj.name,
                extension=path_obj.suffix,
                size=file_size,
                modified_time=datetime.fromtimestamp(path_obj.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                read_success=False,
                error_message=str(e)
            )
    
    def read_files(self, file_paths: List[str], max_length: Optional[int] = None) -> List[FileInfo]:
        """
        批量读取多个文件
        
        Args:
            file_paths: 文件路径列表
            max_length: 每个文件最大读取字符数
            
        Returns:
            FileInfo对象列表
        """
        results = []
        for path in file_paths:
            results.append(self.read_file(path, max_length))
        return results
    
    def read_directory(self, dir_path: str, 
                      extensions: Optional[List[str]] = None,
                      recursive: bool = False,
                      max_files: int = 50) -> List[FileInfo]:
        """
        读取目录下的所有文本文件
        
        Args:
            dir_path: 目录路径
            extensions: 指定扩展名列表（如 ['.py', '.txt']），None表示所有支持的类型
            recursive: 是否递归读取子目录
            max_files: 最大读取文件数
            
        Returns:
            FileInfo对象列表
        """
        dir_obj = Path(dir_path)
        
        if not dir_obj.exists() or not dir_obj.is_dir():
            return []
        
        results = []
        count = 0
        
        # 确定遍历方式
        if recursive:
            iterator = dir_obj.rglob('*')
        else:
            iterator = dir_obj.iterdir()
        
        for item in iterator:
            if count >= max_files:
                break
                
            if item.is_file():
                # 检查扩展名
                ext = item.suffix.lower()
                if extensions is None:
                    # 使用内置支持的扩展名
                    if ext not in self.TEXT_EXTENSIONS and ext != '':
                        continue
                else:
                    if ext not in extensions:
                        continue
                
                file_info = self.read_file(str(item))
                if file_info.read_success:
                    results.append(file_info)
                    count += 1
        
        return results
    
    def search_files(self, dir_path: str, 
                    keyword: str,
                    extensions: Optional[List[str]] = None) -> List[Dict]:
        """
        在目录中搜索包含关键字的文件
        
        Args:
            dir_path: 目录路径
            keyword: 搜索关键字
            extensions: 指定扩展名列表
            
        Returns:
            包含匹配信息的字典列表
        """
        results = []
        files = self.read_directory(dir_path, extensions, recursive=True, max_files=100)
        
        for file_info in files:
            if keyword in file_info.content:
                # 找到匹配的行
                lines = file_info.content.split('\n')
                matching_lines = []
                for i, line in enumerate(lines, 1):
                    if keyword in line:
                        matching_lines.append({
                            'line_number': i,
                            'content': line.strip()[:200]  # 限制行长度
                        })
                
                results.append({
                    'file_path': file_info.path,
                    'file_name': file_info.name,
                    'matches': matching_lines[:10]  # 最多返回10个匹配
                })
        
        return results
    
    def get_file_summary(self, file_info: FileInfo) -> str:
        """
        获取文件的摘要信息（用于展示给大模型）
        
        Args:
            file_info: FileInfo对象
            
        Returns:
            格式化的文件信息字符串
        """
        if not file_info.read_success:
            return f"文件: {file_info.name}\n错误: {file_info.error_message}\n"
        
        lines = file_info.content.split('\n')
        
        summary = f"""{'='*60}
文件: {file_info.name}
路径: {file_info.path}
大小: {file_info.size} 字节
行数: {len(lines)} 行
编码: {file_info.encoding}
修改时间: {file_info.modified_time}
{'='*60}
内容:
{file_info.content}
{'='*60}
"""
        return summary
    
    def format_for_llm(self, file_infos: Union[FileInfo, List[FileInfo]]) -> str:
        """
        将文件信息格式化为适合大模型阅读的格式
        
        Args:
            file_infos: 单个FileInfo或FileInfo列表
            
        Returns:
            格式化后的字符串
        """
        if isinstance(file_infos, FileInfo):
            file_infos = [file_infos]
        
        formatted = []
        for info in file_infos:
            formatted.append(self.get_file_summary(info))
        
        return '\n'.join(formatted)


# 便捷函数
def read_file(file_path: str, max_length: Optional[int] = None) -> str:
    """
    快速读取文件内容的便捷函数
    
    Args:
        file_path: 文件路径
        max_length: 最大读取字符数
        
    Returns:
        文件内容字符串，失败返回错误信息
    """
    reader = FileReader()
    result = reader.read_file(file_path, max_length)
    
    if result.read_success:
        return result.content
    else:
        return f"读取失败: {result.error_message}"


def read_files(file_paths: List[str], max_length: Optional[int] = None) -> Dict[str, str]:
    """
    批量读取文件的便捷函数
    
    Args:
        file_paths: 文件路径列表
        max_length: 每个文件最大读取字符数
        
    Returns:
        字典，键为文件路径，值为内容或错误信息
    """
    reader = FileReader()
    results = reader.read_files(file_paths, max_length)
    
    return {
        info.path: info.content if info.read_success else f"读取失败: {info.error_message}"
        for info in results
    }


# 示例用法
if __name__ == "__main__":
    # 创建文件读取器（限制在项目目录下）
    reader = FileReader(base_path=".")
    
    # 读取单个文件
    print("=== 读取单个文件 ===")
    result = reader.read_file("chatbot.py", max_length=5000)
    print(reader.get_file_summary(result))
    
    # 读取目录
    print("\n=== 读取目录中的Python文件 ===")
    files = reader.read_directory(".", extensions=['.py'], max_files=5)
    for f in files:
        print(f"- {f.name} ({f.size} 字节)")
    
    # 搜索文件
    print("\n=== 搜索包含 'class' 的文件 ===")
    search_results = reader.search_files(".", keyword="class", extensions=['.py'])
    for r in search_results[:3]:
        print(f"文件: {r['file_name']}")
        for match in r['matches'][:2]:
            print(f"  行 {match['line_number']}: {match['content']}")
