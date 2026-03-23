@echo off
chcp 65001 >nul
echo ========================================
echo AI-Memory-Next 启动程序 (Ollama 版本)
echo ========================================
echo.

echo [1/3] 检查 Python 环境...
C:\Users\ChenTaooo\AppData\Local\Programs\Python\Python314\python.exe --version
if errorlevel 1 (
    echo ❌ Python 未找到！
    pause
    exit /b 1
)
echo ✅ Python 已就绪
echo.

echo [2/3] 检查依赖包...
C:\Users\ChenTaooo\AppData\Local\Programs\Python\Python314\python.exe -c "import requests, chromadb" 2>nul
if errorlevel 1 (
    echo ⚠️  缺少依赖包，正在安装...
    C:\Users\ChenTaooo\AppData\Local\Programs\Python\Python314\Scripts\pip.exe install requests chromadb sentence-transformers numpy
) else (
    echo ✅ 依赖包已安装
)
echo.

echo [3/3] 启动 AI-Memory-Next...
echo 💡 提示：首次运行会下载嵌入模型，请耐心等待
echo.
C:\Users\ChenTaooo\AppData\Local\Programs\Python\Python314\python.exe StartMain.py

pause
