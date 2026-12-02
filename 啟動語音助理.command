#!/bin/zsh
# 雙擊啟動：載入模型（約 20 秒）後說「我準備好了，請說」，之後直接說話即可。關閉視窗或按 Ctrl+C 結束。
cd "$(dirname "$0")"
caffeinate -i .venv-rag/bin/python voice/chat.py "$@" 2>/dev/null
