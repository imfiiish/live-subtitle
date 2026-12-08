#!/usr/bin/env bash
# 一键启动 live-subtitle：确保虚拟环境存在，然后透传所有参数。
#   ./start.sh                 # 英文/中文按 $LANG 自动选择，系统声音
#   ./start.sh --list-sources
#   ./start.sh -l en -s mic --srt out.srt
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

BIN=.venv/bin/live-subtitle

if [[ ! -x $BIN ]]; then
    echo "==> 首次运行：创建 .venv 并安装依赖" >&2
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.12 .venv
        uv sync
    else
        python3 -m venv .venv
        .venv/bin/python -m pip install -U pip
        .venv/bin/python -m pip install -e .
    fi
fi

exec "$BIN" "$@"
