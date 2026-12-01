#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    bai[1-4]) ;;
    *) echo "Cách dùng: bash setup.sh {bai1|bai2|bai3|bai4}" >&2; exit 2 ;;
esac
if [[ $# -ne 1 ]]; then
    echo "Chọn một bài cho mỗi lần chạy." >&2
    exit 2
fi

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$project_dir/$1"

if [[ ! -x .venv/bin/python || ! -f .venv/bin/activate ]]; then
    if ! command -v python3.12 >/dev/null; then
        echo "Cần cài Python 3.12 có mô-đun venv để tạo môi trường của bài." >&2
        exit 1
    fi
    python3.12 -m venv .venv
fi

source .venv/bin/activate
python -m pip install -r requirements.txt
exec python -m jupyterlab
