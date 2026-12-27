#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
mkdir -p tmp logs mail
exec >>logs/pipeline.log 2>&1
trap 's=$?; echo "$s" > logs/pipeline.exit.tmp; mv logs/pipeline.exit.tmp logs/pipeline.exit; exit "$s"' EXIT
if [[ "${1:-}" == --join-pilot ]]; then
    wait_stage() {
        while [[ ! -s logs/$1.exit ]]; do sleep 4; done
        if [[ $(cat "logs/$1.exit") != 0 ]]; then
            python -c "from pipeline import notify; notify('alert-$1','预检查未通过','请查看 logs/$1.log，已保留已完成的数据。')"
            exit 1
        fi
    }
    wait_stage main_collect
    python -u project/audit_v3.py main >logs/main_audit.log 2>&1
    wait_stage preflight_train
fi
python -B -u pipeline.py
