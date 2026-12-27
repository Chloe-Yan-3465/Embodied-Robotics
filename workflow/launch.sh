#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ "${1:-}" != --gpu-confirmed ]]; then echo '未确认 GPU，保持无卡模式。'; exit 64; fi
source env.sh
export V4_GPU_CONFIRMED=yes
mkdir -p tmp logs reports mail
if [[ "${2:-}" != --worker ]]; then
  command -v tmux >/dev/null
  python -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name())'
  if python -B -c 'import notifier,sys;sys.exit(not notifier.AUTH.is_file())'; then
    tmux has-session -t =exp3-mail-v4 2>/dev/null || tmux new-session -d -s exp3-mail-v4 -c "$PWD" 'python3 -Bu notifier.py run >> logs/notifier.log 2>&1'
  else
    echo 'SMTP 尚未配置，事件将保存在 mail，配置后可启动补发。'
  fi
  exec tmux new-session -d -s embodied-exp3-v4 -c "$PWD" 'bash launch.sh --gpu-confirmed --worker'
fi
exec >> logs/pipeline.log 2>&1
trap 'echo $? > logs/pipeline.exit' EXIT
for attempt in 1 2 3 4; do
  if python -Bu runner.py; then exit 0; fi
  if ! tail -c 8000 logs/pipeline.log | grep -Ei 'Errno 28|No space left|5 GiB reserve|No usable temporary'; then exit 1; fi
  sleep 90
  until python -B -c 'import os,shutil,tempfile;assert shutil.disk_usage(".").free>5.5*2**30;f=tempfile.TemporaryFile(dir="logs");f.write(b"x"*8192);f.flush();os.fsync(f.fileno())'; do sleep 120; done
  python -B -c "from runner import notify;notify('alert-recovery-$attempt','存储已恢复','已检查数据盘写入，正在从最近断点恢复。')"
done
exit 1
