#!/usr/bin/env bash
set -uo pipefail
cd -- "$(dirname -- "$0")"
source env.sh
exec 9>logs/supervisor.lock
flock -n 9 || exit 73
for attempt in 1 2 3 4; do
    if [[ -e verification.json && -e mail/07-submission.json ]]; then exit 0; fi
    if [[ -e logs/pipeline.exit ]]; then mv logs/pipeline.exit "logs/pipeline.$(date +%s).exit"; fi
    printf '\n' >>logs/pipeline.log
    bash launch.sh
    code=$?
    if [[ "$code" == 0 ]]; then exit 0; fi
    if ! tail -c 8000 logs/pipeline.log | grep -Eiq 'No space left on device|Errno 28|disk reserve|Insufficient storage' && [[ -e logs/pipeline.exit ]]; then exit "$code"; fi
    sleep 60
    until python3 -B -c 'import tempfile,os,shutil; assert shutil.disk_usage(".").free>3.8*2**30; f=tempfile.TemporaryFile(dir="logs");f.write(b"0"*8192);f.flush();os.fsync(f.fileno());f.close()'; do sleep 120; done
done
exit 1
