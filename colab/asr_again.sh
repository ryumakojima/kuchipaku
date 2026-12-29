#!/bin/bash
# 文字起こしだけをやり直す（口の特徴を出しているあいだに、横で動かす）
cd /tmp/kuchi; git -C repo pull -q
python3 - <<'E'
s = open("repo/colab/long.py", encoding="utf-8").read(); q = "'" * 3
open("asr.py", "w", encoding="utf-8").write(s.split("ASR = r" + q)[1].split(q)[0])
E
rm -f takes/*.asr; V=/tmp/kuchi/kvenv; N=$V/lib/python3.12/site-packages/nvidia; export LD_LIBRARY_PATH=$N/cublas/lib:$N/cudnn/lib:$LD_LIBRARY_PATH; unset PYTHONPATH
for r in 0 1 2; do $V/bin/python -u asr.py $r 3 /tmp/kuchi/takes >> log.txt 2>&1 & done; wait
echo "文字起こしのやり直しが終わりました $(ls takes/*.asr | wc -l)" >> log.txt
