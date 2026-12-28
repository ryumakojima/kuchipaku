#!/bin/bash
# 会見の学習が終わったら、新しいモデルで自分の口の学習をやり直す: bash after.sh /tmp/kuchi/go.py
# （引数は、見守っているセルにまだ動いていると知らせるための目印）
cd /tmp/kuchi; export MULTIVSR=/tmp/kuchi/multivsr; mkdir -p own_out
while pgrep -f '^python3 /tmp/kuchi/go.py' > /dev/null; do sleep 20; done
if grep -q 全部おわり log.txt; then python3 own_train.py own_out >> log.txt 2>&1; fi
sleep 40
