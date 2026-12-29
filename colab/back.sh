#!/bin/bash
# Kaggleの置き場（kuchipaku-colab）を、この学習を始める前の状態に戻す
cd /tmp/kuchi; rm -rf back; mkdir back; ln inp/state/kuchipaku_state.bin back/ || cp inp/state/kuchipaku_state.bin back/; cp out/dataset-metadata.json back/
echo '{"at": 1798494729, "target": 60, "minutes": 73.9, "clips": 1019, "finished": true, "mode": "学習だけ", "blocked": false, "before": 59.940357852882705, "after": 55.31809145129225}' > back/summary.json
kaggle datasets version -p back -m "back to the 55.3% model" 2>&1 | tail -c 300
