# 口パク日本語入力：学習の自動運転

2時間ごとにGitHub ActionsがKaggleの無料GPUを動かし、動画集め → 学習 → 動画を増やして再学習（60 → 180 → 360分）を進める。スマホもPCもつけておかなくてよい。

必要な設定は1つだけ：Settings → Secrets and variables → Actions に `KAGGLE_API_TOKEN` を登録する。

- `state.json`：いまどこまで進んだか
- `results/`：文字誤り率と読み取り例、止まったときのエラー
- 節目と停止はIssueで通知
