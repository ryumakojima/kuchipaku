# 口パク日本語入力：学習の自動運転

2時間ごとにGitHub ActionsがKaggleの無料GPUを動かし、動画集め（CPU）→ 学習（GPU）→ 動画を増やして再学習（60 → 180 → 360分）を進める。スマホもPCもつけておかなくてよい。

必要な設定は1つだけ：Settings → Secrets and variables → Actions に `KAGGLE_API_TOKEN` を登録する。

- `state.json`：いまどこまで進んだか
- `results/`：文字誤り率と読み取り例、止まったときのエラー
- 節目と停止はIssueで通知

## 口パク入力のページ（web/）

声を出さずに口を動かすと文字になる。計算は全部スマホのブラウザの中で行い、映像は外に送らない。

- 学習が1回終わるたびに `export.py` がモデルをブラウザ用に変換し、`web.yml` がGitHub Pagesに載せる
- `web/lib/` は onnxruntime-web 1.31.1 と、顔の位置を取る BlazeFace（MediaPipe）

### 大型モデル

名前は「大トロ 1.0」（もとからあるモデルは「トロ 1.0」）。ページの下で選べる。スマホではメモリが足りずに落ちることがある。[AVista large](https://huggingface.co/enactic/avista-large)（Enactic、Apache-2.0）を、口の映像だけで読めるように日本語の動画 約24時間で学習し直したもの。研究用・非商用。`colab/big.py` で学習し、`colab/bigweb.py` でブラウザ用に変換する。
