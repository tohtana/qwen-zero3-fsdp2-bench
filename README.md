# A100 ×4 で ZeRO-3 と FSDP2 を比較する

[Implicit None のベンチマーク](https://implicit-none.com/ja/deepspeed-zero-vs-fsdp2-benchmark/)を Qwen2.5-3B で再実行し、ZeRO-3 の各 decoder layer を Leaf Module に指定した効果を調べた。

**Leaf 指定だけで 9,982 → 15,239 tok/s（+52.7%）に改善し、FSDP2 reshard と同程度の速度になった。** ピークメモリの増分は 0.13 GiB/GPU。公開コードで観測した ZeRO-3 の速度は FSDP2 の 70% で、記事の 55% ほどの差は出なかった。

## FSDP2 no-reshard を含む追加測定

[English results and reproduction steps for all four configurations](FOURWAY.md)

別の A100 40GB ×4 ノードで、FSDP2 の reshard あり・なしと ZeRO-3 の Leaf あり・なしを各 5 回測定した。下に掲載した初回の 6 条件とは別に、[4 条件の結果とログ](reference/fourway/)を保存した。

```bash
python3 scripts/fourway.py reference/fourway  # 保存済みの英語表を再集計
bash run.sh fourway                          # 同じ 4 条件を GPU で再測定
```

## 使い方

GitHub から取得する場合は、次のコマンドを実行する。

```bash
git clone https://github.com/tohtana/qwen-zero3-fsdp2-bench.git
cd qwen-zero3-fsdp2-bench
```

ZIP を受け取った場合は展開して `qwen-zero3-fsdp2-bench` に移動する。Git bundle を受け取った場合は次のように clone する。

```bash
git clone qwen-zero3-fsdp2-bench.bundle qwen-zero3-fsdp2-bench
cd qwen-zero3-fsdp2-bench
```

以降のコマンドはリポジトリのルートで実行する。保存済みの測定を確認するだけなら、Python 3.10 以降の標準ライブラリだけでよい。

```bash
python3 scripts/summarize.py reference
python3 scripts/verify.py
```

最初のコマンドは各 rank のログから下の表を再計算する。2 番目は参照データの SHA-256、生成したベンチマークと実測コードの一致、README の表を検証する。GPU、Docker、ネットワークは使わない。

### GPU で再測定する

Linux x86-64、Bash、Docker、NVIDIA Container Toolkit、CUDA 12.8 対応ドライバが必要。GPU 0〜3 に NVIDIA A100 40GB を割り当て、`nvidia-smi topo -m` で 4 枚が NVLink 接続であることを確認する。各 GPU をほかのジョブと共有しない。コンテナは共有メモリ 16 GiB を使う。

```bash
bash run.sh compare
```

| モード | 実行内容 |
|---|---|
| `bash run.sh stock` | 公開コードで ZeRO-3 と FSDP2 reshard を各 1 回実行。モード省略時も同じ |
| `bash run.sh compare` | stock に続けて、ZeRO-3、FSDP2、ZeRO-3 + Leaf を各 5 回実行 |
| `bash run.sh all` | stock に続けて表の全 6 条件を各 5 回実行。さらにフックの軽量計測と決定的実行による重み検証を行う |

初回の 6 条件と診断を再現するには `all`、no-reshard を含む追加測定には `fourway` を使う。Docker Hub、PyPI、Hugging Face に接続してイメージ、依存パッケージ、モデル設定、トークナイザーを取得する。学習済み重みやデータセットは不要。PyTorch イメージは digest、主要パッケージは [requirements.txt](settings/requirements.txt)、モデルの revision とファイルは [model.txt](settings/model.txt) で固定した。

実行ごとに新しい `runs/<mode>.<ランダム文字列>/` を作り、最初に出力先を表示する。失敗時も途中のログは残る。完了時の集計は `summary.txt` に出力する。再集計には、表示されたパスを `python3 scripts/summarize.py` に渡す。`fourway` では `python3 scripts/fourway.py` を使う。

### 手元の ZeRO-3 設定に Leaf を追加する

[元の設定](upstream/ds_configs/zero3.json)の `zero_optimization` に次の項目を追加する。[設定全体](settings/dl.json)も参照。

```json
"leaf_module": {
  "classes": ["Qwen2DecoderLayer"]
}
```

速度比較では、同じ 36 層を Python API で指定した。下のコードを `deepspeed.initialize()` より前に実行する。JSON と API のどちらか一方を使う。

```python
from deepspeed.utils import set_z3_leaf_modules

set_z3_leaf_modules(model, [type(model.model.layers[0])])
```

## 測定結果（2026-12-03）

### 公開コードの再実行

各 1 試行。記事は ZeRO-3 が 8,151 tok/s、FSDP2 reshard が 14,936 tok/s だった。今回は AWS の 8 GPU ノードから 4 枚を使用した。記事の GKE 環境との差を生んだ要因は特定していない。

| 公開コード | tok/s | ms/step | GiB/GPU | NCCL 比 |
|---|---:|---:|---:|---:|
| zero-3 | 10,305 | 795.0 | 18.19 | 39.2% |
| fsdp2-reshard | 14,669 | 558.4 | 13.34 | 23.2% |

### 初期重みと入力を揃えた比較

各条件を順番に 5 周した。モデルの seed は 1234、合成入力は 9000 + rank。初回のランダム初期化結果を測定外で保存し、後続の試行で読み込んだ。各試行は独立した 4 プロセスで実行した。

| 条件 | tok/s 中央値 | 最小〜最大 | ms/step | GiB/GPU |
|---|---:|---:|---:|---:|
| ZeRO-3 (z) | 9,982 | 9,965〜10,451 | 820.7 | 18.19 |
| ZeRO-3 + Leaf (l) | 15,239 | 15,135〜15,952 | 537.6 | 18.32 |
| ZeRO-3 常駐なし (p) | 8,871 | 8,517〜9,345 | 923.5 | 18.12 |
| ZeRO-3 + Leaf・常駐なし (lp) | 15,297 | 14,407〜15,464 | 535.5 | 18.12 |
| FSDP2 reshard (f) | 14,718 | 14,661〜14,761 | 556.6 | 13.34 |
| FSDP2 FP32 更新 + clip (fm) | 13,873 | 13,828〜13,878 | 590.5 | 19.00 |

常駐なしは `stage3_param_persistence_threshold=0`。Leaf なしでは遅くなり、Leaf ありでの追加効果は試行間のばらつきの範囲だった。**元の常駐設定を維持し、まず Leaf だけを指定する**のがこのモデルでの推奨。

FSDP2 の公開設定は BF16 の重みと Adam 状態、FP32 の勾配通信、clip なし。ZeRO-3 は FP32 のマスター重みと Adam 状態、BF16 の勾配通信、clip 1.0。`fm` は FSDP2 の更新と Adam 状態を FP32 にして clip 1.0 を加えた参考値。勾配通信の精度と optimizer 実装には引き続き差がある。

### フックと通信

| 軽量計測 | フック回数 | 経過時間 (ms) | CPU 時間 (ms) |
|---|---:|---:|---:|
| ZeRO-3 | 2,791 | 270.5 | 263.4 |
| ZeRO-3 + Leaf | 235 | 99.7 | 98.4 |

軽量計測は 2 試行 × 10 step × 4 rank の中央値。forward と backward の前後に呼ばれるパラメータ管理関数を計測した。CPU 時間には呼び出し先のネイティブ処理も含む。

別に取得した rank 0 の 1 step のトレースでは、forward / backward の AllGather が **187 → 56 回**、出力要素数の合計が **57.2 億 → 51.0 億**に減った。optimizer 更新後の AllGather はどちらも 253 回、ReduceScatter は 7 回だった。

Leaf は子モジュールのフック登録を省き、層単位でパラメータをまとめて取得する。フック内の CPU 時間と通信の両方が減った。CPU と GPU の処理は重なるため、step の短縮 283 ms のうち Python フック単独の寄与は特定できない。

### 学習結果

比較試行は全 rank で loss が有限で、重みの更新を確認した。初回の ZeRO-3 に対する loss の最大絶対差は Leaf で 0.00285、ZeRO-3 自身の再試行で 0.00378 だった。

別途 `torch.use_deterministic_algorithms(True)` と `CUBLAS_WORKSPACE_CONFIG=:4096:8` を設定し、通常の ZeRO-3 と JSON で Leaf を指定した ZeRO-3 を比較した。**全 15 step の loss と、最終 FP32 マスター重み全要素の SHA-256 が全 4 rank で一致した。** 長期の収束は未検証。

## 測定条件とログ

- A100-SXM4-40GB ×4、NVLink（NV12）、Xeon Platinum 8275CL。PyTorch 2.8.0、CUDA 12.8、実行時 NCCL 2.27.3。記事の Dockerfile で固定されていない DeepSpeed と Transformers は 0.19.6 と 4.57.6 を使用。
- Qwen2.5-3B、BF16、micro-batch 1、系列長 2,048、勾配蓄積 1、勾配チェックポイントあり、offload なし。1 step は合計 8,192 tokens。
- 入力生成後から optimizer 更新までを CUDA 同期で挟み、15 step の最初の 5 step を除外。tok/s は 8,192 を rank 0 の step 秒数の中央値で割った値。複数試行の表はその中央値と範囲。
- メモリは PyTorch の peak allocated。公開コードは初期化後の rank 0、比較ではウォームアップ後に統計をリセットし、全 rank の最大値を使用。
- プロファイルは速度測定後に別途取得。公開コードの NCCL 比は CUDA 時間の集計値で、通信待ちが step に占める割合は示さない。

| ファイル | 内容 |
|---|---|
| [reference/logs](reference/logs) | 公開コードと比較試行の stdout / stderr |
| [reference/artifacts](reference/artifacts) | 結果 JSONL、rank 別の loss と秒数、初期・最終重みサンプル、フック計測値、決定的実行のハッシュ |
| [reference/environment](reference/environment) | CPU、GPU、接続、パッケージ一覧、インストール済みコードのハッシュ |
| [reference/collectives.txt](reference/collectives.txt) | フェーズ別の通信回数、要素数、累計カーネル時間 |
| [reference/summary.json](reference/summary.json) | 試行別集計、重みサンプルと loss の比較 |

通信集計は `python3 scripts/comm.py reference/artifacts/*.trace.gz` で再生成できる。Chrome trace は gzip を展開して Perfetto で開ける。`*.pstats` はメインスレッドの cProfile。`*.npz` は各パラメータのローカル shard から最大 64 要素を抽出したもの。`*.master` は全 FP32 マスター重みのハッシュ。

参照ログからクラウド識別情報、GPU UUID、コンテナ名、実行先パスを除去し、測定値は保持した。新規実行のログは未加工なので共有前に確認する。

## 出典と検証範囲

[公開コード](https://github.com/tsho/tsho-lab/tree/ac938704003de6a211a5691d880b7d163e97a4d0/distributed-training-bench)の必要ファイルを [upstream/](upstream/) に無変更で同梱した。これらには [Apache License 2.0](upstream/LICENSE) が適用される。比較用の変更は別名のファイルに生成する。

初回の 6 条件はこのリポジトリをまとめる前に測定した。元のコード、設定、生成後の計測コードを実測時の [SHA-256](settings/benchmark.sha256) と照合した。追加測定では `bash run.sh fourway` を GPU ノードで実行した。他のモードは起動スクリプトからの一括再実行を検証していない。
