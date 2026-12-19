# i-See-through

人物イラスト1枚を、編集できるPSDと部位ごとの深度画像に分けます。4つのONNXモデルをCPUで実行します。

**[モデル4点をまとめてダウンロード（ZIP・191.8 MB）](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/i-See-through-models-v0.1.0.zip?download=true)** · [学習方法](../training/README.ja.md)

![イラストから分割した19枚の表示レイヤーを6組にまとめたアニメーション](../examples/violet.gif)

中央が[入力画像](../examples/violet.png)です。前髪と髪飾り、上着と袖、顔と表情、スカートと装飾、後ろ髪、脚とブーツの6組に分けて表示しています。

## GIFの作例でSee-throughと比較

パーツ分解から深度PNGの保存まで、i-See-throughは**7.96秒**、See-throughは**307.92秒**でした。初回のモデル読み込みを除き、同じApple M5（32 GiB）で576 × 1024 pxの画像を各1回処理しました。i-See-throughはCPU 4スレッド、本家は公式の重みをMac向けの省メモリ設定（MPS）で実行しました。本家の深度処理中に、Mac全体のスワップ使用量が最大2.08 GiB増えました。

![処理時間、モデル容量、部位マスクの重なり、元画像との色の一致率を比較したグラフ](../benchmarks/violet-comparison-color-ja.png)

合成後の画像で、RGBの各値が元画像の±5以内に収まった画素は、i-See-throughで**83.62%**、本家で**25.89%**でした。i-See-throughは見えている部分に元画像の色を使います。ここでは合成後に元の色がどれだけ保たれたかを測っています。[実測データと計測条件（CSV）](../benchmarks/violet-comparison-color.csv)

## 実行方法

Python 3.11以降を使います。

[Hugging Faceのモデル](https://huggingface.co/Takenoko12345678/i-See-through)はログイン不要でダウンロードできます。

1. [v0.1.0のZIP](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/i-See-through-models-v0.1.0.zip?download=true)をダウンロードして展開し、中の `models/` を `pyproject.toml` と同じ階層に置きます。`models/body.onnx` があることを確認してください。
2. プロジェクトのルートで以下を実行します。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
i-seethrough --check-models
i-seethrough examples/violet.png -o out/violet
python checks/verify_outputs.py out/violet
python examples/animate_violet.py out/violet/layers.zip out/violet.gif
```

最後のコマンドはこの作例専用です。日本語フォントが見つからない環境では英語のラベルを使います。`--font フォントのパス` で日本語フォントを指定できます。

## 出力例

| 元のイラスト | CLIへの入力 | 分割後の合成画像 |
| :---: | :---: | :---: |
| ![元画像](../examples/violet-original.png) | ![背景を除いた入力画像](../examples/violet.png) | ![19枚を重ねた画像](../examples/violet-composite.png) |

この例では、事前に別のツールで背景を取り除きました。表示レイヤー19枚と深度画像19枚に加え、PSDには非表示の頭部と元画像が入ります。後ろ髪には顔や服の色が一部残っています。

背景が透明な正面の人物画が得意です。入力は2,000万画素以内の静止画にしてください。出力先には毎回新しいフォルダを指定します。

- `layers.psd` には部位ごとのレイヤーと、非表示の元絵が入ります。
- `layers.zip` には同じ座標の透過PNG、深度の生データ、境界をぼかした深度、合成画像、元絵、一覧が入ります。深度は手前が0、奥が255です。
- `run.json` に画像の大きさ、部位数、段階ごとの処理時間と全体の所要時間を記録します。

書き出した `layers.psd` は、オープンソースのWebGL2プレイヤー [LivLiv Player](https://github.com/livliv-dev/player)（Apache-2.0）の[ブラウザインポーター](https://livliv-dev.github.io/player/example/import.html)にドロップすると、Cubismなしでまばたき・口パク・Webカメラのフェイストラッキングまでブラウザ上で試せます。

## モデルの個別ダウンロード

[`body.onnx`](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/body.onnx?download=true) · [`head.onnx`](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/head.onnx?download=true) · [`refiner.onnx`](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/refiner.onnx?download=true) · [`depth.onnx`](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/depth.onnx?download=true)

上のリンクで取得したファイルは `models/` に保存します。一括ZIPには同じ4点とモデルカード、ハッシュ一覧、ライセンス文書が入っています。ZIPのSHA-256は `872933e1e3c0a66c47bf198a39e997bcc787eceec71d3fcfd09aac3bf659e364` です。

Hugging Face CLIを使う場合は、以下のコマンドで4点をまとめて取得できます。

```sh
python -m pip install huggingface_hub
hf download Takenoko12345678/i-See-through body.onnx head.onnx refiner.onnx depth.onnx --revision 8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0 --local-dir models
i-seethrough --models-dir models --check-models
```

モデルの場所は `--models-dir` または環境変数 `I_SEETHROUGH_MODELS` で変更できます。補完と深度が不要なときは `--no-refiner --no-depth` を指定します。

## 学習方法

[学習ガイド](../training/README.ja.md)では、教師出力の準備から、体・頭・補完・深度の4モデルの学習、ONNXへの書き出しまでを説明しています。配布モデルをダウンロードせずに、[合成データで一連の処理を試せます](../training/README.ja.md#動作確認)。元の学習データと補完モデルの初期重みは含まれません。

## ライセンス

CLIのコードは[Apache-2.0](../LICENSE)です。重みには上流のOpen RAIL++-MとOpen RAIL-Mの利用制限も適用されます。作例のイラストと派生画像の出典は[NOTICE](../NOTICE)に記載しています。

[モデルカード](../MODEL_CARD.md) · [計測結果](../benchmarks/RESULTS.md) · [出力仕様](output-format.md) · [ライセンス](../LICENSE) · [帰属表示](../NOTICE)
