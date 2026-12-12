# i-See-through

人物イラスト1枚を、編集できるPSDと部位ごとの深度画像に分けます。4つのONNXモデルをCPUで実行します。

![Irisの16枚の表示レイヤーが4組に分かれる例](../examples/separation.gif)

中央に元絵を残し、分割結果を前髪、服、顔と後ろ髪、目や口の4組で示しています。髪の裏に元の色が残ることがあり、服と手などを誤って分ける場合もあります。

## 実行方法

Python 3.11以降を使います。重みは未公開です。手元にある場合は `body.onnx`、`head.onnx`、`refiner.onnx`、`depth.onnx` を `models/` に置きます。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
i-seethrough --check-models
i-seethrough examples/iris.png -o out/iris
python checks/verify_outputs.py out/iris
```

背景が透明な正面の人物画が得意です。入力は2,000万画素以内の静止画にしてください。出力先には毎回新しいフォルダを指定します。

- `layers.psd` には部位ごとのレイヤーと、非表示の元絵が入ります。
- `layers.zip` には同じ座標の透過PNG、深度の生データ、境界をぼかした深度、合成画像、元絵、一覧が入ります。深度は手前が0、奥が255です。
- `run.json` に画像の大きさ、部位数、段階ごとの処理時間と全体の所要時間を記録します。

モデルの場所は `--models-dir` または環境変数 `I_SEETHROUGH_MODELS` で変更できます。補完と深度が不要なときは `--no-refiner --no-depth` を指定します。

[モデルカード](../MODEL_CARD.md) · [計測結果](../benchmarks/RESULTS.md) · [出力仕様](output-format.md) · [ライセンス](../LICENSE) · [帰属表示](../NOTICE)
