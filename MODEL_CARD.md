# i-See-through モデルカード

アニメ調の人物画 1 枚を、部位ごとの RGBA レイヤー・PSD/ZIP・部位ごとの深度に分ける
軽量な ONNX 一式（4 モデル、合計 191,714,558 バイト ≒ 192 MB）と、それを動かす CLI。
推論は ONNX Runtime の CPU（fp32）だけで、GPU を必要としない。

- コード: `src/i_seethrough/`（Apache-2.0）
- 重み: `src/i_seethrough/MANIFEST.json` にファイル名・SHA-256・学習元の版を固定
- 上流の条件: `NOTICE`、`third_party/` の LICENSE / NOTICE

## 1. 重み

| 役割 | ファイル名 | 大きさ | SHA-256（先頭 16） | 学習元の版 |
|---|---|---|---|---|
| 体 | `i-seethrough-body-v4b_aug_wd.onnx` | 72,939,378 | `6b6c7c205e12a96a` | v4b_aug_wd（best epoch 30、val wIoU 0.6711） |
| 頭 | `i-seethrough-head-v4b_aug_wd.onnx` | 44,463,607 | `bc02f7d2f9c4d23f` | v4b_aug_wd（strong aug、wd 0.05、40 epochs） |
| 補完 | `i-seethrough-refiner-r2-colour.onnx` | 1,551,778 | `f2fb9c1791ded63c` | r2 colour（3,901 steps） |
| 深度 | `i-seethrough-depth-d1.onnx` | 72,759,795 | `1ff45dca34990945` | d1（4,222 steps） |

完全な SHA-256 と学習時の版は `src/i_seethrough/MANIFEST.json`。

## 2. 由来

| モデル | 何から作ったか | 教師・初期値 |
|---|---|---|
| 体・頭 | See-through の教師出力から蒸留した `CoarsePartDecomposer`（体 18.22M、頭 11.10M パラメータ） | `layerdifforg/seethroughv0.0.2_layerdiff3d`（revision `4477e6ce529bc6a141732e1a55a4932176db3b89`、ST_RECT=1、10 steps、頭 512px）と `layerdifforg/seethroughv0.0.1_marigold`（revision `4f4ffc46050b6feb764b628859968a26e76e6b6a`）の出力 |
| 補完（Refiner） | `GuidedSpatialRefinerNet`（約 0.25M パラメータ）。形は凍結した元の Refiner の alpha に L1 で保ち、隠れた所の色だけを学習し直した | 初期値は `Castor-3D-lab-igpu-proto`（Neon）の Refiner。教師は See-through のレイヤー 2,207 枚 |
| 深度 | 体の生徒の骨組みに入口・出口を足した部位深度モデル（18.17M パラメータ） | See-through の Marigold 深度（長辺 512、2 steps） |

## 3. ライセンスと条件（コードと重みで違う）

- **このリポジトリのコード**（`src/i_seethrough/`）: Apache License 2.0。`LICENSE`。
- **重み**: 上流の条件を引き継ぐ。私たち自身の寄与は Apache-2.0 だが、重み全体としては
  **Open RAIL++-M**（と LayerDiff 3D 由来の Open RAIL-M）の条件に従う。
  重みはこのリポジトリに含めていない。

See-through のコードは Apache-2.0 だが、重みは別の条件で公開されている（本家の README と
重みの LICENSE もそう書いている）。重みの条文は「Derivatives of the Model」に、
**教師モデルの出力を使った蒸留**を明確に含む。

（Open RAIL++-M、Section I。全文は同梱のライセンスを参照。）

そのため、See-through の出力から蒸留した体・頭・深度はこの「Derivative」に当たり、
元の Marigold / Stable Diffusion 2（体・頭・深度）と LayerDiff 3D / Animagine XL / SDXL
（体・頭）の条件を引き継ぐ。補完モデルも See-through の教師出力で学習しているので同じ扱い。

### 上流の内訳

| 重みの系統 | 引き継ぐ条件 |
|---|---|
| Marigold 深度（体・頭・深度の教師） | Marigold Depth v1.1（PRS, ETH Zürich）の Open RAIL++-M、その土台の Stable Diffusion 2 の CreativeML Open RAIL++-M |
| LayerDiff 3D（体・頭の教師） | Animagine XL 4.0 / Stable Diffusion XL 1.0 の CreativeML Open RAIL++-M、LayerDiffuse の CreativeML Open RAIL-M、SDXL-VAE-FP16-Fix の MIT |

条文の全文は `third_party/` にそのまま置いた:
`see-through-marigold-LICENSE.txt`、`see-through-layerdiff3d-LICENSE.txt`、
`see-through-code-LICENSE.txt` と各 NOTICE。

### 利用制限（Open RAIL++-M の Attachment A、必ず引き継ぐ）

モデルとその派生を使うとき、次の用途は禁止される（要約。正文は `third_party/` の LICENSE を読む）:

- 法令に違反する用途
- 未成年者を搾取・危害する目的
- 他者を害する目的で、偽の情報や個人を特定できる情報を出し広めること
- 中傷・侮辱・嫌がらせ
- 人の法的権利を害する完全自動の意思決定、または拘束力のある義務を作る・変えること
- 差別・危害（オンライン／オフラインの行動や性格の推定によるものを含む）
- 特定の集団の弱み（年齢・社会・身体・精神）を突いて行動をゆがめること
- 保護される属性による差別
- 医療上の助言・診断結果の解釈
- 司法・警察・入国・庇護の手続きに使う情報（犯罪の予測など）

重みを配布する・サービスとして公開するときは、この利用制限を利用契約に**強制可能な条項として入れ**、
利用者に「このモデルがその制限の対象であること」を知らせなければならない。

## 4. Refiner のコードとデモ画像の権利

- Refiner の初期モデルは Neon の実験に由来する。元フォルダに独自のライセンス表示はなかったため、重みの配布前に帰属と条件を確認する。
- README の Violet はプロジェクトに提供されたイラスト。背景を別途除いて推論し、その結果から合成画像と GIF を作成した。計測用の Iris はこのプロジェクト用に作成した別の作例。
- 計測用の 015・019 は配布せず、数値のみを記録している。

## 5. 性能と品質

[計測結果](benchmarks/RESULTS.md) に測定条件と時間の内訳を示した。
ラボ版の 015・019 では推論中央値が 2.733 秒と 3.080 秒だった。
独立版の Iris は補完タイル数が多く、推論 11.26 秒、書き出しを含めて 13.54 秒だった。
前髪の下など、隠れた領域には元の色が残る場合がある。

## 6. 想定用途と制限

- 想定: イラスト制作、Live2D などのリグの下ごしらえ、2.5D 表示の試作。
- 苦手: 実写、複雑な小物、顔の細部の隠れた所（色が残ることがある）、頭（`head`）の深度は出さない
  （本家 See-through も頭の深度は別扱い）。出力は必ず人が確かめる。
- 医療・法務・採用・入国などの判断には使わない。生成物の責任は利用者にある。

## 7. 再現

```bash
# モデルを models/ に置き（MANIFEST.json の名前）、
python -m i_seethrough input.png --models-dir models -o out/
python -m i_seethrough --check-models --models-dir models   # SHA-256 の確認だけ
```

計測は `benchmarks/run_benchmark.py`。詳しくは `README.md`。
