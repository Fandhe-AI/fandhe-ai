# Guides

`facade` の背景にある設計・契約を解説するページです。API の使い方は
[Getting Started](/getting-started/)・[API Reference](/api/) を、動く
コード例は [Examples](/examples/) を参照してください。

## ページ一覧

- [バックエンド構成](/guides/backends/): cfg ベースのバックエンド切替・
  fail-fast 設計
- [数値一致契約](/guides/numerical-parity/): バックエンド間の統一複合
  判定・FMA 契約
- [性能の考え方](/guides/performance/): REQ-8 段階的下限・計測規約
- [ONNX・safetensors 相互運用](/guides/interop/): 相互運用層の設計と
  現在のサポート境界
- [GPU での学習](/guides/gpu-training/): `fit_on` の使い方・対応範囲・
  未対応のときのエラー
- [長さの違う系列の conv1d と最大値プーリング](/guides/masked-max-pool/):
  `conv1d_relu_masked_max` の書き方・mask の向き・速さ
- [MLX から移るときの違い](/guides/from-mlx/): conv1d の入力の並び・AdamW の補正・
  weight_decay の既定
