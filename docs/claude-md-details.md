# CLAUDE.md から移した詳細

`CLAUDE.md` から原文のまま移した内容。

## Repository Structure（scripts/bench）

```
│   └── bench/
│       ├── oss-gemm-compare/ # CPU GEMM OSS 直接比較ハーネス（本体 workspace 外の独立 Cargo パッケージ。matrixmultiply・gemm crate）
│       ├── gemm_bench_torch_mps_f16.py／gemm_bench_torch_mps_f32.py # PyTorch MPS 参照計測
│       ├── gemm_bench_torch_cpu_f32.py # PyTorch CPU f32 GEMM 参照計測
│       ├── gemm_bench_mlx_f32.py # MLX f32 GEMM 計測
│       └── framework-compare/parity_torch_truth.py # PyTorch GEMM の parity fail 要素を厳密真値と突合する診断専用ツール（`parity_dump_truth.py` 同型。`bench_py.py` と同じ入力・参照・複合判定を再現し c／線形 K・√K 形の救済表を出力。`--self-test` は torch 不在で torch 経路 skip）
```
