"""MLX f32 GEMM 計測スクリプト（OSS 直接比較ハーネス）。

`crates/backend-metal/examples/gemm_f32_prepared_bench.rs`（「デバイス内」
= prepared 境界）・`crates/backend-metal/examples/gemm_bench.rs`
（`MetalGemm::dispatch_auto`。「転送込み」= H2D + GEMM + D2H 境界）と
同一実機・同一形状（M=N=K=512/1024/2048/4096）・同一決定的シード
（`0xC0FFEE`）で計測する。`scripts/bench/gemm_bench_torch_mps_f32.py`
（PyTorch MPS 版）と同一プロトコル（warmup 20 回・計測 20 回・
`time.perf_counter()` 中央値）・同一出力形式に揃える
（`docs/perf/oss-gemm-comparison-baseline.md` 参照）。

## 2 つの計測境界（MLX のユニファイドメモリ特性に関する注記）

MLX はユニファイドメモリ上で動作し、明示的な H2D/D2H コピー API を持たない
（配置・移動は遅延評価グラフの評価時に処理系が決める）。そのため 2 境界は
物理コピーの有無ではなく、計測プロトコル上の「同じ操作の反復回数」で近似する:

- **デバイス内（prepared 相当）**: `mx.array` 変換をループ外で 1 回だけ行い、
  ループ内は `mx.matmul` + `mx.eval`（完了待ち）のみを計測する。
- **転送込み（dispatch_auto 相当）**: ループ内で毎回 NumPy 配列から
  `mx.array(...)` を作り直し、結果を `np.array(c)`（暗黙の同期が走る）で
  ホスト側へ読み戻すまでを 1 回の計測区間に含める。

いずれも MLX 内部のメモリ移動を含みうるため、Rust 側 Metal 実装との対比は
注記付き参考値として扱う（`docs/perf/oss-gemm-comparison-baseline.md` の計測境界節）。

### デバイス内境界の残存非対称性（出力確保コスト）

`measure_device_resident` の `mx.matmul(a, b)` は呼び出しのたびに新しい出力
配列を生成する（MLX の配列は immutable で、`out=` 相当の API が無く、
`mx.compile` の donation による再利用は実機未検証のため採用しない）。一方
`gemm_f32_prepared_bench.rs` は `c_buf` をループ外で 1 回だけ確保する。
MLX 側にだけ出力確保コストが含まれ、自作実装を相対的に有利に見せうるため、
直接比較には使わず参考値として扱う（`docs/perf/oss-gemm-comparison-baseline.md`
§3 の当該行）。

本リポジトリの依存ポリシー（`.claude/rules/deps-policy.md`）は MLX を
許容依存 8 区分に含めない。本スクリプトは `Cargo.toml`／`Cargo.lock` に
影響しない実機側の一時的な計測手段である（`gemm_bench_torch_mps_f32.py` と同じ位置づけ）。

## 実行前準備（macOS・Apple Silicon 実機）

```sh
python3 -m venv .venv-mlx-bench
source .venv-mlx-bench/bin/activate
pip install mlx numpy
python3 scripts/bench/gemm_bench_mlx_f32.py
```

## 引数の扱い（OWASP A03 観点）

コマンドライン引数は受け取らない（形状・回数は本スクリプト内の定数で
固定し、シェル展開・eval を一切使わない。`.claude/rules/security.md`
「A03 インジェクション」対応）。
"""

import statistics
import time

import mlx.core as mx
import numpy as np

# `crates/backend-metal/examples/gemm_bench.rs::SEED` と同一値
# （PoC-v2 系・既存 bench・`gemm_bench_torch_mps_f32.py` と同じ入力分布に
# 揃える）。
SEED = 0xC0FFEE

# `bench-harness::protocol::run`（TASK-8.1）の下限と同一（warmup 20 回・
# 計測 20 回。`.claude/rules/coding-rust.md`「ベンチは 5 回計測の中央値を
# 採用」の下限を満たす）。
WARMUP_ITERS = 20
MEASURE_ITERS = 20

# `gemm_bench.rs` の正方形状計測対象（既存 f32/f16 スクリプトと同一系列）。
SIZES = [512, 1024, 2048, 4096]


def require_metal_device() -> None:
    """MLX の既定デバイスが GPU（Metal）であることを確認する
    （実機依存の明示化。CPU フォールバックを計測に混入させない）。"""
    device = mx.default_device()
    if device.type != mx.DeviceType.gpu:
        raise SystemExit(
            f"mx.default_device() == {device}: 本スクリプトは Apple Silicon "
            "実機（Metal/GPU backend）でのみ実行できる"
        )


def tflops(size: int, median_secs: float) -> float:
    flops = 2.0 * (size**3)
    return flops / median_secs / 1e12


def make_inputs(size: int, generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """`[-1.0, 1.0)` 一様分布の f32 入力を NumPy 側で生成する
    （`bench_harness::rng::Xorshift64Star::next_f32` と分布形状を揃える。
    厳密な PRNG アルゴリズム一致までは求めず、値域・分布形状の整合のみを
    条件とする。既存 `gemm_bench_torch_mps_f32.py` と同じ判断）。"""
    a = generator.random((size, size), dtype=np.float32) * 2.0 - 1.0
    b = generator.random((size, size), dtype=np.float32) * 2.0 - 1.0
    return a, b


def measure_device_resident(size: int, generator: np.random.Generator) -> float:
    """デバイス内境界: `mx.array` 変換をループ外で 1 回だけ行う。"""
    a_np, b_np = make_inputs(size, generator)
    a = mx.array(a_np)
    b = mx.array(b_np)
    mx.eval(a, b)

    for _ in range(WARMUP_ITERS):
        c = mx.matmul(a, b)
        mx.eval(c)

    secs: list[float] = []
    for _ in range(MEASURE_ITERS):
        start = time.perf_counter()
        c = mx.matmul(a, b)
        mx.eval(c)
        secs.append(time.perf_counter() - start)

    median_secs = statistics.median(secs)
    return tflops(size, median_secs)


def measure_transfer_included(size: int, generator: np.random.Generator) -> float:
    """転送込み境界: 毎回 NumPy → `mx.array` 変換と `np.array(...)` による
    ホスト読み戻しを計測区間に含める（`dispatch_auto` の「1 ディスパッチ
    ごとに A・B アップロードと C readback を含む」境界に対応。ファイル
    冒頭コメント参照）。"""
    a_np, b_np = make_inputs(size, generator)

    for _ in range(WARMUP_ITERS):
        a = mx.array(a_np)
        b = mx.array(b_np)
        c = mx.matmul(a, b)
        _ = np.array(c)

    secs: list[float] = []
    for _ in range(MEASURE_ITERS):
        start = time.perf_counter()
        a = mx.array(a_np)
        b = mx.array(b_np)
        c = mx.matmul(a, b)
        _ = np.array(c)
        secs.append(time.perf_counter() - start)

    median_secs = statistics.median(secs)
    return tflops(size, median_secs)


def main() -> None:
    require_metal_device()
    print(f"mlx={mx.__version__} device={mx.default_device()}")
    generator = np.random.default_rng(SEED)
    for size in SIZES:
        device_resident = measure_device_resident(size, generator)
        transfer_included = measure_transfer_included(size, generator)
        print(
            f"size={size} "
            f"mlx_f32_device_resident_tflops={device_resident:.4f} "
            f"mlx_f32_transfer_included_tflops={transfer_included:.4f}"
        )


if __name__ == "__main__":
    main()
