> 調査日 2026-09-12・対象 HEAD `097bff19`（#1556 Metal resident grad staging
> 含む）。出典: 低レイヤー診断 artifact
> （https://claude.ai/code/artifact/4e107064-a190-4861-897d-3dce44d05428）
> §2「ギャップ根拠」節。イシューツリー起票（`p1-docs`）に伴い本ドキュメントへ
> 取り込む。内容は取り込み元から変更していない（下記「#1621 追記」節を除く）。
>
> **#1621 追記（線形代数）**: 本調査時点で §2.6「線形代数」に inv／solve／
> det／qr／cholesky／svd／matrix_norm の行は存在しなかった（`matmul`／`bmm`／
> `einsum`／`transpose` の 4 行のみ）。イシュー #1621 でこれらを実装した
> （`Var::inv`／`solve`／`det`／`cholesky`／`qr`／`svd`／`matrix_norm`。
> `docs/autodiff-linalg-design.md` 参照）。§0「Var の演算メソッドは 15 個の
> み」・§1.5 の一覧・§1.7 の `BackendOps` 演算 API 一覧・§2.6 の表へ、
> 実装結果を反映する追記を各該当箇所に加える（取り込み元の記述自体は残し、
> 追記であることを明示する）。

# fandhe-ai 公開面（facade）と PyTorch/TensorFlow の機能ギャップ表

調査日: 2026-09-12。対象は `crates/facade/src/`（`fandhe_ai` crate）から到達可能な公開 API のみ。
実装コードを読んで確定した事実のみを「あり」とする（ドキュメント上の意図・将来計画は「なし」扱い）。

## 0. 総括

fandhe-ai の公開面は現時点で **MLP（全結合＋3 活性化＋MSE/CrossEntropy 損失＋SGD/AdamW）専用**の
薄いラッパーである。テンソルの汎用演算（indexing・slice・cat・stack・任意 elementwise・
縮約の複数軸同時指定・`keepdim`・除算・べき乗等）は `Var`（autodiff 公開型）レベルにすら存在せず
（単一軸の `dim: Option<usize>` 指定〈`sum`/`max`〉自体はあるが複数軸同時指定・`keepdim` はない）、
`Tensor<T>`（tensor-core 型）レベルでも shape 変形（transpose/permute/reshape/broadcast/narrow）
止まりで、CNN・RNN・Attention を組むための演算プリミティブは構造的に欠落している。

- Var の演算メソッドは **15 個のみ**（`crates/autodiff/src/var.rs`）:
  `matmul`・`matmul_checksum`・`add`・`mul`・`sum`・`max`・`mse_loss`・`mse_loss_with`・
  `cross_entropy_loss`・`relu`・`exp`・`tanh`・`sigmoid`・`reshape`・`transpose`。
  減算（`sub`）・除算（`div`）・べき乗（`pow`）・平方根（`sqrt`）・対数（`log`）・
  比較演算・`softmax`（Var メソッドとしては存在しない）は **一切ない**。
  **#1621 追記**: 上記 15 個に加え、線形代数 7 個（`inv`・`solve`・`det`・
  `cholesky`・`qr`・`svd`・`matrix_norm`）を実装した（§1.5・§1.7・§2.6 参照）。
  減算・除算・べき乗等の欠落は本追記の対象外のまま不変。
- `nn::Module` 実装は `Linear`・`Relu`・`Sigmoid`・`Tanh` の **4 種のみ**
  （`crates/autodiff/src/nn/module.rs:105,171,193,212`）。Conv・BatchNorm・LayerNorm・
  RMSNorm・Dropout・Embedding・Attention・RNN/LSTM/GRU・Pooling は **一切ない**。
- 損失は `MseLoss`・`CrossEntropyLoss` の 2 種のみ（`crates/autodiff/src/nn/loss.rs`）。
- optimizer は `Sgd`（momentum・dampening・weight_decay・nesterov 対応）・`AdamW` の 2 種
  （`crates/facade/src/optim.rs:78-81`）。Adam（無 weight-decay 版）・RMSprop・Adagrad・
  LAMB は **ない**。
- scheduler は `ConstantLr`・`StepLr` の 2 種のみ（`crates/autodiff/src/nn/optim/lr_scheduler.rs`）。
  Cosine annealing・ExponentialLR・ReduceLROnPlateau・OneCycle は **ない**。
- dtype は `f32` 演算専用。`Tensor<T>` は `Element` trait 経由で `f32`/`f64`/`i32`/`f16`/`i64`/`bool`
  をジェネリックに保持できる（`crates/tensor-core/src/element.rs`）が、
  **算術カーネル dispatch（`BackendOps`）は `f32` 固定**（同ファイル冒頭コメント「`i64`/`bool` は
  算術・backend dispatch 対象には含めない」）。`facade` の `Var`/`Tensor<f32>` は事実上 f32 のみ。
- device は CPU／CUDA（単一 ordinal）／Metal の 3 種（`crates/tensor-core/src/device.rs`）。
  多 GPU 学習（DDP・model/tensor parallel）は **ない**。
- データローディング（`DataLoader`/`Dataset`）・`state_dict` 相当の汎用シリアライズ・
  ONNX export・量子化・JIT/`compile()` は facade に **ない**（ONNX の読み込みは
  `onnx-interop` にあるが非公開クレート）。
- メモリ管理 API（`release_cached_memory`・`memory_pool_stats`）・デバイス常駐パラメータ更新
  （`DeviceParamStore`）・CUDA Graph capture opt-in・TF32/split-K opt-in 等、
  **性能インフラ層の公開 API は PyTorch/TF より充実**している箇所もある（下記 1 節参照）。

---

## 1. fandhe-ai 公開面の実装済み機能一覧

### 1.1 composition root（`crates/facade/src/lib.rs`）

| 機能 | 場所 |
|------|------|
| `tape()`（既定 CPU バックエンドで `Tape` 構築） | `crates/facade/src/lib.rs:271-275` |
| `tape_for(Device)`（CPU/CUDA/Metal を明示選択） | `crates/facade/src/lib.rs:283-286` |
| `Device`・`BackendError`・`PoolStats`・`Tensor` 再エクスポート | `crates/facade/src/lib.rs:122` |
| `release_cached_memory(Device)`（REQ-14 明示解放） | `crates/facade/src/lib.rs:334-336` |
| `memory_pool_stats(Device)`（プール統計スナップショット） | `crates/facade/src/lib.rs:345-347` |
| `set_cuda_tf32_gemm_enabled`/`cuda_tf32_gemm_enabled`（CUDA TF32 opt-in） | `crates/facade/src/lib.rs:364-372` |
| `set_cuda_gemm_precision`/`cuda_gemm_precision`（`Fp32Strict`/`Tf32`/`Tf32x3`） | `crates/facade/src/lib.rs:471-479` |
| `set_cuda_graph_step_enabled`/`cuda_graph_step_enabled`（CUDA Graph step capture opt-in） | `crates/facade/src/lib.rs:400-408` |
| `cuda_graph_step_mode`/`cuda_graph_step_stats`（診断） | `crates/facade/src/lib.rs:426-437` |
| `set_cuda_managed_memory_enabled`/`cuda_managed_memory_enabled`（managed memory opt-in） | `crates/facade/src/lib.rs:518-526` |
| `set_metal_split_k_gemm_enabled`/`metal_split_k_gemm_enabled`（Metal split-K opt-out。macOS 限定） | `crates/facade/src/lib.rs:556-565` |
| `set_cuda_gpu_linalg_enabled`/`cuda_gpu_linalg_enabled`・`set_metal_gpu_linalg_enabled`/`metal_gpu_linalg_enabled`（GPU 線形代数 opt-in。既定 OFF。Metal は macOS 限定。#3405） | `crates/facade/src/lib.rs`（`set_cuda_gpu_linalg_enabled` 付近） |
| `Tape::reset`/`leaf_count`/`leaf`（tape 再利用。学習ループ最適化） | `crates/facade/src/lib.rs:169-184` |
| `Tape::step_device_param_store`/`backward_device_param_store`/`sync_device_param_store_to_host`/`resident_grads_to_host`/`param_grads_to_host`（デバイス常駐更新） | `crates/facade/src/lib.rs:194-262` |

### 1.2 `compat::array`（numpy `np.array` 慣習）

`Tensor<f32>` を 1-D（`Vec<f32>`/`&[f32]`/`[f32; N]`）・2-D（`Vec<Vec<f32>>`/`[[f32; N]; M]`）から生成。
jagged 2-D 入力は事前検証で拒否。`crates/facade/src/compat/array.rs:98-101`。

### 1.3 `compat::Sequential`（Keras `Sequential` 慣習）

| 機能 | 場所 |
|------|------|
| `add_linear`/`add_relu`/`add_sigmoid`/`add_tanh` | `crates/facade/src/compat/sequential.rs:116-144` |
| `forward`（学習用。外部 `Tape` 上、Linear→ReLU 融合結線あり） | 同 152-194 |
| `predict`（推論。tape 不要経路→フォールバックで tape 経路） | 同 221-304 |
| `bind`/`SequentialVars`（学習可能パラメータのテープ登録） | 同 318-331, 648-785 |
| `trainable_parameters`/`apply_parameters`（shape 保存・2-pass アトミック更新） | 同 339-462 |
| `init_device_param_store`/`forward_resident`/`predict_resident`（デバイス常駐パラメータ学習・推論） | 同 477-640 |

### 1.4 `optim`（`crates/facade/src/optim.rs`）

| 機能 | 場所 |
|------|------|
| `Sgd`/`SgdConfig`（momentum・dampening・weight_decay・nesterov） | `crates/autodiff/src/optim/sgd.rs:32-224` |
| `AdamW`/`AdamWConfig` | `crates/autodiff/src/nn/optim/adamw.rs:23-160` |
| `clip_grad_norm`/`global_grad_norm`/`ClipGradResult` | `crates/autodiff/src/nn/optim/clip.rs` |
| `clip_grad_value`（#1753・親 #1631。要素ごと `[-clip_value, clip_value]` クランプ） | `crates/autodiff/src/nn/optim/clip.rs` |
| `ConstantLr`/`StepLr`/`LrScheduler` | `crates/autodiff/src/nn/optim/lr_scheduler.rs` |

### 1.5 `Var` の演算メソッド一覧（`crates/autodiff/src/var.rs`）

| メソッド | 行 | 備考 |
|---------|-----|------|
| `value`/`to_tensor`/`host_view` | 98,107,135 | 借用ビュー読み出しは #1335 で追加 |
| `matmul` | 195 | GEMM。CPU BLIS／CUDA／Metal 各カーネルへ dispatch |
| `matmul_checksum` | 233 | デバイス側 f64 checksum 縮約（#1339） |
| `add`/`mul` | 339,362 | elementwise binary（融合対象） |
| `sum`/`max` | 382,402 | 縮約。`dim: Option<usize>` のみ（`amax` 均等分配なし。tie は最初の要素へ先勝ち） |
| `mse_loss`/`mse_loss_with` | 425,447 | mean/sum 縮約。単一融合カーネルあり |
| `cross_entropy_loss` | 508 | log-softmax 安定化込みの融合オペ |
| `relu`/`exp`/`tanh`/`sigmoid` | 556,568,580,600 | elementwise unary |
| `reshape`/`transpose` | 623,672 | view 系（#1080 で再計算方式・中間バッファなし） |
| `inv`/`solve`/`det`/`cholesky` | - | **#1621 追記**。線形代数（rank-2 限定）。CPU 実装先行・GPU は `Unsupported` フォールバック |
| `qr`/`svd` | - | **#1621 追記**。多出力（`QrVars`/`SvdVars`。テープは 1 ノード 1 出力のため出力ごとに別ノード） |
| `matrix_norm` | - | **#1621 追記**。`MatrixNormOrd`（`Fro`/`One`/`Inf`/`Nuc`/`Spectral`）指定 |

`Op` enum（`crates/autodiff/src/tape.rs:87-`）はこの Var メソッド集合と 1:1 対応する
（`Leaf`・`MatMul`・`Add`・`Mul`・`Relu`・`Exp`・`Tanh`・`Sigmoid`・`Sum`・`Max`・`MseLoss`・
`CrossEntropyLoss`・`ResidentLeaf`・`LinearResident`・`LinearAct`・`Reshape`・`Transpose`・
`Inv`・`Solve`・`Det`・`Cholesky`・`QrQ`・`QrR`・`SvdU`・`SvdS`・`SvdVh`・`MatrixNorm`
〈**#1621 追記**〉）。

### 1.6 `Tensor<T>`（`crates/tensor-core/src/tensor.rs`）の shape 操作

`new`/`from_slice`/`zeros`/`ones`/`full`/`from_shape_fill`/`scalar`（生成）、
`shape`/`strides`/`offset`/`rank`/`numel`/`is_empty`/`get`/`as_slice`/`host_slice`/`as_view_slice`（アクセス）、
`transpose`/`transpose_2d`/`permute`/`narrow`/`is_contiguous`/`reshape`/`contiguous`/`broadcast_to`/`broadcast_with`（shape 変形）。
**indexing（花形インデックス）・`cat`/`stack`・`split`・`squeeze`/`unsqueeze`・`gather`/`scatter`・`expand`（`broadcast_to` はあるが `expand` API 名はない）は `Tensor<T>` レベルにも存在しない**。

### 1.7 `BackendOps` trait（`crates/tensor-core/src/backend_ops.rs`）が定義する演算 API 全量

`gemm`・`add`・`mul`・`relu`・`exp`・`tanh`・`sum`・`max`・`mse_loss`/`mse_loss_backward`・
`gemm_bias_act`（Linear+活性化 epilogue 融合）・`gemm_resident_rhs`/`_act`・`gemm_resident_lhs`・
`linear_forward_device`・`run_fused`（elementwise 融合実行）・`sgd_step_device`/`_tracked`・
`captured_segment_key`/`run_captured_sgd_step_segment`（CUDA Graph）・`gemm_checksum`・
`release_cached_device_memory`/`device_memory_pool_stats`・`linalg_inv`/`_solve`/`_det`/
`_cholesky`/`_qr`/`_svd`/`_matrix_norm`（**#1621 追記**。CPU 実装済み・CUDA／Metal は既定
`Unsupported` を明示オーバーライド）。**`sub`/`div`/`pow`/`sqrt`/`log`/
`sigmoid`（`BackendOps` に独立メソッドなし。`Op::Sigmoid` は `eval::sigmoid`〈`crates/autodiff/src/eval.rs:355-356`。数値安定形のホスト scalar 参照実装〉で計算し、GPU バックエンド選択時も `BackendOps` を経由しない）/`softmax`/`layer_norm`/
`conv`/`batch_norm`/`embedding`/`gather`/`scatter` はいずれも `BackendOps` に存在しない**。

なお `rmsnorm`・`softmax` の**行レベルカーネル実装自体**は CPU/CUDA/Metal 各バックエンドの
内部モジュール（`crates/backend-cpu/src/rmsnorm.rs`・`softmax.rs`、
`crates/backend-cuda/src/kernels_rmsnorm.rs`・`kernels_softmax.rs`、
`crates/backend-metal/src/rmsnorm.rs`・`softmax.rs`）に**存在する**が、`BackendOps` trait の
公開メソッドとして立っておらず、`Var`/`Tape`（autodiff）・`facade` のいずれからも到達できない
（ベンチ・parity テスト専用の内部実装。`crates/bench-harness/src/transformer_workload.rs` 等が
直接呼ぶのみ）。

### 1.8 dtype・device

- dtype: `Element` trait（`f32`/`f64`/`i32`/`half::f16`/`i64`/`bool`）は `Tensor<T>` の生成 API のみ対応
  （`crates/tensor-core/src/element.rs:26-84`）。算術は `f32` 固定。`half::f16` は GPU カーネル内部の
  中間表現としては使われる（CUDA/Metal の Tensor Core 経路）が、facade の公開型としては現れない。
- device: `Device::Cpu`/`Device::Cuda(ordinal)`/`Device::Metal`（`cfg(target_os = "macos")`）
  （`crates/tensor-core/src/device.rs`）。`to()` に相当する明示転送 API・複数デバイス間の
  自動フォールバック・デバイス列挙（`Device::available()`）は `docs/public-api-design.md` §4.1 で
  未決事項として明記され未実装（`crates/facade/src/lib.rs:75-78`）。

### 1.9 リポ内非公開（`onnx-interop`。crates.io 非公開・facade から到達不可）

ONNX opset の一部演算がホスト参照実装として存在する（`crates/onnx-interop/src/onnx/interp.rs`）:
`Gemm`・`Relu`・`Sigmoid`・`Shape`・`Gather`・`Unsqueeze`・`Concat`・`Slice`・`Add`・`Mul`・`Div`・`Mod`・
`Sqrt`・`Constant`・`Cast`・`Reshape`・`Squeeze`・`Transpose`・`MatMul`・`Softmax`・`Erf`・
`LayerNormalization`・`Conv`（#2076）・`Clip`・`Tanh`・`Gelu`・`Where`・`Expand`・`ReduceMean`・`Pad`・
`Resize`（#2186）。**これらは autograd（`Tape`/`Var`）に接続されておらず推論専用のグラフ解釈器**
であり、`fandhe_ai`（facade）からは到達しない。`docs/compat-api-scope.md` の対象範囲外。

---

## 2. ギャップ表（大分類ごと）

凡例: 状態 = あり／部分／なし／リポ内非公開。難度 S=数時間〜1日, M=数日, L=1〜2週, XL=それ以上（複数バックエンド×新カーネル×VJP×parity 一式）。

### 2.1 テンソル生成

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `torch.tensor`/`from_numpy` | `tf.constant` | あり（`compat::array`・`Tensor::new`） | - | - |
| `torch.zeros`/`ones`/`full` | `tf.zeros`/`ones`/`fill` | あり（`Tensor::zeros`/`ones`/`full`。ただし `Var`/`compat` からは未再エクスポート＝`Tensor` 経由のみ） | compat 側の薄いラッパー追加 | S |
| `torch.arange`/`linspace` | `tf.range`/`linspace` | なし | `Tensor` 生成関数 1 個追加 | S |
| `torch.randn`/`rand`（乱数テンソル） | `tf.random.normal` 等 | なし（`Linear::new` 内部の重み初期化にシードベース乱数はあるが公開 API なし） | 汎用乱数テンソル生成 API（RNG 契約含む） | S〜M |
| `torch.eye` | `tf.eye` | なし | 生成関数 1 個 | S |
| `torch.sparse_coo_tensor`／`to_sparse()` | `tf.sparse.SparseTensor` | **なし（非対応。`Tensor<T>` は dense のみ。決定記録 `docs/tensor-core-sparse-complex-decision.md`〈#1633〉）** | 対象外（REQ-9 `docs/spec/archive/04-requirements.pre-behavior.md:233`） | - |

### 2.2 index/slice/gather/scatter

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| 基本スライス `x[a:b]` | `tf.slice`/`x[a:b]` | なし（`Tensor::narrow` は単一 dim 開始/長さのみ。`Var` レベルでは全くなし） | `Var::narrow`（VJP: 逆方向は zero-pad scatter）＋3 バックエンドカーネル or ホスト実装＋parity | M |
| 花形インデックス `x[idx]` | `tf.gather`（`gather_nd`） | なし | 新 Op（`Gather`）＋forward/backward＋3 バックエンド | L |
| `scatter`/`scatter_add`/`index_put_` | `tf.tensor_scatter_nd_*` | なし | 新 Op（`Scatter`）＋VJP＋3 バックエンド | L |
| `masked_select`/`where` | `tf.where` | なし | 新 Op（条件付き選択）＋VJP | M |
| `torch.topk`/`sort` | `tf.math.top_k`/`sort` | なし | 縮約系の拡張・非連続勾配経路の設計 | L |

### 2.3 形状操作

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `reshape`/`view` | `tf.reshape` | あり（`Var::reshape`。`Tensor::reshape`） | - | - |
| `permute`/`transpose` | `tf.transpose` | あり（`Var::transpose` は 2 軸限定 swap のみ・`Tensor::permute` は任意順だが `Var` に未接続） | `Var::permute`（VJP は逆置換）＋既存 `Tensor::permute` への接続 | S〜M |
| `cat`/`stack` | `tf.concat`/`tf.stack` | なし | 新 Op（`Concat`）＋backward（勾配を各入力へ narrow で分配）＋3 バックエンド | M〜L |
| `split`/`chunk` | `tf.split` | なし | 新 Op（`Split`）＋backward（勾配を `Concat`）＋3 バックエンド | M |
| `expand`/`broadcast_to` | `tf.broadcast_to` | 部分（`Tensor::broadcast_to`/`broadcast_with` はあるが明示 `expand`/`Var::broadcast_to` API はない。**`Var::add`/`mul` は暗黙ブロードキャストに対応済み（確定）**: `BackendOps::add`/`mul` の shape 検査 `elementwise_out_shape`〈`crates/tensor-core/src/ops_shape.rs:82-86`〉が `broadcast_shape` へ委譲しており NumPy 慣習のブロードキャストを行う） | 明示 `Var::broadcast_to`/`expand` API の追加（VJP の縮約方向勾配はブロードキャスト対応 add/mul で既に検証済みのロジックを流用可能） | S〜M |
| `squeeze`/`unsqueeze` | `tf.squeeze`/`expand_dims` | なし（`Tensor` レベルにも直接の API はない。`reshape` で代用可） | 薄いラッパー | S |

### 2.4 要素演算

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `+`/`add` | 同左 | あり（`Var::add`） | - | - |
| `*`/`mul` | 同左 | あり（`Var::mul`） | - | - |
| `-`/`sub` | 同左 | **なし** | 新 Op（`Sub`）＋VJP（片方 `-upstream`）＋`BackendOps::sub` を CPU/CUDA/Metal へ追加＋parity | M |
| `/`/`div` | 同左 | **なし** | 新 Op（`Div`）＋VJP（商の微分）＋3 バックエンドカーネル＋parity | M |
| 比較演算（`>`,`==` 等） | 同左 | なし | bool 出力の新 Op 群（非連続勾配のため VJP はゼロ扱い） | M |
| `sin`/`cos`/`tan` | 同左 | なし | elementwise unary Op×3＋VJP＋3 バックエンド | M（各） |
| `pow`/`sqrt` | 同左 | なし | elementwise unary/binary Op＋VJP＋3 バックエンド | M |
| `log`/`log2`/`log10` | 同左 | なし（`cross_entropy_loss` 内部にのみ log-sum-exp あり。汎用 log は非公開） | elementwise unary Op＋VJP（`1/x`）＋3 バックエンド | M |
| `sigmoid` | `tf.sigmoid` | あり（`Var::sigmoid`。`eval::sigmoid`〈ホスト scalar 参照実装〉で計算し `BackendOps` を経由しない。VJP は `out_value` 再利用方式で既存） | 高速化するならバックエンド専用カーネル追加＋`BackendOps::sigmoid` 新設 | S〜M（現状で機能は十分・性能改善のみ） |
| `gelu`/`silu`(swish) | 同左 | **なし**（`docs/compat-api-scope.md` が GELU を明示的スコープ外と記載） | elementwise unary Op＋VJP＋3 バックエンド。Transformer 必須 | M |
| `softmax`/`log_softmax` | 同左 | **なし（Var メソッドとしては無い）**。`cross_entropy_loss` 内部に log-softmax の融合実装があるのみ（`grad.rs`）。行カーネル自体は CPU/CUDA/Metal に既存（`softmax.rs` 系）だが `BackendOps` 未接続 | `BackendOps::softmax` を 3 バックエンドの既存行カーネルへ接続＋新 Op＋VJP（Jacobian-vector 積） | M（カーネルは既にあるため配線中心） |

### 2.5 縮約

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `sum(dim)` | `tf.reduce_sum` | あり（`Var::sum`。単一 dim または全体のみ、複数軸指定不可） | 複数軸・`keepdim` 対応への拡張 | S〜M |
| `mean(dim)` | `tf.reduce_mean` | なし（`mse_loss` 内部にのみ mean 縮約あり。汎用 `Var::mean` はない） | `sum` を分母で割るラッパー、または専用 Op | S |
| `max(dim)`/`min(dim)` | `tf.reduce_max`/`min` | 部分（`Var::max` あり・`min` なし・`argmax`/`argmin` なし・`amax`/`amin` の均等分配は明示的スコープ外） | `min`/`argmax`/`argmin` の新規 Op | M |
| `var`/`std` | `tf.math.reduce_variance`/`reduce_std` | **実装済み**（`Var::var`／`std`。イシュー #1723。`Op::Var`〈専用 Op。`sum`／`max` と同じ `dim: Option<usize>` シグネチャ＋`correction`〉・`f64` 二段計算〈平均→二乗和〉・`BackendOps::var` 既定 `Unsupported` のホストフォールバック契約） | — | — |
| `norm`（L1/L2） | `tf.norm` | **実装済み**（`Var::norm_l1`／`norm_l2`。イシュー #1723。`Op::VectorNorm`〈専用 Op。`VectorNormOrd::L1`／`L2`〉・`f64` 累積・`BackendOps::vector_norm` 既定 `Unsupported` のホストフォールバック契約。汎用 `norm(ord, dim)` の facade 公開〈`VectorNormOrd` 再エクスポート〉は Tier 1 未列挙のため見送り） | — | — |

### 2.6 線形代数

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `matmul`（2D） | `tf.matmul` | あり（`Var::matmul`。CPU BLIS／CUDA Tensor Core／Metal simdgroup 全対応・TF32/split-K opt-in 込み） | - | - |
| `bmm`（バッチ行列積） | `tf.linalg.matmul`（バッチ次元対応） | **なし（確定）**。`crates/tensor-core/src/ops_shape.rs:43-` `matmul_out_shape` が `lhs.len() != 2`/`rhs.len() != 2` を `ShapeError::RankMismatch` で拒否し、`Var::matmul`（`var.rs:195-208`）はこれを経由するため rank 2 のみ受理する | バッチ次元対応の GEMM 拡張（3 バックエンドのループ or バッチ化カーネル） | L |
| `einsum` | `tf.einsum` | **あり（#1620）**。`Var::einsum`（オペランド 1〜2 個・batch 添字を伴う縮約は対象外〈末尾追補参照〉） | - | - |
| `transpose`（線形代数用） | 同左 | あり（2.3 節参照） | - | - |
| `torch.linalg.inv` | `tf.linalg.inv` | **あり（#1621）**。`Var::inv`（rank-2 正方限定。CPU 実装・GPU は `Unsupported`） | - | - |
| `torch.linalg.solve` | `tf.linalg.solve` | **あり（#1621）**。`Var::solve` | - | - |
| `torch.linalg.det` | `tf.linalg.det` | **あり（#1621）**。`Var::det`（特異行列は `0.0`。エラーにしない） | - | - |
| `torch.linalg.cholesky` | `tf.linalg.cholesky` | **あり（#1621）**。`Var::cholesky`（下三角のみ・`upper=True` 相当は対象外） | - | - |
| `torch.linalg.qr` | `tf.linalg.qr` | **あり（#1621）**。`Var::qr`（reduced QR のみ・`m<n` backward は対象外） | - | - |
| `torch.linalg.svd` | `tf.linalg.svd` | **あり（#1621）**。`Var::svd`（reduced SVD のみ・相異なる特異値前提の backward） | - | - |
| `torch.linalg.matrix_norm` | `tf.norm` | **あり（#1621）**。`Var::matrix_norm`（`MatrixNormOrd`: Fro/One/Inf/Nuc/Spectral） | - | - |
| `torch.linalg.eigh`/`lstsq`/`pinv`/`matrix_rank`/`slogdet` | 相当 API | なし（#1621 スコープ外） | 各分解アルゴリズムの追加実装 | M〜L |

### 2.7 NN 層

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `nn.Linear` | `layers.Dense` | あり（`Linear`。bias 有無・epilogue 融合済み） | - | - |
| `nn.Conv1d`/`Conv2d` | `layers.Conv1D`/`Conv2D` | **なし** | im2col か直接畳み込みカーネル（CPU/CUDA/Metal）＋VJP（d_input は転置畳み込み・d_weight は相関）＋parity。GEMM 基盤を再利用可能だが新カーネル必須。設計: `docs/conv-ops-design.md`（#1641） | XL |
| `nn.BatchNorm2d` | `layers.BatchNormalization` | **CPU／CUDA／Metal 実装済み**（#1732〈CPU〉・#1735〈CUDA〉・#1736〈Metal〉。`Var::batch_norm`／`batch_norm_infer`・`nn::BatchNorm1d`／`BatchNorm2d`） | ~~新 Op（バッチ統計・running mean/var の状態保持）＋3 バックエンド~~ 実装済み | L |
| `nn.LayerNorm` | `layers.LayerNormalization` | **なし**（`BackendOps` に layer_norm メソッドなし。onnx-interop にはホスト実装あり・非公開） | `BackendOps::layer_norm` 新設＋VJP＋3 バックエンド（rmsnorm の実装パターンを流用可能） | M〜L |
| RMSNorm | （TF に相当レイヤーなし。カスタム実装が一般的） | リポ内非公開（`backend-{cpu,cuda,metal}::rmsnorm` に行カーネルあり・`BackendOps`/`Var` 未接続） | `BackendOps::rmsnorm` 新設・`Var`/`nn::RmsNorm` 配線 | M（カーネルは既存） |
| `nn.Dropout` | `layers.Dropout` | **なし** | RNG 契約設計＋マスク適用 Op（train/eval モード分岐）＋VJP | M |
| `nn.Embedding` | `layers.Embedding` | **なし** | gather 系 Op が前提（2.2 節）＋embedding テーブル管理 | L |
| `nn.MultiheadAttention` | `layers.MultiHeadAttention` | **なし** | softmax・batched matmul・(optional) causal mask・reshape/transpose の組合せ実装。前提演算が軒並み未実装 | XL |
| RNN/LSTM/GRU | `layers.SimpleRNN`/`LSTM`/`GRU` | 内部クレート `fandhe_ai_autodiff::nn::rnn`（`RnnCell`/`LstmCell`/`GruCell`・`Rnn`/`Lstm`/`Gru`）に実装済み（3 バックエンド〈CPU・CUDA・Metal〉数値一致。Metal は実機実測完了・CUDA は本エージェント実行環境に実機なしのため未実測明記 → CUDA〈GB10〉は 2026-09-16 に実測済み（pass。`backend-cuda_rnn_cell_parity` 1 pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`））。**facade（`fandhe_ai`）未公開**（`docs/compat-api-scope.md` §5 の範囲拡張手続きのうちユーザー承認が未取得のため。決定 10）。`forward_seq`（tape 経路）の出力は `Var::stack`〈#1598〉未実装のため `[T,B,H]` ではなく `Vec<Var>`（per-step）。設計: `docs/autodiff-rnn-cell-tape-design.md`（#1646）・実装記録: 同文書 §8（#1647） | XL（設計・内部実装は完了。facade 公開のみ残作業） |
| Pooling（Max/AvgPool） | `layers.MaxPooling2D` 等 | **なし** | Conv 同様の空間走査カーネル＋VJP（max は argmax 経路の逆伝播）。設計: `docs/pooling-ops-design.md`（#1727） | L |

### 2.8 損失

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `MSELoss` | `losses.MeanSquaredError` | あり（`Var::mse_loss`/`mse_loss_with`。mean/sum 縮約・融合カーネル） | - | - |
| `CrossEntropyLoss` | `losses.SparseCategoricalCrossentropy` | あり（`Var::cross_entropy_loss`。log-softmax 融合） | - | - |
| `BCELoss`/`BCEWithLogitsLoss` | `losses.BinaryCrossentropy` | なし | 新融合 Op（MSE/CrossEntropy と同じ設計パターン） | M |
| `NLLLoss` | - | なし（`cross_entropy_loss` が事実上兼ねる設計） | 既存 CrossEntropy から log 済み入力を受け付ける版を分離するかは要判断 | S〜M |
| `HuberLoss`/`SmoothL1Loss` | `losses.Huber` | なし | 新融合 Op（区分的関数の VJP） | M |

### 2.9 optimizer

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `SGD`（momentum/nesterov/weight_decay） | `optimizers.SGD` | あり（`optim::Sgd`。デバイス常駐版 `DeviceParamStore::step` も対応） | - | - |
| `AdamW` | `optimizers.AdamW` | あり（`optim::AdamW`） | - | - |
| `Adam`（coupled L2 weight decay） | `optimizers.Adam` | 部分（decoupled 版 `AdamW` はあり、`weight_decay=0` のときは `Adam` と完全に一致する。`weight_decay>0` の coupled L2 版〈PyTorch `Adam(weight_decay>0)`〉はなし） | `AdamW` の decay 適用箇所（勾配へ加算 vs パラメータへ直接減算）を分岐する薄い派生 | S |
| `RMSprop` | `optimizers.RMSprop` | なし | 新 optimizer 型（値型・純関数。`Sgd`/`AdamW` と同型） | S〜M |
| `Adagrad` | `optimizers.Adagrad` | なし | 同上 | S〜M |
| LAMB | - | なし | 同上（layer-wise trust ratio の追加） | M |

### 2.10 scheduler

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `StepLR` | `LearningRateSchedule`（`ExponentialDecay` 等） | あり（`StepLr`） | - | - |
| 定数 LR | 同左 | あり（`ConstantLr`） | - | - |
| `CosineAnnealingLR` | `CosineDecay` | なし | 新 `LrScheduler` 実装（純関数） | S |
| `ExponentialLR` | `ExponentialDecay` | なし | 同上 | S |
| `ReduceLROnPlateau` | `ReduceLROnPlateau`（callback） | なし | 状態保持（履歴・patience）を持つ scheduler 型 | M |
| `OneCycleLR` | - | なし | 同上 | M |

### 2.11 autograd

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| 動的テープ・`backward()` | `tf.GradientTape` | あり（`Tape::backward`。動的テープ方式。`Tape::reset` で再利用可能） | - | - |
| `no_grad()`/`torch.inference_mode()` | `tf.stop_gradient` | なし（テープに載せない選択肢は「別 `Tape` を使わない」設計自体にない。`tape_free` 推論経路〈`Sequential::predict`〉はあるが汎用 `no_grad` コンテキストではない） | 葉ノード登録をスキップする API、または `Var` を「追跡なし」でラップする型 | M |
| `detach()` | `tf.stop_gradient` | なし | 既存 `Var` から新規葉ノードへ変換する Op | S〜M |
| `retain_graph=True` | - | 該当なし（`Tape::backward` はグラフノード〈`nodes`〉を破棄せず、呼び出しごとに独立した `Gradients` を新規生成するのみで、グラフ保持は既定動作。`retain_graph` フラグ自体が不要な設計。ただし PyTorch の `.grad` 蓄積〈複数回 `backward()` の勾配加算〉に相当する契約は無く、同一 loss に対する複数回 `backward()` の勾配蓄積セマンティクスは未検証） | 設計判断が必要（複数回 backward の勾配蓄積契約） | M |
| 高階微分（`grad of grad`） | `tf.GradientTape` のネスト | 部分実装済み（`Tape::backward_create_graph`／`CreateGraphResult`。elementwise／sum 系 11 variant〈`Leaf`／`Add`／`Mul`／`Relu`／`Exp`／`Tanh`／`Sigmoid`／`Sum`／`Mean`／`Reshape`／`BroadcastTo`〉＋ `MatMul`〈rank 2 × rank 2 限定。#1943〉の 12 variant・内部クレート `fandhe_ai_autodiff` のみで facade 非公開。#1942・#1943） | 残る対象 Op（`ScalarUnary`／`ScalarBinary`・`Transpose` 等）の拡張・rank≥3 matmul・facade 公開（`docs/autodiff-higher-order-grad-decision.md` §10 承認事項 5。#1622） | XL |
| custom `autograd.Function` | `tf.custom_gradient` | なし（`Op` enum は crate 非公開の固定 variant 集合。ユーザー定義 Op を挿す口がない） | 拡張可能な Op プラグイン機構の設計（現行のクローズドな `Op` enum 設計を変更）。設計: `docs/autodiff-custom-function-decision.md`（#1623） | XL |
| `torch.utils.checkpoint`（activation checkpointing） | `tf.recompute_grad` | 部分（view 系ノード〈reshape/transpose〉は #1080 で再計算方式化済みだが、任意サブグラフの再計算チェックポイントではない） | 汎用チェックポイント機構の設計 | L |

### 2.12 dtype

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `float32` | `float32` | あり（唯一の演算 dtype） | - | - |
| `float64` | `float64` | 部分（`Tensor<f64>` は生成できるが `BackendOps`/`Var` の算術対象外） | `Element` 抽象を活かした dtype 別 dispatch の設計・全カーネルの多重化（設計はイシュー #1648・`docs/backend-dtype-dispatch-design.md` で確定済み。実装は #1649〜#1651 へ引き継ぎ） | XL |
| `float16`/`bfloat16` | 同左 | 部分（GPU カーネル内部の中間表現・Tensor Core 経路にのみ存在。公開 dtype ではない） | 公開 `Tensor<f16>` 演算経路・VJP のスケーリング契約設計（mixed precision）（dtype dispatch 方式はイシュー #1648・`docs/backend-dtype-dispatch-design.md` で確定済み。AMP スケーリング契約は #1625 の対象） | XL |
| `int32`/`int64`/`bool` | 同左 | 部分（`Tensor<T>` 生成のみ。CrossEntropy の `targets: Tensor<i32>` のように限定的に内部使用） | 汎用整数演算・型変換 API | L |
| `.to(dtype)`（型変換） | `tf.cast` | なし | dtype 変換 Op（勾配は型により打ち切り／恒等など個別設計） | M |
| AMP（自動混合精度） | `tf.keras.mixed_precision` | なし（`optim.rs` doc に「損失スケーリング（AMP）は現時点で未実装」と明記） | 損失スケーリング・unscale ステップの追加（`optim.rs` の適用順序契約に定義済みの拡張点） | L |
| `complex64`／`complex128`（`torch.fft` 含む） | `tf.complex64`／`tf.signal.fft` | **なし（非対応。`Scalar` は実数 4 型に封印。ONNX COMPLEX は `UnknownDataType` で拒否。決定記録 同上）**。実部・虚部対表現（`f32`・`[..., n, 2]`）による FFT の設計は `docs/autodiff-fft-design.md`（イシュー #2151）を参照。complex dtype 自体の非目標は本行の判定と変わらない | 対象外（同上） | - |

### 2.13 device

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| 単一 GPU 選択（`device='cuda:0'`） | `tf.device` | あり（`Device::Cuda(ordinal)`） | - | - |
| `.to(device)`（テンソル転送） | `tf.identity` with device | なし（`tape_for` でバックエンドごと `Tape` を切替える設計。テンソル単体を明示転送する API はない） | `Tensor`/`Var` のデバイス間コピー API | M |
| 複数 GPU・`DataParallel`/`DDP` | `tf.distribute.MirroredStrategy` | なし | 勾配 all-reduce・パラメータ複製の設計（ネットワーク層から必要）。設計: `docs/facade-multi-gpu-ddp-decision.md`（#1628）。格上げ条件表案: `docs/ddp-grade-up-conditions.md`（#2074） | XL |
| デバイス自動列挙（`torch.cuda.device_count()`） | `tf.config.list_physical_devices` | なし（`docs/public-api-design.md` §4.1 未決事項として明記） | `Device::available()` 相当の列挙 API | S〜M |

### 2.14 データ

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `Dataset`/`DataLoader`（バッチ化・シャッフル） | `tf.data.Dataset` | なし | イテレータ・シャッフル・バッチ化の薄い層（既存 `Tensor` の上に構築可能） | M |

### 2.15 保存・相互運用

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `state_dict()`/`load_state_dict()` | `model.save_weights` | 実装済み（#1752。`nn::Module::state_dict`/`load_state_dict`〈defaulted・`HashMap<String, Tensor<f32>>`・strict・two-pass アトミック〉・`compat::Sequential::state_dict`/`load_state_dict`〈1 行委譲。facade 新規 `pub fn` 2 件〉。safetensors への直列化自体は #1754 が対象） | — | — |
| safetensors 読み書き | - | **実装済み（#2019。`fandhe_ai::interop::safetensors::{LoadError, SaveError, load_safetensors_f32, load_safetensors_f32_from_bytes, require_keys, save_safetensors_f32, save_safetensors_f32_to_bytes}`。`onnx-interop::st_load`/`st_save` からの純再エクスポート）** | `Sequential` の層構成込み save/load は `compat::save_model`／`load_model`（#2369〜#2373）で実装済み、`ModelCheckpoint` は `to_file`（#2073）で実装済み | — |
| ONNX export | `tf2onnx` 等 | なし（`onnx-interop` は import 方向のみ・かつ非公開） | export 側の実装＋facade 公開判断 | XL |
| ONNX import | `torch.onnx`（逆方向） | リポ内非公開（`onnx-interop::onnx::interp`。autograd 未接続の推論専用グラフ解釈器） | facade への公開判断＋（学習させるなら）`Tape` への変換層 | L（公開のみなら）〜XL（学習可能化） |

### 2.16 推論・その他

| PyTorch | TF/Keras | fandhe-ai | 実装に必要なもの | 難度 |
|---|---|---|---|---|
| `torch.compile`（グラフ最適化 JIT） | `tf.function`（AutoGraph・XLA） | 部分（`run_fused`＝elementwise カーネル融合・CUDA Graph capture opt-in はあるが、汎用グラフ JIT コンパイラではない） | 既存インフラの延長線上で拡張可能（新規 JIT は不要）。設計: `docs/autodiff-graph-optimization-scope-decision.md`（#1632） | - |
| 量子化（int8 等） | `tf.lite` 量子化 | なし | 量子化 dtype・演算対応（2.12 節の dtype 拡張が前提） | XL |
| 乱数シード固定（`manual_seed`） | `tf.random.set_seed` | 部分（`Linear::new(.., seed: u64)` など個別 API にシード引数はあるが、グローバル RNG 状態を握る `manual_seed` 相当はない） | グローバル RNG 契約の設計（Dropout 等 今後追加する確率的演算との整合が前提） | M |
| KV キャッシュ（`past_key_values` 相当） | `TFCache` 相当（`transformers` 経由） | なし（設計判断: `docs/facade-inference-serving-scope-decision.md` §6。「実装する」〈既存 `Var` 演算の合成のみで新規 `Op`／`BackendOps`／依存なし。§5 経路 2 承認待ちの起票案 K-1／K-2〉。設計確定は `docs/kv-cache-design.md`〈#2083〉） | `nn::MultiheadAttention` に射影済み K/V の入出力口を追加（`docs/facade-inference-serving-scope-decision.md` §9） | M |
| トークナイザ（BPE 等） | Hugging Face `tokenizers`／`tf.text`／`keras_nlp` | なし（設計判断: `docs/facade-inference-serving-scope-decision.md` §6。「非目標」〈PyTorch／TensorFlow 本体も同梱しない・許容依存区分外・自作は非信頼入力パース面を増やす〉。spec 提案文案: `docs/tokenizer-non-target-spec-proposal.md`〈#2086・未起票〉） | — | — |

---

## 3. 「MLP → CNN → Transformer」に必要な最小集合（Tier 1）と長尾（Tier 2）

### Tier 1（MLP はほぼ揃っている。CNN・Transformer に必須の欠落）

| 機能 | 現状 | compat-api-scope.md の位置づけ |
|------|------|-------------------------------|
| **MLP** | ほぼ揃っている（Linear・ReLU/Sigmoid/Tanh・MSE/CrossEntropy・SGD/AdamW） | 対象範囲内（1 節） |
| `Var::sub`/`div`/`pow`/`sqrt` | なし | 記載なし（対象範囲・対象外いずれにも明記なし＝5 節の範囲拡張手続きが必要な未定義事項） |
| `softmax`（Var/nn 単体） | なし（CrossEntropy 内部にのみ融合実装） | **明示的に対象外**（`docs/compat-api-scope.md:194` 「CrossEntropy と密結合のため対象外」）。単体 softmax の公開には spec 側（対象範囲）の改定が必要 |
| GELU/SiLU | なし | **明示的に対象外**（同 :195「必要になった時点で後続イシューに切り出す」） |
| LayerNorm | なし（`BackendOps` 未接続） | 記載なし（Keras の「全レイヤー種別の網羅を対象外」に該当し得るため spec 側確認が必要） |
| Conv1d/Conv2d | なし | **明示的に対象外**（同 :192「Conv 系」） |
| MultiheadAttention | なし（softmax・batched matmul・masking いずれも未実装） | 記載なし（Keras レイヤー網羅の対象外に準ずると推定） |
| cat/stack/split（Transformer の head 分割・結合に必須） | なし | 記載なし |
| gather（Embedding の前提） | なし | 記載なし |
| Embedding | なし | **明示的に対象外**（同 :192「Embedding 等」） |
| Dropout | なし | 記載なし（Keras レイヤー網羅の対象外に準ずると推定） |
| bmm（batched matmul。Attention の QK^T に必須） | **なし（確定。`matmul_out_shape` が rank 2 以外を拒否）** | 記載なし |

**結論**: MLP は Tier 1 として成立している。CNN（Conv・Pooling・BatchNorm）・Transformer
（softmax・LayerNorm・Embedding・MultiheadAttention・cat/split・bmm）に進むには、
上表の欠落項目のうち **softmax・GELU・Conv・Embedding の 4 項目は `docs/compat-api-scope.md`
2 節が明示的にスコープ外と定めており、対象範囲を広げるには 5 節の手続き（正本 spec 側の
REQ-9 受け入れ基準改定、またはユーザー承認を得たうえでの本文書更新）を経る必要がある**。
LayerNorm・MultiheadAttention・Dropout・cat/stack・bmm・gather は現行の compat-api-scope.md に
明記がなく、範囲判断自体を要する。

### Tier 2（長尾。当面の MLP/CNN/Transformer 到達には不要）

RNN/LSTM/GRU・Pooling 各種・BatchNorm・einsum・高階微分・custom autograd Function・
AMP・量子化・DDP・多 GPU・DataLoader/Dataset・ONNX export・state_dict 汎用シリアライズ・
花形インデックス・scatter 系・比較演算・三角関数・var/std・cosine/exponential/plateau
scheduler・RMSprop/Adagrad/LAMB。

---

## 4. 既存 Op 追加のパターン（実例トレース）

**題材**: `BackendOps::mse_loss`/`mse_loss_backward` の融合実装追加（イシュー #1045、コミット
`1e13b773`「perf(autodiff): MSE loss の reduction を単一カーネルへ融合する (#1078)」）。
既存 `Op::MseLoss` 自体はホスト参照実装（`eval::mse_loss`）としてそれ以前から存在しており、
本コミットは「ホスト参照実装 → 3 バックエンド融合カーネル」への昇格パターンを示す好例
（新規 Op の追加も基本的に同じファイル群に触れる）。

| 層 | 触ったファイル | 内容 |
|----|----------------|------|
| tensor-core（trait 定義） | `crates/tensor-core/src/backend_ops.rs`（+107 行） | `BackendOps::mse_loss`/`mse_loss_backward` のデフォルト実装（`Unsupported`）と `MseReduction` enum を追加 |
| tensor-core（再エクスポート） | `crates/tensor-core/src/lib.rs` | 新規型の公開 |
| autodiff（Var/Op/VJP） | `crates/autodiff/src/var.rs`（+60）、`crates/autodiff/src/grad.rs`（+58） | `Var::mse_loss_with` が `BackendOps::mse_loss` を優先し `Unsupported` のみ `eval::mse_loss` へフォールバック。VJP も同様に `mse_loss_backward` 優先＋フォールバック |
| autodiff（テスト） | `crates/autodiff/tests/mse_loss_fusion.rs`（新規 385 行） | 融合 forward/backward の数値・フォールバック契約テスト |
| backend-cpu | `crates/backend-cpu/src/mse.rs`（新規 188 行）・`ops.rs`（+72）・`lib.rs`（+1） | CPU カーネル実装・`BackendOps` 実装への配線 |
| backend-cpu（parity） | `crates/backend-cpu/tests/mse_parity.rs`（新規 139 行） | 数値一致テスト |
| backend-cuda | `crates/backend-cuda/src/kernels_mse.rs`（新規 254 行）・`mse.rs`（新規 229 行）・`ops.rs`（+131）・`context_cache.rs`（+13）・`lib.rs`（+3） | NVRTC カーネル・コンテキストキャッシュ・`BackendOps` 配線 |
| backend-cuda（parity） | `crates/backend-cuda/tests/mse_parity.rs`（新規 145 行） | 数値一致テスト（`#[ignore]` 実機依存） |
| backend-metal | `crates/backend-metal/src/mse.rs`（新規 326 行）・`shaders/mse.metal`（新規 163 行）・`ops.rs`（+82）・`context_cache.rs`（+9）・`lib.rs`（+4） | MSL カーネル・`BackendOps` 配線 |
| backend-metal（parity・証跡） | `crates/backend-metal/tests/mse_parity.rs`（新規 111 行）・`mse_source_evidence.rs`（新規 104 行） | 数値一致テスト・融合カーネルが実際に呼ばれることのソース走査証跡 |
| ドキュメント | `docs/kernel-fusion.md`（+2） | 汎用 reduction 融合の限界注記を更新 |

**合計 23 ファイル・約 2569 行追加**（`1e13b773` の diffstat）。新規 elementwise Op
（例: `sub`/`div`/`gelu`）を素朴に追加する場合はこれよりやや小さく（VJP が単純・
struct variant 化不要）、Conv や Attention のような新規演算カテゴリを追加する場合は
これより大きくなる（新規 shader/kernel 設計・タイル戦略・reuse/fresh 両モード対応が必要）。

**再利用可能なテンプレート（この 1 コミットから読み取れる型）**:
1. `tensor-core::BackendOps` に新メソッド（デフォルト実装 `Unsupported`）を追加
2. `autodiff::Var` に新メソッド、`autodiff::grad::vjp` に対応 VJP 分岐を追加
   （`BackendOps` 優先・`Unsupported` のみホスト実装へフォールバックする二段構え）
3. `backend-cpu`/`backend-cuda`/`backend-metal` それぞれで実装・`ops.rs` へ配線
4. 各バックエンドに parity テスト（数値一致複合判定）・Metal は「実際にそのカーネルが
   呼ばれる」ことを保証する source-evidence テストを追加
5. `docs/` の関連設計ドキュメントを更新

## 追補（2026-09-12・イシュー #1594）

§2.4 の「`softmax`/`log_softmax`」行（上記表）は取り込み元スナップショット
（調査日 2026-09-12 時点）のギャップ記述のため変更していないが、同イシューで
このギャップは解消済みである: `tensor-core::BackendOps::softmax`／
`log_softmax`（デフォルト `Unsupported`）を新設し、`autodiff::tape::Op::
Softmax`／`LogSoftmax`＋VJP・`autodiff::var::Var::softmax`／`log_softmax`・
`nn::activation::Softmax`／`LogSoftmax`（`Module` 実装）を追加した（上記
「再利用可能なテンプレート」と同型のテンプレートで実装）。3 バックエンドの
既存行カーネル（CPU/CUDA/Metal の `softmax.rs`。§2.4 が「既存」と記す
カーネル）へ接続済み。**GPU（CUDA／Metal）の `log_softmax` は行カーネルを
新設せず、`BackendOps::log_softmax` の既定 `Unsupported` のままホスト参照
実装（`eval::log_softmax_along`）へフォールバックする**（CPU のみ融合
カーネル `backend-cpu::softmax::run_log_softmax_f32` で本番オーバーライド
する）。非最終軸 softmax／log_softmax も同様にホストフォールバック。
`cross_entropy_loss` 内部の log-softmax（`eval::softmax_along`。1 個の融合
オペとして解析形で forward/backward を閉じる既存実装）は本イシューで
変更しない（別実装のまま独立に存在する）。GPU `log_softmax` カーネル・
非最終軸 GPU 対応は out-of-scope として記録し、起票はユーザー承認後に限る
（`.claude/rules/out-of-scope-tracking.md`）。

## 追補（イシュー #1952）

上記「GPU（CUDA／Metal）の `log_softmax` は行カーネルを新設せず…
ホスト参照実装へフォールバックする」という記述は **backward（VJP）に
ついて Metal は解消済み**である: `BackendOps::log_softmax_backward`
（既定 `Unsupported`。#1949 と共有の trait 拡張）を新設し、`crate::
log_softmax_backward::MetalLogSoftmaxBackward`（`Σ_dim(g)` の縮約・
`exp(y)` との乗算・`g` からの減算を binary64 ソフトウェア
エミュレーションで計算する 2 カーネル構成）へ結線した。`exp(y)`
自体の丸めは Metal `precise::exp` とホスト `f32::exp` で bit 一致が
保証されないため REQ-2 統一複合判定で検証し、`y=0`／`y=-inf` の行
（`exp` の丸め差が生じない）に限り bit 完全一致を実機テストで検証
する契約（`docs/backend-metal-reduce-sum-design.md` §12）。**forward
（`log_softmax` 自体）は本イシューのスコープ外で無変更のまま**（CPU
融合カーネルのみが本番オーバーライドされ、GPU forward は引き続き
ホスト参照実装フォールバック）。facade 新規公開面なし。CUDA 側
backward（#1949）は別イシュー。M4 Max 実機実測は本実装セッション
（Linux 環境）では未実施のまま Mac セッションへ申し送り
（`docs/perf/logs/metal-log-softmax-backward-1952/README.md`）。

## 追補（2026-09-13・イシュー #1624）

§2.11 の「`torch.utils.checkpoint`（activation checkpointing）」行（上記
表）は取り込み元スナップショットのギャップ記述のため変更していないが、
同イシューで「部分」から「あり（対象 Op 限定）」へ前進した: `Var::
checkpoint_from`（内部クレート `Tape::checkpoint` の低儀式な代替入口。
facade へは既存の `Var` 再エクスポート経由で到達）を追加し、`Op::MatMul`／
`Sigmoid`／`Sum`／`Max`（+ 既存の view 系 `Reshape`／`Transpose`）に限り
forward の中間値を解放し backward 時に再計算する（`docs/
autodiff-checkpoint-design.md`）。`MseLoss`／`CrossEntropyLoss`／
`LinearAct`／`Softmax`／`LogSoftmax`・線形代数系は非対象のまま値を保持する
（正しさ優先・エラーにはならない）。facade `Tape::checkpoint`（閉包版）
passthrough は承認未取得のため未追加（`docs/compat-api-scope.md` §1.3）。
### 追補（イシュー #1596）

§2.7 の表（`nn.LayerNorm`／RMSNorm の行）は本ドキュメント作成時点（対象 HEAD
`097bff19`）のスナップショットとして不変のまま残す。イシュー #1596 で以下を実装し、
上記ギャップを解消した（設計・実機実測状況の詳細は `docs/norm-ops-design.md` を正とする）:

- `fandhe_ai_tensor_core::BackendOps::rmsnorm`／`layer_norm` を新設（既定 `Unsupported`）。
  `rmsnorm` は既存の RMSNorm 行カーネル（`backend-{cpu,cuda,metal}::rmsnorm`）を
  `run_fused`（canonical 融合プラン限定経路）とは別の独立エントリとして接続した。
  `layer_norm` は 3 バックエンドとも新設カーネルで実装した
- `fandhe_ai_autodiff::Var::rms_norm`／`layer_norm`・`nn::RmsNorm`／`LayerNorm`
  （`RmsNormVars`／`LayerNormVars` 込み）を追加し、`Module` trait を実装した
- VJP（`grad.rs::rmsnorm_vjp_rows`／`layer_norm_vjp_rows`）をホスト側に実装し、
  数値微分・解析的性質（`Σ_row dx = 0` 等）で検証した
- facade（`crates/facade/src/`）への新規 `pub use`／`pub fn` 追加は**行っていない**。
  既存の `Var` 再エクスポート経由でユーザーへ到達する（#1594 softmax と同型の方針）
- 対象外: GPU backward カーネルの結線（VJP はホスト側実装のまま）・CUDA 既存
  RMSNorm backward カーネル（`rmsnorm_bwd_*`）への接続・多次元 `normalized_shape`・
  `Sequential::add_rms_norm`／`add_layer_norm`（#1618 のスコープ）・CPU 側 NEON
  ベクトル化・CUDA 実機実測（本エージェント実行環境に CUDA 実機への到達手段がない
  ため未実施のまま記入欄を残す → CUDA〈GB10〉は 2026-09-16 に実測済み
  （pass。`backend-cuda_rmsnorm_parity` 3 pass・`backend-cuda_rmsnorm_
  backward_parity` 2 pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/
  README.md`）

## 追補（イシュー #1597）

§2.3「形状操作」表（上記）は取り込み元スナップショットのギャップ記述の
ため変更していないが、`permute`／`expand`（`broadcast_to`）／
`squeeze`／`unsqueeze` の各行が指す欠落は本イシューで解消済みである。

- `Var::permute`（新規 `tape::Op::Permute { input, perm }`。`Tensor::permute`
  への zero-copy 接続・VJP は逆置換 `upstream.permute(&inverse_perm)`）
- `Var::broadcast_to`（新規 `tape::Op::BroadcastTo { input }`。
  `Tensor::broadcast_to` への stride 0 view 接続・VJP は `Op::Add`/`Op::Mul`
  の暗黙ブロードキャストと同じ `reduce_to_shape` 縮約を再利用）
- `Var::expand`（`Var::broadcast_to` への薄い委譲。PyTorch 名の別名。
  負値〈-1 で軸維持〉は `shape: &[usize]` の型上表現できないため非対応）
- `Var::squeeze`／`Var::unsqueeze` は新規 `Op` を持たず、いずれも
  `Var::reshape`（既存 `Op::Reshape`）へ委譲する薄いラッパー（§4 の
  「薄いラッパー」区分どおり）。`squeeze(Some(d))` は `shape[d] != 1` の
  場合 PyTorch 準拠で no-op（numpy／TF はエラーにするが、適合する
  `ShapeError` variant が存在せず crates.io 公開クレート `tensor-core` の
  公開 enum への variant 追加は semver 可視の変更になるため見送った）
- `Var::flatten`（PyTorch `torch.flatten(start_dim, end_dim)` 相当。同じく
  `Var::reshape` への委譲。§2.3 表には行がないが同じ Tier 1 issue の
  スコープとして実装した）

いずれも `Var::reshape`／`transpose` と同じ「非 contiguous な入力への
適用は `ShapeError::NonContiguousReshape`」制約（案 A）を継承する（
`Var::contiguous()`〈明示コピー Op〉は本イシューでは追加せず、
out-of-scope として記録した）。`cat`／`stack`／`split`（§2.3 の残り 2 行）
は #1598 へ引き継ぎ。5 演算自体はホスト `Tensor` の stride 再解釈のみで
`BackendOps` を経由しないため 3 バックエンドへの個別実装は不要——
下流の融合経路（`add`）・GEMM カーネル（`matmul`）が view を正しく
消費することを `crates/facade/tests/shape_ops_backend_parity.rs` で
検証した（CPU 属性なし・Metal／CUDA `#[ignore]`）。

## 追補（イシュー #1598）

`cat`／`stack`／`split`（§2.3）・`narrow`（`docs/spec/archive/04-requirements.pre-behavior.md`
「index 系」・#1599 の対象だった行）を実装済み化した:

- `Var::cat(vars, dim)` — 新 Op `Op::Concat`（コピーを伴う `push_eager`
  ノード。`BackendOps::concat`〈既定 `Unsupported`〉→ `eval::concat`
  フォールバック）。3 バックエンド（CPU／CUDA／Metal）の専用カーネルは
  本イシューでは実装せず（既定実装のホストフォールバックのみ）、
  性能最適化は別イシューへ引き継ぐ（out-of-scope）。
- `Var::stack(vars, dim)` — 各要素を `unsqueeze(dim)` してから `cat`
  （PyTorch の定義そのもの）。
- `Var::narrow(dim, start, len)` — 新 Op `Op::Narrow`（zero-copy view
  ノード。`push_view`／`resolve_view` 経由。`Tensor::narrow` の再導出）。
  `docs/compat-api-scope.md` §1.2「index 系」行の narrow はこれで解消
  済み（残る where／gather／scatter は #1599 が引き続き対象）。
- `Var::split(split_size, dim)`／`split_with_sizes(sizes, dim)`／
  `chunk(chunks, dim)` — いずれも `Var::narrow` への委譲（PyTorch
  意味論。`split` の VJP は「Split の VJP は Concat」の原則で
  `Op::Narrow` の VJP が zero-pad `Concat` により入力 shape へ戻す）。

facade への到達経路は既存の `pub use fandhe_ai_autodiff::Var` 再エクス
ポートのみで、新規 `pub use`／`pub fn` は追加していない（`docs/
compat-api-scope.md` §5 の手続きは Tier 1 列挙済み機能につき再適用
不要と判断）。

## 追補（イシュー #1637）

§2.2「`masked_select`/`where`」行（スナップショット時点の記述は不変の
まま）を実装済み化した:

- `Var::where_cond(cond: &Tensor<bool>, a: &Var, b: &Var)` — 新 Op
  `Op::Where { cond: Tensor<f32>, a: NodeId, b: NodeId }`（コピーを伴う
  `push_eager` ノード。`BackendOps::where_cond`〈既定 `Unsupported`〉→
  `eval::where_cond` フォールバック）。`cond`（`&Tensor<bool>`）は
  `Var::where_cond` が `out_shape`（`a`／`b`／`cond` **3 入力**の
  broadcast 後 shape。`cond` 単独が軸を拡張するケースも含む。PR #1684
  で is-shape 契約を訂正）へ broadcast してから 1 回だけ f32 マスク
  （`{0.0, 1.0}`）へ変換し Op が保持する（`MemoryOps` の f32 専用契約
  に合わせるため）。真偽判定は 3 バックエンド共通で `c != 0.0`。
- `Var::masked_fill(&self, mask: &Tensor<bool>, value: f32)` — 新 Op
  `Op::MaskedFill { input: NodeId, mask: Tensor<f32> }`（`value` は
  forward が焼き込んだ `TapeNode::value` に含まれるため Op へ二重保持
  しない）。`BackendOps::masked_fill`〈既定 `Unsupported`〉→ `eval::
  masked_fill` フォールバック。
- **CPU／CUDA／Metal の 3 バックエンドとも専用カーネルを実装**
  （`backend-cpu::elementwise::{where_slice, masked_fill_slice}`・
  CUDA `kernels_elementwise.rs::{EW_WHERE_F32, EW_MASKED_FILL_F32}`・
  Metal `shaders/elementwise.metal::{ew_where_f32, ew_masked_fill_f32}`。
  `#1598` の cat／narrow 系とは異なりホストフォールバックのみに留めて
  いない）。選択演算は丸めを伴わないため 3 バックエンドとも bit 同一
  になることを parity テスト（`crates/backend-cuda/tests/
  where_masked_fill_parity.rs`・`crates/backend-metal/tests/
  where_masked_fill_parity.rs`。Metal は M4 Max 実機実測完了・CUDA は
  本エージェント実行環境に実機なしのため未実測明記）で確認した。
- **VJP はホスト実装**（`Op::Relu` と同型。`grad::elementwise_mul_mask`
  を再利用）。デバイス常駐 VJP（`binary_elementwise_device` 相当）は
  本イシューのスコープ外。
- facade への到達経路は既存の `pub use fandhe_ai_autodiff::Var` 再エク
  スポートのみで、新規 `pub use`／`pub fn` は追加していない（`docs/
  compat-api-scope.md` §1.2「index 系」行を参照。§5 の範囲拡張手続きは
  Tier 1 列挙済み機能につき再適用不要と判断）。
- gather／scatter／scatter_add／index_select（`docs/compat-api-scope.md`
  §1.2「index 系」行の残対象）は #1638 へ引き継ぐ。

## 追補（イシュー #1620）

§2.6「`einsum`」行（スナップショット時点の記述は不変のまま）を実装済み
化した:

- `Var::einsum(spec: &str, operands: &[&Var])` — 新 Op `Op::Contiguous
  { input: NodeId }`（`permute` 後の非 contiguous view を `reshape` へ
  渡す前段の明示実体化。eager・`push_eager`。VJP はホスト側で upstream
  パススルー）以外の新規カーネルは追加せず、既存の `Var::matmul`
  （GEMM）・`sum`（縮約）・`permute`／`reshape`（view）・`mul`
  （broadcast 乗算）への分解として実装した。`BackendOps` へのメソッド
  追加はなし——分解先の演算がすでに CPU／CUDA／Metal の 3 バックエンド
  で実装済みのため「該当バックエンドすべてに実装」は分解によって自動
  的に充足される。VJP も `einsum` 専用のものは追加せず、分解先各演算の
  VJP 合成として自動的に成立する。
- 受理範囲（v1・安全側）: 添字は ASCII 英字のみ・オペランド 1〜2 個・
  `->` 省略時は NumPy 既定（入力に 1 回だけ現れる添字を ASCII 昇順）。
  ellipsis（`...`）・同一オペランド内の添字重複（対角／trace）・出力
  添字の重複・オペランド 3 個以上は `AutodiffError::InvalidArgument`
  で拒否する。
- **batch 添字を伴う縮約（例 `"bij,bjk->bik"`）は非対応**。当初の見積
  もり（本表 §2.6「実装に必要なもの」列。スナップショット記述）は
  「バッチ次元対応の GEMM 拡張」とだけ記していたが、実装時に判明した
  正確な見積もりは以下のとおり: `einsum` 分解ドライバ自体は rank≥3
  `matmul`（`bmm`。#1600）の有無に関わらず batch 添字の分類
  （`compute_binary_plan`）まで機構として持っているため、対応は単なる
  「ガード撤去」では済まず、#1600 実装後に `einsum_matmul_path` を
  `[batch..., L, K] × [batch..., K, R]` 形状の rank≥3 `matmul` 呼び出し
  （現行の 2 次元 `[L, K] × [K, R]` から一般化）・対応する `reshape`／
  `permute` 目標形状（batch 次元を保持したまま `left`／`contract`／
  `right` を畳み込む）へ再設計する必要がある。
- **検証と `Var` 操作の分離**: `compute_binary_plan`（純関数・添字集合
  のみで分類・拒否判定を行う）がすべての検証（presum 計画・
  batch/contract/left/right 分類・内部整合性検査・batch∧contract 非空
  の拒否）を完了してから、初めて `Var::sum`（presum の実行）を呼ぶ
  設計とした。分類は添字集合のみで決まり presum の実行結果には依存
  しないため、拒否時に tape へ迷子ノードが残らない。
- **恒等最適化**: 恒等 permute（並べ替え不要）・shape 不変の reshape
  はいずれも `Var::permute`／`reshape` を呼ばずスキップする。この結果
  `"ij,jk->ik"` は `Var::matmul` 直接呼び出しと bit 同一（`MatMul`
  ノード 1 個だけを記録する）。
- facade への到達経路は既存の `pub use fandhe_ai_autodiff::Var` 再エク
  スポートのみで、新規 `pub use`／`pub fn` は追加していない（`docs/
  compat-api-scope.md` §1.3「einsum」行参照）。
- CPU（`CpuBackendOps`）・Metal（M4 Max 実機実測完了）は分解先演算の
  parity を確認済み。CUDA は本エージェント実行環境に実機がないため
  `#[ignore]` テスト（`crates/facade/tests/einsum_backend_parity.rs`）
  として未実測のまま記録し、GB10 実機セッションへ引き継ぐ。

## 追補（イシュー #2149）

上記「batch 添字を伴う縮約は非対応」の見積もりに沿い、rank≥3
`Var::matmul`（#1715）実装後に `einsum_matmul_path` を
`[batch..., L, K] × [batch..., K, R]` の rank≥3 GEMM へ一般化した:

- `crate::einsum` に `BatchContraction`（`Reject`／`Allow`）モードを
  導入し、`compute_binary_plan` の batch∧contract 拒否判定を
  `Reject` 限定にした。`einsum_matmul_path` は `batch` が空なら従来
  どおりの 2 次元経路、非空なら `[batch..., left..., contract...]
  → [B, L, K]`／`[batch..., contract..., right...] → [B, K, R]` へ
  正規化してから rank≥3 `Var::matmul`（`gemm_batched`）を 1 回呼ぶ
  経路を通る。新規 `Op`・新規 VJP は追加していない（既存の
  `permute`／`reshape`／`matmul` への分解のまま）。
- **（#2517 で facade 公開済み。ルート #2499 の一括承認。`Var::einsum` が batch 添字付き縮約を受理し `BatchContraction` モードは撤去、保留ガードは正ガードへ反転。`docs/autodiff-einsum-batch-decision.md` §11）以下は #2149 時点の記録**: facade 公開は本イシューの承認事項のため未実施だった。`Var::einsum`
  （facade `fandhe_ai::Var::einsum` へそのまま到達する公開入口）は
  引き続き `Reject` モードで呼び出し、batch 添字を伴う縮約を
  `AutodiffError::InvalidArgument` で拒否する。内部クレート限定の
  到達入口として `fandhe_ai_autodiff::einsum_batch::einsum_batched`
  を追加した（[`bool_ops`]／[`rearrange_ops`]／[`matrix_ops`] と同じ
  「facade 公開承認待ち保留」の枠組み。facade 側の保留ガードは
  `crates/facade/src/lib.rs::VarEinsumBatchHoldDoctestGuard`・
  `crates/facade/tests/api_surface.rs` のソース走査 4 テスト）。
  設計判断・承認後の切替手順は `docs/autodiff-einsum-batch-decision.md`
  を参照。
- **既知の制約**: `create_graph::validate_ancestors` は rank≥3 の
  `MatMul` を高階微分の対象から拒否するため、batch 添字を伴う einsum
  は `Tape::backward_create_graph` 下では型付きエラー（`AutodiffError::
  Backward`）になる（panic はしない）。size-1 broadcast は引き続き
  非対応（次元サイズの完全一致のみ）。
- CPU（`CpuBackendOps` 経由 `gemm_batched`）は分解先演算の parity を
  確認済み。CUDA／Metal は本エージェント実行環境に実機がないため
  `#[ignore]` テスト（`crates/facade/tests/
  einsum_batch_backend_parity.rs`）として未実測のまま記録し、
  `docs/perf/logs/einsum-batch-2149/README.md` へ申し送る。

## 追補（イシュー #1634）

§2.4「要素演算」の各行（`sub`／`div`／比較演算／`sin`/`cos`/`tan`／
`pow`/`sqrt`／`log`系／`gelu`/`silu`）が挙げる「実装に必要なもの」の
うち、**enum・dispatch 機構・CPU 参照実装・VJP は #1634 で共通基盤とし
て実装済み**（`ScalarUnaryOp`／`ScalarBinaryOp`。`tensor-core::
scalar_op`・`BackendOps::scalar_unary`／`scalar_binary`〈既定
`Unsupported`〉・`backend-cpu::scalar_elementwise`・`autodiff::Op::
ScalarUnary`／`ScalarBinary`〈汎用 VJP〉。設計記録は `docs/scalar-op-
dispatch-design.md`）。表の各行自体は変更しない（本イシューでは
`Var` 個別メソッド〈`sub`／`div`／`pow`／活性化等〉を追加しないため）。
残作業は 2 系統:

- **CUDA／Metal カーネル**（#1635／#1636）: 現状は `BackendOps::
  scalar_unary`／`scalar_binary` が既定 `Unsupported` のままのため、
  CUDA／Metal 実行時はホスト参照実装（`autodiff::eval::scalar`）への
  フォールバックで動作する（性能最適化はまだ入らない）。
- **`Var` 公開メソッド・facade 配線**（#1593／#1595）: `Var::
  scalar_unary`／`scalar_binary` は `pub(crate)` のまま（公開 API 面の
  範囲拡張は `docs/compat-api-scope.md` §5 の手続きに従い別途ユーザー
  承認を得る）。

比較演算の bool dtype 出力（§2.4 表の該当行）は #1634 の対象外のまま
（f32 の `0.0`／`1.0` 出力。`docs/scalar-op-dispatch-design.md` §10）。

## 追補（イシュー #1776）

§2.2 表の「花形インデックス `x[idx]`」（`Gather`）・「`scatter`/
`scatter_add`/`index_put_`」（`Scatter`）行の**うち `gather`／
`scatter`／`scatter_add`／`index_select` は実装済み化**（`index_put_`
自体〈複数軸の花形インデックス書き込み〉は引き続き対象外）。

- `Op::Gather { input, dim, index: Tensor<i32> }`／`Op::Scatter {
  input, dim, index: Tensor<i32>, src, reduce: ScatterReduce }`
  （`tensor-core::ScatterReduce`。`Overwrite`＝`torch.scatter`・
  `Add`＝`torch.scatter_add`）を新設し、`Var::gather`／
  `Var::index_select`（`gather` への薄い委譲。専用 `Op` は持たない）・
  `Var::scatter`／`Var::scatter_add`（共通実装 `scatter_impl` 経由）
  として実装済み。
- `BackendOps::gather`／`scatter`（既定 `Unsupported`）・CPU 参照
  実装（`backend-cpu::gather_scatter`）・ホストフォールバック
  （`autodiff::eval::gather`／`scatter`）まで実装済み。CUDA／Metal
  専用カーネルは #1777／#1778 が対象（現状はホストフォールバック
  経由で機能する。性能最適化はまだ入らない）。
- `scatter_add` は決定的集約順序契約（`index`／`src` を行優先で走査
  し `f64` アキュムレータへ逐次加算。`tensor-core::ScatterReduce`
  doc・`.claude/rules/coding-rust.md`「勾配の長軸縮約」節の先取り
  適用）を持つ。
- `Var` 公開メソッド追加のみで facade 新規公開面はない（既存 `Var`
  再エクスポート経由でそのまま到達可能。`docs/compat-api-scope.md`
  §5 手続きの再適用は不要）。
- `masked_select`（出力 shape が動的）・`index_put_`（複数軸の花形
  インデックス書き込み）・負値インデックスの wrap-around・
  `index.shape()[d] <= src.shape()[d]` のみを要求する PyTorch の緩い
  scatter 制約（本実装は `index.shape() == src.shape()` を要求する
  簡略化版）は引き続き対象外（`docs/autodiff-linalg-design.md` と
  同型の対象外整理。詳細は本文書 §2.2 表・実装計画のスコープ外節を
  参照）。

## 追補（イシュー #1724）

`§2.1`（テンソル生成）に列挙されていた「乱数生成と RNG 契約」の欠落は、
プロセスグローバルな決定的 RNG 契約（`fandhe_ai::manual_seed`。PyTorch
`torch.manual_seed` 相当）を新設したことで**基盤機構のみ実装済み**へ
更新する。設計記録は `docs/rng-global-contract-design.md`。

- 実装した契約: `manual_seed(seed: u64)`（facade 経由）・内部アクセサ
  `tensor-core::rng::with_global_rng`（`autodiff`／`facade` へは非公開。
  #1725 が `randn`／`rand`／`randint` を実装する際の消費側）。
- 既存の個別シード API（`nn::Linear::new(.., seed)` 等）とは完全に独立
  した別機構であり、本イシューはそれらのシグネチャ・挙動を変更していな
  い（独立性は `crates/autodiff/src/nn/linear.rs::tests::
  linear_new_is_unaffected_by_global_manual_seed_state` で機構的に固定）。
- 実際の乱数テンソル生成（`randn`／`rand`／`randint`）自体は #1725 で
  実装済み（下記「追補（イシュー #1725）」参照）。`arange`／`linspace`／
  `eye`／`zeros_like`／`ones_like` も #1726 で実装済み（下記「追補
  （イシュー #1726）」参照）。
- facade 新規公開面: `pub fn manual_seed`（新規）。内部型・アクセサは
  facade へ露出させない（`crates/facade/tests/api_surface.rs::
  facade_does_not_expose_rng_internal_types` で機械検査）。

## 追補（イシュー #1777）

gather／scatter／scatter_add（#1637 で where／masked_fill を実装済みへ
更新した「index 系」欄。#1776 で Op 定義・CPU 参照実装・VJP を実装済み）
の CUDA ネイティブカーネル（`CudaBackendOps::gather`／`scatter`。
`crates/backend-cuda/src/gather_scatter.rs`・`kernels_gather_scatter.rs`）
を実装した。

- **数値契約**: bit 同一（run-to-run 完全一致・CPU 参照実装と bit 完全
  一致）。`scatter_add` は `fandhe_ai_tensor_core::ScatterReduce` doc の
  決定的集約契約（row-major 走査順・`f64` アキュムレータ・最後に 1 回
  だけ `f32` downcast）を CUDA カーネル内で再現する。
- **fail-closed 検査**: `input`／`index`／`src` の shape 再検査
  （`gather_out_shape`／`scatter_out_shape`）・`index` 値の範囲検査は
  ホスト側でデバイス初期化より前に行い、CPU 実装と同一の
  `BackendError::ShapeMismatch(ShapeError::IndexOutOfRange)` を返す。
- **性能最適化は対象外**（`O(numel_out × index_shape[dim])` 走査。並列化
  方式の高度化は別イシューのスコープ）。
- **GB10 実機実測は未実施**（本エージェント実行環境に CUDA 実機なし。
  実行コマンドは `crates/backend-cuda/tests/gather_scatter_parity.rs`
  冒頭コメント参照）。
- facade 新規公開面なし（既存 `Var::gather`／`scatter`／`scatter_add`／
  `index_select` の再エクスポート経由でそのまま CUDA バックエンドへ
  到達する）。Metal 専用カーネルは #1778 が残対象。
#### #1697 の追補（`backend-cpu` の `TypedOps<f64>` 実装）

- 319 行目の `float64` 行の「部分」記載は本イシューにより CPU バックエンド限定で解消: `crates/backend-cpu` が `TypedOps<f64>`（`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max` の 8 演算）を実装し、`CpuBackendOps::typed_ops_f64()` accessor 経由で到達可能になった（`docs/backend-dtype-dispatch-design.md` §10）
- `Var`／`Tape`／facade は本イシューの対象外のまま不変（表本体の「XL」見積り自体は #1650／#1651〈CUDA／Metal〉・`Var`／`Tape` 昇格の残作業を含むため据え置く）。CUDA（#1650）・Metal（#1651）は未実装のまま

## 追補（イシュー #1778）

イシュー #1776 の追補で「CUDA／Metal 専用カーネルは #1777／#1778 が対象」
としていた Metal 側を実装した。

- `MetalBackendOps::gather`／`scatter`（`crates/backend-metal/src/
  gather_scatter.rs`・`shaders/gather_scatter.metal`）を新設し、
  `BackendOps::gather`／`scatter` の Metal 実装として結線済み
  （CUDA 側は #1777 で実装済み）。
- 数値契約: gather・scatter(Overwrite) は丸めを伴わない純粋コピー・
  上書きのため CPU 参照実装（`backend-cpu::gather_scatter`）と bit
  完全一致。scatter(Add) は `.claude/rules/coding-rust.md`「勾配の
  長軸縮約」節と同じ精度規律（binary64 逐次加算の 64bit 整数ソフト
  ウェアエミュレーション。`gemm.metal::bias_f64_*`／`layer_norm.metal::
  ln_f64_*` と同型の意図的複製）で CPU 参照実装と bit 完全一致（NaN
  のみクラス一致）。
- 出力定常（output-stationary）方式のカーネル（1 スレッド = 1 出力
  位置）を採用し、CPU の行優先（row-major）全走査と同じ集約順序に
  なることをホスト側逐語モデル（`gather_scatter_model.rs`）で
  Linux 実行可能に検証した。
- facade 新規公開面なし（#1776 と同じく `Var` 再エクスポート経由で
  到達）。性能最適化（並列縮約木・専用形状特化等）は対象外のまま
  （`.claude/rules/out-of-scope-tracking.md` 対象）。
- 実機（Apple M4 Max）での `tests/gather_scatter_parity.rs`
  （`#[ignore]`）実行は本エージェント実行環境に Apple Silicon 実機
  がないため未実施のまま Mac セッションへ申し送る（Linux 実行可能な
  ホスト逐語モデル bit 一致テスト・ソース証跡テスト・
  `aarch64-apple-darwin` クロス型検査は本 PR で完了済み）。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（gather／scatter forward・
  scatter_add は pass。`gather_backward_matches_cpu_tape` は Metal tape
  上の loss 縮約 `Var::sum` が `MetalBackendOps::sum` 未実装の
  `Unsupported` を返すため判定不能＝FAIL 記録。演算自体の不一致は未観測。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md` §3.1）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （`crates/backend-cuda/tests/gather_scatter_parity.rs` の gather／
  scatter／one_hot forward 3 件・facade `index_ops_backend_parity.rs` の
  `cuda_` 4 件はいずれも pass。Metal 側にある `gather_backward_matches_cpu_tape`
  相当の tape backward テストは CUDA 側テストファイルに存在しないため、
  gather backward は本セッションでは未検証〈FAIL ではない〉。
  `docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

#### #1703 の追補（`backend-cuda` の `TypedOps<f64>`／`TypedOps<f16>` 実装）

- 319 行目の `float64` 行: CUDA バックエンドは本イシューでも `Unsupported` のまま（8 演算すべて driver 非接触の fail-closed。性能上の目的がないため実装対象外。`docs/backend-dtype-dispatch-design.md` §11）。CPU 限定の解消（#1697）は不変
- 320 行目の `float16` 行: CUDA バックエンドは本イシューにより一部到達可能になった——`crates/backend-cuda` が `TypedOps<half::f16>`（`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max` の 8 演算）を実装し、`CudaBackendOps::typed_ops_f16()` accessor 経由で到達可能。`gemm` は既存 `CudaGemmAuto::run_f16`（`mma.sync` 優先の Tensor Core 自動選択経路）への結線、残り 7 演算は f32 昇格→既存カーネル→1 回丸め（`docs/backend-dtype-dispatch-design.md` §11）
- `Var`／`Tape`／facade は本イシューの対象外のまま不変。bf16（#1704）・Metal（#1705）は未実装のまま
- CUDA〈GB10〉は 2026-09-16 に実測済み（`gemm` の 2 テストは pass だが、
  `typed_f16_elementwise_and_reduction_match_cpu_backend_ops_rounded`
  は CUDA reduction カーネル〈`kernels_reduce.rs`〉が GB10 の NVRTC で
  `identifier "INFINITY" is undefined` のコンパイルエラーとなり `sum`
  が失敗するため FAIL。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/
  README.md`）

#### #1698 の追補

`float16` 行（319〜320 行目）のスナップショット本文は不変のまま、CPU
バックエンド限定で `TypedOps<half::f16>` が実装され `Tensor<f16>` の
`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max` が CPU 経由で到達
可能になった（`crates/backend-cpu/src/typed_f16.rs`。イシュー #1698）。
CUDA（#1650）・Metal（#1651）は未実装のまま。`Var`／`Tape`／VJP・facade
公開面（`Tensor<f16>` を受け取る facade API）は引き続き未接続で、本表の
「未実装（欠落側）」列の評価（`Var` レベルの mixed precision）は変わらない。

#### #1699 の追補

`§2.12`（float64／float16・bfloat16。320 行目）の bfloat16 行に関して、
CPU バックエンド限定で `fandhe_ai_tensor_core::TypedOps<half::bf16>` が
`CpuBackendOps` に実装され、`BackendOps::typed_ops_bf16()` accessor
経由で bf16 の 8 演算（`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／
`sum`／`max`）が CPU 上で実行可能になった（`crates/backend-cpu/src/
typed_bf16.rs`。設計 `docs/backend-dtype-dispatch-design.md` §11）。

- 実装方式は既存 f32 カーネルの再利用（bf16→f32 昇格 → f32 カーネル
  → f32→bf16 丸め）であり、新規カーネルは追加していない。
- `facade`（唯一の公開 API 面）への新規公開面はない。`Var`／`Tape`／
  VJP・resident 系・カーネル融合は対象外のまま。
- f16（#1698）・CUDA bf16（#1704）・Metal bf16（#1706）は本イシューで
  は触れていない。表本体のスナップショット（対象 HEAD `097bff19`）・
  必要工数見積り（XL）は変更しない（本追補は snapshot 後の部分実装差分
  の記録）。

## #1704 の追補

`float64`／`float16`／`bfloat16` 行（319〜320 行目）のスナップショット本文
は不変のまま、CUDA バックエンド限定で `TypedOps<half::bf16>` が実装され
`Tensor<bf16>` の `gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max`
が CUDA 経由で到達可能になった（`crates/backend-cuda/src/typed_bf16.rs`。
cudarc 0.19.8 が `half::bf16` の `DeviceRepr`／`ValidAsZeroBits` を実装
していることを確認したうえでの実装。イシュー #1704・
`docs/backend-dtype-dispatch-design.md` §12）。CUDA `TypedOps<f64>`／
`TypedOps<f16>`（#1703）・Metal bf16（#1651）は未実装のまま（CPU bf16 は
#1699・PR #1794 で実装済み・origin/main マージ済み。上記「#1699 の追補」参照）。`Var`／`Tape`／VJP・facade 公開面（`Tensor<bf16>` を受け
取る facade API）は引き続き未接続で、本表の「未実装（欠落側）」列の評価
（`Var` レベルの mixed precision）は変わらない。
- CUDA〈GB10〉は 2026-09-16 に実測済み（`typed_ops_bf16_matches_across_
  shapes` は同じく CUDA reduction カーネル〈`kernels_reduce.rs`〉が
  GB10 の NVRTC で `identifier "INFINITY" is undefined` のコンパイル
  エラーとなり FAIL。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/
  README.md`）

**追補（イシュー #1715）**: 上記スナップショット時点で「bmm」（#2.6）と
記載されていた rank≥3 の行列積（PyTorch `torch.matmul`／`bmm` 相当）が
実装済みへ更新された。`Var::matmul` が rank≥2（先頭 rank−2 軸を NumPy
互換ブロードキャストするバッチ次元）を受理するようになり、
`fandhe_ai_tensor_core::BackendOps` に `gemm_batched`／
`gemm_batched_fp32_strict`（既定は per-batch `gemm`/`gemm_fp32_strict`
への合成。非破壊拡張のデフォルトメソッド）を追加し、`backend-cpu` が
専用オーバーライド（`CpuBackendOps::gemm_batched`。既存 2 次元
`gemm`/`gemm_into_slice` と bit 同一）を持つ。facade 新規公開面なし
（既存 `Var` 再エクスポート経由でそのまま到達可能）。CUDA は既定合成
実装のまま（機能的に到達可能・専用バッチカーネルは #1716）。
`einsum`（rank≥3 matmul を伴う batch 添字縮約。#1600 が未実装として
いた対象）は本イシューでは対象外のまま残る。

**追補（イシュー #1717）**: Metal に専用オーバーライド
（`MetalBackendOps::gemm_batched`／`gemm_batched_fp32_strict`）が
実装済みになった。既定合成実装（バッチをほどいて `batch_len` 回
`self.gemm` を呼ぶ——各呼び出しが独自に upload・`dispatch_auto`〈内部
同期〉・download する）と異なり、正規化済みオペランドを 1 回ずつ
upload し、バッチごとの GEMM を `gemm::MetalGemm::
encode_strided_bias_act_prepared_with_c_offset`（`gemm_fp32_strict_
into`〈#1555〉・`linear_forward_device`〈#1216〉が確立した encode-only
パターン。`gemm.rs`／shader 自体は無変更）で 1 つのコマンドバッチへ
encode するだけで積み、`download` 1 回だけが GPU 完了を待つ「バッチ
ループ方式」にする。rank≥3 は classic strided カーネル
（`gemm_tiled_bias_act`）を経由するため per-batch `gemm`
（`dispatch_auto` = `gemm_simdgroup_tiled`／split-K）とは bit 同一を
主張せず、REQ-2 統一複合判定（相対誤差 1e-3 未満 または 絶対誤差
1e-5 未満）を受け入れ契約とする。本経路は `dispatch_auto`／
`tile::select_route_for_device` を経由しないため split-K 実行時
トグル（`crate::split_k_runtime`。既定 `true`）の状態に依存しない。
facade 新規公開面なし。M4 Max 実機実測は本エージェント実行環境に
Apple Silicon 実機がないため未実施のまま Mac セッションへ申し送る。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

**追補（イシュー #1716）**: `CudaBackendOps::gemm_batched`／
`gemm_batched_fp32_strict` 専用オーバーライド（デバイス常駐バッチループ
経路 `CudaGemm::run_tiled_f32_batched`。既定合成実装〈per-batch
`gemm_fp32_strict_impl` 呼び出し〉と bit 完全一致）を実装済み。TF32
opt-in（`Tf32`／`Tf32x3`）時は新設した薄い公開ラッパー
`fandhe_ai_tensor_core::gemm_batched_via_per_batch_gemm` 経由で per-batch
`gemm` 合成へフォールバックし、既存 TF32 系カウンタ・fail-closed 挙動
（#1042／#1355）は不変。facade 新規公開面なし・`Op`／`Var`／VJP の追加
なし（#1715 で既に実装済み）。GB10 実機での bit 同一・REQ-2 parity 実測
は未実施のまま申し送り（`crates/backend-cuda/tests/gemm_batched_parity.rs`）
→ CUDA〈GB10〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
Metal は既定合成実装ではなく、上記のとおり encode-only バッチループ
方式（`MetalBackendOps::gemm_batched` オーバーライド）を実装済み
（#1717）。

## #1636（#1707〜#1709）の追補

Metal バックエンドの `ScalarOp`（`ScalarUnaryOp`／`ScalarBinaryOp`。
`tensor-core::scalar_op`）カーネルが CUDA（#1700〜#1702）と同等の範囲まで
実装済みになった。#1707（算術系 `Sub`／`Div`／`Pow`／`Sqrt`）・#1708
（超越関数系 `Neg`／`Abs`／`Log`／`Log2`／`Log10`／`Sin`／`Cos`／`Tan`）に
加え、#1709 で比較演算 6 種（`Gt`／`Ge`／`Lt`／`Le`／`Eq`／`Ne`）＋`Clamp`
（初のペイロード付き unary kind）を実装し、親イシュー #1636 の対象 kind
をすべて実装完了した（`crates/backend-metal/src/scalar_op_source.rs`。
MSL テンプレート生成＋`context_cache` のプロセス内キャッシュ）。
facade 新規公開面はない（既存 `BackendOps::scalar_unary`／`scalar_binary`
の実装追加のみ）。`Var` 公開メソッド・facade 配線は引き続き #1593／#1595
の担当。M4 Max 実機での parity・キャッシュ非分裂テスト（`#[ignore]`）は
本イシューの実行環境に Apple Silicon 実機がないため未実施のまま Mac
セッションへ申し送り。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #1652 の追補（ONNX import の facade 公開可否の設計判断）

§1.9・347 行目「ONNX import」のスナップショット本文（`onnx-interop::onnx::interp`
が facade から到達不可であること）は不変のまま、facade 公開の可否を設計判断として
記録した（`docs/facade-onnx-import-exposure-decision.md`。イシュー #1652）。

- 判断: facade へ公開する方針は「薄いラッパー型」（案 B。`prost`／`half::f16` を
  公開面に出さない専用型）として推奨する。DDP（#1628）・量子化（#1627）と異なり、
  ONNX import 公開は正本 spec の除外事項に従属していない。
- ただし facade は crates.io 公開クレートであり非公開クレートへの通常依存を
  持てないため、「facade から公開する」は `onnx-interop` 自体を 7 クレート目として
  crates.io へ公開することと構造的に等価になる。この publish 承認（命名確定・
  `release-all.yml` の `RELEASE_CRATES` 変更を含む）は 2026-09-12 の facade 公開面
  拡張の承認範囲には含まれない別個の事項であり、現時点では未取得。
- 現状（本追補時点）は非公開・未実装のまま変わらない。実装（facade ラッパー・
  `api_surface.rs` 拡張）は publish 承認取得後の別 issue へ引き継ぐ。
- #1775（ONNX export の facade 公開）・#1754（safetensors save／load の facade
  再公開）は同じ publish 前提を共有するため blocked のまま close しない
  （`docs/facade-onnx-import-exposure-decision.md` §6.2）。

## 追補（イシュー #1725）

上記「追補（イシュー #1724）」が未実装のまま残していた実際の乱数テンソル
生成（`randn`／`rand`／`randint`。`§2.1`「乱数生成と RNG 契約」の残対象）
を実装した。設計・実装記録は `docs/rng-global-contract-design.md` §10。

- 実装した API: `fandhe_ai::{randn(shape), rand(shape), randint(low,
  high, shape)}`（実体は `tensor-core::rng`。`autodiff` は素通しのみ）。
  `manual_seed` が設定したプロセスグローバル決定的 RNG をホスト側だけで
  消費し（`BackendOps` 非経由）、返る `Tensor` は既存の `Tape::var` で
  任意デバイスへアップロードする（#1602 本文の設計方針どおり）。
- `Op`／`BackendOps`／VJP は追加していない（乱数生成は微分不能な葉値
  であり `torch.randn` にも勾配は無いため。受け入れ条件テンプレの
  「Op／BackendOps／VJP」項は本イシューでは非適用）。
- `randint` の dtype は `i32`（PyTorch 既定の int64 とは異なる意図的な
  差異。index／targets 型契約に合わせた）。
- facade 新規公開面: `pub fn randn`／`rand`／`randint`（新規）・
  `pub use ...::RngError`（`randint` の戻り値型。1 行の再エクスポート）。
  内部型・アクセサ（`Xorshift64Star`・`with_global_rng`）は引き続き
  facade へ露出させない（`facade_does_not_expose_rng_internal_types` で
  機械検査）。
- 対象外: `arange`／`linspace`／`eye`／`zeros_like`／`ones_like`
  （#1726 で実装済み。下記「追補（イシュー #1726）」参照）・
  `randn_like`／`rand_like`／`normal`／`uniform_`／`bernoulli`／
  `multinomial`／`randperm`・非グローバル RNG（`torch.Generator` 相当）・
  CUDA／Metal デバイス側乱数カーネル・`nn::Dropout`（#1603 で実装済み。
  §1.2「Dropout」行参照）・`randint` の int64 版。

## 追補（イシュー #1726）

上記「追補（イシュー #1725）」が対象外としていた決定的テンソル生成
（`arange`／`linspace`／`eye`／`zeros_like`／`ones_like`。`§2.1`「乱数
生成と RNG 契約」の残対象）を実装した。設計・実装記録は
`docs/rng-global-contract-design.md` §11。

- 実装した API: `fandhe_ai::{arange(start, end, step), linspace(start,
  end, steps), eye(n), zeros_like(like), ones_like(like)}`（実体は
  `tensor-core::creation`。`autodiff` は素通しのみ）。`randn`／`rand`／
  `randint` と同じくホスト側だけで完結し `BackendOps` を経由しない。
- `Op`／`BackendOps`／VJP は追加していない（生成結果は微分不能な葉値
  であり `torch.arange` 等にも勾配は無いため。受け入れ条件テンプレの
  「Op／BackendOps／VJP」項は本イシューでも非適用。#1725 と同じ根拠）。
- `arange`／`linspace` の数値契約（`f64` 中間計算・PyTorch 2 分割方式）
  はプラットフォーム横断で bit 同一（`docs/rng-global-contract-design.md`
  §11 参照）。
- facade 新規公開面: `pub fn arange`／`linspace`／`eye`／`zeros_like`／
  `ones_like`（新規）・`pub use ...::CreationError`（`arange`／
  `linspace` の戻り値型。1 行の再エクスポート）。
- 対象外: 1 引数／2 引数の `arange` 便宜版・i32／i64 版 `arange`・
  長方形 `eye(rows, cols)`・`full_like`／`empty_like`／`randn_like`／
  `rand_like`・`logspace`・`Var::zeros_like` 等の `Var` 側メソッド・
  CUDA／Metal デバイス側の生成カーネル・`compat::array`／`Sequential`
  の変更。

**#1773 追記（ONNX export の op 逆マッピング）**: `onnx-interop` 内部
（`crate::onnx::export_ops`）に `interp.rs` 対応 22 op すべての逆マッピング
（`ExportOp` -> `NodeProto`。op_type・入力順・属性 name/type/既定値）を実装した
（`docs/onnx-export-op-mapping.md`）。`build_model_proto` は組み立て前に
`check_exportable`（layer B。allowlist・既定 opset の fail-closed 検査）を
経由するよう変更済み。`onnx-interop` は crates.io 非公開クレートであり facade
新規公開面はなし（#1775 の判断は本追補の対象外のまま変わらない）。

**#1774 追記（ONNX import→export→import の roundtrip 構造一致テスト）**:
`crates/onnx-interop/tests/onnx_export_roundtrip.rs` に、import -> export ->
import の総合 roundtrip（構造一致・bit 同一）・`interp::run` 結果の bit 同一・
未対応 op を含むモデルの fail-closed（`ExportError::UnsupportedOp`）を固定する
テストを追加した（`docs/onnx-export-op-mapping.md` §6）。テスト追加のみで
`onnx-interop` 本番コード（`export.rs`／`export_ops.rs`／`graph.rs`／
`interp.rs`）は無変更・facade 新規公開面はなし（#1775 の判断は本追補の対象外の
まま変わらない）。

**#1775 追記（ONNX export の facade 公開）**: 設計判断を
`docs/facade-onnx-export-exposure-decision.md` として記録した。#1652（ONNX
import 公開可否）と同じ publish 前提（`onnx-interop` の crates.io 公開という
ユーザー承認未取得の別個の事項）を共有するため、上記「ONNX export」行
（346 行目）のスナップショット本文は不変のまま、facade 公開は段階 0・
blocked のまま close しない（`docs/facade-onnx-import-exposure-decision.md`
§6.2）。本 issue の唯一のコード変更は
`crates/facade/tests/api_surface.rs` への負の guard テスト 2 件
（`facade_does_not_depend_on_unpublished_onnx_interop`／
`facade_sources_do_not_reference_onnx_interop`。facade が非公開クレート
`onnx-interop` へ依存しないことの機械的固定）であり、facade 新規公開面は
なし。ONNX export 自体はこの追記時点でも段階 0 のまま不変（下記 #2017
追記は import 側のみを扱う）。

**#2017 追記（ONNX import の facade 公開）**: 上記「ONNX import」行
（347 行目）のスナップショット本文は不変のまま、`fandhe_ai::interop::
onnx::{OnnxModel, OnnxValue, OnnxError}`（`OnnxModel::from_bytes`／
`from_path`／`run`）として facade から実装済み・到達可能になった
（`docs/facade-onnx-import-exposure-decision.md` §12）。推論専用・
ホスト CPU 実行のみ（`BackendOps`／`Device` 非経由）・autograd 未接続
（出力は `Tensor` であり `Var` ではない）という制約は不変。旧負ガード
2 件は「承認済み依存形状の検査」（`facade_depends_on_onnx_interop_
only_in_approved_shape`／`facade_sources_reference_onnx_interop_only_
in_interop_module`）へ差し替え済み。ONNX export・safetensors save／load
は引き続き未公開のまま段階 0。

## #1705 の追補

`float64`／`float16` 行（319〜320 行目）のスナップショット本文は不変のまま、Metal バックエンド限定で以下が確定した（イシュー #1705・`docs/backend-dtype-dispatch-design.md` §14）。

- **`float64`**: Metal は `TypedOps<f64>` を実装せず（accessor `typed_ops_f64()` は既定 `None` のまま）、恒久 `Unsupported` として確定した。MSL に `double` 型が存在せず GEMM 全体を `f64` 精度で動かす手段が構造的にないため（CUDA・CPU のような「実装したうえで `Unsupported` を返す」形ではなく、accessor 自体を `None` のまま維持する capability 不在の明示）
- **`float16`**: Metal バックエンド限定で `TypedOps<half::f16>` が実装され、`Tensor<f16>` の `gemm`（既存 `MetalGemm::dispatch_f16_auto_unverified` への内部結線）・`add`／`mul`／`relu`／`exp`／`tanh` が Metal 経由で到達可能になった（`crates/backend-metal/src/typed_f16.rs`）。`sum`／`max` は Metal f32 reduction カーネル自体が未実装のため `Unsupported` を継承する（f32 版が実装されれば自動的に有効化される設計）
- CUDA `TypedOps<f64>`／`TypedOps<f16>`（#1703）・bf16（#1706）は本イシューでは触れていない。`Var`／`Tape`／VJP・facade 公開面は引き続き未接続で、本表の「未実装（欠落側）」列の評価は変わらない

## #1706 の追補

`float64`／`float16`／`bfloat16` 行（319〜320 行目）のスナップショット本文
は不変のまま、Metal バックエンド限定で `TypedOps<half::bf16>` が実装され
`Tensor<bf16>` の `gemm`／`add`／`mul`／`relu`／`exp`／`tanh` が Metal 経由で
到達可能になった（`sum`／`max` は Metal f32 `BackendOps` が GPU カーネル
未実装のため `Unsupported` のまま。`crates/backend-metal/src/
typed_bf16.rs`。イシュー #1706・`docs/backend-dtype-dispatch-design.md`
§15）。

- (a) `TypedOps<bf16>` の実装可否と (b) MSL `bfloat`／`simdgroup_bfloat8x8`
  の実機可用性は独立の問題であることが判明し、(a) はホスト側変換＋既存
  f32 経路委譲方式（CUDA #1704・CPU #1699 と同型）で MSL `bfloat` の
  可用性に依存せず実装できた。(b)（デバイス常駐ネイティブ bf16 経路の
  実現可能性）はコンパイルプローブ（`crate::typed_bf16_probe_diag_tests`。
  全 `#[ignore]`・非 gating）へ切り出し、本エージェント実行環境に
  Apple Silicon 実機がないため未実測のまま Mac セッションへ申し送る。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。`typed_bf16_probe.log`
  5 pass・非 gating。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/
  README.md`）・CUDA〈GB10〉は引き続き未実測。
- CPU bf16 は #1699・CUDA bf16 は #1704 で実装済み・origin/main マージ
  済み。3 バックエンドとも bf16 の主要 6 演算（`gemm`／`add`／`mul`／
  `relu`／`exp`／`tanh`）に到達可能になった。
- facade 公開面への新規追加はない。`Var`／`Tape`／VJP は引き続き未接続で、
  本表の「未実装（欠落側）」列の評価（`Var` レベルの mixed precision）は
  変わらない。

## 追補（イシュー #1733）

§2.2「`torch.topk`/`sort`」行はスナップショット時点の記述（「なし」）の
まま不変とし、以下を追記する: `Var::sort`／`argsort`／`topk`（`torch.sort`／
`torch.argsort`／`torch.topk` 相当）を実装済み化した（`tape::Op::Sort`／
`Op::Topk`〈`push_eager` の非融合 eager 演算・`Op::Gather` と同型の最小
保持方針〉・CPU 参照実装〈`backend-cpu::sort_topk`〉・ホスト参照実装
〈`fandhe_ai_autodiff::eval::sort`／`topk`〉・scatter ベース VJP〈`values
= gather(input, dim, index)` と数学的に同一のため `Op::Gather` と同じ
`scatter_add` 式を再利用〉）。同値（ties）は `descending` の値に関わらず
元インデックス昇順・NaN は任意の非 NaN より大きい・±0 は同値、という
順序契約（`fandhe_ai_tensor_core::BackendOps::sort` doc）を CPU 参照実装・
ホストフォールバックの両方で固定し、`crates/backend-cpu/tests/
sort_topk_parity.rs` で bit 完全一致を回帰確認した。`Var::argsort` は
`Op::Sort` を記録せず（非微分演算）、`sort` と同じ検査・フォールバック
経路を通した `index` のみを返す。CUDA／Metal 専用カーネルは既定
`Unsupported`（ホストフォールバックで機能する）のまま #1741 へ引き継ぐ。
facade 新規公開面なし（既存の `Var` 再エクスポート経由）。`sorted=False`
の topk・負 `dim`・非安定ソート（本実装の同値タイブレークとは異なる
意味論）・`k` の `Var` 化は対象外のまま。

## #1710 の追補

Var 演算欠落リストの `sub`／`div`／`pow`／`sqrt` 行（スナップショット本文
は不変）が実装済みになった。`Var::sub`／`div`／`pow`（`ScalarBinaryOp`。
`add`／`mul` と同じ NumPy 互換ブロードキャスト）・`Var::sqrt`
（`ScalarUnaryOp::Sqrt`）は #1634 の汎用 dispatch 機構（`crates/autodiff/
src/var.rs::scalar_unary`／`scalar_binary`）への薄い委譲として実装され、
CPU／CUDA／Metal 3 バックエンドの `BackendOps::scalar_unary`／
`scalar_binary`（既に #1700・#1707 等で実装済み）経由で到達する
（`docs/scalar-op-dispatch-design.md`）。facade 新規公開面はない（既存
`Var` 再エクスポート経由）。CUDA／Metal 実機での facade parity 実測は
本エージェント実行環境に実機がないため未実施のまま申し送る。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
`pow_scalar`（スカラー指数版）は対象外のまま（`log`／三角関数／`abs`／
`neg` は #1711、`clamp`／比較演算は #1712 で実装済み。下記参照）。

## #1711 の追補

§2.4 の「`sin`/`cos`/`tan`」「`log`/`log2`/`log10`」行（221・223 行目）の
スナップショット本文は不変のまま、以下が実装済みになった（イシュー
#1711）。

- `Var::log`／`log2`／`log10`／`sin`／`cos`／`tan`／`abs`／`neg` の 8 個の
  `pub fn` を `crates/autodiff/src/var.rs` に追加し、いずれも既存の
  `Var::scalar_unary`（`ScalarUnaryOp` 汎用 dispatch。#1634 で実装済み）
  への薄い委譲とした。3 バックエンド（CPU／CUDA／Metal）のカーネル・
  VJP 係数・CPU 参照実装は #1634／#1635／#1636（#1707〜#1709）で既に
  実装済みのため、本 issue の新規実装は `Var` 公開メソッドと facade
  到達経路の配線のみ（新規カーネル・`Op` 追加なし）。
- facade（`crates/facade/src/lib.rs`）への新規 `pub use`／`pub fn` は
  追加していない。既存の `pub use fandhe_ai_autodiff::Var` 再エクスポート
  経由でそのまま到達可能になる。
- `abs`／`neg` は §2.4 表に専用行がないが、`docs/compat-api-scope.md`
  §1.2「要素演算」行の実装 issue（#1592・#1593）の分解対象に含まれる
  ため同行の範囲として扱った（レビューで異論があれば分離して除外できる
  独立テスト単位で実装済み）。
- テストは `crates/autodiff/src/grad.rs`（Tape 経由 forward／backward・
  `log` の非正定義域〈`-inf`／`NaN`〉・`abs` の劣勾配・`neg` の `-0.0`
  符号ビット反転）と `crates/facade/tests/
  scalar_unary_transcendental_backend_parity.rs`（CPU vs NaiveOps の
  REQ-2 複合判定・`matmul → log → sum` 合成勾配・`#[ignore]` の
  Metal／CUDA 実機比較）に追加した。CUDA（DGX Spark GB10）・Metal
  （Apple Silicon）実機での facade parity テストは、本実装エージェント
  の実行環境に実機への到達手段がないため未実測のまま Mac／GB10 セッション
  へ申し送る。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
- `sub`／`div`／`pow`／`sqrt`（#1710）・`clamp`／比較演算（#1712）は本
  issue の対象外のまま。

## #1712 の追補

Var 演算欠落リストの `clamp`／比較演算（`gt`／`ge`／`lt`／`le`／`eq`／
`ne`）行（スナップショット本文は不変）が実装済みになった。いずれも
#1634 の汎用 dispatch 機構（`Var::scalar_unary`／`scalar_binary`）への
薄い委譲として実装され、CPU／CUDA／Metal 3 バックエンドの
`BackendOps::scalar_unary`／`scalar_binary`（`ScalarUnaryOp::Clamp`・
`ScalarBinaryOp::{Gt,Ge,Lt,Le,Eq,Ne}`。#1634／#1635／#1636 で既に実装
済み）経由で到達する。facade 新規公開面はない（既存 `Var` 再
エクスポート経由）。

出力は f32 の `0.0`／`1.0`（bool dtype 出力・`Tensor<bool>` は #1613
〈OPEN〉の対象で本イシューの範囲外。`where_cond`／`masked_fill` の
bool 引数との直接合成も #1613 待ち）。VJP は両入力とも常にゼロ勾配
（比較演算は局所的に階段関数のため微分不可能）。CUDA／Metal 実機での
facade parity 実測は本エージェント実行環境に実機がないため未実施の
まま申し送る。
→ CUDA〈GB10〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。


#1723 で §2.5「縮約」`var`／`std`・`norm`（L1/L2）行を実装済み化
（`Var::var`／`std`／`norm_l1`／`norm_l2`。既存 `sum`／`max` と同じ
`dim: Option<usize>` シグネチャ〈`var`／`std` は `correction` 引数を
追加〉。当初は `Op::Var`／`Op::VectorNorm` の 2 新規 Op・`BackendOps::
var`／`vector_norm`〈既定 `Unsupported`〉・CPU 参照実装〈`backend-cpu::
reduction`〉・ホストフォールバック〈`eval::var_along`／
`vector_norm_along`〉のみで `std` を `Var::var(..).sqrt()`（新規 `Op`
を追加しない合成）として実装していたが、`Op::Var` の forward 値が
分散を `f32` へ downcast してから `Op::Sqrt` に渡すため、真の分散が
`f32` の範囲を超える極端な入力（例 `[-1e20, 1e20]`）で `std` 自体は
`f32` で表現可能なはずが `inf` になる問題があったため（codex-review
P2 指摘。PR #1826 レビュー是正）、専用の `Op::Std` ノードを追加し
forward・backward とも `f64` の分散を経由してから最後に 1 回だけ
`sqrt` を計算する方式へ変更した（`eval::std_along`／`grad::std_vjp`。
現在は `Op::Var`／`Op::VectorNorm`／`Op::Std` の計 3 新規 Op。
`BackendOps::std` は設けず常にホストフォールバックを使う——`var`／
`vector_norm` とは異なり `BackendOps` 対応メソッドの非破壊拡張余地を
残したまま、現時点ではホスト参照実装のみに限定する判断）。数値契約は
`.claude/rules/coding-rust.md`「正規化統計は要素を先に `f64` へ昇格
してから二乗し、最後に 1 回だけ `f32` へ downcast する」契約に従う
（`var` は平均→二乗和の 2 段計算・`norm_l2` は二乗和→`sqrt`）。`std`
の勾配（`Op::Std` の VJP）は縮約対象が全て同値の定数列（`std == 0`）
の要素でゼロ勾配へ明示的にマスクする——PyTorch `torch.std`
backward（`std_backward`。`FunctionsManual.cpp`）の
`masked_fill_(result == 0, 0)` と一致する規約であり、`var==0` から
単純に `0.0 / 0.0 = NaN` が伝播する `Var::var(..).sqrt()` 合成とは
意図的に異なる（PR #1826 レビュー是正。`crates/autodiff/src/var.rs`
`Var::std` doc「数値規約」参照）。CUDA／Metal
専用カーネルは本 issue のスコープ外で既定 `Unsupported` のまま
ホストフォールバック経由のみ（後続 issue 候補・多軸／`keepdim` 版・
`norm(ord, dim)` の facade 公開〈Tier 1 未列挙〉も同様にスコープ外。
facade 新規公開面なし——既存 `Var` 再エクスポート経由。CUDA／Metal
実機での facade parity 実測は本エージェント実行環境に実機がないため
未実施のまま申し送る → CUDA〈GB10〉は 2026-09-16 に実測済み
（`crates/facade/tests/var_norm_backend_parity.rs`
〈`cuda_var_and_norm_forward_and_backward_match_cpu_tape_on_real_device`〉
が CUDA reduction カーネル〈`kernels_reduce.rs`〉の GB10 NVRTC
`identifier "INFINITY" is undefined` コンパイルエラーにより `Var::sum`
が失敗し FAIL。演算自体の不一致は未観測。
`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #1755 の追補

#1755 で `one_hot`（`torch.nn.functional.one_hot`／`tf.one_hot` 相当。
**非微分演算**）が実装済みになった（`Var::one_hot`・`Op::OneHot`。
VJP は明示ゼロ〈`Gradients::get` で観測可能な形で入力へゼロ勾配を流す。
寄与なしではない〉）。CPU（`backend-cpu::gather_scatter::one_hot`）・
CUDA（`kernels_gather_scatter::ONE_HOT_F32`。座標展開・ストライドを
使わない `row = idx / num_classes`・`c = idx % num_classes` の単純な
整数除算・剰余のみ）・Metal（`shaders/gather_scatter.metal::
one_hot_f32`。CUDA 版と同型の設計）の 3 バックエンドとも専用カーネルを
実装済み（既定 `Unsupported` フォールバックのホスト参照実装
`eval::one_hot` も整備済み）。facade 新規公開面はない（既存 `Var` 再
エクスポート経由）。CUDA・Metal 実機での facade parity 実測（`#[ignore]`
分離済み）は本エージェント実行環境に実機がないため未実施のまま
申し送る。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #1734 の追補

`torch.unique(input, sorted=True)` の values のみを実装済み化した
（`Var::unique`。イシュー #1734・`docs/unique-facade-exposure-decision.md`）。
他の Var 演算と異なり非微分演算（勾配を持たない）であり、出力形状が
入力値に依存して動的に決まるため `Var`（tape ノード・静的 shape）では
なく **detached な `Tensor<f32>`** を返す（`Op` を tape に記録しない）。
CPU（参照実装）・CUDA／Metal（ビットニックソート方式。整数
compare/swap のみで浮動小数点演算を含まないため決定的）の 3
バックエンドとも bit 完全一致契約。CUDA／Metal 実機（DGX Spark
GB10・Apple Silicon）は本実装環境に到達手段がなく `#[ignore]`
テストとして未実測のまま GB10／Mac セッションへ申し送る。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
`return_inverse`／`return_counts`／`dim` 指定・`sorted=false`・
`unique_consecutive`・GPU 側 prefix-sum 圧縮は対象外のまま
（decision doc §5／§6）。facade 新規公開面なし（既存 `Var`
再エクスポート経由）。

**#2153 追補**: `topk` の `sorted=false`（既存 topk を `dim` 軸上の
元添字昇順へ並べ替える決定的契約）・負 `dim`、`unique` の `dim`
指定・`return_inverse`／`return_counts`・`unique_consecutive`（元
順序のまま隣接群化）を内部クレート限定モジュール
`fandhe_ai_autodiff::topk_unique_ops`（`topk_with_options`・
`unique_with_options`・`unique_consecutive`）として実装済み化した。
新規 `BackendOps::unique_ext`（既定 `Unsupported`。CUDA／Metal は
override しない）を追加、`topk` は新規 `BackendOps` メソッドなし
（既存 `topk_with_fallback` を再利用）。選択演算のため 3 バックエンド
bit 完全一致契約。facade 公開（`Var` への委譲メソッド追加）は未承認
のまま対象外（`VarTopkUniqueOpsHoldDoctestGuard`・`api_surface.rs`
の 4 テストで多層固定）。CUDA／Metal 実機は本実装環境に到達手段が
なく `#[ignore]` のまま GB10／Mac セッションへ申し送る
（`docs/perf/logs/topk-unique-2153/README.md`）。詳細は
`docs/autodiff-topk-unique-ops-decision.md`。


## #1713 の追補

`Var::gelu`／`gelu_tanh`／`softplus`（GELU 誤差関数版・tanh 近似版・
Softplus）を実装済み化した。`ScalarUnaryOp::Gelu`／`GeluTanh`／
`Softplus`（#1634 で enum・dispatch・CPU 参照実装・VJP まで実装済み）
への薄い委譲。CUDA（`erff`／`tanhf`／`log1pf`／`expf`）・Metal（自作
`scalar_erf_f32`〈A-S 7.1.26 の `float` 精度複製〉・
`metal::precise::tanh`・自作 `scalar_log1p_f32`〈Kahan 補正式〉・
`metal::precise::exp`）のカーネル実装まで本 issue で追加した（超越関数
のため REQ-2 統一複合判定のみで検証・bit 同一は主張しない）。
`nn::activation::Gelu`／`GeluTanh`／`Softplus`（`Module` 実装込み）も
追加。facade 新規公開面なし（既存 `Var` 再エクスポート経由のみ）。
`compat::Sequential::add_gelu`／`add_gelu_tanh`／`add_softplus` 等の
builder はユーザー承認待ちで対象外のまま。CUDA／Metal 実機での facade
parity テストは本実装エージェントの実行環境に実機への到達手段がない
ため未実測のまま Mac／GB10 セッションへ申し送る。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

**#1714 追補（SiLU・LeakyReLU・ELU・Hardswish）**: 本調査時点で §2.4／
§2.7 が欠落と判定した ReLU 系派生活性化のうち、SiLU／LeakyReLU／ELU／
Hardswish を実装済み化した（GELU／Softplus は #1713 で別途実装済み。
上記「#1713 の追補」参照）。
`Var::silu`／`leaky_relu`／`elu`／`hardswish`（`ScalarUnaryOp::Silu`／
`LeakyRelu`／`Elu`／`Hardswish` への薄い委譲。`#1592`／`#1634` が敷いた
`ScalarUnaryOp` 汎用 dispatch 基盤の上）・`nn::activation::{Silu,
Hardswish, LeakyRelu, Elu}`（`Module` 実装込み）・
`compat::Sequential::add_silu`／`add_hardswish`／`add_leaky_relu`／
`add_elu`を追加した。CUDA（`kernels_scalar_op.rs`）・Metal
（`scalar_op_source.rs`）の専用カーネルも実装済み（`LeakyRelu`／
`Hardswish` は選択・算術のみで bit 同一想定、`Silu`／`Elu` は超越関数
〈`exp`〉を含むため REQ-2 統一複合判定のみ）。`LeakyRelu`／`Elu` は本
実装で初めて 1 引数ペイロード（CUDA／Metal 双方に
`UnaryPayload::One`）を持つ unary kind として追加した。Metal の `Elu`
は MSL に `expm1` 相当が存在しないため、`exp`／`log` から桁落ちなく
再構成する自作ヘルパー `fai_expm1_f32`（`u = exp(x)` を計算し
`u == 1.0` なら `expm1(x) ≈ x`、`u == 0.0`〈underflow〉なら `-1.0f`、
それ以外は `(u - 1) * x / log(u)` で再構成）を使う。単純な
`exp(x) - 1.0f` による代替は `x=-1e-8, alpha=1e8` のようなゼロ近傍・
大 `alpha` の入力で桁落ちし REQ-2 統一複合判定を満たさなかったため
不採用（PR #1825 codex-review P1 是正）。ホスト `f32::exp_m1`（正確な
libm 実装）とは一般に bit 同一にならず、超越関数系と同じく REQ-2
統一複合判定のみで検証する（`scalar_op_source.rs` モジュール doc
「`Elu` の `expm1` 非対応」参照）。facade `compat::Sequential::add_*` 4
件の新規公開面は親 #1595 コメント（2026-09-12 ユーザー承認）に基づく
`docs/compat-api-scope.md` §5 経路 2 の適用。CUDA（DGX Spark GB10）・
Metal（Apple Silicon）実機での parity テストは、本実装エージェントの
実行環境に実機への到達手段がないため未実測のまま Mac／GB10 セッションへ
申し送る。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #1719 の追補

§2.5「縮約」の `sum(dim)`／`mean(dim)`／`max(dim)`/`min(dim)` 行
（スナップショット本文は不変）のうち、複数軸対応・`keepdim` 対応・
`mean` 新設部分が実装済みになった。

- `Var::sum_dims(&dims, keepdim)`／`max_dims(&dims, keepdim)`（複数軸・
  `keepdim` 対応。PyTorch `sum(dim=[...], keepdim=)`／`amax(dim=[...],
  keepdim=)` 相当）・`Var::mean(dim)`／`mean_dims(&dims, keepdim)`（新設。
  PyTorch `mean(dim, keepdim)` 相当）を追加した。
- 実現方式（`crates/autodiff/src/reduce_dims.rs`。新規 `pub(crate)`
  モジュール）: 縮約対象軸が単一・全軸のいずれかなら既存
  `Var::sum(Option<usize>)`／`max(Option<usize>)` へ無加工で直接委譲
  する（`sum_dims(&[d], false)` が `sum(Some(d))` と bit 同一になる
  契約はこの分岐が担う）。複数軸・非全軸の場合は `Var::permute`
  （kept 軸 → reduced 軸の順。恒等順列なら省略）→ `Var::contiguous`
  （非 contiguous のときのみ実体化）→ `Var::reshape`（reduced 軸を 1 軸
  へ併合）で単一軸縮約へ帰着させる（逐次〈軸ごと〉縮約にしない理由は
  同モジュール doc 参照。f64 アキュムレータの 1 パス蓄積・`max_dims`
  の同値タイ決定性を軸をまたいで維持するため）。新規カーネルは追加せず
  `BackendOps` も非拡張——既存 `sum`／`max`（CPU／CUDA。Metal は
  TASK-1.9c スコープ外の `Unsupported` を継承）カーネルをそのまま
  再利用する分解方式（`Var::einsum`〈#1620〉と同じ設計方針）。
- `Var::mean`（単一軸／全軸）は新 `Op::Mean`（`tape::Op`）として追加した。
  `BackendOps` に対応メソッドを持たず、forward は `self.tape.ops().sum`
  の結果をホスト側で縮約対象要素数 `n` により**1 回だけ除算**する合成
  （CPU バックエンド参照実装の「sum の後に 1 回だけ除算する」丸め規律
  と同じ）。`n == 0` は `AutodiffError::InvalidArgument` で fail-closed
  に拒否する（PyTorch は `NaN` を返すが安全側を採用）。VJP（`grad.rs::
  mean_vjp`）は `Sum` の VJP（複製）を `1/n` でスケールしたものに帰着
  する。checkpoint（`Op::is_checkpoint_eligible`）にも対応し、
  `recompute_value` が forward と同一の `ops.sum` → 同一除算で再導出
  するため checkpoint 有無で backward の値が bit 同一であることを
  統合テストで確認済み。
- `max_dims` の同値タイは `grad.rs::max_vjp` の既存「先勝ち決定的」
  規約（軸をまたいだ場合も「kept 軸〈元の順序〉→ reduced 軸〈昇順〉」
  の併合順で最初に現れる要素）をそのまま維持する。`amax`／`max` の
  勾配分配方式（先勝ち決定的 対 均等分配）を確定する #1718 は本
  イシュー時点（2026-09-14）で未解決の OPEN のまま・決定 doc も
  `docs/` に存在しないため、安全側として `max_vjp` は無変更（先勝ち
  維持）とした。#1718 が均等分配へ確定した場合は `max_dims` の期待値
  も追従して更新する必要がある。
- facade 新規公開面なし（既存 `Var` 再エクスポート経由のみ）。CUDA
  （DGX Spark GB10）実機での facade parity テスト（`crates/facade/tests/
  reduce_backend_parity.rs` の `#[ignore]` テスト）は本実装エージェント
  の実行環境に実機への到達手段がないため未実測のまま GB10 セッション
  へ申し送る。Metal は `sum`／`max` 自体が `Unsupported`（TASK-1.9c
  スコープ外）のため合成実装もその挙動を継承し対象外のまま。
- `min`／`argmax`／`argmin`（#1720）・`var`／`std`／`norm`（#1723）は
  本 issue の対象外のまま。

## 追補（イシュー #1720）

§2.5「Var 演算」の `min`／`argmax`／`argmin` 欠落行はスナップショット
不変のまま、`Var::min`／`argmax`／`argmin` を実装済み化したことを
ここに追補する。`min` は `dim: Option<usize>` を取る `torch.min(dim)`
相当（`BackendOps::min`。`sum`／`max` と異なりデフォルトメソッド。
既定 `Unsupported`）、`argmax`／`argmin` は `torch.argmax`／`argmin`
相当で非微分演算（`Tensor<i32>` を返しテープにノードを追加しない。
`Var::argsort` と同じ扱い）。CPU（`backend-cpu::reduction::min`／
`argmax`／`argmin`）はネイティブ実装済み。CUDA は `min`（`reduce::
CudaReduce::run_min_all_f32`／`run_min_axis_f32`。`fminf`・単位元
`+INFINITY`）を実装済みだが `argmax`／`argmin` は GPU カーネル未実装
（明示 `Unsupported`。`CudaBackendOps::argmax`／`argmin` が driver 非
接触で即座に返す）。**Metal は #1951 で `argmax`／`argmin` のカーネル
を実装済み**。`min` は引き続き明示 `Unsupported`。いずれも `Unsupported`
の場合は `Var::min`／`argmax`／`argmin` がホスト参照実装
（`fandhe_ai_autodiff::eval::min`／`argmax`／`argmin`）へフォールバック
するため forward は全バックエンドで動作する。`min` の VJP（`Op::Min`）は
`Op::Max` と共有するヘルパー`grad::extremum_first_match_vjp`（forward 記録
値と `==` 一致する最初の位置へ勾配を伝播する先勝ち決定的方式。旧 `max_vjp`
を改称し `max_vjp` 自体は既存呼び出し元を壊さない薄いラッパーとして維持）を
使う——#1718（amax／amin 勾配分配方式の確定）が均等分配へ変更する場合は
このヘルパー 1 箇所の差し替えで `Max`／`Min` 両方へ反映される。facade 新規
公開面なし（既存の `Var` 再エクスポート経由）。**2026-09-18 M4 Max 実測済み
（#1951）: Metal の `argmax`／`argmin` テスト 5/5 pass・添字完全一致**。

## 追補（イシュー #1731）

`Var::cumsum`／`cumprod`（`torch.cumsum`／`torch.cumprod` 相当）を実装済み化した。スナップショット本体（対象 HEAD `097bff19`）は不変のまま、以下を追記する。

- `tensor-core::BackendOps::cumsum`／`cumprod`（既定 `Unsupported`）・`autodiff::Op::Cumsum`／`Op::Cumprod`・CPU 参照実装（`backend-cpu::scan`）・ホストフォールバック（`eval::cumsum_along`／`cumprod_along`）まで実装済み。
- forward は lane（縮約軸以外の全軸の組）ごとに `f64` アキュムレータを保持する逐次スキャン契約（`.claude/rules/coding-rust.md` の f64 アキュムレータ方針を forward の scan へ拡張）。VJP はホスト側のみ（`grad.rs::cumsum_vjp_along`／`cumprod_vjp_along`）で、`cumprod` は除算を用いない厳密形（排他的 prefix 積 `L` と後ろ向き Horner 型再帰 `S` の積）のため零要素を含む入力でも成り立つ。
- CUDA／Metal 専用カーネルは本イシューのスコープ外（既定 `Unsupported` フォールバックのまま）で後続イシューへ引き継ぐ。
- facade 新規公開面なし（既存 `Var` 再エクスポート経由でそのまま到達可能。`docs/compat-api-scope.md` §1.3）。

## 追補（イシュー #1718）

`amax`／`amin` 勾配分配方式（先勝ち決定的 対 均等分配）の設計判断を確定した。上記 #1719／#1720 追補が「#1718 が均等分配へ確定した場合はヘルパー 1 箇所の差し替えで反映される」と記していた前提は**採用しない**ことが確定した——`Var::max`／`min`／`max_dims`（`max(dim)`／`min(dim)` 族の意味論）は crates.io 公開全版で出荷済みの先勝ち決定的挙動を**維持**し、`grad::extremum_first_match_vjp` は差し替えない。PyTorch `torch.amax`／`amin` 相当の均等分配は、実装する場合は別 `Op`（`Op::Amax`／`Op::Amin`）・別 VJP ヘルパーとして独立に追加する方針とする（未実装・後続 issue 提案のまま。本イシューはコード変更を伴わない設計判断の確定のみ）。詳細・根拠は `docs/autodiff-amax-grad-distribution-decision.md` を参照。

## 追補（イシュー #1757）

`interpolate`（`torch.nn.functional.interpolate`／`tf.image.resize`
相当。nearest モードのみ）を実装済み化。

- `tensor-core::InterpolateMode`（`#[non_exhaustive]`。現状 `Nearest`
  のみ）・`BackendOps::interpolate`（既定 `Unsupported`。非破壊拡張）・
  `ops_shape::interpolate_out_shape`（shape 検査。空間軸＝末尾
  `size.len()` 軸・先頭の残り軸は素通し）を追加。
- `autodiff::Op::Interpolate`（非融合・常実体化）・`eval::
  interpolate_nearest`（ホスト参照実装）・`Var::interpolate`（`pub
  fn`）まで実装済み。添字式は `src = (dst * in_size) / out_size`
  （整数除算＝床。float を使わないため forward は 3 バックエンド間で
  構造的に bit 完全一致）。PyTorch `mode='nearest'` は `floor(dst *
  (in/out))` を `f32` で計算するため極端な形状で 1 要素ずれうる差異が
  ある（`nearest-exact` は対象外・別演算として扱う）。
- VJP は各出力要素の勾配を対応する単一入力要素へ加算する scatter_add
  型（`grad::nearest_src_index_map` が forward と同じ添字式
  〈`eval::nearest_src_coord`〉を共有する単一情報源・`scatter_with_
  fallback` へ委譲）。
- CPU／CUDA／Metal 3 バックエンドとも専用カーネル実装済み（算術を
  含まない純粋なコピー演算のため bit 完全一致契約）。CUDA／Metal
  実機（DGX Spark GB10／Apple Silicon）での parity テストは未実測の
  まま Mac／GB10 セッションへ申し送り。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
- facade は `InterpolateMode` の新規 `pub use`（`Var::interpolate` の
  `mode` 引数型のため。`Var::interpolate` 自体は既存 `Var` 再
  エクスポート経由）。
- 対象外（`docs/compat-api-scope.md` §1 の Tier 列挙・実装計画
  「スコープ外」節）: `scale_factor` 引数・`nearest-exact`・
  `align_corners`・bilinear（後続 #1762）・`reflect` 系・VJP 専用 pull
  型 GPU カーネル（現状は既存 scatter_add の汎用カーネルを再利用）。

## 追補（イシュー #1762）

`interpolate`（bilinear モード）を実装済み化した（`Nearest` は #1757 で
実装済み）。

- `InterpolateMode::Bilinear { align_corners: bool }`（`#[non_exhaustive]`
  variant 追加。公開 API 非破壊）。空間軸は**ちょうど 2 軸**
  （`size.len() == 2`。末尾 2 軸 = `(H, W)`）限定——`ops_shape::
  interpolate_out_shape_for_mode`（新規）が rank 違反を
  `ShapeError::RankMismatch` で fail-closed に拒否する（`Nearest` は
  従来どおり `interpolate_out_shape` のまま）。
- 座標・重みの計算は新設モジュール `tensor-core::interpolate`
  （`bilinear_scale`／`bilinear_src_coord`／`bilinear_blend`）を
  単一情報源とし、`autodiff::eval::interpolate_bilinear`（forward
  ホスト参照実装）・`backend-cpu::interpolate::interpolate_bilinear`
  （CPU ネイティブ）・`backend-metal::interpolate_model::
  interpolate_bilinear_model`（Metal ホスト逐語モデル）がいずれも
  この関数を直接呼ぶ（`Nearest` の「クレートごとに添字式を独立実装」
  方式とは異なる設計——bilinear は算術を含み乖離の実害が大きいため）。
- 座標式は PyTorch `F.interpolate(mode='bilinear', align_corners=…)`
  相当（`align_corners=false`: half-pixel 変換 `src=(dst+0.5)*scale
  -0.5`〈負値は 0 へクランプ〉・`align_corners=true`:
  `src=dst*scale`）。ブレンドは `fma` を用いる固定式順序
  （`lerp(lerp(v00,v01,l1x), lerp(v10,v11,l1x), l1y)`）で 3 バックエンド
  間の丸えを可能な限り揃えるが、**受入契約は REQ-2 統一複合判定**
  （`assert_parity`）であり `Nearest` のような bit 完全一致は前提と
  しない（NVRTC の `fmad` 既定契約により GPU 側が Rust ホスト参照
  実装と丸めが完全一致する保証がないため。ただし CPU ネイティブ ⟷
  ホスト参照・Metal 逐語モデル ⟷ CPU は同一 Rust 関数呼び出しのため
  実際には bit 完全一致し、テストもそれを検証する）。
- VJP は 4 近傍（`(y0,x0)`／`(y0,x1)`／`(y1,x0)`／`(y1,x1)`）への
  重み付き scatter_add（`grad::bilinear_src_index_and_weight_map`が
  forward と同じ座標式を共有する単一情報源。`ScatterReduce::Add`
  の決定的集約契約〈出力位置 major・コーナー minor の固定順序逐次和〉
  に従う。重複コーナー〈境界・`in_size==1`〉はそのまま複数回加算
  され、forward の重みの和が 1 のまま保たれることと対応する）。
- CPU／CUDA／Metal 3 バックエンドとも専用カーネル実装済み。CUDA／
  Metal 実機（DGX Spark GB10／Apple Silicon）での parity 実測は
  未実施のまま Mac／GB10 セッションへ申し送り。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
- facade 新規公開面なし（`InterpolateMode` 自体の再エクスポートは
  #1757 で完了済み。`Bilinear` variant 追加のみで新規アイテムは
  発生しない）。
- 対象外（引き続き）: `scale_factor`／`recompute_scale_factor` 引数・
  `antialias`・`linear`（1 次元）／`trilinear`（3 次元）／`bicubic`・
  `nearest-exact`・VJP 専用 pull 型 GPU カーネル（既存 scatter_add
  汎用カーネルを再利用したまま。CUDA scatter_add の O(out×index)
  コストは #1834 が既知として記録済み）。

## 追補（イシュー #2152）

上記「対象外」に列挙していた `linear`／`trilinear`／`bicubic`／
`nearest-exact`（`InterpolateMode` の残り 5 variant のうち
`NearestExact`／`Area`／`Linear`／`Trilinear`／`Bicubic`）と
`scale_factor` を実装済み化した。イシュータイトルの「6 モード」は
「PyTorch の `mode` 7 種のうち未実装だった 5 種＋`scale_factor`」の
意で、実在しない 6 番目のモードは追加していない（詳細な解釈・設計
判断は `docs/autodiff-interpolate-modes-decision.md` を正とする）。

- `InterpolateMode` に 5 variant を追加（`#[non_exhaustive]` のため
  公開 API 非破壊）: `NearestExact`（`Nearest` と同型の bit 完全一致
  純コピー演算・半ピクセルオフセット添字）・`Area`（adaptive average
  pooling と同型・空間軸は任意 `1..=rank`）・`Linear { align_corners
  }`（1 軸限定）・`Trilinear { align_corners }`（3 軸限定）・
  `Bicubic { align_corners }`（2 軸限定・16 tap）。rank 検査は
  `ops_shape::interpolate_out_shape_for_mode` に集約（`Bilinear` と
  同型の `ShapeError::RankMismatch` fail-closed 拒否）。
- 座標・重み・ブレンドの単一情報源を `tensor-core::interpolate`
  （`nearest_exact_src_coord`・`linear_blend`・`trilinear_blend`・
  `bicubic_src_taps`／`bicubic_blend`）へ追加し、`autodiff::eval::
  interpolate_*`（ホスト参照）・`backend-cpu::interpolate::
  interpolate_*`（CPU ネイティブ）がいずれも同じ関数を同じ順序で
  呼ぶ（`Bilinear` と同型の設計。`crates/facade/tests/
  interpolate_backend_parity.rs` が bit 完全一致を検証済み）。
  `Bicubic` の `align_corners=false` は PyTorch `area_pixel_compute_
  source_index(..., cubic=true)` と同じく `src<0` をクランプしない
  （`UpSample.h` 実測で確認済み。`bilinear_src_coord` の `max(0.0)`
  クランプとは異なる契約）。
- VJP は `Bilinear` と同型の固定 K タップ scatter_add
  （`NearestExact`=1・`Linear`=2・`Trilinear`=8・`Bicubic`=16。
  `grad::interpolate_fixed_tap_scatter_vjp` に共通化）。`Area` のみ
  出力位置あたりの tap 数が可変なため、`Op::AdaptiveAvgPool2d` の
  VJP と同型の「`f64` アキュムレータを持つ稠密配列への直接加算」
  方式（`grad::interpolate_area_vjp`）を採用する（scatter_with_
  fallback を経由しないため backend 側 GPU scatter は使わないが、
  `adaptive_avg_pool2d_vjp` も同じ設計であり本クレート内の既存
  先例に沿う妥当な簡略化）。
- `scale_factor` は `Var` の新規メソッドとしてではなく、`tensor-core`
  の純関数 `interpolate_size_from_scale_factor(spatial_in, scale_
  factor) -> Result<Vec<usize>, ScaleFactorError>` として実装した
  （`tensor-core` は内部クレートのため facade からは再エクスポート
  されず、facade 公開面の拡張にはならない——`docs/compat-api-
  scope.md` §0）。導出した `size` を既存の `Var::interpolate(&size,
  mode)` へそのまま渡す設計で、`recompute_scale_factor=True` と同じ
  座標系になる（既定の `1/scale_factor` を直接座標へ使う経路とは
  非整数倍で結果が異なりうる——対象外として明記）。
- 対象外（引き続き）: GPU 専用カーネル（CUDA／Metal は本 5 モードも
  `Unsupported` によるホストフォールバックのまま。実機 parity は
  Mac／GB10 セッションへ申し送り。`docs/perf/logs/
  interpolate-modes-2152/README.md`）・`antialias`・
  `recompute_scale_factor=False`（既定）相当の座標系・`Var` への
  `interpolate_scale_factor` 等の新規メソッド・facade 新規公開面・
  TF 固有の `lanczos3/5`／`gaussian`／`mitchellcubic`。

## 追補（イシュー #1722）

AMP（自動混合精度。§2.12 の上記行「なし（`optim.rs` doc に「損失スケーリング（AMP）は現時点で未実装」と明記）」）を実装済み化した。スナップショット本体（対象 HEAD `097bff19`）は不変のまま、以下を追記する。

- `fandhe_ai_autodiff::nn::optim::amp`（#1721 で実装済み。`GradScaler`／`GradScalerConfig`／`UnscaleResult`／`scale_loss`／`scale_grads`／`unscale_grads`／`has_non_finite`）を `fandhe_ai::optim` から素の再エクスポート（案 A。`docs/facade-optimizer-promotion-decision.md` §4）で公開した。`crates/facade/src/optim.rs` の適用順序契約 doc を「AMP を使わない場合」（既存の `backward → clip → optimizer step`。無変更）と「AMP を使う場合」（`scale_loss → backward → unscale＋非有限検出 → 非有限なら clip・optimizer step を両方スキップ → clip → optimizer step → 必ず `GradScaler::update`）の 2 節へ更新した。
- 新規 `Op`／`BackendOps` メソッド／VJP は追加していない（`scale_loss` は既存 `Var::mul` の合成のみ）。
- 対象外事項の明記: (a) 真の混合精度（f16 forward・f32 master weight）は `docs/backend-dtype-dispatch-design.md` §8 のとおり対象外。(b) デバイス常駐更新経路（`DeviceParamStore`／`Tape::step_device_param_store`）には unscale／非有限検出が結線されておらず、AMP はホスト `Tensor<f32>` 勾配（`Gradients::get`／`SequentialVars::trainable_grads`／`Tape::param_grads_to_host` 経由）にのみ適用できる。
- facade のみ import する統合テスト（`crates/facade/tests/optim_amp_train_loop.rs`）で、収束・1 step の勾配 bit 完全一致（scale_loss→backward→unscale と非スケール backward の勾配が `f32::to_bits()` で一致すること。CPU バックエンド）・非有限勾配時の skip／backoff を固定した。

## 追補（イシュー #2181）

上記「追補（イシュー #1722）」の対象外事項 (b)（デバイス常駐更新経路への
unscale／非有限検出の未結線）を解消した。スナップショット本体は不変の
まま、以下を追記する。

- `fandhe_ai_autodiff::optim::device_store::amp`（新規子モジュール）に
  `DeviceParamStore::step_amp`／`step_adam_amp`／`step_adamw_amp`（SGD・
  Adam・AdamW の 3 optimizer 限定）を実装し、facade `Tape::
  step_device_param_store_amp`／`_adam_amp`／`_adamw_amp` の薄い委譲で
  公開した（RmsProp／Adagrad／LAMB は対象外のまま）。
- 実装は既存 `step`／`step_adam`／`step_adamw`（更新フェーズ・CUDA Graph
  capture・`poisoned` 遷移を含む）を 1 バイトも変更せず、`Tape::
  param_grads_to_host`（#1479）でスケール済み勾配をホストへ実体化して
  unscale・非有限検出した結果を合成 `Gradients`（`pub(crate)`
  コンストラクタ）として既存メソッドへそのまま渡す方式を取った。新規
  `BackendOps`／`MemoryOps` trait メソッドは追加していない（CUDA／Metal
  はホスト計算フォールバックで到達する。デバイス側 unscale カーネルは
  後続候補として記録するのみ）。
- skip 時（非有限検出）は `step`／`step_adam`／`step_adamw` を一切呼ばず
  （カーネル起動 0 回）、`abandon_pending_forward` で forward 登録のみを
  消費する。`step_count`／`sgd_used`／`velocity`／`adam_state` は skip
  では一切進めない（Adam の bias correction が `t` に依存するため）。
- 単体テスト（`crates/autodiff/src/optim/device_store.rs::tests`）で
  非 skip 経路のホスト参照 bit 完全一致・skip 時のパラメータ不変・
  pending 消費・skip 後の次回 backward の鮮度判定を固定した。facade
  統合テスト（`crates/facade/tests/device_param_store_amp_train.rs`）で
  `scale == 1.0` 固定時の非 AMP 経路との per-step bit 完全一致（SGD／
  Adam／AdamW）・overflow による skip／backoff を固定した。
- fit（`compat::Sequential::fit`）への `use_amp` 追加・デバイス側 unscale
  カーネルの実装は本イシューのスコープ外のまま（`docs/device-resident-
  update-design.md` 追補「後続候補」参照）。

## 追補（イシュー #1740）

上記「追補（イシュー #1731）」で「本イシューのスコープ外」としていた CUDA／Metal 専用カーネルを実装済み化した。スナップショット本体（対象 HEAD `097bff19`）は不変のまま、以下を追記する。

- CUDA（`backend-cuda::scan::CudaScan`。`kernels_scan.rs` の NVRTC カーネル `cumsum_f32`／`cumprod_f32`）・Metal（`backend-metal::scan::MetalScan`。`shaders/scan.metal` の `cumsum_f32`／`cumprod_f32`）とも `CudaBackendOps::cumsum`／`cumprod`・`MetalBackendOps::cumsum`／`cumprod` を実装済み（`Unsupported` フォールバックだった経路を置換）。
- 数値契約は #1731 の forward 契約（lane ごとの逐次スキャン・`f64` 相当アキュムレータ）を維持したまま GPU 側へ拡張: CUDA は `double` ネイティブ、Metal は MSL が `double` 非対応のため `crate::soft_f64` と同型の binary64 逐次加算・乗算を 64bit 整数でソフトウェアエミュレーションし、いずれも CPU 参照実装（`backend-cpu::scan`）と **bit 完全一致**する（NaN のみ payload がハードウェア依存のためクラス一致）。
- サイズ上限とエラー写像（PR #1849 codex-review／Cursor Bugbot 指摘の是正）: (1) 要素数積が `usize` オーバーフローする形状は CUDA／Metal とも `run_scan` 冒頭の検査（`checked_shape_numel`／`gather_scatter_model::checked_numel`）で `BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)` として**拒否**し、ホストフォールバックには入らない。(2) カーネル引数の上限超過は両バックエンドとも**バックエンド固有上限として `BackendError::Unsupported` へ写像**し、`Var::cumsum`／`cumprod` のホストフォールバック（`eval::cumsum_along`／`cumprod_along`）へ委譲する——CUDA は `lanes = outer * inner`／`axis_len`／`inner`／`numel` が `int` 引数の範囲（`i32::MAX`）を超えると `CudaError::ScanSizeLimitExceeded`（`ops.rs::map_scan_error` がこの variant のみ `Unsupported` へ）、Metal は `lanes`／`axis_len`／`inner` が `uint` 引数の範囲（`u32::MAX`）を超えると `scan_model::plan_scan` が `dispatch_sync` 前に `ScanPrepareError::SizeLimitExceeded` を返し `ops.rs::map_scan_prepare_error` が `Unsupported` へ写像する（Metal `sort`／`unique` の事前検査と同型。Linux 実行可能な単体テスト付き）。(3) 内部契約違反（CUDA `InvalidScanShape` → `ShapeMismatch(ElementCountOverflow)`・Metal `scan.rs` 内の二重検査失敗 → `KernelLaunchFailed`）・driver／起動失敗はフォールバックで覆い隠さない（`.claude/rules/security.md` A08）。
- facade 新規公開面なし（#1731 と同じく既存 `Var` 再エクスポート経由でそのまま到達可能）。
- CUDA／Metal 実機（DGX Spark GB10・Apple Silicon）での parity 実測は本エージェント実行環境に到達不能のため未実施のまま GB10／Mac セッションへ申し送る（Linux 実行可能なソース証跡テスト・環境適応スモーク・型検査〈`cargo check --target aarch64-apple-darwin`〉は完了済み）。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`crates/backend-cuda/tests/scan_parity.rs`（クレートレベル）が
  pass。facade レベルの `scan_ops_backend_parity.rs` は本セッションで
  `cuda_` 接頭辞テストが 0 件のため未検証のまま。
  `docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #1627 の追補（int8 量子化の段階 0 設計判断）

スナップショット本体（対象 HEAD `097bff19`）の 354 行目「量子化（int8 等）」行（`なし・量子化 dtype・演算対応・難度 XL`）は不変のまま、以下を追記する。

- 正本 spec の除外事項「分散学習・量子化の網羅対応」（Won't・条件付き〈量子化 GEMM〉）は「spec 側で REQ として承認されるまで実装リポは量子化カーネルを起票・実装しない」と定めており、この判断は変わっていない（`docs/spec/archive/04-requirements.pre-behavior.md:356-364`）。
- 本イシューでは `Op`／`BackendOps`／`Var`／facade のコード実装を行わず、格上げ条件（a〜e）の充足状況の棚卸しと再開条件を `docs/backend-int8-quantization-decision.md` として記録した（#1628・#1652・#1775 と同型の段階 0）。格上げ条件のうち (a)（REQ-2 複合判定の改定）は実質充足と読めるが、(b)〜(e)（実機 MMA プローブ・Transformer 複合 WL ベースライン・量子化専用許容基準・依存追加なし設計の実装確認）は未達のまま（同 doc §2.1）。
- issue 上の承認コメント（`unsafe asm!`〈SME〉・`BackendOps` trait 拡張・facade 公開面拡張の技術的許可）は実装着手前の技術的許可事項に限られ、spec 側の除外事項ゲート自体を解除する文言ではないと整理した（同 doc §0.1）。
- facade 新規公開面なし（コード変更を伴わないため）。実装着手は本追補のスコープ外のままである。#1627 は 2026-09-14 に PR #1836 で自動 close〈CLOSED〉されており、spec 承認まで凍結して #2991 で追跡する（#2995 項 4・2026-10-11）。

## #1741 追補

- `Var::sort`／`argsort`／`topk`（#1733 実装済み）の CUDA／Metal 専用カーネルを実装した（前段落「CUDA／Metal 専用カーネルは既定 `Unsupported`（ホストフォールバックで機能する）のまま #1741 へ引き継ぐ」の残対象を解消）。
- 両バックエンドとも 64bit 合成キー（`hi`：値を「NaN は最大・NaN 同士は同値・±0 は同値」へ正規化した `u32` totalOrder 風キー・`descending` のときのみ反転／`lo`：ライン内の元添字。`lo` を反転しないことで非安定ソートでも `key` 自体がライン内で一意になり、`docs/spec` の順序契約（同値タイブレークは `descending` に関わらず元添字昇順）が構造的に成立する）によるビットニックソート方式で実装した（CUDA: `crates/backend-cuda/src/{sort_model.rs,kernels_sort.rs,sort.rs}`。Metal: `crates/backend-metal/src/{sort_model.rs,shaders/sort.metal,sort.rs}`）。
- CPU 参照実装（`backend-cpu::sort_topk`）との bit 完全一致（`values`・`index` とも）を、実機なしで Linux 上検証できるホストモデル（`sort_model.rs::sort_lines_host_model` が実カーネルと同一アルゴリズムを意図的に複製）で網羅的に確認済み（12 形状 × `descending` × 複数 `out_len`）。
- `facade/tests/sort_topk_backend_parity.rs`（CPU vs NaiveOps の forward・backward parity。scatter ベース VJP を含め bit 完全一致確認済み）・`backend-cuda/tests/sort_topk_parity.rs`・`backend-metal/tests/{sort_topk_parity.rs,sort_topk_source_evidence.rs}` を追加した。CUDA・Metal 実機での `#[ignore]` テスト実行（形状網羅・非 contiguous 入力・`k` 網羅）は本エージェント実行環境に両実機への到達手段がないため未実施のまま GB10／Mac セッションへ申し送り。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
- facade 新規公開面なし（既存の `Var` 再エクスポート経由のまま）。`sorted=False` の topk・負 `dim`・`k` の `Var` 化は引き続き対象外。
## #1753 の追補（親 #1631）

`clip_grad_value`（PyTorch `torch.nn.utils.clip_grad_value_` 相当。各
勾配要素を独立に `[-clip_value, clip_value]` へクランプする value 方式
gradient clipping）を実装済み化した。`fandhe_ai_autodiff::nn::optim::
clip::clip_grad_value`（既存 `clip_grad_norm` と同型の純関数。
`Gradients`／`Var` に非依存）・facade 到達経路は `crates/facade/src/
optim.rs` への `pub use` 1 行追加（`fandhe_ai::optim::clip_grad_value`）
のみで、新規 `Op`／`BackendOps`／VJP は追加していない（勾配マテリアラ
イズ後のホスト側後処理のため）。

`clip_grad_norm`（global L2 norm 方式）と異なりテンソル間の相関を見ず
各要素を独立にクランプするためスケーリングを伴わず、範囲内の要素は
bit 同一のまま返る。非有限（NaN／±Inf）の `clip_value` および勾配要素
はいずれも `AutodiffError::InvalidArgument` で拒否する fail-closed 契約
（`f32::clamp` の NaN 境界 panic を避けるため `max`/`min` 合成で実装し、
クランプ前に全要素の有限性を検査して NaN/Inf の静かな正規化による
隠蔽を防ぐ）。3 バックエンド専用カーネルは対象外（ホスト
`Tensor<f32>` のみを操作するため）。

## 追補（イシュー #1604）

§2.7 の `nn.Embedding` 欠落記述（「なし（gather 系 Op が前提＋embedding
テーブル管理）」）はスナップショット不変のまま、`Var::embedding`
（`tape::Op::Embedding`）・`nn::Embedding`／`EmbeddingVars` を実装済み
化したことをここに追補する。forward は `BackendOps::gather`（dim=0）、
backward は `BackendOps::scatter`（`ScatterReduce::Add` の決定的集約
契約）へ委譲する合成のみで、`BackendOps` 自体は非拡張（#1776 で 3
バックエンドとも実装済みの gather／scatter カーネルをそのまま再利用）。
`padding_idx` は forward では特別扱いせず当該行の現在値をそのまま
返し（PyTorch 準拠）、backward のみ `Op::Embedding` の VJP が当該行を
明示ゼロへ上書きする。`Embedding::new` は `N(0, 1)` 初期化（`nn/
init.rs::normal_init`。Box–Muller・`Linear::new` と同じくグローバル
`manual_seed` 状態から独立）で `padding_idx` 行をゼロ初期化し、
`Embedding::from_parameters` は与えられた値をそのまま保持する
（safetensors ロード相当の入口）。**`Module` trait は実装しない**（id
入力〈`Tensor<i32>`〉が `Module::forward` の f32 `Var` 契約と不一致な
うえ、`compat::Sequential` の学習可能パラメータ収集が `as_linear`
フック限定のため、実装すると `Sequential` に積んだ `Embedding` が
黙って学習されない罠になる。`Module`／`Sequential` 統合は本 issue の
スコープ外として別 issue へ引き継ぐ）。facade 新規公開面なし（既存の
`Var`／`nn` 再エクスポート経由）。CUDA／Metal 実機での facade parity
テストは未実測のまま Mac／GB10 セッションへ申し送る。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## 追補（イシュー #1756）

`Var::pad`（`torch.nn.functional.pad(mode='constant')` 相当。定数
パディング）を実装済み化。`pads: &[(usize, usize)]` は先頭次元から
順に対応する（PyTorch `F.pad` の「末尾次元から逆順の平坦リスト」とは
意図的に異なる設計）。負パディング（クロップ）は非対応（`Var::narrow`
を使う）・`reflect`／`replicate` モードは対象外（本イシューのスコープ
外）。

- `BackendOps::pad`（既定 `Unsupported`。`Var::pad` は `Unsupported`
  のときのみホスト参照実装 `eval::pad` へフォールバック）・`Op::Pad`・
  CPU（`backend-cpu::constant_pad`）・CUDA（`backend-cuda::
  constant_pad`。NVRTC カーネル）・Metal（`backend-metal::
  constant_pad`。実行時コンパイルカーネル）の 3 バックエンド専用実装を
  本 issue で新規実装済み。
- VJP は新規カーネルを作らず、既存の `Tensor::narrow`（#1598 で確立した
  zero-copy view 基盤）を各軸へ連鎖適用してパディング領域を落とす
  （pad の forward ⟷ narrow の VJP・pad の VJP ⟷ narrow の forward
  という `Op::Concat`⟷`Op::Narrow` の双対性と同型の設計）。
- 出力は「入力要素のコピー」と「定数」のみで算術を含まないため、3
  バックエンド間は REQ-2 複合判定ではなく **bit 完全一致**（`value` が
  NaN の場合のみクラス一致）。
- facade 新規公開面なし（既存 `Var` 再エクスポート経由。`compat-api-
  scope.md` §5 の範囲拡張手続きは #1598／#1637／#1733 と同じ理由で
  再適用不要と判断）。
- CUDA／Metal 実機（GB10／M4 Max）での parity テストは、本実装
  エージェントの実行環境に実機への到達手段がないため未実測のまま
  Mac／GB10 セッションへ申し送る（`crates/backend-cuda/tests/
  constant_pad_parity.rs`・`crates/backend-metal/tests/
  constant_pad_parity.rs` の `#[ignore]` テストを参照）。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #1633 の追補（sparse／complex テンソルの非対応を明文化）

§2.1「テンソル生成」・§2.12「dtype」に上記 2 行（sparse・complex）を追加した。決定記録は `docs/tensor-core-sparse-complex-decision.md`（#1633）。

- 段階 0（現時点非対応の明文化）。`Op`／`BackendOps`／`Var`／facade のコード実装・依存追加は行わない。
- spec REQ-9 の「引き続き対象外」判断（`docs/spec/archive/04-requirements.pre-behavior.md:233,432`）と整合しており、spec への新規提案は不要（同 doc §3）。
- ONNX complex dtype（`COMPLEX64`/`COMPLEX128`）は `GraphError::UnknownDataType` で fail-closed 拒否される一方、`GraphProto.sparse_initializer`（未宣言フィールド）は prost の仕様どおり無言でスキップされる非対称な挙動を事実として記録した（同 doc §2・§9(a)。是正は本イシューのスコープ外で、ユーザー承認を得たうえで別イシューへ引き継ぐ）。
- facade 新規公開面なし。

## 追補（イシュー #1639）

§2.7 の `nn.MultiheadAttention` 行（268 行目）・§9 相当欄
（374〜386 行目）のスナップショット本文は不変のまま、親 #1605 の
sub-issue (a)（scaled dot product attention 関数）が実装済みになった。

- `Var::scaled_dot_product_attention`（`crates/autodiff/src/
  attention.rs`。`query`／`key`／`value`／`attn_mask`／`is_causal`／
  `scale` を受け取る関連関数）を追加した。`QK^T`（バッチ行列積）→
  scale → （任意の）causal／padding mask → softmax → `V` との
  バッチ行列積、という計算を既存の `Var::matmul`（rank≥2。#1715）・
  `transpose`（zero-copy view）・`mul`（`nn::optim::amp::scale_loss`
  と同じスカラー Leaf パターン）・`masked_fill`（#1637）・`softmax`
  （#1594）への分解のみで実装し、新規 `Op`／`BackendOps` メソッド／
  カーネルは追加していない（`crate::einsum` と同型の設計方針）。
- VJP は各構成演算の既存 VJP 合成として自動的に成立する
  （`grad.rs` へ専用 VJP を追加していない）。
- causal マスクは PyTorch 参照実装（`torch.ones(L, S).tril(diagonal=0)`
  の否定）と同一規約（top-left aligned。`j <= i` のみ attend 許可・
  `L != S` の非正方形状も対応）。`attn_mask`（`true` = attend。
  PyTorch bool mask 規約）と `is_causal` は同時指定不可
  （`AutodiffError::InvalidArgument`）。
- 全 masked 行（softmax がバックエンド依存の不定値を生みうる）・
  非有限／非正の `scale`（既定値 `1/sqrt(E)` 含む）・`E == 0` かつ
  `scale == None` はいずれも演算グラフへ記録する前に型付きエラーで
  拒否する（fail-closed）。`E`／`S` 不一致・バッチ broadcast 不能・
  クロステープは内部で呼ぶ `matmul`／`transpose` の既存検査へ委譲する。
  `L == 0`／`S == 0`／`Ev == 0` は panic せず既存演算の 0 サイズ契約
  （`gemm_batched`／`softmax`）へ委ねる。
- facade（`crates/facade/src/lib.rs`）への新規 `pub use`／`pub fn` は
  追加していない。既存の `pub use fandhe_ai_autodiff::Var` 再エクス
  ポート経由でそのまま到達可能になる。
- テストは `crates/autodiff/src/attention.rs`（`#[cfg(test)]`。causal
  マスク生成・全 masked 行検出・`scale` 検証の単体テスト）・
  `crates/autodiff/tests/attention.rs`（ブルートフォース `f64` 参照
  実装との forward 突合〈rank 2／rank 4／バッチ broadcast／causal／
  明示 mask〉・手動合成との forward bit 完全一致・中央差分による
  backward 突合〈mask なし／causal／明示 mask／self-attention〉・
  拒否系〈rank・shape・mask 同時指定・全 masked 行・scale・テープ
  不一致〉・0 サイズ・大入力での有限値確認）・`crates/facade/tests/
  attention_backend_parity.rs`（CPU vs NaiveOps の REQ-2 複合判定・
  facade 到達確認・`#[ignore]` の Metal／CUDA 実機比較）に追加した。
  CUDA（DGX Spark GB10）・Metal（Apple Silicon）実機での facade
  parity テストは、本実装エージェントの実行環境に実機への到達手段が
  ないため未実測のまま Mac／GB10 セッションへ申し送る。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（forward pass・backward は
  Metal tape 上の loss 縮約 `Var::sum` が `MetalBackendOps::sum` 未実装の
  `Unsupported` を返すため判定不能＝FAIL 記録〈`metal_sdpa_backward_dq_matches_cpu`〉。
  演算自体の不一致は未観測。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md` §3.1）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （forward pass〈`cuda_sdpa_forward_matches_cpu`〉・backward は CUDA
  reduction カーネル〈`kernels_reduce.rs`〉が GB10 の NVRTC で
  `identifier "INFINITY" is undefined` のコンパイルエラーとなり
  `Var::sum` が失敗するため判定不能＝FAIL 記録〈`cuda_sdpa_backward_dq_
  matches_cpu`〉。演算自体の不一致は未観測。
  `docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
- 対象外（既存 issue で追跡可能）: `dropout_p`（SDPA への結線は対象外。
  `Var::dropout` 自体は #1603 で実装済み）・`enable_gqa`・attention weights の返却・f16／bf16 経路
  （#1626）・CUDA／Metal 専用の融合 attention カーネル（性能最適化。
  `docs/kernel-fusion.md` の方針と整合）・`MultiheadAttention` Module
  自体（in/out projection・head 分割。親 #1605 の sub-issue (b)・
  #1640）。
## #1640 の追補（`nn::MultiheadAttention` Module）

§2.7 の `nn.MultiheadAttention`／`layers.MultiHeadAttention` 行はスナップショット（対象 HEAD `097bff19`）として不変のまま、以下を実装済みとして追記する（親 #1605 sub-issue (b)）。

- `nn::MultiheadAttention`（パラメータ本体。q/k/v/out の 4 `nn::Linear`）・`nn::MultiheadAttentionVars`（テープ登録済み。`forward(query, key, value, attn_mask, is_causal)`）を追加した（`crates/autodiff/src/nn/attention.rs`）。新規 `Op`／`BackendOps` メソッドは一切追加せず、既存の `Var::matmul`（rank≥3 バッチ。#1715）・`transpose`（zero-copy view）・`mul`（scale）・`masked_fill`（#1637）・`softmax`（#1594）と `nn::Linear`（4 層）の合成のみで実装した——分解先の演算はいずれも CPU／CUDA／Metal 全てに実装済みのため、「対応する Op／`BackendOps`／VJP を追加する」という受入要件は合成によって自動的に充足される（`crate::einsum`・#1639 と同型の論法）。
- 前提 sub-issue #1639（`Var::scaled_dot_product_attention`）は本 issue の着手時点で未マージ（PR #1845 OPEN）だったため、attention 本体（scale・causal／`attn_mask`・softmax）は private ヘルパー `sdpa_compose` として #1639（PR #1845）と数式・mask 極性（`true`=attend。PyTorch bool mask 規約）・causal 規約（top-left aligned `j<=i`。非正方対応）を完全に一致させて複製した。#1639 マージ後、`sdpa_compose` は `Var::scaled_dot_product_attention` 呼び出しへ置き換える対象として残る（別 PR）。
- 入出力契約は rank-3・batch_first 固定（`query: [B,L,E]`・`key`/`value: [B,S,E]` → `[B,L,E]`）。unbatched 入力・`batch_first=false`・`kdim`/`vdim`・`key_padding_mask` 引数・`dropout_p`（MHA への結線は対象外。`Var::dropout` 自体は #1603 で実装済み）・`need_weights`／attention weights 返却・`add_bias_kv`／`add_zero_attn`・packed `in_proj_weight`（#1616）は対象外のまま。
- `Module` trait は実装した（`forward` は self-attention `q=k=v=input`・mask なし・非 causal として定義）。`compat::Sequential` 用の `as_linear`／`as_relu` フックはいずれも trait 既定のままオーバーライドしない（Embedding〈#1604〉と異なり `Module::forward` 自体は実装するが、学習可能パラメータの自動収集対象には含めない）。
- facade 新規公開面なし（既存 `Var`／`nn` 再エクスポート経由。`compat-api-scope.md` §5 の範囲拡張手続きは Tier 1 列挙済み機能につき再適用不要）。
- CUDA／Metal 実機（GB10／M4 Max）での facade parity テストは、本実装エージェントの実行環境に実機への到達手段がないため未実測のまま Mac／GB10 セッションへ申し送る（`crates/facade/tests/mha_backend_parity.rs` の `#[ignore]` テストを参照）。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #2163 の追補（`nn::MultiheadAttention` のオプション: batch_first・kdim/vdim・key_padding_mask）

「#1640 の追補」節の対象外列挙（「unbatched 入力・`batch_first=false`・`kdim`/`vdim`・`key_padding_mask` 引数・…は対象外のまま」）のうち、`batch_first=false`・`kdim`/`vdim`・`key_padding_mask` の 3 項目をイシュー #2163（親 #2131）で実装した。残る対象外（unbatched 入力・`dropout_p`・`need_weights`／attention weights 返却・`add_bias_kv`／`add_zero_attn`・packed `in_proj_weight`）は不変。

- `nn::MultiheadAttentionConfig`（構築時オプション。`with_bias`／`with_batch_first`／`with_kdim`／`with_vdim`）・`MultiheadAttention::from_config`／`from_parameters_with_config`・`MultiheadAttentionVars::new_with_config`／`forward_with_key_padding_mask`（呼び出し時オプション）を追加した（`crates/autodiff/src/nn/attention.rs`）。新規 `Op`／`BackendOps`／カーネルは追加せず、既存 `Var` 演算（`transpose`／`reshape`／`matmul`／`masked_fill`／`softmax`）の合成のみで実装した。
- `MultiheadAttention::new`（シグネチャ不変）は内部で `from_config`（`kdim=vdim=embed_dim`・`batch_first=true` 固定の config）へ委譲し、初期値は変更前と bit 同一（単体テスト `new_matches_from_config_bit_identical`）。`MultiheadAttentionVars::forward`（シグネチャ不変）も `forward_with_key_padding_mask(.., key_padding_mask=None, ..)` へ委譲し、`batch_first=true`（既定）の経路はテープに積むノード列が変更前と bit 同一。
- `key_padding_mask: Tensor<bool> [B, S]` の極性は本モジュールの `attn_mask` と同じ `true` = attend（`sdpa_compose` の既存規約を踏襲。PyTorch `nn.MultiheadAttention` の `key_padding_mask`〈`True` = 無視〉とは逆）。PyTorch 互換の極性反転フラグは追加しない（Issue の明示スコープ外）。
- 未対応経路の fail-closed 化: `multihead_attention_forward_low_precision`（#2071）・`MultiheadAttentionVars::forward_with_cache`（#2084。cache 更新前に拒否し原子性を保つ）・`TransformerEncoderLayer::from_parameters`／`TransformerEncoderLayerVars::new`（#2068）は、非既定 config（`batch_first=false` または `kdim`/`vdim != embed_dim`）を渡すと `InvalidArgument` で拒否する（無言で batch-first 解釈しない）。
- facade 公開（#2530 で公開済み。以下は #2163 時点の保留記述）: `MultiheadAttentionConfig` の facade 再エクスポート・`compat::Sequential` のオプション付き構築メソッド（例: `add_multihead_attention_with_config`）はいずれも未承認のため保留していた（`crates/facade/src/lib.rs` の `MhaOptionsHoldDoctestGuard`・`crates/facade/tests/api_surface.rs` の否定ガードで固定）。承認事項の詳細は `docs/autodiff-mha-options-decision.md` を参照。
- CUDA（DGX Spark GB10）／Metal 実機での `#[ignore]` parity（`crates/facade/tests/mha_options_backend_parity.rs`）は本実装エージェントの実行環境に実機への到達手段がないため未実測のまま Mac／GB10 セッションへ申し送る（`docs/perf/logs/mha-options-2163/README.md`）。

## #1739 の追補（`HuberLoss`／`SmoothL1Loss`）

§2.8 の `HuberLoss`/`SmoothL1Loss` 行はスナップショット（対象 HEAD `097bff19`）として不変のまま、以下を実装済みとして追記する。

- `Var::huber_loss(target, delta, reduction)`（PyTorch `nn.HuberLoss(delta)` 相当）・`Var::smooth_l1_loss(target, beta, reduction)`（`nn.SmoothL1Loss(beta)` 相当。`beta = 1.0` のとき `huber_loss(delta=1.0)` と一致）を追加した（共通実装 `Var::huber_loss_impl`。`crates/autodiff/src/var.rs`）。`nn::loss::HuberLoss`／`SmoothL1Loss`（`crates/autodiff/src/nn/loss.rs`）は `MseLoss`／`CrossEntropyLoss` と同型の薄いラッパー。
- 新設 `Op::HuberLoss`（`tape.rs`）・`BackendOps::huber_loss`／`huber_loss_backward`（`tensor-core::backend_ops.rs`。既定 `Unsupported`）・`HuberKind`（`{Huber, SmoothL1}`。`#[non_exhaustive]`）を追加し、CPU（`backend-cpu::huber`）・CUDA（`backend-cuda::huber`／`kernels_huber`。forward 2 段 reduction・backward 1 段。`kernels_mse.rs` と同型構成）・Metal（`backend-metal::huber`／`shaders/huber.metal`。`ctx.encode` + `DispatchFailureCell` 方式を新規実装時点から採用）の 3 バックエンドすべてに専用融合カーネルを実装した（`MseLoss` と同型の「解析形の専用ノードであり融合 IR〈`run_fused`〉を経由しない」設計）。
- VJP は `dPred = scale·grad_elem(pred−target)`・`dTarget = −dPred`（`grad::huber_loss_vjp`。`BackendOps::huber_loss_backward` が `Unsupported` を返したときのみホスト参照実装へフォールバック）。`sign(d)` は 3 バックエンドとも `copysign`（Rust `f32::copysign`・CUDA `copysignf`・MSL `copysign`）で統一。
- `delta`／`beta` はホスト側（`Var::huber_loss_impl`）で有限かつ `> 0` を検証し、違反は `AutodiffError::InvalidArgument`（PyTorch の `beta = 0`〈`nn.L1Loss` 相当への退化〉は本実装の対象外）。
- facade 到達経路は既存 `Var` 再エクスポート経由（`compat-api-scope.md` §5 の範囲拡張手続きは Tier 1 列挙済み機能につき再適用不要）・新規 `pub use`／`pub fn` は facade へ追加していない。
- `reduction='none'`（要素別損失出力）は対象外のまま。
- CUDA（DGX Spark GB10）・Metal（Apple Silicon）実機での facade parity テストは、本実装エージェントの実行環境に実機への到達手段がないため未実測のまま Mac／GB10 セッションへ申し送る（`crates/backend-cuda/tests/huber_parity.rs`・`crates/backend-metal/tests/huber_parity.rs`・`crates/facade/tests/huber_backend_parity.rs` の `#[ignore]` テストを参照）。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
## #1742 の追補（`Adam`。coupled L2 weight decay）

§2.9 の `Adam`（coupled L2 weight decay）行はスナップショット（対象 HEAD `097bff19`）として不変のまま、以下を実装済みとして追記する（親 #1610）。

- `fandhe_ai_autodiff::nn::optim::adam`（`Adam`・`AdamConfig`）を追加した（`crates/autodiff/src/nn/optim/adam.rs`）。`AdamW`（decoupled。`nn/optim/adamw.rs`）を意図的に鏡写しにした別実装であり、内部ループの共通化 refactor は行っていない（`AdamW` は crates.io 出荷済み公開 API であり、既存 fixture テストの統一複合判定〈相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満〉では bit ドリフトを検出できないリスクがあるため）。差分は decay の適用箇所のみ: `Adam` は `g_eff = grad + weight_decay*param`（PyTorch `_single_tensor_adam` と同じ分岐で `weight_decay == 0.0` のときは演算自体を skip し生の `grad` を使う）で moment（`m`／`v`）を更新し、`param` 自体への decay 乗算は行わない。
- 新規 `Op`／`BackendOps` メソッド／`Var` メソッド／VJP は一切追加していない（`AdamW`・AMP〈#1722〉と同じく `Tape`／`Var`／`BackendOps` に依存しない値型・純関数。`params`／`grads` を `&Tensor<f32>` 参照列として受け取り更新後 `Tensor<f32>` 列を返す `step()` シグネチャは `AdamW::step` と同一）。
- 受入検証（`crates/autodiff/tests/nn_optim_adam.rs`）: 新規 PyTorch 参照値 fixture は追加せず、(1) `weight_decay=0` ケースでは `torch.optim.Adam` と `torch.optim.AdamW(weight_decay=0)` が定義上完全に一致するため、既存 `adamw-pytorch-reference/adamw_reference.json`（実 PyTorch 2.13.0+cpu 実行値）の `weight_decay_zero` ケースへ `Adam` を直接突合（既存統一複合判定）、(2) 全 3 ケースで `weight_decay` を 0 に強制し `Adam` と `AdamW` の bit 完全一致を固定、(3) `weight_decay>0` は PyTorch `_single_tensor_adam` の定義（`grad = grad.add(param, alpha=weight_decay)`）に基づく恒等式 `Adam(wd).step(p, g) == AdamW(wd=0).step(p, mul_add(wd, p, g))` を bit 完全一致で固定——の 3 段で担保する。
- facade（`crates/facade/src/optim.rs`）は `pub use fandhe_ai_autodiff::nn::optim::{Adam, AdamConfig};` の 1 行のみ追加（純再エクスポート。`docs/facade-optimizer-promotion-decision.md` §4 案 A）。`crates/facade/tests/api_surface.rs` の期待集合・到達性検査、`crates/facade/tests/optim_train_loop.rs` の facade-only 学習ループ収束テスト（`adam_with_clip_converges_via_facade_only`）も追加済み。
- **`DeviceParamStore` 非対応**: `crate::optim::device_store::DeviceParamStore::step` は `BackendOps::sgd_step_device` 専用のデバイス常駐更新経路であり、`Adam` は結線されていない（`AdamW` も同様に未結線）。`Adam::step` はホスト `Tensor<f32>` を介した optimizer step のみを提供する。
- RMSprop／Adagrad（#1743）・LAMB（#1744）は本 issue の対象外のまま残る。
## 追補（イシュー #1737）

`Var::bce_loss`（PyTorch `nn.BCELoss` 相当・確率入力）・`Var::bce_with_logits_loss`（`nn.BCEWithLogitsLoss` 相当・logits 入力。sigmoid をカーネル内に内包した数値安定な合成式）を実装済み化した。スナップショット本体（対象 HEAD `097bff19`）は不変のまま、以下を追記する。

- `tensor-core::BceKind`（`Probabilities`／`Logits`。`#[non_exhaustive]`）・`BackendOps::bce_loss`／`bce_loss_backward`（既定 `Unsupported`。`MseReduction` を共用）・`autodiff::Op::BceLoss`・CPU／CUDA／Metal 3 バックエンドの融合カーネル（`backend-cpu::bce`・`backend-cuda::bce`／`kernels_bce`・`backend-metal::bce`／`shaders/bce.metal`）・ホストフォールバック（`eval::bce_loss`・`grad::bce_loss_vjp`）まで実装済み。
- `nn::loss::BceLoss`／`BceWithLogitsLoss`（`MseLoss` と同型の薄いラッパー）を追加した。
- `Probabilities` kind のみ `input`／`target` の `[0, 1]` 範囲検査（NaN 含む）を実体化直後・バックエンド呼び出し前にホスト側で行い、違反は `AutodiffError::InvalidArgument`（`cross_entropy_loss` の targets 範囲検査と同配置）。`Logits` kind は範囲制約なし。
- `dInput`（`Probabilities` kind は分母をクランプした勾配 `(p − y) / max(p·(1−p), 1e−12)`。forward のクランプ済み式の厳密な導関数ではない点に注意。厳密な導関数となるのは `dTarget` 側）のみをカーネルが返し、`dTarget` は呼び出し元がホスト側の逐次 map で計算する契約（`MseLoss` の `dTarget = -dPred` という単純合成が成り立たないため）。
- facade 新規公開面なし（既存 `Var` 再エクスポート経由でそのまま到達可能。`docs/compat-api-scope.md` §1.2）。CUDA／Metal 実機での facade parity テスト・性能実測は未実施のまま Mac／GB10 セッションへ申し送る。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #1743 の追補（`RmsProp`／`Adagrad`）

- `torch.optim.RMSprop`／`torch.optim.Adagrad` 相当の欠落（`Sgd`・`AdamW` の 2 種のみだった optimizer 面）を解消した。`crates/autodiff/src/nn/optim/{rmsprop,adagrad}.rs` に `AdamW`（#194）を鏡写しにした別実装として追加した（内部ループの共通化は行わない。統一複合判定では共通化による bit ドリフトを検出できないため）。
- いずれも `Tape`／`Var`／`BackendOps` に一切依存しない値型・純関数（`(param, grad)` の参照列を受け取り更新後 `Tensor<f32>` の列を返す）であり、新規 `Op`／`BackendOps` メソッド／`Var` メソッド／VJP は追加していない（カーネルなし）。
- RMSprop の更新則は `torch.optim.rmsprop._single_tensor_rmsprop`（torch 2.14.0+cpu で確認）と同一演算順（`square_avg` 更新 → `centered` 時は `grad_avg` の lerp と分散差 → `sqrt` の後に `eps` 加算 → `momentum>0` 時は momentum buffer 経由の更新、それ以外は直接更新）。Adagrad の更新則は `torch.optim.adagrad._single_tensor_adagrad` と同一演算順（`clr` の逐次計算・`state_sum` 累積・`std` 加算後の除算）。
- 正しさの検証は VJP・parity テストの字義どおりの適用ができないため、実 PyTorch 2.14.0+cpu 実行値 fixture（`tests/fixtures/{rmsprop,adagrad}-pytorch-reference/`）との統一複合判定（`.claude/rules/coding-rust.md` 既存 tolerance。緩和なし）・閉形式（t=1）一致・決定性（bit 完全一致）で行う（`tests/nn_optim_{rmsprop,adagrad}.rs`）。
- facade は `fandhe_ai::optim::{RmsProp, RmsPropConfig, Adagrad, AdagradConfig}` の素の再エクスポートのみ（`docs/facade-optimizer-promotion-decision.md` §4 案 A。`crates/facade/src/optim.rs`）。`crate::DeviceParamStore` へは未結線（対応する `BackendOps` メソッドを本 issue では追加していないため非対応）。
- Adam（coupled L2 weight decay）は #1742 で実装済み・LAMB は #1744 の追補（次節）で実装済み。

## #1744 の追補（LAMB。coupled trust ratio optimizer）

§2.9 の LAMB 行（「PyTorch 側にも `torch.optim` 直下の対応物なし」）はスナップショット（対象 HEAD `097bff19`）として不変のまま、以下を実装済みとして追記する（親 #1610）。

- `fandhe_ai_autodiff::nn::optim::lamb`（`Lamb`・`LambConfig`）を追加した（`crates/autodiff/src/nn/optim/lamb.rs`）。You et al., 2019, arXiv:1904.00962 Algorithm 2（bias correction 込み）をそのまま再現し、φ（trust ratio のスケーリング関数）は恒等写像固定（`torch_optimizer.Lamb` の `‖x‖` clamp・apex の `max_grad_norm`／NVLAMB 除外は非採用）。moment（`m`／`v`）更新は `AdamW` と同一の演算列（`step_size = lr/bias_correction1`・`denom = sqrt(v)/sqrt(bias_correction2) + eps`）を使うが、weight decay は paper 定義どおり更新方向 `u` へ coupled で織り込む（`u = r + weight_decay*x`）点が `AdamW`（decoupled 乗算減衰）と異なる。trust ratio はパラメータテンソル（1 スロット＝1 layer）ごとに独立計算し、`step()` へ渡した複数 `(param, grad)` ペア間で norm を合算しない。
- `norm_x`／`norm_t`（trust ratio の分子・分母）は f64 アキュムレータの逐次和→f64 で `sqrt`→f64 のまま係数を計算し 1 回だけ `f32` へ downcast する（`.claude/rules/coding-rust.md` の勾配長軸縮約 f64 契約に沿う独立実装）。**非有限 norm（NaN／Inf）検出時は `Err(InvalidArgument)` を返す fail-closed 契約**を新設した（`AdamW`／`Adam` が非有限勾配を黙って伝播させるのとは意図的に異なる。trust ratio は 1 テンソル全体で共有するスカラー係数のため）。`step()` は検証（状態変更なし）→計算（状態変更なし。ここで非有限を検出）→コミット（ここで初めて状態を変更する）の 3 フェーズ構成。
- PyTorch `torch.optim` 本体・実行環境の `torch_optimizer` いずれにも LAMB 実装がないため、新規 PyTorch 参照値 fixture は追加しない。代わりに (1) テストファイル内に独立に書いた f64 参照実装（paper Algorithm 2 そのまま。本体の「lr を先に折り込んだ」実装形とは異なる演算列）との統一複合判定突合、(2) 解析的恒等式 3 件（zero-grad かつ `wd>0` での結果が `wd` 非依存・`wd=0` での更新量が独立算出した trust ratio 込みで `AdamW(wd=0)` の更新量と一致・`wd=0` での 2 の冪スケール不変性は bit 完全一致）、(3) 再現性（run-to-run bit 同一）・MLP 収束テストの 3 段で受け入れを担保する（`crates/autodiff/tests/nn_optim_lamb.rs`）。
- facade（`crates/facade/src/optim.rs`）は `pub use fandhe_ai_autodiff::nn::optim::{Lamb, LambConfig};` の 1 行のみ追加（純再エクスポート）。`crates/facade/tests/api_surface.rs` の期待集合・到達性検査（既定値 `eps=1e-6`・`weight_decay=0.0` のドリフトガード込み）、`crates/facade/tests/optim_train_loop.rs` の facade-only 学習ループ収束テスト（`lamb_with_clip_converges_via_facade_only`。trust ratio により実効ステップが縮むため `AdamW` 用 lr のままでは収束せず、lr=0.02 へ調整）も追加済み。
- **`DeviceParamStore` 非対応（#2175 で解消済み。下記追補参照）**: 本イシュー時点では `crate::optim::device_store::DeviceParamStore::step` は `BackendOps::sgd_step_device` 専用のデバイス常駐更新経路であり、`Lamb` は結線されていなかった（`AdamW`／`Adam` も同様）。LAMB のデバイス常駐化にはパラメータテンソルごとの L2 norm reduction カーネルと trust ratio 適用カーネル（3 バックエンド）が必要で本イシューの対象外だった。
- 新規 `Op`／`BackendOps` メソッド／`Var` メソッド／VJP は一切追加していない（`AdamW`／`Adam` と同じく `Tape`／`Var`／`BackendOps` に依存しない値型・純関数）。

## #2175 の追補（RmsProp・Adagrad・LAMB の `DeviceParamStore` 常駐化）

上記 #1743／#1744 の追補が記す「`DeviceParamStore` 非対応」は本イシューで解消した（親 #1610「optimizer（Adam／RMSprop／Adagrad／LAMB）」の残タスク）。

- `DeviceParamStore::step_rmsprop`／`step_adagrad`／`step_lamb`（`facade::Tape::step_device_param_store_rmsprop`／`_adagrad`／`_lamb`）を新設し、それぞれ新規 `BackendOps` メソッド `rmsprop_step_device`／`adagrad_step_device`／`lamb_step_device`（`_tracked` 版込み。既定 `Unsupported`）へ結線した。`Adam`／`AdamW`（#1959）と同じ「デフォルトメソッド追加」による非破壊拡張。
- CPU 実装（`crates/backend-cpu/src/ops.rs`）はホスト参照実装（`RmsProp::step_with_slot_hparams`／`Adagrad::step_with_slot_hparams`／`Lamb::step_with_slot_hparams`）の演算列を逐語再現し、**bit 完全一致**で検証する（`crates/backend-cpu/tests/{rmsprop,adagrad,lamb}_device_parity.rs`）。CUDA／Metal のネイティブカーネルは本イシューの対象外（`.claude/rules/out-of-scope-tracking.md` 対象）。
- LAMB は連結バッファ内の `segment_numels`（`DeviceParamStore::layout` から導出）で layer-wise trust ratio の segment 境界を表現する。非有限検出時の `Err(InvalidArgument)` は `param`／`m`／`v` を一切変更しない no-op 失敗であり、`DeviceParamStore::step_lamb` は poison しない（ホスト `Lamb::step` と同じ fail-closed 契約）。
- 状態種別ガード: SGD（`step()`）・Adam 系・RmsProp・Adagrad・LAMB は互いに排他的。いずれか 1 つで使用済みのストアへ他の optimizer を呼ぶと `BackendError::InvalidArgument` で一律拒否される（`lr` のみ可変）。
- facade 新規公開面は `Tape::step_device_param_store_rmsprop`／`_adagrad`／`_lamb` の 3 メソッドのみ（既存の `RmsPropConfig`／`AdagradConfig`／`LambConfig` をそのまま渡せる）。
- 詳細・設計判断は `docs/device-resident-update-design.md`「RmsProp・Adagrad・LAMB の常駐 step 結線（イシュー #2175）」節を正とする。

## #2171 の追補（`Adadelta`／`Adamax`／`NAdam`／`RAdam`）

§2.9 の `RMSprop`／`Adagrad`（既に #1743 で「なし」から実装済みへ更新済み）に続き、PyTorch `torch.optim.{Adadelta, Adamax, NAdam, RAdam}` 相当の欠落を解消した（親 #2131「PyTorch／TF 置き換えの API 網羅（対応表の行内深掘り）」）。

- `fandhe_ai_autodiff::nn::optim::{adadelta, adamax, nadam, radam}`（`Adadelta`／`AdadeltaConfig`・`Adamax`／`AdamaxConfig`・`NAdam`／`NAdamConfig`・`RAdam`／`RAdamConfig`）を追加した（`crates/autodiff/src/nn/optim/{adadelta,adamax,nadam,radam}.rs`）。`AdamW`（#194）・`RmsProp`／`Adagrad`（#1743）を鏡写しにした別実装であり、内部ループの共通化は行わない（統一複合判定では共通化による bit ドリフトを検出できないため）。
- いずれも `Tape`／`Var`／`BackendOps` に一切依存しない値型・純関数（`(param, grad)` の参照列を受け取り更新後 `Tensor<f32>` の列を返す）であり、新規 `Op`／`BackendOps` メソッド／`Var` メソッド／VJP は追加していない（カーネルなし）。
- 演算順は実 PyTorch 2.14.0+cpu の `torch/optim/{adadelta,adamax,nadam,radam}.py::_single_tensor_*` を実装前に読んで確認済み（各 fixture README 参照）。`Adadelta` は eps を sqrt の内側に加算する点が `RmsProp`（sqrt の後）と逆。`Adamax` の `exp_inf` 更新は `torch.maximum` 相当の NaN 伝播版 max を自前実装（`f32::max` の NaN 無視挙動は不使用）。`NAdam`／`RAdam` の bias correction 係数（`mu`／`mu_next`・`rho_t` 等）は `f64`（`powf` による実数指数）で計算し最後に `f32` へ downcast する（PyTorch の Python float 演算を再現。`AdamW` の逐次積 `beta.powi` とは異なる）。
- 正しさの検証は VJP・parity テストの字義どおりの適用ができないため、実 PyTorch 2.14.0+cpu 実行値 fixture（`tests/fixtures/{adadelta,adamax,nadam,radam}-pytorch-reference/`）との統一複合判定（`.claude/rules/coding-rust.md` 既存 tolerance。緩和なし）・閉形式（t=1）一致・決定性（bit 完全一致）で行う（`tests/nn_optim_{adadelta,adamax,nadam,radam}.rs`）。`RAdam` は `rho_t`（近似 SMA 長）の rectified／non-rectified 分岐境界を fixture 生成時に assert 済み（10 step 以内に両分岐を通り、境界 5.0 から `1e-3` 以上離れる。README 参照）。
- **facade（`fandhe_ai::optim`）へはイシュー #2501 で素の再エクスポートとして公開済み**（`crates/facade/src/optim.rs`。保留ガードは削除し、`crates/facade/tests/api_surface.rs::facade_reexports_optimizer_ext_items_only_in_approved_shape*` が承認形のみを許す正ガードとして固定）。承認形は `docs/autodiff-optimizer-adadelta-adamax-nadam-radam-decision.md` §8 参照。
- facade 側のテスト（`crates/facade/tests/compat_sequential_optim_ext.rs`。`fandhe_ai_autodiff` を直接 import する契約）で、`compat::Sequential` の手動 step ループと `nn::Linear` 直組みの手動ループが 4 種すべてで bit 完全一致すること・loss が減少することを確認済み。
- **`DeviceParamStore` 非対応**: `crate::optim::device_store::DeviceParamStore::step` は `BackendOps::sgd_step_device` 専用のデバイス常駐更新経路であり、本 4 種は結線されていない。ホスト `Tensor<f32>` を介した `step()` のみを提供する。
- `compile()`（`compat::Optimizer` enum）への統合・param groups（#2173）・`maximize`／`foreach`／`capturable`／`differentiable`・複素数パラメータは対象外（親 #2131 配下の別イシュー、または一般に対象外）。

## 追補（イシュー #1745）

§2.10 の `CosineAnnealingLR`・`ExponentialLR` 行を実装済み化した。スナップショット本体（対象 HEAD `097bff19`）は不変のまま、以下を追記する。

- `CosineAnnealingLr`・`ExponentialLr`・`LinearWarmupLr`（`crates/autodiff/src/nn/optim/lr_scheduler.rs`）を `ConstantLr`／`StepLr` と同じ `LrScheduler` trait 実装として追加した。いずれも `lr_at(step) -> f32` のみを持つ stateless 純関数で、新規 `Op`／`BackendOps`／`Var` は拡張していない。
- `CosineAnnealingLr` は PyTorch `CosineAnnealingLR._get_closed_form_lr` 準拠の閉形式（`eta_min + (base_lr - eta_min) * (1 + cos(π * step / t_max)) / 2`）を採用し、`step > t_max` では TensorFlow `CosineDecay` のように clamp せず周期的に振る舞う（PyTorch 準拠）。
- `ExponentialLr` は `lr(step) = base_lr * gamma^step`（PyTorch `ExponentialLR` と同一）。
- `LinearWarmupLr` は PyTorch に同名クラスがないため、`LinearLR` の `end_factor = 1.0` 固定形として定義した独自スケジューラ。
- いずれも `f64` で中間計算し最後に 1 回だけ `f32` へ downcast する（`cos`／`powf` の libm 差による ULP 揺れを抑える精度方針。bit 同一契約は主張しない）。
- facade は `crates/facade/src/optim.rs` への `pub use` 1 行追加のみ（新規型・関数を facade 側に定義しない）。
- 状態保持型の `ReduceLROnPlateau`・`OneCycleLR` は #1746／#1747 の追補（下記）でいずれも実装済み化した。

## #1746 の追補（`ReduceLrOnPlateau`）

PyTorch `torch.optim.lr_scheduler.ReduceLROnPlateau` 相当の欠落（`ConstantLr`／`StepLr` の 2 種のみだった stateless scheduler 面）を解消した（親 #1611）。

- `crates/autodiff/src/nn/optim/reduce_lr_on_plateau.rs` に `ReduceLrOnPlateau`／`ReduceLrOnPlateauConfig`／`PlateauMode`／`ThresholdMode` を新規追加した。既存 `ConstantLr`／`StepLr`（`lr_scheduler.rs` モジュール doc が明記する stateless 純関数契約）とは異なり、検証指標の観測に応じて内部可変状態（`best`・`num_bad_epochs`・`cooldown_counter`）を進める **唯一の状態保持型スケジューラ**である。
- `LrScheduler` trait は実装するが、`lr_at(_step)` は引数を無視して現在の学習率を返すだけ（`ConstantLr::lr_at` と同型）で、状態を進める入口は `ReduceLrOnPlateau::step(metric)`（検証指標を受け取る）に限定される。`&dyn LrScheduler` 経由で `lr_at` のみを呼んでも状態は変化しない。
- 意味論は `torch/optim/lr_scheduler.py::ReduceLROnPlateau` に準拠: `is_better` の 4 分岐（`mode`×`threshold_mode`）・`num_bad_epochs > patience`（厳密に大なり）での発火・`new_lr = max(lr*factor, min_lr)`・`eps` ガード（`lr - new_lr <= eps` のとき据え置くが、その場合でも `cooldown_counter`／`num_bad_epochs` はリセットする）・cooldown 中は `num_bad_epochs` をクリアする、という手順を実装済み。`Default` は PyTorch 既定値（`mode=min, factor=0.1, patience=10, threshold=1e-4, threshold_mode=rel, cooldown=0, min_lr=0, eps=1e-8`）と一致する。
- **fail-closed 逸脱**: PyTorch は `metric` が NaN でも黙って「悪化」として処理を継続するが、本実装は `.claude/rules/coding-rust.md`（本番経路で `unwrap`/`expect` を使わない）・既存 `clip_grad_norm` 等の契約に合わせ、`metric` が非有限（NaN／±inf）のとき `AutodiffError::InvalidArgument` を返し状態を変更しない。
- 新規 `Op`／`BackendOps` メソッド／`Var` メソッド／VJP は一切追加していない（`Tape`／`Var`／`BackendOps` に一切依存しない値型・純関数。`ConstantLr`／`StepLr` と同じ性質）。
- 受入検証（`crates/autodiff/tests/nn_optim_reduce_lr_on_plateau.rs`）: PyTorch の `is_better`／発火手順の定義から導出した参照系列テスト（既定設定・`patience=0`・Max モード・Abs threshold 境界・cooldown・`min_lr` フロア・`eps` ガード時のカウンタリセット・`lr_at` の状態非依存性）11 件、および fail-closed 入力検証テスト（`base_lr`／`factor`／`threshold`／`min_lr`／`eps` の不正値・`min_lr > base_lr`・非有限 `metric`）で担保する。
- facade（`crates/facade/src/optim.rs`）は `pub use fandhe_ai_autodiff::nn::optim::{PlateauMode, ThresholdMode};` と `pub use fandhe_ai_autodiff::nn::optim::{ReduceLrOnPlateau, ReduceLrOnPlateauConfig};` の 2 行のみ追加（純再エクスポート）。`crates/facade/tests/api_surface.rs` の期待集合・到達性検査、`crates/facade/tests/optim_reduce_lr_on_plateau.rs`（facade のみに依存する学習ループ統合テスト。`backward → clip → optimizer step` の適用順序契約を踏襲し、`ReduceLrOnPlateau::step(loss)` の返り値で毎 step `SgdConfig` を作り直す）も追加済み。
- Issue 本文の「`Op`／`BackendOps`／`Var` メソッド追加」「VJP 追加」「parity テスト」という受け入れ条件は、`Var`／`Tape`／`BackendOps` に一切依存しないホスト側純データ構造（`clip.rs`／`amp.rs` と同カテゴリ）である本機能には該当しないため、上記の参照系列テスト・fail-closed 検証テスト・facade 統合テスト・`api_surface.rs` 機械検査で代替した。
- `DeviceParamStore` は非対応（対応する `BackendOps` メソッドを本 issue では追加していないため。他の scheduler・optimizer と同様に無関係）。
- OneCycle は下記 #1747 の追補で実装済み化した。

## 追補（イシュー #1747）

§2.10 の `OneCycleLR` 行を実装済み化した。スナップショット本体（対象 HEAD `097bff19`）は不変のまま、以下を追記する。

- `OneCycleLr`・`OneCycleLrConfig`・`OneCycleAnneal`（`crates/autodiff/src/nn/optim/lr_scheduler.rs`）を PyTorch `torch.optim.lr_scheduler.OneCycleLR` 相当として追加した。「フェーズ管理を要する」ため上記 #1745 の追補時点では状態保持型として見送っていたが、`OneCycleLr::new` 構築時にフェーズ境界（`end_step`・`start_lr`・`end_lr` の表）を事前計算して保持することで、`lr_at` 自体は参照のみで完結する stateless 純関数として表現できた（内部可変状態を持たないため他のスケジューラと同じ `LrScheduler` trait を実装できる）。
- `initial_lr = max_lr / div_factor`・`min_lr = initial_lr / final_div_factor` から、2 フェーズ形式（既定・`three_phase=false`）では `initial_lr → max_lr → min_lr` の 2 区間、3 フェーズ形式（`three_phase=true`）では `max_lr → initial_lr` のフェーズを挟んだ 3 区間を作り、`anneal_strategy`（`Cos`〈既定〉／`Linear`）に従って各区間内を補間する。参照系列は PyTorch を実行できないため `OneCycleLr::new`／`lr_at` のアルゴリズムを python3 で忠実に再現し手計算した値で固定した（`crates/autodiff/tests/nn_optim_lr_scheduler.rs` §5）。
- `step >= total_steps` の扱いは PyTorch（`step > total_steps` で `ValueError`）と意図的に異なる: `lr_at` は `Result` を返せない trait 契約のため、`step` を `total_steps - 1` へ clamp し最終フェーズの `end_lr`（`min_lr`）を返し続ける（panic しない安全側の挙動。`OneCycleLr::new` doc 参照）。
- `OneCycleLrConfig::new(max_lr, total_steps)` が `pct_start=0.3`・`anneal_strategy=Cos`・`div_factor=25.0`・`final_div_factor=1e4`・`three_phase=false` という PyTorch の既定値を埋める（`AdamWConfig` 等と同じ Config 構造体方式。7 引数 positional `new` を避ける）。
- momentum cycling（`cycle_momentum`／`base_momentum`／`max_momentum`）・`epochs`／`steps_per_epoch` からの `total_steps` 自動導出・param group ごとの `max_lr` は対象外のまま。新規 `Op`／`BackendOps`／`Var`／VJP は拡張していない（テンソル演算ではなくホスト側 `f32` 純関数のため）。
- facade は `crates/facade/src/optim.rs` への `pub use` 1 行追加のみ（新規型・関数を facade 側に定義しない）。
- 状態保持型（Plateau／OneCycle）・式ベース型（Cosine／Exponential／LinearWarmup）とも実装済みとなり、本節の対象外事項はなくなった。

## 追補（イシュー #1748）

- `Tape::var_no_grad`（追跡なし葉。`requires_grad=false` の `Op::Leaf`）・`Var::detach`（既存 `Var` を追跡なし葉へ変換）を実装済み化。`TapeNode::requires_grad` の前方伝播・`Tape::backward` の起点／蓄積スキップ・`Gradients::get` の型付きエラー（`AutodiffError::GradientTrackingDisabled`）で構成する（設計は `docs/autodiff-nograd-leaf-dinput-skip-decision.md` §5「案 B」）。
- facade 新規公開面: `Tape::var_no_grad`（薄いラッパー 1 メソッド）のみ。`Var::detach` は既存 `Var` 再エクスポート経由で新規公開面なし。
- 算術を伴わない機構のため CPU 本番 ops と naive 参照実装の勾配が bit 完全一致。CUDA／Metal 実機での facade parity テストは未実測のまま Mac／GB10 セッションへ申し送り。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（no_grad／`Var::detach` の
  機構自体は成立。`metal_detach_weight_grad_matches_cpu` は Metal tape 上の
  loss 縮約 `Var::sum` が `MetalBackendOps::sum` 未実装の `Unsupported` を
  返すため判定不能＝FAIL 記録。機構自体の不一致は未観測。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md` §3.1）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （no_grad／`Var::detach` の機構自体は成立。
  `cuda_detach_weight_grad_matches_cpu` は CUDA reduction カーネル
  〈`kernels_reduce.rs`〉が GB10 の NVRTC で
  `identifier "INFINITY" is undefined` のコンパイルエラーとなり
  `Var::sum` が失敗するため判定不能＝FAIL 記録。機構自体の不一致は
  未観測。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。
- `torch.no_grad()` コンテキスト（演算そのものをテープに載せない）は引き続き `Tensor<f32>` のまま演算する既存の型分離方式（`docs/public-api-design.md` §3.1）が担う。本 issue が追加したのは「テープに載せたノードを勾配経路から外す」機構であり、両者は独立。
- `retain_graph`（複数回 backward の勾配蓄積契約）は兄弟イシュー #1749 で実装済み。詳細は下記「追補（イシュー #1749）」を参照。

## 追補（イシュー #1750）

§2.12 の `.to(dtype)`（型変換）行「なし」を実装済み化した。スナップショット本体（対象 HEAD `097bff19`）は不変のまま、以下を追記する。

- `CastDType`（`#[non_exhaustive]`。`f32`／`f64`／`i32`／`i64`／`bool` の 5 dtype タグ）・`CastElement`（sealed trait。要素単位の変換規則の単一情報源）・`BackendOps::cast_ops` capability accessor・`CastOps`（8 方向。既定 `Unsupported`）・ホスト参照実装（`fandhe_ai_tensor_core::cast::{cast_from_f32, cast_to_f32}`）を `tensor-core` に新設した。
- CPU 実装（`backend-cpu::cast`）は 8 方向すべてをホスト参照実装へ委譲する。CUDA／Metal のネイティブカーネル（accessor は現状 `None` のためホストフォールバックのみ機能する）は #1751 が担当する。
- `Var::cast<T: CastElement>() -> Result<Tensor<T>, AutodiffError>`（**非微分演算**。VJP は明示的な打ち切り——`Var::argmax`／`unique` と同型に tape ノードを記録しない）・`Var::to_f32() -> Var<'t>`（f32 系の恒等射。勾配は通常どおり伝播）・`Tape::var_from<T: CastElement>(&Tensor<T>) -> Result<Var<'_>, AutodiffError>`（非 f32 dtype から葉ノードを直接登録）を実装した。
- facade は `CastDType`／`CastElement` の純再エクスポート（1 行）と `facade::Tape::var_from` の委譲メソッド追加のみ。`CastOps`（動的ディスパッチ面）は facade へ再エクスポートしない（`crates/facade/tests/api_surface.rs::facade_does_not_reexport_cast_ops` が機械的に固定）。
- 数値契約（NaN→0 の飽和整数変換・`v != 0.0` の bool 変換等）・API 配置案の比較は `docs/tensor-core-cast-design.md` を正とする。CUDA／Metal 実機での facade parity テストは未実測のまま GB10／Mac セッションへ申し送り。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測。

## 追補（イシュー #1749）

- `retain_graph`（PyTorch 相当）は追加 API なしで常時成立する契約として確定した——`Tape` は明示的に `reset`（#1048）／drop するまでグラフ（`TapeNode::value`）を保持し続けるため、同一グラフに対し `Tape::backward` を何度呼んでも成功しノードを追加しない。`retain_graph=false` 相当の「backward 後にノード値を解放するモード」は意図的に追加しない（`Var::value()` の契約〈未実体化かつ `recompute==false` なら契約違反〉と衝突するため。理由は `docs/autodiff-retain-graph-accumulate-decision.md` §2.1）。
- `Tape::backward_accumulate(&self, loss: &Var<'_>, into: &mut Gradients) -> Result<(), AutodiffError>` を新設した。PyTorch の複数回 `loss.backward()` による `.grad` 蓄積相当の opt-in API——素の `backward` の意味論（独立 `Gradients`）は不変のまま、利用者が明示的に指定した `into` へのみ蓄積する。クロステープ／世代不一致（`reset` をまたいだ場合）は `TapeMismatch`、resident 勾配経路（`DeviceParamStore::backward`）由来の `Gradients` への蓄積は `Backward` で fail-closed に拒否する（fingerprint 契約と衝突するため）。マージは既存 fan-out 蓄積と同じ `grad::vjp_elementwise_add` を使い、全要素の加算成功後にのみ `into` へ書き戻す原子的更新（途中失敗で `into` が部分更新されない）。
- facade は `Tape::backward_accumulate` の 1 メソッド追加のみ（新規型・`Op`／`BackendOps` 拡張なし）。CPU 本番 ops と naive 参照実装の勾配が bit 完全一致（同一 loss を 2 回蓄積した `2g` の比較）。CUDA／Metal 実機での facade parity テストは未実測のまま Mac／GB10 セッションへ申し送り。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（`backward_accumulate` の機構
  自体は成立。`metal_backward_accumulate_weight_grad_matches_cpu` は
  Metal tape 上の loss 縮約 `Var::sum` が `MetalBackendOps::sum` 未実装の
  `Unsupported` を返すため判定不能＝FAIL 記録。機構自体の不一致は未観測。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md` §3.1）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （`backward_accumulate` の機構自体は成立。
  `cuda_backward_accumulate_weight_grad_matches_cpu` は CUDA reduction
  カーネル〈`kernels_reduce.rs`〉が GB10 の NVRTC で
  `identifier "INFINITY" is undefined` のコンパイルエラーとなり
  `Var::sum` が失敗するため判定不能＝FAIL 記録。機構自体の不一致は
  未観測。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

## #1738 の追補（NLLLoss／KLDivLoss）
§2.8「損失関数」の `NLLLoss` 行（`なし。cross_entropy_loss が事実上兼ねる設計`）はスナップショット（対象 HEAD `097bff19`）として不変のまま、以下を実装済みとして追記する（イシュー #1738・親 #1609）。`KLDivLoss` はスナップショット当時の同節に未掲載のため新規行として追記する。

- `Var::nll_loss(targets, class_dim, reduction)`（`self` = log 確率。`targets` は `Var::cross_entropy_loss` と同じ非追跡 `Tensor<i32>`）・`Var::kl_div_loss(target, reduction)`（`Probabilities`。`input`／`target` とも追跡対象）・`Var::kl_div_loss_with_log_target(target, reduction)`（`LogProbabilities`）を追加した（`crates/autodiff/src/var.rs`）。`log_softmax(x).nll_loss(t)` の forward 値が `cross_entropy_loss(x, t)` と一致することを統合テストで確認済み（`crates/autodiff/tests/nn_nll_kl_div_loss.rs`）。
- `tape::Op::NllLoss`／`Op::KlDivLoss`・`fandhe_ai_tensor_core::KlDivTarget`（`#[non_exhaustive]`。`Probabilities`／`LogProbabilities`）・`BackendOps::nll_loss`／`nll_loss_backward`・`kl_div_loss`／`kl_div_loss_backward`（`MseReduction` を共用・既定 `Unsupported`）を追加した。CPU／CUDA／Metal 3 バックエンドとも融合カーネル（forward 2 段 reduction・backward 1 段。`MseLoss`〈#1045〉・`BceLoss`〈#1737〉と同型構成）を実装済み。
- `nn::loss::NllLoss`／`KlDivLoss`（薄いラッパー。`Default` は PyTorch 既定 `class_dim=1`／`reduction='mean'`／`log_target=false` と一致）を追加した。
- facade 新規公開面なし（既存 `Var`／`nn` 再エクスポート経由。`compat-api-scope.md` §5 の範囲拡張手続きは Tier 1 列挙済み機能につき再適用不要）。
- CUDA／Metal 実機（GB10／M4 Max）での facade parity テストは、本実装エージェントの実行環境に実機への到達手段がないため未実測のまま Mac／GB10 セッションへ申し送る（`crates/facade/tests/nll_kl_div_backend_parity.rs`・`crates/backend-cuda/tests/{nll,kl_div}_parity.rs`・`crates/backend-metal/tests/{nll,kl_div}_parity.rs` の `#[ignore]` テストを参照）。
  → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。
  `docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・
  CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み
  （pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

#1764 で追補を追記（`Var::conv2d`（im2col＋GEMM。cross-correlation。NCHW 固定。groups は `gemm_batched` の broadcast で吸収）実装済み化。`BackendOps::im2col`／`col2im`／`conv2d`〈既定 `Unsupported`〉・`Op::Conv2d`・CPU 実装〈`backend-cpu::im2col`〉まで実装済み・facade 新規公開面なし・CUDA／Metal 専用カーネルは #1643／#1644・`nn::Conv2d` 層は #1645 へ引き継ぎ）。

#1751 で追補を追記（`CastOps`〈dtype 変換。#1750〉の CUDA〈8 方向すべて〉・Metal〈f64 2 方向を除く 6 方向。MSL `double` 非対応のため既定 `Unsupported` のままホストフォールバック〉のネイティブカーネルを実装済み化。`crate::cast_ops` accessor が `None` → `Some(self)` へ切り替わったため、GPU 非搭載環境で当該 tape から `Var::cast` を呼ぶと `Unsupported` 経由の暗黙フォールバックではなく `CudaUnavailable`／`KernelLaunchFailed` が表面化する挙動変更を伴う（`Var::unique`／`matmul` と同じ既存契約であり退行ではない。`docs/tensor-core-cast-design.md` §11）。facade 新規公開面なし・CUDA／Metal 実機での facade parity テストは未実測のまま Mac／GB10 セッションへ申し送り。
→ Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。

#1614 で追補を追記（デバイス転送と列挙の実装済み化。`fandhe_ai::available_devices()`〈3 バックエンドの `DeviceProvider` を束ねた列挙入口。`Device::Cpu` を常に含み `Device::Cuda(0..n)` 昇順・`Device::Metal`〈macOS のみ〉の順で決定的〉・`Var::device`／`Var::to(device)`〈PyTorch `Tensor.to(device)` 相当。同一デバイスなら恒等・不一致なら新設 `AutodiffError::DeviceMismatch { requested, actual }` を返す fail-fast の検査であり黙ってフォールバックしない〉・`Var::to_tape(target)`〈別 `Tape` への実際の値転送。同一 tape への転送は恒等・別 tape は `materialize_fallible` 経由で実体化した値〈算術を含まないため bit 完全一致〉を新しい葉として登録し `requires_grad` を引き継ぐ〈勾配はテープをまたがない非微分境界〉・checkpoint 解放済みで再計算に失敗した poison ノードは `Var::detach` と同じ fail-closed 方針で `Err` を返す〉・facade `Tape::device`／`Tape::transfer`〈`Var::to_tape` への薄い委譲。facade 利用者が生の `fandhe_ai_autodiff::Tape` を取り出せないため cross-device 転送の唯一の入口〉。`Tensor<f32>` はデバイス常駐を持たない設計のため独立の `.to(device)` は設けず `tape_for(device)?.var(&t)` と等価という非対応を明記。新規 `Op`／`BackendOps`／VJP は追加していない。設計・実装記録は `docs/facade-device-transfer-enumeration-design.md`。CUDA／Metal 実機（GB10／M4 Max）での facade parity テスト〈`crates/facade/tests/device_transfer_backend_parity.rs` の `#[ignore]` 2 件〉は、本実装エージェントの実行環境に実機への到達手段がないため未実測のまま Mac／GB10 セッションへ申し送る → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`））。

#1765 で追補を追記（`Var::conv1d`〈`Var::conv2d` を `H` 軸固定 `[N, Cin, 1, L]`／`[Cout, Cin_g, 1, k]` へ reshape 併合する薄いラッパー。新規 `Op`／`BackendOps`／VJP／バックエンドカーネルなし〉実装済み化。`contiguous`〈`pub(crate)`〉前段で `Var::reshape` の非 contiguous 拒否契約と `conv2d`〈transpose 済み入力も受理〉の非対称を解消。facade 新規公開面なし・`nn::Conv1d` 層・`compat::Sequential::add_conv1d` は #1645 へ引き継ぎ）。
#1615 で追補を追記（Dataset／DataLoader 実装済み化。`data::Dataset`／`data::TensorDataset<T>`〈map-style。異種 dtype／複数列は 2/3 要素タプル impl〉・`data::DataLoader`／`data::DataLoaderConfig`〈batch_size／shuffle／drop_last〉・`data::Batches`〈`ExactSizeIterator`〉・`data::DataError`。`rng`／`creation` と同じホスト側完結レイヤーで `Op`／`BackendOps`／`Var`／VJP を一切経由しない・シャッフルは Fisher–Yates＋`rng::with_global_rng` の rejection sampling（`manual_seed` 契約下で決定的）。facade は `fandhe_ai::data::{Batches, DataError, DataLoader, DataLoaderConfig, Dataset, TensorDataset}` の純再エクスポートのみ。設計は `docs/dataset-dataloader-design.md`）。
**#2182 追記（Sampler・collate・transform フックは内部クレート限定で追加。facade 公開面拡張は未承認のまま保留）**: 上記 #1615 追記が「`Dataset`/`DataLoader`（バッチ化・シャッフル）」を実装済み化した後も対象外のまま残っていた「添字の選び方の差し替え（`Sampler`）」「サンプル単位の変換（`transform`）」「バッチの束ね方の差し替え（`collate_fn`）」を実装した。`tensor-core::data` に `Sampler` trait（`SequentialSampler`／`RandomSampler`／`WeightedRandomSampler` の 3 実装）・`SamplerDataLoader<D>`（`Sampler` の添字をそのまま `Dataset::batch` へ渡す。タプルデータセットでも成分間で同じ添字を使う）・`HookedDataLoader<T>`（`TensorDataset<T>` 限定でサンプル単位 `TransformFn`・collate 単位 `CollateFn` を追加）を新設した。既存 `DataLoader`／`DataLoaderConfig` は不変のまま維持（フィールド追加・inherent メソッド追加とも行わない。`DataLoaderConfig` が `#[non_exhaustive]` でない `Copy` 型のため）。イシュー本文が承認事項として列挙していた facade 公開面拡張（`fandhe_ai::data` への `Sampler` 系・`HookedDataLoader` 系の再エクスポート）は、#2182・親 #2131 とも承認コメントが確認できなかったため本 PR では実施していない。`crates/facade/src/lib.rs::DataHooksHoldDoctestGuard`（正のプローブ doctest。`RngDistributionsHoldDoctestGuard`〈#2156〉と同型）と `crates/facade/tests/api_surface.rs` の否定ガード 4 件で「facade 未公開」状態を機械固定した。既存 6 型（`Batches`／`DataError`／`DataLoader`／`DataLoaderConfig`／`Dataset`／`TensorDataset`）の再エクスポート集合は不変。バックエンド別カーネルを持たないホスト側ユーティリティのため CUDA／Metal 実機 parity は対象外。設計記録は `docs/tensor-core-data-sampler-hooks-decision.md`・`docs/dataset-dataloader-design.md` §11 参照。

**#2505 追記（#2182 の Sampler・フック系 11 名を `fandhe_ai::data` から純再エクスポートとして facade 公開。`DataLoader` への統合はしない。保留ガードは承認形の正ガードへ反転。詳細は `docs/tensor-core-data-sampler-hooks-decision.md` §8）**

**#2183 追記（マルチワーカー prefetch は内部クレート限定で追加。facade 公開面拡張・`Sequential::fit` 結線はいずれも未承認のまま保留）**: 上記 #2182 追記が対象外として残していた「`num_workers` 並列プリフェッチ」を実装した。`tensor-core::data` に `PrefetchConfig`（`num_workers`／`prefetch_depth` の検証付き設定）・`PrefetchDataLoader<D>`（`Sampler` の添字を worker スレッドへ分配し並列に `Dataset::batch` を実行、結果を呼び出し順に並べ直す reorder buffer を持つ）・`PrefetchBatches<D>`（そのイテレータ。`Drop` でタスク送信側を閉じ worker の `join` を待つ）を新設した。`rayon` ではなく `std::thread`／`std::sync::mpsc` を使う（`rayon.workspace = true` の `fandhe-ai-tensor-core` への追加は依存管理規約上の承認事項であり本 PR では未実施。`backend-cpu` の GEMM 等が使う rayon のグローバル pool と prefetch worker の競合を避ける目的もある）。出力列は同一の `Sampler` を使う `SamplerDataLoader` と、任意の `(num_workers, prefetch_depth)` の組み合わせで bit 完全一致する（決定性契約。前提は `Dataset::batch` が添字だけで決まる純関数であること）。既存 `DataLoader`／`Sampler` 系・facade 6 型再エクスポートは不変のまま追加のみ。facade（`fandhe_ai::data`）への再エクスポート、`Sequential::fit`（`compat::training::run_fit`）への `num_workers`／`prefetch_depth` 結線はいずれも承認事項として未実施のまま `crates/facade/tests/api_surface.rs` の否定ガード＋インベントリで「facade 未公開」状態を機械固定した。新規 `Op`／`BackendOps`／VJP は一切追加していないため CUDA／Metal 実機 parity は対象外。性能実測（record_only）は `docs/perf/logs/data-loader-prefetch-2183/README.md`。設計記録は `docs/tensor-core-data-prefetch-decision.md`・`docs/dataset-dataloader-design.md` §12 参照。

**#2506 追記（#2183 の prefetch 3 型を `fandhe_ai::data` から純再エクスポートとして facade 公開。`Sequential::fit` への結線はしない。保留ガードは承認形の正ガードへ反転。詳細は `docs/tensor-core-data-prefetch-decision.md` §4）**

**#2605 追記（`Sequential::fit_with_prefetch` を facade 公開。`fit_with_metrics` と bit 一致する `PrefetchDataLoader` の fit 結線。詳細は `docs/tensor-core-data-prefetch-decision.md` §4「#2605 実装記録」）**

**#2661 追記（`Subset`・`ConcatDataset`・`random_split` は内部クレート限定で追加。facade 公開面拡張は未承認のまま保留）**: 上記 #2182 追記までで対象外のまま残っていた「部分集合・連結・乱数分割」を `tensor-core::data`（`data/compose.rs`）に実装した。`Subset<D>`（`Arc` 共有の添字部分集合）・`ConcatDataset<D>`（累積和・同型成分限定。先頭軸連結用 `ConcatBatch` trait を伴う）・`random_split`／`random_split_fractions`（同一 `manual_seed` で `RandomSampler` の順列と bit 完全一致）を追加し、既存の公開型・trait へは何も足していない。facade 公開（承認依頼 #2677・公開は承認後の #2679）は `DatasetComposeHoldDoctestGuard` と `api_surface.rs` の否定ガードで「未公開」を機械固定した。実 PyTorch 2.14.0 実行値 fixture と突合済み。設計記録は `docs/tensor-core-dataset-compose-decision.md`・`docs/dataset-dataloader-design.md` §13 参照。
**#2662 追記（`IterableDataset`・`BatchSampler` は内部クレート限定で追加。facade 公開面拡張は未承認のまま保留）**: 上記までで対象外のまま残っていた「長さ不定の iterable-style データセット」と「`BatchSampler`」を `tensor-core::data`（`data/iterable.rs`・`data/batch_sampler.rs`）に実装した。`IterableDataset`（`iter_samples` が `Result` 要素のストリームを返す。`Dataset` とは別系統）・`IterableDataLoader`（`StackSamples` で `Tensor`・2／3 要素タプルを積む。途中 `Err` は部分バッチを捨てて 1 回 yield し打ち切る）・`BatchSampler`（既存 `Sampler` の具象型。RNG 非消費）を追加し、既存の公開型・trait へは何も足していない。facade 公開（承認依頼 #2677・公開は承認後の #2679）は `IterableBatchSamplerHoldDoctestGuard` と `api_surface.rs` の否定ガードで「未公開」を機械固定した。実 PyTorch 2.14.0 実行値 fixture と突合済み。設計記録は `docs/tensor-core-iterable-dataset-batch-sampler-decision.md`・`docs/dataset-dataloader-design.md` §14 参照。
**#2679 追記（Phase 4 の層・学習系を facade へ公開。上記 #2661・#2662 追記の「未公開」は当時のもの）**: ルート #2499 の 2026-10-07 ユーザー承認コメント（issuecomment-6033824965）に従い、`fandhe_ai::data` へ `Subset`・`ConcatDataset`・`ConcatBatch`・`random_split`・`random_split_fractions` と `BatchSampler`・`IterableBatches`・`IterableDataLoader`・`IterableDataset`・`StackSamples` を、`fandhe_ai::optim` へ `Rprop`・`Asgd`・`Adafactor`・`Lion`・`PolynomialLr`・`ChainedScheduler`・`SwaLr`・`SwaAnneal` と facade 独自ラッパー `AveragedModel` を、`fandhe_ai::nn::rnn` へ可変長系列（`PackedSequence` ほか 5 型・自由関数 8 本）を、`fandhe_ai::compat` へ Functional API（`FunctionalBuilder`・`FunctionalModel`・`Node`・`save_functional_model`・`load_functional_model`）を、`compat::Sequential` へ活性化 9 種の `add_*` を公開した（追加のみ・`fandhe-ai =0.10.0` の既存 API は不変）。公開した識別子・反転したガード・確認依頼の判断は `docs/compat-api-scope.md` §5 の適用記録（#2679）と各決定記録の「#2679 実装記録」節を参照。活性化 9 層は `save_model`／ONNX export に未対応（manifest の kind が未承認のため `UnsupportedModel` で拒否）。CUDA／Metal 実機 parity は未実測。
**#2678 追記（Phase 4 の演算・自動微分を facade へ公開。#2631〜#2653・#2670 追記の「未公開」は当時のもの）**: ルート #2499 の 2026-10-07 ユーザー承認コメント（issuecomment-6033824965）に従い、`Var` の委譲メソッド（FFT・低精度 forward・逆三角／双曲線・非有限値・累積・順序統計・ヒストグラム／二分探索・形状・索引付き更新・テンソル積・pad モード・活性化 9 種）と、facade `Tape` の `bincount`・`bincount_weighted`・`jacobian`・`hessian`・`backward_detect_anomaly`、型 8 種（`FftNorm`・`StftPadMode`・`StftOptions`・`IstftOptions`・`QuantileInterpolation`・`ScatterReduceMode`・`PadMode`・`MeshgridIndexing`）のクレートルート再エクスポートを公開した（追加のみ・`fandhe-ai =0.10.0` の既存 API は不変）。**保留を維持**: 損失 3 本（`Reduction` の公開経路〈#2602〉待ち）・`Tape::gradcheck`／`GradcheckOptions`／`GradcheckReport`（facade シグネチャが記録に未記載。→ #2846 で記録・#2847 で公開）・行 12〜15（3D プーリング等。承認の対象外）。公開した識別子・反転したガードは `docs/compat-api-scope.md` §5 の適用記録（#2678）と各決定記録の「#2678 実装記録」節を参照。CUDA／Metal 実機 parity は未実測。

#1758 で追補を追記（`nn::Module` trait に `set_training`／`training`〈既定 no-op／`true`。無状態モジュールは全実装〈`Linear`・活性化関数群・`RmsNorm`／`LayerNorm`・`Softmax`／`LogSoftmax`・`MultiheadAttention`・`Rnn`／`Lstm`／`Gru`〉不変のまま・モードの正はコンテナが保持する契約〉・`named_parameters`〈struct フィールド名／accessor 名ベースの命名契約〉実装済み化。`compat::Sequential` に `set_training`／`train`／`eval`／`training`／`named_parameters`〈index 接頭辞契約・`trainable_parameters()` と同一順序〉を追加・facade 新規 `pub fn` 5 件。新規 `Op`／`BackendOps`／VJP／GPU カーネルなし・数値経路 bit 完全一致のため CUDA／Metal 実機 parity は対象外。`predict`／`forward_host` とモード〈Dropout 等の `training=False` 意味論〉の整合は #1603 へ申し送り）。
#1766 で追補を追記（`BackendOps::im2col`／`col2im` の CUDA 実装済み化。`crates/backend-cuda/src/{im2col.rs, kernels_im2col.rs}`。`conv2d` 自身は override せず `conv2d_with_fallback`／既存 VJP の段階的合成が CUDA `im2col`／`gemm_batched`／`col2im` へ自動的に到達する設計〈`autodiff` 側コード変更なし〉。im2col は算術を含まない純粋コピーのため 3 バックエンド bit 完全一致・col2im は CPU `f64` 逐次和と bit 完全一致〈CUDA は `double` ネイティブ〉・facade 新規公開面なし・GB10 実機での facade parity テスト（`crates/facade/tests/conv2d_backend_parity.rs::{cuda_conv2d_forward_matches_cpu, cuda_conv2d_backward_matches_cpu}`）は未実測のまま申し送り → CUDA〈GB10〉は 2026-09-16 に実測済み（forward pass・backward は CUDA reduction カーネル〈`kernels_reduce.rs`〉が GB10 の NVRTC で `identifier "INFINITY" is undefined` のコンパイルエラーとなり `Var::sum` が失敗するため判定不能＝FAIL 記録。演算自体の不一致は未観測。`docs/perf/logs/conv-realdevice-1771/cuda/`）。Metal 専用カーネルは #1644 へ引き継ぎ）。#1759 で追補を追記（`fandhe_ai_autodiff::nn::container::{ModuleList, Sequential}`〈PyTorch `nn.ModuleList`／`nn.Sequential` 相当〉実装済み化。`compat::Sequential` の層保持・Linear→ReLU 融合先読み走査（forward）・`set_training`／`training`／`named_parameters` を移設し、`compat::Sequential` を `inner: nn::Sequential` の薄いラッパーへ再構成。facade 新規公開面なし（`Module` trait 非公開のため `ModuleList`／`Sequential` は再エクスポートしない）・公開シグネチャ・数値挙動は不変〈既存 30 件のテストで bit 完全一致確認済み〉。ネストしたコンテナ内 `Linear` は compat の学習契約〈`bind`／`trainable_parameters`／`apply_parameters`・デバイス常駐経路〉に到達しない制限が残るが、facade からはネストを構築する経路自体が公開されていないため到達不能）。

#1767 で追補を追記（CUDA Conv1d 経路の検証済み化。`Var::conv1d`〈#1765〉は新規カーネルを持たない `conv2d` への reshape 併合のため、#1766 の CUDA `im2col`／`col2im` へ既に自動到達していたことをテストで固定——新規 `Op`／`BackendOps`／カーネル追加なし・facade 新規公開面なし。`crates/backend-cuda/tests/im2col_col2im_parity.rs::CASES` へ 1d 形状〈`H=1`・`kh=1`〉6 件を追加し `LaunchShape::derive`／`ops.rs` の `N=0` 早期リターンを 1d でも driver 非接触テストで確認。`crates/facade/tests/conv1d_backend_parity.rs` に `cuda_conv1d_backward_matches_cpu`〈REQ-2 複合判定〉・`cuda_conv1d_matches_manual_reshape_conv2d_bit_exact`〈同一 CUDA tape 上で `conv1d` と手動 reshape `conv2d` が forward／backward とも bit 完全一致する「特化」契約の直接検証〉・groups＋dilation forward parity を追加。CUDA／Metal 実機での facade parity テストは未実測のまま `docs/perf/logs/cuda-conv1d-1767/` へ申し送り → CUDA〈GB10〉は 2026-09-16 に実測済み（forward pass〈`cuda_conv1d_forward_matches_cpu`／`cuda_conv1d_forward_matches_cpu_groups_dilation`〉。backward〈`cuda_conv1d_backward_matches_cpu`〉および conv1d↔conv2d bit 一致〈`cuda_conv1d_matches_manual_reshape_conv2d_bit_exact`〉は同じ CUDA reduction カーネルの NVRTC `INFINITY` 未定義エラーにより `Var::sum` が失敗し判定不能＝FAIL 記録。演算自体の不一致は未観測。`docs/perf/logs/conv-realdevice-1771/cuda/`）。

#1603 で追補を追記（`nn.Dropout` 実装済み化。`Var::dropout(p, training)`〈inverted dropout。`torch.nn.functional.dropout` 相当〉・`tape::Op::Dropout`・`nn::Dropout`〈`p`／`training` を保持し `Module::set_training`／`training` を実際にオーバーライドする本クレート内実装で唯一の層〉・`compat::Sequential::add_dropout`〈facade 新規 `pub fn` 1 件〉。マスク生成は `crate::grad::dropout_mask` がホスト側のグローバル RNG（`fandhe_ai_tensor_core::rng::rand`。#1602）を経由し、forward／backward とも既存必須メソッド `BackendOps::mul` への単一乗算に帰着するため新規 `BackendOps` メソッドは追加していない（当初の想定は「RNG 契約設計＋マスク適用 Op〈train/eval モード分岐〉＋VJP」〈338 行目〉だったが、実装の結果 `BackendOps` trait 自体の拡張は不要と判明）。`predict`／`forward_host` とモードの整合は「コンテナの `training` フラグを尊重する」方式〈PyTorch `model(x)` と同じ。Keras の常時推論モードは不採用〉で確定。CUDA／Metal 実機での facade parity テストは未実測のまま Mac／GB10 セッションへ申し送り → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・CUDA〈GB10〉は引き続き未実測）。#1754 で追補を追記（`Tensor<T>` の `Debug`／`Display`〈打ち切り付き値プレビュー〉実装済み化。`tensor-core::tensor_fmt`〈非公開モジュール〉・facade 新規公開面なし〈既存 `pub use fandhe_ai_tensor_core::Tensor` 経由でそのまま到達〉・`Tape: Debug`〈`docs/public-api-design.md` §7 の既存公開契約〉越しの出力サイズ有界性〈PyTorch `torch.set_printoptions` 既定と同値の `threshold=1000`／`edgeitems=3`〉を確認済み。safetensors save／load の facade 再公開自体は `onnx-interop` の publish 承認前提が未充足のため段階 0 のまま変更なし。`docs/facade-safetensors-exposure-decision.md` 参照）。
#1732 で追補を追記（`nn.BatchNorm2d` 行を CPU 実装済み化。`Var::batch_norm`／`batch_norm_with_batch_stats`／`batch_norm_infer`・`tape::Op::BatchNorm`〈`fixed_stats: Option<(Tensor<f32>, Tensor<f32>)>` payload で train／eval を切替〉・`BackendOps::batch_norm_train`／`batch_norm_infer`〈既定 `Unsupported`〉・`nn::BatchNorm1d`／`BatchNorm2d`〈本クレート内で初めて `Module::set_training`／`training` を実際にオーバーライドするモード依存層。running stats は `RefCell` で保持し `named_parameters` には含めない〉。縮約順序は LayerNorm（#1596）の `warp_reduce_f64` butterfly 契約をチャネル方向の `M=n*spatial` 要素へ適用・CPU カーネルとホスト参照実装は bit 完全一致。facade 新規公開面なし〈`Var::batch_norm*` は既存 `Var` 再エクスポート経由〉。CUDA／Metal 専用カーネルは #1735／#1736 へ引き継ぎ。`docs/batch-norm-ops-design.md`）。

#1752 で追補を追記（`state_dict()`/`load_state_dict()` 実装済み化。`nn::Module` trait に `set_parameter`〈defaulted・既定 `Err`。`Linear`／`RmsNorm`／`LayerNorm`／`MultiheadAttention`／`Rnn`／`Lstm`／`Gru`／`ModuleList`／`Sequential` で実装〉・`state_dict`／`load_state_dict`〈defaulted。`named_parameters`／`set_parameter` の上に組む合成のみ・`HashMap<String, Tensor<f32>>`・strict・two-pass アトミック〈パス 1 でキー集合完全一致・shape 完全一致を検証してから、全通過後のパス 2 で書き戻す。`compat::Sequential::apply_parameters` の #294／#426 と同型の不変条件〉〉を追加し、`compat::Sequential::state_dict`／`load_state_dict`〈facade 新規 `pub fn` 2 件〉へ 1 行委譲。数値経路（`Op`／`BackendOps`／VJP）を一切追加しない機構のため CPU での bit 完全一致を統合テストで確認済み・CUDA／Metal 実機 parity は数値経路非依存のため対象外。safetensors save／load の facade 再公開は #1754 が対象）。

#1761 で追補を追記（`compile()`／`fit()`／`evaluate()` 最小版実装済み化。`compat::{Loss, Optimizer, FitConfig, History, FitTarget}`・`Sequential::{compile, is_compiled, fit, evaluate}`。`Sequential::bind`／`fandhe_ai::optim`／`fandhe_ai::data::DataLoader`／`Var::mse_loss`／`cross_entropy_loss` の合成のみで新規 `Op`／`BackendOps`／VJP なし・CPU `tape()` 固定。正しさは手動学習ループとのパラメータ・loss 系列 bit 完全一致で検証。callbacks／`validation_data`／metrics／LR スケジューラ連携は #1763 へ引き継ぎ）。

#1768 で追補を追記（`BackendOps::im2col`／`col2im` の Metal 実装済み化。`crates/backend-metal/src/{im2col.rs, im2col_model.rs, shaders/im2col.metal}`。`conv2d` 自身は override せず `conv2d_with_fallback`／既存 VJP の段階的合成が Metal `im2col`／`gemm_batched`／`col2im` へ自動的に到達する設計〈`autodiff` 側コード変更なし〉。im2col は算術を含まない純粋コピーのため 3 バックエンド bit 完全一致・col2im は CPU `f64` 逐次和と bit 完全一致〈Metal は binary64 ソフトウェアエミュレーション。`Im2colDims`〈19 × `uint`〉を 1 回の `setBytes` でまとめて渡す方式〉・facade 新規公開面なし・M4 Max 実機での facade parity テスト（`crates/facade/tests/conv2d_backend_parity.rs::{metal_conv2d_forward_matches_cpu, metal_conv2d_backward_matches_cpu}`）は未実測のまま申し送り → Metal〈M4 Max〉は 2026-09-16 に実測済み（forward pass・backward は Metal tape 上の loss 縮約 `Var::sum` が `MetalBackendOps::sum` 未実装の `Unsupported` を返すため判定不能＝FAIL 記録。演算自体の不一致は未観測。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md` §3.1）・CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み（#1766 の CUDA `im2col`／`col2im` 実装が forward pass・backward は CUDA reduction カーネルの NVRTC `INFINITY` 未定義エラーにより判定不能＝FAIL 記録。`docs/perf/logs/conv-realdevice-1771/cuda/`）。Metal Conv1d 経路の実機検証は #1769 へ引き継ぎ）。
#1769 で追補を追記（Metal Conv1d 経路〈`Var::conv1d`〉を検証済み。origin/main 時点で `Var::conv1d`（#1765）は `Var::conv2d` への reshape 併合のみで新規 `Op`／`BackendOps`／カーネルを持たず、Metal `BackendOps::im2col`／`col2im`（#1768）は形状汎用カーネルのため 1d 形状（`H=1`・`kh=1`）もそのまま処理する構造が既に成立していた。本イシューは `crates/backend-metal/src/im2col_model.rs::CASES` へ `tests/im2col_col2im_parity.rs::CASES` と同一の 1d 形状 6 件を追加（Linux CI で回る唯一の 1d 実効検証）・`ops.rs` の N=0 早期リターンを 1d 形状で確認するテスト 2 件・`crates/facade/tests/conv1d_backend_parity.rs` へ Metal 版 3 テスト（backward parity・`conv1d`↔手動 reshape `conv2d` の bit 完全一致・groups＋dilation forward parity）を追加。facade 新規公開面なし・M4 Max 実機実測は未実施のまま `docs/perf/logs/metal-conv1d-1769/` へ申し送り → Metal〈M4 Max〉は 2026-09-16 に実測済み（forward pass・backward は Metal tape 上の loss 縮約 `Var::sum` が `MetalBackendOps::sum` 未実装の `Unsupported` を返すため判定不能＝FAIL 記録。演算自体の不一致は未観測。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md` §3.1）・CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み（#1767 と同一の conv1d backward・conv1d↔conv2d bit 一致 判定不能＝FAIL 記録。`docs/perf/logs/conv-realdevice-1771/cuda/`））。
#1735 で追補を追記（CUDA `batch_norm_train`／`batch_norm_infer` 実装済み化。`kernels_batch_norm.rs`〈train／infer 2 カーネル。1 warp = 1 channel・`double` アキュムレータ〉・`CudaBackendOps::batch_norm_train`／`batch_norm_infer`。`i32` 上限超過のみ `Unsupported` でホストフォールバック・facade 新規公開面なし・GB10 実機 parity は未実測のまま申し送り → CUDA〈GB10〉は 2026-09-16 に実測済み（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`））。#1736 で追補を追記（`nn.BatchNorm2d` 行を Metal 実装済み化。`shaders/batch_norm.metal`（train／infer 2 カーネル。soft-f64 方式——issue 題名の Neumaier＋scale/ssq は `layer_norm.metal`〈#1596〉が反例により不採用へ転換した経緯を踏襲し実装時点から不採用）・`MetalBackendOps::batch_norm_train`／`batch_norm_infer`。CPU との bit 一致は主張せず REQ-2 統一複合判定で検証。facade 新規公開面なし・M4 Max 実機実測は未実施のまま `docs/perf/logs/metal-batch-norm-1736/` へ申し送り → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）。`docs/batch-norm-ops-design.md` §9）。 
#1770 で追補を追記（`nn::Conv2d`／`nn::Conv1d` 層・`compat::Sequential::add_conv2d`／`add_conv1d` 実装済み化。`Module::as_conv2d`／`as_conv1d`〈各 `_mut` 込み〉フック・学習経路〈`trainable_parameters`／`bind`／`SequentialVars::forward`／`trainable_vars`／`trainable_grads`／`apply_parameters`〉を Conv 層対応へ拡張。デバイス常駐経路は Conv 層を含む `Sequential` を fail-closed 拒否のまま対象外。facade 新規公開面は `add_conv2d`／`add_conv1d` の 2 件のみ・CUDA／Metal 実機での facade parity テストは未実測のまま Mac／GB10 セッションへ申し送り → CUDA〈GB10〉は 2026-09-16 に実測済み（`nn_conv_backend_parity` 6 件中 5 passed・1 failed〈`cuda_sequential_conv1d_matches_manual_reshape_conv2d_bit_exact`。CUDA reduction カーネルの NVRTC `INFINITY` 未定義エラーにより `Var::sum` が失敗し判定不能＝FAIL 記録〉。`docs/perf/logs/conv-realdevice-1771/cuda/`）。#1771 で追補を追記（#1766〜#1770 の実行手順・事前登録判定規則を `docs/perf/logs/conv-realdevice-1771/` へ統合し、nn 層（`compat::Sequential`）の backward・Conv1d・「特化」契約〈conv1d と手動 reshape conv2d の bit 完全一致〉・学習ループ〈record-only〉を対象とする `#[ignore]` テスト 12 件（CUDA／Metal 各 6 件）を `crates/facade/tests/nn_conv_backend_parity.rs` へ追加。facade 新規公開面なし・CUDA／Metal 実機実測は本エージェント実行環境に実機なしのため未実施のまま親 #1645 を受け皿として GB10／Mac セッションへ申し送り → Metal〈M4 Max〉は 2026-09-16 に実測済み（forward pass・backward は Metal tape 上の loss 縮約 `Var::sum` が `MetalBackendOps::sum` 未実装の `Unsupported` を返すため判定不能＝FAIL 記録。演算自体の不一致は未観測。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md` §3.1）・CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み（`nn_conv_backend_parity` 6 件中 5 passed・1 failed〈`cuda_sequential_conv1d_matches_manual_reshape_conv2d_bit_exact` が CUDA reduction カーネルの NVRTC `INFINITY` 未定義エラーにより判定不能＝FAIL 記録〉。`docs/perf/logs/conv-realdevice-1771/cuda/`）。
#1763 で追補を追記（callbacks〈`EarlyStopping`／`ModelCheckpoint`〉・`validation_data`・LR スケジューラ連携実装済み化。`compat::{Callback, EarlyStopping, ModelCheckpoint, LrSchedule, Monitor, MonitorMode}`・`Sequential::fit_with_callbacks`・`fandhe_ai::optim::{Sgd, AdamW, Adam}::set_lr`〈学習率更新 API〉新設。テンソル演算を一切追加しないホスト側状態機械のみのため新規 `Op`／`BackendOps`／VJP／カーネルなし。facade 新規公開面は上記型・メソッドのみ。正しさは手動ループとの bit 完全一致で検証（`crates/facade/tests/compat_sequential_callbacks.rs`）。設計判断は `docs/compat-callbacks-design.md`。metrics は引き続き対象外のまま）。
#1728 で追補を追記（§2.7「Pooling（Max/AvgPool）」の CPU 実装済み化。`Var::max_pool2d`／`max_pool1d`／`avg_pool2d`／`avg_pool1d`／`adaptive_avg_pool2d`／`adaptive_avg_pool1d`・`nn::{MaxPool1d, MaxPool2d, AvgPool1d, AvgPool2d, AdaptiveAvgPool1d, AdaptiveAvgPool2d}`・`tape::Op::MaxPool2d`／`Op::AvgPool2d`／`Op::AdaptiveAvgPool2d`〈`is_checkpoint_eligible=false`・`push_eager` 常時実体化〉・`BackendOps::max_pool2d`／`avg_pool2d`／`adaptive_avg_pool2d`〈既定 `Unsupported`〉・`tensor-core::{Pool2dParams, pool_out_len, pool2d_out_shape, adaptive_pool2d_out_shape, adaptive_window}`。MaxPool の VJP は `[N·C, H·W]` へ reshape してから `scatter_add`（`ScatterReduce::Add` の決定的集約契約）・索引域外は `AutodiffError::Backward` で fail-closed 拒否。AvgPool／AdaptiveAvgPool の VJP は出力 major ループの `f64` アキュムレータ配列（入力 major ループと同一の加算順であることを doc comment に導出記録）。MaxPool は forward（値・索引）・backward とも CPU 参照実装とホストフォールバック（`eval::*`）で bit 完全一致・AvgPool／AdaptiveAvgPool も `f64` 縮約契約が一致するため同じく bit 完全一致。facade 新規公開面なし（既存 `Var` 再エクスポート経由）。CUDA／Metal 専用カーネルは #1729／#1730 へ引き継ぎ〈既定 `Unsupported` → ホストフォールバックのため機能的には到達可能〉。設計は `docs/pooling-ops-design.md` §15）。#1729／#1730 マージ後の追従 PR（#1607 ツリー）で `ops.rs::CudaBackendOps`／`MetalBackendOps` への override 配線を完了し、本番経路がカーネル実装（既定 `Unsupported` フォールバックではなく専用カーネル）へ到達するよう修正した（CUDA／Metal 実機での数値実測は未実施のまま申し送り → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。facade 配線経由の `facade_pooling_backend_parity.log` 3 pass・`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み（pass。facade 配線経由の `facade_pooling_backend_parity.log` 3 pass・`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`））。
#1760 で追補を追記（`compat::Sequential::add_layer_norm`／`add_rms_norm`／`add_batch_norm1d`／`add_batch_norm2d`／`add_embedding`／`add_multihead_attention` 実装済み化。`nn::Module` trait への `as_layer_norm`／`as_rms_norm`／`as_batch_norm1d`／`as_batch_norm2d`／`as_embedding`／`as_multihead_attention`〈`_mut` 込み。defaulted・非破壊拡張〉フック追加・`Embedding` への `impl Module` 新設（f32 `Var` 入力を厳格に整数 id へ変換する `EmbeddingVars::forward_from_var` 経由。`nn/embedding.rs` の「`Module` trait は実装しない（確定判断）」節を解消）・`compat::Sequential` の `bind`／`trainable_parameters`／`apply_parameters`〈`Module::set_parameter` による in-place 更新で BatchNorm の running stats／`num_batches_tracked`／`training` を保持〉／常駐経路ガード（`contains_conv_layer` → `contains_resident_unsupported_layer` 改名・拡張）への結線まで実装済み。新規 `Op`／`BackendOps`／VJP／カーネルなし〈既存 `Var::layer_norm`／`rms_norm`／`batch_norm_*`／`embedding`・既存 `matmul`／`transpose`／`masked_fill`／`softmax` の合成のみ〉・facade 新規公開面は `add_*` 6 件のみ。CUDA／Metal 実機での facade parity は未実測のまま Mac／GB10 セッションへ申し送り → Metal〈M4 Max〉は 2026-09-16 に実測済み（pass。`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md`）・CUDA〈GB10〉は引き続き未実測 → CUDA〈GB10〉も 2026-09-16 に実測済み（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`）〈`crates/facade/tests/compat_sequential_layers_backend_parity.rs`〉）。
#1729 で追補を追記（Pooling（Max/AvgPool）行の CUDA 実装状況を追記。`crates/backend-cuda/src/{pooling, kernels_pooling}.rs` に MaxPool2d／AvgPool2d／AdaptiveAvgPool2d の forward カーネル 3 種を実装済み（`docs/pooling-ops-design.md` §5／§7 の数値契約〈MaxPool は先勝ち決定的タイ規則＋NaN 伝播で算術なしの純粋選択・Avg 系は `double` 逐次加算＋1 回 `float` downcast〉を CUDA 上で実装し、`pooling_model.rs`〈ホスト Rust 逐語モデル〉と値・索引とも bit 完全一致）。実装時点で兄弟イシュー #1728（`backend-cpu`。共有基盤 `Pool2dParams`・`BackendOps` 3 メソッド・出力 shape 関数）が `main` に未マージだったため、`CudaPooling` はプリミティブ引数で自己完結し `ops.rs::CudaBackendOps` への override 配線を持たない（#1728 マージ後の追従 PR へ引き継ぐ）。facade 新規公開面なし・GB10 実機実測は未実施のまま `docs/perf/logs/cuda-pooling-1729/` へ申し送り → CUDA〈GB10〉は 2026-09-16 に実測済み（pass。`docs/perf/logs/cuda-realdevice-phase2-2026-09-16/README.md`））。
#1896 で追補を追記（`MetalBackendOps::sum` を `context_cache::cached_reduce` 経由で `reduce::MetalReduce`（#1895）へ結線済み化。`Var::sum`／`Var::mean`／`sum_dims`／`Op::Mean` 再計算・`TypedOps<f16|bf16>::sum` が Metal 上で到達可能になった（コード変更は `typed_f16.rs`／`typed_bf16.rs` に及ばず委譲先の実装差し替えのみで自動有効化。`max`／`min` は引き続き `Unsupported`）。facade 新規公開面なし。`Var::sum` のホストフォールバックは実装せず段階 0（`docs/backend-metal-reduce-sum-design.md` §10。未承認）。2026-09-16 に判定不能だった 11 テスト（`docs/perf/logs/metal-realdevice-phase2-2026-09-16/README.md` §3.1）の再実測は未実施のまま `docs/perf/logs/metal-reduce-sum-wiring-1896/README.md` へ申し送り）。
#1946 で追補を追記（custom autograd Function〈案 B〉を内部クレート限定（`docs/autodiff-custom-function-decision.md` §12.5 (a)）で実装済み化。`fandhe_ai_autodiff::{CustomFunction, Tape::custom}`・`tape::Op::Custom { inputs, func }`〈`is_checkpoint_eligible=false`・`for_each_input` は `inputs` 全件 yield・`push_eager` 常時実体化〉。`grad::vjp` へ既存演算を一切変更せずに 1 腕のみ追加。自作 `CustomRelu` と組み込み `Var::relu` の forward／`dx`／`dw` が bit 完全一致することで検証済み（`crates/autodiff/tests/custom_function.rs`）。facade 公開面（`fandhe_ai::CustomFunction` 再エクスポート・facade `Tape::custom` 転送）は§12.5 (b) 未承認のまま対象外——`crates/facade/tests/api_surface.rs` の否定ガード 2 件で機械固定。CUDA／Metal は常に host 実行のため実機 parity は対象外。`create_graph`（#1942／#1943）との関係は `Op::supports_create_graph()` が `Op::Custom` に `false` を返すことで非対応・型付き `Err(Backward)` に fail-closed 拒否される〈`docs/autodiff-custom-function-decision.md` §14〉）。
#1950 で追補を追記（LayerNorm／RMSNorm backward の CUDA カーネル実装済み化。`fandhe_ai_tensor_core::BackendOps::rmsnorm_backward`／`layer_norm_backward`〈既定 `Unsupported`〉を新設し、`fandhe_ai_autodiff::grad::vjp` の `Op::RmsNorm`／`Op::LayerNorm` 分岐がこれを優先・`Unsupported` のときのみ既存のホスト参照実装（`rmsnorm_vjp_rows`／`layer_norm_vjp_rows`）へフォールバックするよう結線。CUDA 実装（`crate::norm_backward::CudaNormBackward`。recompute-in-backward・forward カーネルとは独立）は dx（1 warp = 1 行・`double` アキュムレータ）・dw／db（列方向 grid-stride・`.claude/rules/coding-rust.md` の長軸縮約契約）の 2 段カーネル構成。forward・既存の学習ループ専用 backward API（`CudaRmsNorm::run_rmsnorm_bwd_f32`。#596）は無変更のまま維持・facade 新規公開面なし。dx は行内縮約順序が host 参照実装と異なるため REQ-2 統一複合判定（bit 一致は非主張）。CPU／Metal はこの default をオーバーライドしないため引き続きホスト VJP へフォールバックする経路自体は維持されるが、**既存挙動が bit 完全一致で不変というわけではない**（Metal backward カーネルは #1953 のスコープ）。GB10 実機実測は未実施のまま `docs/perf/logs/cuda-norm-backward-1950/` へ申し送り → **CUDA〈GB10〉は 2026-09-18 に実測済み**（`norm_backward_parity` 5/5 pass・facade `norm_backend_parity` `cuda_` 4/4 pass・非後退確認 3 バイナリ 9/9 pass。`docs/perf/logs/cuda-norm-backward-1950/README.md`「記入欄」・全群 330 pass／12 FAIL は `docs/perf/logs/cuda-realdevice-phase4-2026-09-18/README.md`））。PR #1995（codex-review P1／P2 是正）で dx カーネルの行内縮約順序に関する記述を精密化: `dot`／`sum_dxhat`（符号付き項の行内総和）は host 参照実装（`rmsnorm_vjp_rows`／`layer_norm_vjp_rows`）自体を先頭からの単純逐次和から GPU の butterfly 縮約順序（`eval::warp_reduce_f64`）へ変更して相殺入力での REQ-2 逸脱を解消済みであり、この変更はオーバーライドしない CPU・Metal 経路にもそのまま適用されるため、相殺入力（`dy = [1e20, 1.0, -1e20, 0.0, ...]`）では CPU・Metal の `dx[1]` も従来の `1.0` から `0.96875` へ変わる（`docs/norm-ops-design.md` §10 参照）。`rstd` 導出の二乗和（符号なし項のみ）は対象外のまま単純逐次和を維持するため dx 全体としては引き続き bit 一致を非主張（同 §10）。
#1949 で追補を追記（`log_softmax` backward の CUDA 専用カーネル実装済み化。`BackendOps::log_softmax_backward`〈非破壊拡張・既定 `Unsupported`〉・`crates/backend-cuda/src/{kernels_log_softmax_backward.rs, log_softmax_backward.rs}`〈1 warp = 1 行・`Σ_dim(g)` は lane 0 のみが `i` 昇順で逐次和する方式（`double` アキュムレータ）で縮約し、ホスト参照実装〈`grad::log_softmax_vjp_along` の添字昇順逐次和〉と完全同順にする。当初採用していた `__shfl_xor_sync` butterfly reduction は加算順序がホストと異なり、大きさの近い符号違いの値が相殺する入力（例: `logits=[0,0,0,0]`・`g=[1e20,-1e20,1,0]`）で桁落ちの位置がずれ dx の一部要素が REQ-2 統一複合判定を外れる具体例が判明したため撤回した〉・`ops.rs::CudaBackendOps::log_softmax_backward`〈`row_softmax_layout` で非最終軸を `Unsupported` に区別・`softmax` オーバーライドと同型〉・`crates/autodiff/src/grad.rs::vjp` の `Op::LogSoftmax` 分岐を `Op::NllLoss` と同型の 3 分岐（`Ok`／`Unsupported` フォールバック／その他エラー伝播）へ変更。forward（`Var::log_softmax`・`BackendOps::log_softmax`・CUDA `softmax` forward）は無変更のまま bit 同一・CPU／Metal 側の backward は既定 `Unsupported` のままホストフォールバック維持。`expf` の丸め差異は残るため bit 完全一致は主張せず REQ-2 統一複合判定で検証（tolerance／baseline 不変）。facade 新規公開面なし。GB10 実機実測は未実施のまま `docs/perf/logs/cuda-log-softmax-backward-1949/README.md` へ申し送り → **CUDA〈GB10〉は 2026-09-18 に実測済み**（`log_softmax_backward_parity` 4/4 pass〈相殺反例・run-to-run bit 同一を含む〉・facade `softmax_backend_parity` 3/3 pass。`docs/perf/logs/cuda-log-softmax-backward-1949/README.md`「記入欄」・全群 330 pass／12 FAIL は `docs/perf/logs/cuda-realdevice-phase4-2026-09-18/README.md`））。

#1948 で追補を追記（§2.5「Var 演算」の `argmax`／`argmin` 行の CUDA 実装状況を更新。イシュー #1720 追補で「CUDA は GPU カーネル未実装（明示 `Unsupported`）」としていた状態を解消し、`arg_reduce::CudaArgReduce`（`kernels_arg_reduce.rs`／`arg_reduce.rs`。`reduce.rs::CudaReduce` とは別ハンドルへ分離——`sum`／`max`／`min` の初回コンパイルコストに 6 カーネルを相乗りさせないため）として単一軸・全軸（2 段チャンク分割方式）のネイティブカーネルを実装した。走査契約（タイは最初の添字・NaN は bit パターン直接検査で無視）は添字選択のみで浮動小数点演算を伴わないため結合順序に依存せず、CPU 参照実装（`backend-cpu::reduction::argmax`／`argmin`）と**添字完全一致**する（`f64` アキュムレータ契約とは無関係の別系統）。`ops.rs::CudaBackendOps::argmax`／`argmin` は `arg_reduce_dispatch` 経由で委譲し、通常経路では `Unsupported` を返さない（`Var::argmax`／`argmin` の `argext_with_fallback` は `Unsupported` 限定でホストへ迂回する契約のため、CUDA 経路のフォールバック条件は `CudaUnavailable`〈環境不在。この場合はそのまま `Err` として伝播し `Unsupported` 経由のホスト迂回は発火しない〉に加え、カーネル引数 `int` 上限〈`i32::MAX`〉超過の巨大テンソル〈`CudaError::ArgReduceSizeLimitExceeded`。PR #2005 の Cursor Bugbot 指摘を受け是正・`map_reduce_error` が本 variant のみ `Unsupported` へ写像しホストフォールバックへ委ねる〉のときに発火する）。facade 新規公開面なし。Linux 実行可能な単体テスト（ホストモデル vs CPU 参照実装の突合・`arg_all_plan` の網羅性検証・静的カーネルソース検査・`ArgReduceSizeLimitExceeded` の分類固定テスト）は green・GB10 実機実測（`crates/backend-cuda/tests/reduce_parity.rs::argmax_and_argmin_*`）は未実施のまま `docs/perf/logs/cuda-argmax-argmin-1948/README.md` へ申し送り → **CUDA〈GB10〉は 2026-09-18 に実測済み**（`argmax_and_argmin_*` 5/5 pass・添字完全一致・run-to-run bit 同一。`docs/perf/logs/cuda-argmax-argmin-1948/README.md`「実測結果」・全群 330 pass／12 FAIL は `docs/perf/logs/cuda-realdevice-phase4-2026-09-18/README.md`）。Metal は #1951 でネイティブカーネル実装済み（下記 #1951 追補参照）。
#1951 で追補を追記（§2.5「Var 演算」の `argmax`／`argmin` 行を更新。Metal `argmax`／`argmin` を `crate::reduce::MetalReduce` の argext カーネル（全要素 2 段・単一軸 1 段。`argext_all_chunked` の等価性証明・NaN 除外／±0 同値化した整数ビットキー比較。`docs/backend-metal-reduce-sum-design.md` §11）へ結線済み化（`ops.rs::MetalBackendOps::argmax`／`argmin` の明示 `Unsupported` を解消）。CPU 参照実装〈`fandhe_ai_backend_cpu::reduction::{argmax, argmin}`〉と添字完全一致する契約。facade 新規公開面なし。CUDA は #1948 で `arg_reduce::CudaArgReduce` として先行実装済み（本イシューの本文執筆時点では #1948 は未マージだったため「引き続き `Unsupported`」としていたが、マージ後は CUDA・Metal とも argmax／argmin のネイティブカーネルを持つ）。M4 Max 実機実測は本実装エージェント実行環境〈Linux〉に Apple Silicon 実機への到達手段がなく未実施のまま `docs/perf/logs/metal-argext-1951/README.md` へ申し送り）。

#1941 で §2.11「高階微分（`grad of grad`）」行の実装状態は「なし」のまま不変（コード変更なし）だが、設計記録（`docs/autodiff-higher-order-grad-decision.md`。#1622）を前提 issue（#1593／#1597／#1599／#1601／#1612。いずれも CLOSED 確認済み）完了後の HEAD へ更新し、主案 A-2（子テープ方式）の `create_graph` API 契約案・`Op` enum 69 variant 全体の対象／非対象／保留分類を確定した。段階 0（非対応の明文化）から段階 1（設計確定・実装未着手）へ位置づけを更新。実装着手はユーザー承認（同 doc §10）が前提のまま。
#1959 で追補を追記（Adam／AdamW を `DeviceParamStore` の常駐 step へ結線済み化。`BackendOps::adam_step_device(_tracked)`・`AdamStepConfig`・`DeviceParamStore::step_adam`／`step_adamw`・facade `Tape::step_device_param_store_adam`／`_adamw`。CPU 実装はホスト参照実装〈`Adam::step`／`AdamW::step`〉と bit 完全一致・facade 新規公開面は上記 2 メソッドのみ・CUDA／Metal カーネルは未実装のまま `docs/perf/logs/adam-device-step-1959/` へ申し送り）。

#1942 で §2.11「高階微分（`grad of grad`）」行を部分実装済みへ更新（`Tape::backward_create_graph`・`CreateGraphResult`〈`crates/autodiff/src/create_graph.rs`。内部クレート限定・`fandhe_ai_autodiff` 非公開の facade 再エクスポートなし〉。elementwise／sum 系 11 variant（`Leaf`・`Add`・`Mul`・`Relu`・`Exp`・`Tanh`・`Sigmoid`・`Sum`・`Mean`・`Reshape`・`BroadcastTo`。`Op::supports_create_graph()` 網羅 match で判定）のみが対象で、`MatMul` 等の残る対象 Op・facade 公開（同 doc §10 承認事項 5）は未承認のまま後続イシューへ引き継ぎ。正しさは有限差分突合〈1 階解析勾配 `Tape::backward` の中央差分。`create_graph` を経由しない独立経路〉・代表的合成の閉形式突合で検証済み〈`crates/autodiff/tests/create_graph.rs`〉。CUDA／Metal 実機実測は未実施のまま申し送り）。#1943 で同行を更新（`Op::MatMul`〈**rank 2 × rank 2 限定**。rank≥3 は入口検査 `validate_ancestors` が型付き `Err` で事前拒否〉を対象へ追加し累計 12 variant。`nn::Linear`〈`MatMul`→`Add` bias〉経由の 2 階微分・小型 MLP〈`Linear`→`tanh`→`Linear`〉の HVP〈ヘッセ・ベクトル積〉を、`create_graph` を経由しない独立な方向微分の中央差分と突合して検証済み〈`crates/autodiff/tests/create_graph.rs`。tolerance 変更なし〉。resident グラフ（`DeviceParamStore`）に対する拒否を、素の `Tape::backward` が返す誤誘導的な `InvalidArgument` より前に構造的検査で型付き `Backward` エラーとして返すよう入口の実行順序を調整（`crates/autodiff/src/optim/device_store.rs::tests::create_graph_rejects_resident_path_with_typed_error`）。facade 新規公開面なし・CUDA／Metal 実機実測は未実施のまま Mac／GB10 セッションへ申し送り）。

#1961 で追補を追記（AMP 行を更新。`compat::Sequential::compile_with_amp`（`compat::{AmpConfig, AmpDType}`）実装済み化。Linear 限定の低精度 forward（`linear_forward_low_precision`・#1960）と `GradScaler`（#1721／#1722）を統合し、`fit` の 1 step を「低精度 forward → scale_loss → backward〈常に f32〉→ unscale → skip 判定 → optimizer step → update」の順で実行する opt-in 経路。`SequentialVars::forward`（`sequential.rs`）を精度指定可能な `forward_with_precision`（`low_precision: Option<ScalarDType>`）へ内部実装化し、`None` 時は既存演算列と bit 同一。facade 新規公開面は `AmpConfig`／`AmpDType`（`#[non_exhaustive]`）・`Sequential::compile_with_amp`／`amp_loss_scale` の 4 件のみ（`ScalarDType` 自体は非公開のまま）。正しさは手動 `GradScaler`＋`linear_forward_low_precision` ループとのパラメータ・loss 系列 bit 完全一致（`crates/facade/tests/compat_sequential_fit_amp.rs`。skip／backoff・状態継続・検証失敗時の compiled 保持を含む）と、MNIST 規模（784→256→10・batch 64・20 step）での f32 比 REQ-2 統一複合判定（`crates/facade/tests/mnist_amp_low_precision_parity.rs`。F16／Bf16 とも `fail_count=0/20` で達成）で検証済み。学習ループ例は `crates/facade/tests/optim_amp_low_precision_fit.rs`。`evaluate`／`predict`・`DeviceParamStore` 常駐経路・backward の低精度化は引き続き対象外。設計記録は `docs/autodiff-low-precision-linear-design.md` §7・`docs/compat-fit-evaluate-design.md` §4）。

#1955 で追補を追記（§2.7 の「RNN/LSTM/GRU」行〈269 行〉はスナップショット不変のまま、facade 公開状況を更新: 内部クレート実装は #1647 で完了済み・**facade 公開は本イシューで完了**〈`fandhe_ai::nn::rnn`。`Rnn`／`Lstm`／`Gru`・`RnnSeqOutput`／`LstmSeqOutput`・`RnnCellVars`／`LstmCellVars`／`GruCellVars` の 8 型純再エクスポート＋`Tape::rnn_forward_seq`／`lstm_forward_seq`／`gru_forward_seq`〈生 `Tape` 引数を取る `forward_seq` への薄い委譲入口〉〉。`compat::Sequential::add_rnn`／`add_lstm`／`add_gru` は追加しない（承認スコープ「選択肢 C」。`Var → Var` 平坦鎖と `forward_seq` の構造的不整合）。`RnnCell`／`LstmCell`／`GruCell`・`Module` trait は facade 非到達のまま（意図した制限）。正しさは facade 経由〈`fandhe_ai` のみ import〉と内部クレート直接呼び出しの CPU forward・backward bit 完全一致で検証済み〈`crates/facade/tests/nn_rnn_facade_bit_identity.rs`〉。CUDA／Metal 実機での facade parity テストは未実測のまま Mac／GB10 セッションへ申し送り。設計・承認記録は `docs/compat-api-scope.md` §5「適用記録（経路 2。イシュー #1955）」・`docs/autodiff-rnn-cell-tape-design.md` §9 参照）。

#1962 で追補を追記（§2.16「推論・その他」へ KV キャッシュ・トークナイザの 2 行を新設。KV キャッシュはなし（設計判断: `docs/facade-inference-serving-scope-decision.md` §6。「実装する」〈既存 `Var` 演算の合成のみで新規 `Op`／`BackendOps`／依存なし。§5 経路 2 承認待ちの起票案 K-1／K-2〉）・トークナイザはなし（同 doc §6。「非目標」〈PyTorch／TensorFlow 本体も同梱しない・許容依存区分外・自作は非信頼入力パース面を増やす〉）。`docs/autodiff-graph-optimization-scope-decision.md` §5 区分 B（グラフ最適化の延長候補）の HEAD 時点ゲート状況も同 doc §2.3 で更新し、B-1（GPU `run_fused` elementwise allowlist）のみ起票案として記録した。コード変更なし）。

#1957 で追補を追記（`compat::Sequential::add_max_pool2d`／`add_max_pool1d`／`add_avg_pool2d`／`add_avg_pool1d`／`add_adaptive_avg_pool2d`／`add_adaptive_avg_pool1d` 実装済み化。2026-09-17 issue コメントでユーザー承認済み〈選択肢 A・6 メソッド一括追加〉。`nn::Module` に `is_pooling(&self) -> bool`〈`as_relu` と同型の bool フック・既定 `false`〉を新設し Pooling 6 型でオーバーライド、`compat::Sequential::contains_resident_unsupported_layer` へ組み込み常駐経路〈`init_device_param_store`／`forward_resident`／`predict_resident`〉を fail-closed 拒否。新規 `Op`／`BackendOps`／VJP なし（#1728〜#1730 で実装済みの Pooling カーネルをそのまま通る合成のみ）。facade 新規 `pub fn` は 6 件のみ。正しさは `crates/facade/tests/compat_sequential_pooling.rs`（26 件。受入条件「`Sequential` 経由の出力が `Var::max_pool2d` 等の直接呼び出しと bit 完全一致」を 6 型すべてで確認・backward の勾配 bit 一致・無効引数の fail-fast・rank 不一致の拒否・パラメータ非寄与・学習ループでの loss 減少・常駐経路 fail-closed・train／eval 非依存）で検証済み。CUDA／Metal 実機での facade parity は `crates/facade/tests/compat_sequential_pooling_backend_parity.rs`〈`#[ignore]`〉として整備したが未実測のまま Mac／GB10 セッションへ申し送り。設計記録は `docs/pooling-ops-design.md` §16・`docs/compat-api-scope.md` §5「適用記録（経路 2。イシュー #1957）」を参照）。
#1939 で §2.12「dtype」の `float64`／`float16`／`bfloat16` 行を追記（`TypedOps<f64>`／`<f16>`／`<bf16>`〈8 演算限定：`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max`〉が facade 公開面へ到達可能になった。`fandhe_ai::{Scalar, ScalarDType, TypedOps}` の純再エクスポート＋`Tape::typed_ops_f64`／`_f16`／`_bf16`〈autodiff 内部クレートの薄い委譲を経由〉。`Var`／`Tape` autograd の dtype 一般化〈§8 のギャップ自体〉は引き続き未解消——本 issue が公開したのは既存 `Tensor<T>` 直接演算への到達経路のみで、`Var` 演算・VJP・勾配追跡は f32 固定のまま不変。facade は `half` 自体を再エクスポートせず、利用者は `fandhe_ai_tensor_core` 経由で `half::f16`／`half::bf16` を直接名指しする前提。CUDA／Metal 実機での facade 経由実測は未実施のまま申し送り。`docs/backend-dtype-dispatch-design.md` §16 参照）。
#1963 で追補を追記（対象 HEAD 時点の §1.9「リポ内非公開（`onnx-interop`。crates.io 非公開・facade から到達不可）」の crates.io 公開状況を更新。`onnx-interop` は `fandhe-ai-onnx-interop` として 7 クレート目の公開準備が完了し（2026-09-17 ユーザー承認・`docs/crates-io-publishing-order.md` §13）次回リリースサイクルから crates.io 公開対象になるが、facade からの ONNX／safetensors 再エクスポートは引き続き未提供のため「facade から到達不可」というギャップ自体は不変。§2 の ONNX import／safetensors／ONNX export 各行の facade 未接続状態も変更なし）。
**#2018 追記（ONNX export の facade 公開）**: 上記「ONNX export」行（346 行目）のスナップショット本文は不変のまま、`fandhe_ai::interop::onnx::{OnnxExportOptions, OnnxModel::to_bytes, OnnxModel::to_path}`（import 済みモデルの roundtrip export ラッパー限定。`compat::Sequential`／`nn` -> `ExportNode` 橋渡しは対象外）として facade から実装済み・到達可能になった（`docs/facade-onnx-export-exposure-decision.md` §14）。`OnnxError` に新規 variant は追加せず（`ExportError::UnsupportedOp` は既存 `OnnxError::UnsupportedOp` へ domain 修飾形で写像）・新規 `Op`／`BackendOps`／VJP なし。facade 単独の統合テスト（`crates/facade/tests/interop_onnx_export.rs`）と内部クレート直接呼び出しとのバイト完全一致テスト（`crates/facade/tests/interop_onnx_internal_parity.rs`）で検証済み。

#2019 で追補を追記（§2.15「safetensors 読み書き」行を実装済みへ更新。`fandhe_ai::interop::safetensors::{LoadError, SaveError, load_safetensors_f32, load_safetensors_f32_from_bytes, require_keys, save_safetensors_f32, save_safetensors_f32_to_bytes}` を案 A（`fandhe_ai_onnx_interop::st_load`／`st_save` の素の再エクスポート。facade への `safetensors` 直接依存追加なし）で公開。`compat::Sequential::state_dict`／`load_state_dict`（#1752）との bit 完全一致往復・特殊値〈NaN／±inf／-0.0／非正規化数〉bit 完全一致・不足キー／dtype 不一致／形状不一致／壊れたバイト列／存在しないパスの fail-closed 拒否を `crates/facade/tests/interop_safetensors_roundtrip.rs`〈`fandhe_ai`／`std` のみ import〉で検証済み。`Sequential`／`ModelCheckpoint` からのファイル保存ラッパーは引き続き対象外。設計記録は `docs/facade-safetensors-exposure-decision.md` §11 参照）。

**#2037 追記（`Sequential` からの ONNX export の facade 公開）**: 上記「ONNX export」行のスナップショット本文は不変のまま、`fandhe_ai::interop::onnx::OnnxModel::from_sequential(&Sequential)` により学習済み `compat::Sequential`（対応層 Linear／ReLU 限定）の書き出しが可能になった。`onnx::export_nn::graph_from_layers`（#2036）への薄い委譲のみ・facade 新規公開面は `from_sequential` の 1 メソッドと `OnnxError::UnsupportedLayer` の 1 variant のみ・新規 `Op`／`BackendOps`／VJP なし。CUDA／Metal は書き出しがホスト側で数値経路非依存のため対象外。詳細は `docs/facade-onnx-export-exposure-decision.md` §17 参照。

**#2066 追記（GroupNorm／InstanceNorm 実装済み化）**: `nn::GroupNorm`／`nn::InstanceNorm`（`crates/autodiff/src/nn/normalization.rs`）を実装済み。既存の最終軸限定 `Var::layer_norm`（affine なし）を「軸削減 reshape → `layer_norm` → 逆 reshape」で呼ぶ合成のみで新規 `Op`／`BackendOps` は追加していない。**PyTorch 既定と異なり affine（学習可能な per-channel `weight`／`bias`）を持たない**（`.claude/rules/coding-rust.md` の勾配長軸縮約契約〈`f64` 相当〉との抵触を避けるため。詳細は `docs/norm-ops-design.md` §11）。`Module` trait への統合（`as_group_norm`／`as_instance_norm`）はあるが、`docs/compat-api-scope.md` §5 の facade 公開面拡張承認が未取得のため `compat::Sequential::add_group_norm`／`add_instance_norm` は追加していない——内部クレート限定で facade からは到達できない。CUDA／Metal 実機 parity は未実施のまま `docs/perf/logs/group-instance-norm-2066/` へ申し送り。
**#2525 追記（GroupNorm／InstanceNorm の facade 公開）**: #2066 追記が「facade からは到達できない」とした `compat::Sequential::add_group_norm`／`add_instance_norm` を #2525 で公開済み（affine なし・学習／保存対応・常駐経路は fail-closed・ONNX export は `UnsupportedLayer`。`docs/norm-ops-design.md` §11.x・`docs/compat-api-scope.md` §5「適用記録（経路 2。イシュー #2525）」）。実機 parity は `docs/perf/logs/compat-sequential-group-instance-norm-2525/` へ申し送り。
**#2065 追記（`compat::Sequential` の活性化・形状層追加）**: `compat::Sequential::add_softmax`／`add_log_softmax`／`add_gelu`／`add_gelu_tanh`／`add_softplus`／`add_flatten` 実装済み化。`Softmax`／`LogSoftmax`／`Gelu`／`GeluTanh`／`Softplus`（`nn::activation`）は #1594／#1713 で実装済みの再利用のみ・`Flatten`（`nn::Flatten`。新規）は `Var::flatten`〈#1597〉の薄いラッパー。新規 `Op`／`BackendOps`／VJP は追加していない・facade 新規公開面は上記 6 `pub fn` のみ。CUDA／Metal 実機での facade parity テストは未実測のまま Mac／GB10 セッションへ申し送り（`docs/perf/logs/compat-sequential-activation-shape-2065/`）。
**#2061 追記（`Var`／`Tape` autograd の dtype 一般化ギャップの設計記録）**: 319〜322 行目の `float64`／`float16`／`bfloat16` 行のスナップショット本文・§2.12 の記述は不変のまま、1938 行目が「引き続き未解消」としていた「`Var`／`Tape` autograd の dtype 一般化」ギャップについて、`docs/autodiff-var-dtype-multiplexing-design.md` として設計判断を記録した（コード変更なし・段階 0）。`Var<'t, T: Scalar>` へのフル一般化（案 A）は facade 破壊的変更・全 `Op` variant（70 個）の数値契約再設計コストに対し実証済みニーズが不足しているため見送り、`docs/autodiff-low-precision-linear-design.md`（#1960／#1961）が確立した narrow opt-in パターン（`Op::LinearAct::compute_dtype` フィールド。forward のみ低精度化・backward は常に f32）を今後の dtype 拡張の推奨案として記録した（案 C。標準契約化は同 doc §10 承認事項 1 の承認待ち・未確定）。ギャップ自体は引き続き「未解消（設計記録済み・実装は別イシュー）」のまま。

**#2599 追記（f64 独立グラフの facade 公開）**: 上記のうち f64 については、`Var<T>` 一般化ではなく独立グラフ（`fandhe_ai_autodiff::f64_autograd`。#2195・#2196）を facade newtype `TapeF64`／`VarF64`／`GradientsF64` として #2599 で公開した（承認形 D-2。`docs/autodiff-var-dtype-multiplexing-design.md` §4.1・§10.1）。319〜322 行目・1106 行目付近の「`Var`／VJP・facade 公開面は未接続」はスナップショット当時の記述で、f64 の独立グラフに限りこの追記が現状。f32 の `Var`／`Tape` の dtype 一般化・f16／bf16 は引き続き未解消。
**#2063 追記（高階微分 API の facade 公開は承認待ちのまま保留）**: §2.11「高階微分（`grad of grad`）」行のスナップショット本文（`Tape::backward_create_graph`／`CreateGraphResult` の内部クレート限定・facade 非公開）は不変。イシュー #2063・親 #2059 のいずれにもリポジトリ所有者による `docs/autodiff-higher-order-grad-decision.md` §10 承認事項 5 の明示的な承認コメントが確認できなかったため（2026-09-19 時点）、`crates/facade/src/**` は変更せず、`crates/facade/tests/api_surface.rs` の否定ガード 2 件（`facade_does_not_reexport_create_graph_result`・`facade_tape_does_not_expose_backward_create_graph_method`）で「facade 未公開」状態を機械固定した。承認取得後の実施範囲は同 doc §15 参照。
**#2545／#2546 追記（高階微分 API の facade 公開。保留ガードは承認形の正ガードへ反転）**: 上記 #2063 追記の保留は当時のもの。ルート #2499 の一括承認の範囲として `docs/autodiff-higher-order-grad-decision.md` §17.2 の確定形が #2545 で公開済み（`fandhe_ai::CreateGraphResult`・facade `Tape::backward_create_graph`）。ガードの反転対応表は同 doc §19、適用記録は `docs/compat-api-scope.md` §5。スナップショット本文は不変。
**#2064 追記（custom autograd Function の facade 公開は承認待ちのまま保留）**: 267 行目「custom autograd Function」行のスナップショット本文（`fandhe_ai_autodiff::{CustomFunction, Tape::custom}` の内部クレート限定・facade 非公開）は不変。イシュー #2064・親 #2059 のいずれにもリポジトリ所有者による `docs/autodiff-custom-function-decision.md` §12.5 (b) の明示的な承認コメントが確認できなかったため（2026-09-22 時点。#2064 のコメントは `2026-09-19T15:45:46Z` の保留通知 1 件のみ・#2059 は 0 件）、`crates/facade/src/**`・`crates/autodiff/src/**` は変更せず、`crates/facade/tests/api_surface.rs` の既存否定ガード 2 件（`facade_does_not_reexport_custom_function`・`facade_tape_does_not_expose_custom_forwarding_method`）に加え、AC-4（高度な合成用 Op の非露出）の否定ガード 4 件（`facade_public_functions_do_not_take_custom_function`・`compat_sequential_does_not_expose_custom_add_method`・`crates/autodiff/tests/architecture_boundaries.rs::custom_function_trait_signatures_are_host_tensor_only`・同`::autodiff_src_does_not_declare_pub_fn_custom_on_var`）を新規追加して「facade 未公開」状態を機械固定した。承認取得後の実施範囲は同 doc §15 参照。

**#2549／#2550 追記（custom autograd Function の facade 公開。保留ガードは承認形の正ガードへ反転）**: 上記 #2064 追記の保留は当時のもの。ルート #2499 の一括承認の範囲として `docs/autodiff-custom-function-decision.md` §16.1 の確定形が #2549 で公開済み（`fandhe_ai::CustomFunction`・facade `Tape::custom`）。ガードの反転対応表は同 doc §17、適用記録は `docs/compat-api-scope.md` §5。スナップショット本文は不変。

**#2072 追記（`fit()` の分類 metrics 対応）**: `docs/compat-callbacks-design.md` §8・`docs/compat-fit-evaluate-design.md` が「引き続き対象外」としていた metrics（accuracy 等）を実装済み化。`compat::{Metrics, MetricsResult}`（`crates/facade/src/compat/metrics.rs`）・`Sequential::fit_with_metrics`（`fit_with_callbacks` の拡張版。`metrics = &[]` で `fit_with_callbacks` と bit 完全一致）・`Monitor::ValMetric(Metrics)` variant（`EarlyStopping`／`ModelCheckpoint`／`LrSchedule` いずれからも監視可能）を新設。metrics 算術はホスト側整数カウント＋`f64` 導出のみ（新規 `Op`／`BackendOps`／VJP／カーネルなし）のためバックエンド非依存（`assert_eq!` 契約）。precision／recall／F1 は macro 平均（zero-division は 0 として寄与）。facade 新規公開面は `Metrics`・`MetricsResult`（`compute` のみ）・`Sequential::fit_with_metrics`・`Monitor::ValMetric` の 4 件。正しさは `crates/facade/tests/compat_sequential_metrics.rs`（bit 完全一致・独立計算との突合・callbacks 結線・fail-closed 4 パターン）で検証済み。CUDA／Metal 実機 parity は `crates/facade/tests/compat_sequential_metrics_backend_parity.rs`〈`#[ignore]`〉として整備したが未実測のまま Mac／GB10 セッションへ申し送り（`docs/perf/logs/compat-sequential-metrics-2072/`）。設計記録は `docs/compat-metrics-design.md`・`docs/compat-api-scope.md` §5「適用記録（経路 2。イシュー #2072）」参照。
**#2080 追記（HF safetensors → `compat::Sequential` 復元ガイド）**: 348 行目の「safetensors 読み書き」行（実装済み。#2019）のスナップショット本文は不変のまま、Hugging Face（PyTorch）レイアウトの safetensors チェックポイントを fandhe `Sequential` へ復元する手順を文書化・機械検証した。`load_safetensors_f32` 自体は暗黙アダプタを持たないため、`Linear.weight` の転置（`[out,in]`→`[in,out]`）・`nn.MultiheadAttention.in_proj_weight`（`[3E,E]`）の q/k/v 3 分割・LM head 等の余剰テンソルの allowlist 分離は呼び出し側が明示的に行う（`crates/facade/examples/hf_safetensors_sequential/convert.rs`）。統合テスト（`crates/facade/tests/interop_safetensors_hf_layout.rs`）は往復 bit 完全一致・不足キー全件報告・allowlist 外キーの型付き拒否・分割前 shape 検証・F32 以外 dtype の fail-closed 拒否を検証済み。facade 公開面（`crates/facade/src/interop/safetensors.rs`）・`api_surface.rs` の allowlist 契約は変更していない。KV キャッシュ統合（#2083／#2084／#2191）は未結線のまま申し送り。詳細は `docs/huggingface-safetensors-interop-guide.md`・`docs/facade-safetensors-exposure-decision.md` §12 参照。

**#2083 追記（KV キャッシュの設計確定）**: 359 行目「KV キャッシュ」行のスナップショット本文（「なし」・§5 経路 2 承認待ちの起票案 K-1／K-2）は不変のまま、既存 `Var` 演算（`cat`／`narrow`／`detach`・`nn/attention.rs` の `project`／`split_heads`／`sdpa_compose`）の合成のみで実装できることを設計確定した。キャッシュはホスト `Tensor<f32>` 保持（`TapeNode::value` がホスト `Tensor<f32>` である現行構造のため）、デバイス常駐化は K-3（段階 0）へ切り分け。コード変更なし（本追記時点の #2083 単体の状態）。**その後、K-1 実装着手は 2026-09-24 にユーザー承認済み・#2084 で実装済み**（`docs/kv-cache-design.md` §6 承認事項 1）。facade 公開面拡張（K-2）を含む facade 側の実装着手は引き続き未承認のまま（**その後 2026-10-07 承認・#2579 で公開。下の #2580 追記を参照**）。詳細は `docs/kv-cache-design.md`（#2083）参照。

**#2134 追記（`ModuleDict`・`named_modules`・`parameter_count`・`summary` は内部クレート限定で追加。facade 公開面拡張は未承認のまま対象外）**: `fandhe_ai_autodiff::nn::Module` trait へ `children`／`named_modules`（PyTorch `Module.named_modules()` 相当）・`parameter_count`（`sum(p.numel() for p in model.parameters())` 相当）・`type_name` の defaulted メソッド 4 件を追加し、`ModuleList`・`Sequential`・`MultiheadAttention`・`TransformerEncoderLayer` に `children` をオーバーライドした。新規コンテナ `nn::ModuleDict`（PyTorch `nn.ModuleDict` 相当。挿入順を保持する `Vec` 実装・空文字列／`'.'` 含みキーは fail-closed で拒否）・自由関数 `nn::summary`（`print(model)` 相当の簡易表示。shape 推定・`extra_repr` は対象外）を `container` モジュールへ追加した。いずれも数値経路（`Op`／`BackendOps`／VJP）を追加しない CPU ホスト側の introspection 機構。イシュー本文が承認事項として列挙していた facade 公開面 4 item（`Module::named_modules`／`Module::parameter_count`・`nn::ModuleDict`・`nn::summary` の再エクスポート）は、(a) #2134・親 #2131 とも承認コメントが確認できない、(b) facade が `Module` trait 自体を公開していないため `Box<dyn Module>` を受ける `ModuleDict`・`&dyn Module` を受ける `summary` は #2133（`Module` trait の facade 公開）完了まで意味を成さない、(c) 既存ガード `nn_mod_declares_only_rnn_submodule`（`crates/facade/tests/api_surface.rs`）が facade `nn/mod.rs` の公開宣言を `pub mod rnn;` 1 件へ固定している、という 3 点により本 PR では実施していない。`crates/facade/src/**` は一切変更せず、代わりに `facade_does_not_reexport_module_dict_or_summary`・`compat_sequential_has_no_introspection_methods`（`crates/facade/tests/api_surface.rs`）の否定ガードで「未公開」状態を固定した。**受入条件「facade レベル unit test（model summary の文字列形式検証）」は本 PR では充足不能**であり、代替として `fandhe_ai_autodiff` 直接の統合テスト（`crates/autodiff/tests/nn_module_introspection.rs`）で `nn::summary` の出力文字列を固定した。承認取得後の実施形は #2133 完了後の `crates/facade/src/nn/mod.rs` 再エクスポート、または `fandhe_ai_facade::compat::Sequential::parameter_count()`／`summary()` の薄い委譲のいずれかを想定する（後続 issue で判断）。実機（CUDA／Metal）依存経路なし（数値経路非依存のため parity テスト・実機申し送りは不要）。 **#2401 追記**: facade の `nn::Module` trait にも `children`／`named_modules`／`parameter_count`／`type_name` の defaulted 4 件を鏡写しした（`docs/facade-nn-module-exposure-decision.md` §18）。`compat::Sequential` への委譲と `ModuleDict`・`summary` は引き続き範囲外（#2402・別途承認）。 **#2402 追記**: `ModuleDict`・`summary` も facade に鏡写し済み（決定記録 §19）。`compat::Sequential::parameter_count()`／`summary()` への委譲は未実施。
**#2133 追記（`nn::Module`／`ModuleList` の facade 公開は承認待ちのまま保留）**: #1759 追記行（1899 行目）が記す「`Module` trait 非公開のため `ModuleList`／`Sequential` は再エクスポートしない」というスナップショット本文は不変。イシュー #2133・親 #2132・#2131 のいずれにもリポジトリ所有者による `docs/facade-nn-module-exposure-decision.md` §10 承認事項 1〜6 の明示的な承認コメントが確認できなかったため（2026-09-23 時点。3 issue ともコメント 0 件。#2132 の設計記録 PR #2230 に付いているのは codex-review 自動レビューのみ）、`crates/facade/src/**`（`#[cfg(doctest)]` 限定の非公開足場 1 件を除く）・`crates/autodiff/src/**` は変更せず、`crates/facade/tests/api_surface.rs` の否定ガード新規 3 件（`facade_does_not_reexport_nn_module_or_containers`・`facade_declares_no_nn_module_items`・`compat_sequential_does_not_expose_module_add_methods`）と `crates/facade/src/lib.rs::NnModuleHoldDoctestGuard`（正のプローブ doctest。`VarCustomHoldDoctestGuard`〈#2064〉と同型）を新規追加し、既存 3 件（`nn_mod_declares_only_rnn_submodule`・`nn_rnn_module_reexports_exactly_expected_surface`・`facade_pub_use_leaves_are_not_modules`）の doc comment へ #2133 保留の担当範囲を追記して「facade 未公開」状態を機械固定した。承認取得後の実施範囲は `docs/facade-nn-module-exposure-decision.md` §12 参照。 **#2338／#2403 追記**: 2026-09-29 に承認され、#2394〜#2402 で facade へ公開済み（`docs/compat-api-scope.md` §5 の適用記録・決定記録 §22）。本行の保留・否定ガードの記述は当時のもの。

**#2140 追記（`nn::init` 初期化関数群は内部クレート限定で追加。facade 公開面拡張は未承認のまま保留）**: イシュー本文は「既存の public 初期化関数群・`Initializer` trait・各層の `with_init` コンストラクタを facade へ再エクスポートするだけ」という前提だったが、実装時点で `crates/autodiff/src/nn/init.rs`（本節冒頭「`init.rs::normal_init`」で既に言及済みの `pub(crate)` ヘルパー群）には該当する public 関数が存在せず、`Initializer` trait・`with_init` コンストラクタもどの層にも存在しなかった（前提の食い違い。`docs/facade-nn-init-exposure-decision.md` §1）。そのため本イシューは `fandhe_ai_autodiff::nn::init` を `pub mod` 化し、PyTorch `torch.nn.init.*` 相当の `uniform`／`normal`／`constant`／`xavier_uniform`／`xavier_normal`／`kaiming_uniform`／`kaiming_normal`／`orthogonal`／`trunc_normal`（9 関数）と補助型（`FanMode`／`Nonlinearity`／`calculate_gain`／`calculate_fan_in_and_fan_out`）を新規実装した。`fandhe_ai_tensor_core::rng::with_global_rng` へ従属し（`manual_seed` 相当。`randn`／`rand` と同じロック粒度）、既存の個別シード方式（`uniform_init`・`derive_seed`・`Linear::new(.., seed)` 等）とは完全に独立（回帰テストで固定）。新規 `Op`／`BackendOps`／VJP は追加せずホスト生成のみ。`nn::Linear::weight` は `[in_features, out_features]`（PyTorch `nn.Linear.weight` の `[out_features, in_features]` とは転置の関係）のため、`calculate_fan_in_and_fan_out` を `Linear::from_parameters` の shape 引数へ適用する際は fan の意味が入れ替わる点に注意（`Conv2d`／`Embedding` は PyTorch と同じレイアウトのため該当しない）。イシュー本文が承認事項として列挙していた facade 公開面（`nn::init::*` の再エクスポート）は、#2140・親 #2131 とも承認コメントが確認できなかったため（2026-09-24 時点）本 PR では実施していない。`crates/facade/src/**` は一切変更していない。承認取得後の実施範囲は `docs/facade-nn-init-exposure-decision.md` §4 参照。実機（CUDA／Metal）依存経路なし（数値経路非依存のため parity テスト・実機申し送りは不要）。 **→ イシュー #2504 で `fandhe_ai::nn::init` として facade 公開済み（`docs/facade-nn-init-exposure-decision.md` §4.1）。**

**#2148 追記（advanced indexing・`index_put`・`index_put_` は内部クレート限定で追加。facade 公開面拡張は未承認のまま保留）**: 725〜728 行目「追補（イシュー #1776）」が「引き続き対象外」としていた `index_put_`（複数軸の花形インデックス書き込み）本体を実装済み化する。`fandhe_ai_autodiff::indexing_ops`（`crates/autodiff/src/indexing_ops.rs`。新規 `pub mod`）に `advanced_indexing`（`x[i0, i1, …]` の読み出し。`torch` の高度な整数配列索引相当）・`index_put`（`torch.index_put` 相当。`accumulate: bool` で上書き／加算を切り替え）・`index_put_`（`Tensor.index_put_`／`x[idx] = v` 相当の in-place 代入）の 3 自由関数を新規実装した。新規 `Op`・`BackendOps` の拡張は一切なく、既存の `Op::Gather`（`Var::index_select` 経由）・`Op::Scatter`（`Var::scatter`／`scatter_add` 経由。`ScatterReduce::Overwrite`／`Add`）と view 系演算（`reshape`／`broadcast_to`／`contiguous`）の合成のみで実装している。`Var<'t>` が `Copy` なハンドル・`Tensor<f32>` が `Arc` 共有の immutable 値・tape が append-only という不変値 API の制約により、`index_put_` は本当の in-place（バッファの書き換え）ではなく「`index_put` を呼んでローカルハンドルを再束縛するだけ」の関数として実装した（同じノードを指す他の `Var` コピーは古い値のまま・旧ノードは tape に残り勾配もそのまま受け取る。エイリアスが無いため PyTorch と異なり requires_grad な葉への in-place も許容する）。重複添字で `accumulate: false` の場合は `ScatterReduce::Overwrite` の契約により行優先走査で最後の書き手が勝つ決定的な結果になる（PyTorch は未定義のためこれより強い契約）。負の添字（wrap-around）・int64 添字・スライスと混在する指定・先頭以外の軸への索引・bool マスク索引は引き続き対象外。イシュー本文が承認事項として列挙していた facade 公開面（`Var::advanced_indexing`／`index_put`／`index_put_` の委譲メソッド追加）は、#2148・親 #2131 とも承認コメントが確認できなかったため（着手時点）本 PR では実施していない。`crates/facade/src/**` は `VarIndexingOpsHoldDoctestGuard`（正のプローブ doctest。`VarReduceOpsHoldDoctestGuard`〈#2147〉と同型）のみ追加し、`crates/facade/tests/api_surface.rs` の否定ガード 4 件で「facade 未公開」状態を機械固定した。CUDA／Metal 実機での parity は `crates/facade/tests/indexing_ops_backend_parity.rs`〈`#[ignore]`〉として整備したが未実測のまま Mac／GB10 セッションへ申し送り（`docs/perf/logs/indexing-inplace-2148/README.md`）。設計記録は `docs/autodiff-indexing-inplace-design.md` 参照。

**#2160 追記（`AdaptiveMaxPool2d`・`AdaptiveMaxPool1d`・`GlobalPool` は内部クレート限定で追加。MaxUnpool は引き続きスコープ外。facade 公開面拡張は未承認のまま保留）**: 270 行目「Pooling（Max/AvgPool）」行の「設計: `docs/pooling-ops-design.md`（#1727）」というスナップショット本文は既に #1728〜#1730・#1957 で実装済み化を追記済みだが、その §11 が対象外としていた `AdaptiveMaxPool` を、ONNX `GlobalAveragePool`／`GlobalMaxPool`（Keras `GlobalAveragePooling*`／`GlobalMaxPooling*` 相当）とあわせて実装した。`fandhe_ai_autodiff::nn::{AdaptiveMaxPool2d, AdaptiveMaxPool1d, GlobalPool}`（`GlobalPoolMode::{Avg, Max}` を `#[non_exhaustive]` enum で保持）を新設し、新規 `Op` は追加せず既存 `tape::Op::MaxPool2d`（VJP が `params` に非依存で `input` shape と `index` のみから `scatter_add` が成立するため）をそのまま forward 記録に再利用した。`GlobalPool(Avg)` は既存 `adaptive_avg_pool2d`／`adaptive_avg_pool1d` へそのまま委譲するため既存カーネル・数値契約は不変。`BackendOps::adaptive_max_pool2d`（既定 `Unsupported`）・CPU 参照実装（`crates/backend-cpu/src/pooling.rs`）・ホスト参照実装（`crates/autodiff/src/eval.rs`）はいずれも `max_pool2d`（タイ先勝ち・NaN 伝播）と `adaptive_avg_pool2d`（`adaptive_window` 窓決定）を組み合わせた新規実装。**MaxUnpool は本イシューでもスコープ外のまま**（`docs/pooling-ops-design.md` §11）。`Var` に inherent メソッドを追加しない既存方針（#2143／#2144／#2146／#2158／#2159 の先例）に加え、forward 本体（`crates/autodiff/src/adaptive_max_pool_ops.rs`）自体を非 `pub mod`（`Var` の外の `pub(crate)` 自由関数）とする、`conv3d_ops`（#2158）よりもさらに一段保守的な設計を採った。イシュー本文が承認事項として列挙していた facade 公開面（`compat::Sequential::add_adaptive_max_pool2d`／`add_adaptive_max_pool1d`／`add_global_pool`・`Var::adaptive_max_pool2d`／`adaptive_max_pool1d` の委譲メソッド追加）は、#2160・親 #2131 とも承認コメントが確認できなかったため本 PR では実施していない。`crates/facade/src/lib.rs::AdaptiveMaxGlobalPoolHoldDoctestGuard`（正のプローブ doctest。`VarConv3dHoldDoctestGuard`〈#2158〉と同型だが自由関数の衝突プローブは不要）と `crates/facade/tests/api_surface.rs` の否定ガード 2 件＋`compat::Sequential` 非公開検査 1 件（＋自己テスト）で「facade 未公開」状態を機械固定した。CUDA／Metal 実機での parity は `crates/facade/tests/adaptive_max_global_pool_backend_parity.rs`〈`#[ignore]`〉として整備したが未実測のまま Mac／GB10 セッションへ申し送り（`docs/perf/logs/adaptive-max-global-pool-2160/README.md`）。設計記録は `docs/autodiff-adaptive-max-global-pool-decision.md`・`docs/pooling-ops-design.md` §17 参照。

**#2193 追記（Python バインディング・TensorFlow 系モデル形式は非目標。facade 公開面の変更なし）**: §2.15「保存・相互運用」・§2.16「推論・その他」（トークナイザ行〈361 行目〉と同様の分類）のいずれにも、Python バインディング（PyO3 等による Python 拡張モジュール配布）・TensorFlow 系モデル形式（SavedModel・TFLite・Keras H5）に対応する行は存在しない。これは網羅漏れではなく、`docs/python-binding-tf-format-non-target-spec-proposal.md`（#2193）が実装リポ側の設計判断として非目標を確定したためである。理由は許容依存 9 区分（`.claude/rules/deps-policy.md`）に PyO3／maturin／FlatBuffers／HDF5 のいずれも含まれないこと、Python バインディングは Rust の型・ライフタイム・エラー型を Python の GIL・ABI 安定性と対応付ける新たな FFI 境界（`unsafe`）を要すること、TF 系形式（特に SavedModel）は数千種類の TF グラフ演算の意味論全体を解釈する必要があり非信頼入力パース面（A03）を増やすこと。書き出しは ONNX（`OnnxModel::to_bytes`／`to_path`／`from_sequential`）への一本化を維持し、safetensors save／load・`state_dict`／`load_state_dict` と合わせて既存の相互運用面のみで完結させる。`crates/**`・`Cargo.toml`／`Cargo.lock` は一切変更していない。spec REQ-9「引き続き対象外」列挙への追記は spec 提案候補（未起票）として `docs/python-binding-tf-format-non-target-spec-proposal.md` §4・§5 に記録した。

**#2580 追記（KV キャッシュは facade へ公開済み）**: 359 行目のスナップショット本文は不変のまま、KV キャッシュ（K-2）は 2026-10-07 の承認（`docs/kv-cache-design.md` §11.6 の P1〜P4 を推奨どおり）を受けて #2579 で公開した。入口は `fandhe_ai::nn::kv_cache::{KvCache, MultiheadAttentionConfig, StatefulAttention}` と `Tape::stateful_attention_forward`（prefill → decode）。既知の制限: self-attention 限定・`batch_first=true`・`kdim = vdim = embed_dim` のみ、padding mask 非対応、過去ステップへ勾配は流れない、デバイス常駐キャッシュ（K-3）と `generate()` の公開は対象外（`generate()` は後続の #2575 で公開。次段落）。保留ガードは正ガードへ置換済みで、#2580 で補強した（同 doc §14・§15）。

**#3112 追記（paged attention〈K-3〉は facade へ公開済み）**: スナップショット本文は不変のまま、デバイス常駐 KV の paged attention は #3018 の承認（2026-10-16）を受けて #3110〜#3112 で実装・公開した。入口は `fandhe_ai::nn::kv_cache::{PagedKvCache, PagedKvCacheConfig}` と `Tape::new_paged_kv_cache`／`Tape::paged_attention_forward`（推論専用）。上の #2580 追記にある「デバイス常駐キャッシュ（K-3）は対象外」は当時の記録。`generate`／`BatchScheduler` への結線・可変長は未実施（`docs/device-resident-kv-paged-attention-design.md` §13）。

**#2576 追記（`generate()` は facade へ公開済み）**: 自己回帰生成ループは #2575 で `fandhe_ai::inference::{AutoregressiveModel, GenerateConfig, SamplingStrategy, generate}` として公開した（token id 列限定・greedy／top-k／temperature の 3 戦略・seed 決定性）。既知の制限: EOS 早期停止・top-p・beam search・repetition penalty・トークナイザは対象外。facade のみでは `forward_step` に渡る `caches` へ書き込めない（`forward_with_cache` の到達経路は未決。#2573）。#2576 で正ガードを全数インベントリへ仕上げた。詳細は `docs/facade-generate-decision.md` §17・§18。

**#2934 追記（speculative decoding〈greedy〉・連続バッチング第 1 段階は facade へ公開済み）**: `fandhe_ai::inference::{generate_speculative, SpeculativeConfig, BatchScheduler, RequestId, SchedulerLimits}` を公開した（承認: ルート #2499 の `issuecomment-6067263650` 項 1）。既知の制限: B = 1（サンプリング版は #3101 で対応済み。同一シードでも `generate` と token 列は一致しない）、生成状態を `caches` の外に持つ内部状態保持型モデルは対象外で出力を保証しない、facade だけでは `caches` を正しく進めるモデルを組む経路が無い（論点 3 は保留）。判定列は変えない。詳細は `docs/facade-speculative-decoding-batching-design.md` §18。

**#3106 追記（テンソル単位バッチの opt-in 経路）**: `BatchScheduler::step_batched` を追加した（decode 中の要求を 1 回の `forward_step` で束ねる。`step` は従来どおり束ねない。判定は単独 `generate` との統一複合判定。判定列は変えない）。詳細は `docs/facade-speculative-decoding-batching-design.md` §26。

**#2937 追記（語彙 lookup 型テキスト変換は facade へ公開済み）**: `fandhe_ai::text::{TextVectorization, TextVectorizationConfig, TextLimits, Standardize, Split, TextError}` を公開した（承認: ルート #2499 の `issuecomment-6067263650` 項 1）。既知の制限: 小文字化と空白分割は ASCII 限定（Unicode の大小文字変換・Unicode White_Space 分割は保留）、出力は整数 id の `[B, L]` のみで出力モード（`multi_hot`／`count`／`tf_idf`）と `StringLookup` 相当は無い、サブワードトークナイザ・語彙の保存／読み込み・ragged 出力は無い、`Sequential` の層ではない。トークナイザ（BPE 等）の行の判定は変えない。詳細は `docs/facade-text-vectorization-design.md` §17。

**#3089 追記（TextVectorization の Unicode 小文字化・空白分割）**: `Standardize::UnicodeLower`（`char::to_lowercase`。文脈非依存で語末 `Σ` も `σ`・標準化後のバイト数にも入力上限を適用）と `Split::UnicodeWhitespace`（Unicode White_Space 分割）を opt-in variant として追加した。既定値・既存 variant は不変で、Unicode 正規化・書記素クラスタは引き続き対象外。上の「ASCII のみ」の既知の制限は既定と既存 variant に限った記述になる。詳細は設計記録 `docs/facade-text-vectorization-design.md` §18。

**#3092 追記（テキスト変換の出力モード 3 種を追加）**: `TextVectorization` に `transform_multi_hot`・`transform_count`・`transform_tf_idf`（`[B, W]` の `Tensor<f32>`。列 i = id i）と `from_vocabulary_with_idf`・`adapt_tf_idf`・`idf_weights`、設定の `pad_to_max_tokens` を足した。既知の制限: `W` は Keras より予約 2 件ぶん大きい／`output_sequence_length` は出力モードでは無視／1 行のトークン数が 2^24 を超えると `TokenCountNotExact`。`StringLookup` 相当は #3093 まで無い。詳細は `docs/facade-text-output-modes-string-lookup-decision.md` と `docs/facade-text-vectorization-design.md` の #3092 実装記録節。
