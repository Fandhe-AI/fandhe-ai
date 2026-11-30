//! 学習 1 step 全体（forward・MSE・backward・SGD）を encode-only で 1 区間に積む内部チェーン
//! （イシュー #3251。公開形の決定は `docs/compat-resident-train-step-decision.md` §4・§11）。
//!
//! # 役割
//! 現状の学習 1 step は同期（`waitUntilCompleted`）を 7 回起こす（Metal の実測は
//! `docs/backend-metal-command-batching-design.md` §7.5.4・§7.7）。本モジュールは
//! 入力 `x`・目標 `y` を常駐入力として受け、`BackendOps::*_tracked`（encode のみ・待たない）
//! の 6 部品（#3218〜#3220・#3224 で実装済み）だけで 1 step を積み、同期を
//! 「loss を読む 1 回」（[`DeviceParamStore::read_train_step_loss`]）へ集約する。
//!
//! # バックエンド非依存
//! チェーンのループは `BackendOps` の trait メソッドだけを呼ぶ。Metal 固有の処理は無い
//! （#3251 の Metal 固有部分は実機テストと記録だけ）。CUDA（#3252）・CPU（#3253）は部品を
//! 実装済みで同じループを再利用する（CPU の部品は `backend-cpu::ops_train_chain_parts`）。部品が `Unsupported` のバックエンドでは本メソッドは
//! `Unsupported` を返し、黙ってホスト経路へ落とさない。
//!
//! # 呼び出し元・境界
//! - 呼ぶ: facade の公開入口 `Sequential::train_step_resident`・`ResidentLoss::read`
//!   （#3254）。入口は先に [`DeviceParamStore::validate_train_step_device_chain`] で範囲外を
//!   型付きエラーにし、チェーンが書き込み前に `Unsupported` を返した場合だけ Tape 経路へ全体
//!   フォールバックする（`download_resident_input`・`record_host_train_step_loss` が内部入口）
//! - 生の autodiff `Tape` を取るため facade の利用者からは到達できない
//!   （`predict_device_chain_resident` と同じ前例）
//!
//! # 対応範囲（これ以外は encode 前に型付きエラー）
//! - 全層が `Linear`（`steps` の並び）で、**中間層は `Activation::Relu`・`Sigmoid`・`Tanh`・`Gelu`
//!   のいずれか、最後の層は `Activation::Relu`・`Sigmoid`・`Tanh`・`Gelu` または `Activation::None`**（末尾活性化はイシュー #4373。
//!   末尾の `Gelu` は `pre[last]` を `src` に渡す）。活性化のない中間 Linear では勾配が転置格納のまま
//!   dW に渡り、Metal の dW デバイス版が `Unsupported` になる（Tape 経路もホスト経路へ落ちて bit
//!   一致を保証できない）ため。Sigmoid／Tanh／Gelu（イシュー #4371・#4372）は `Linear(None)` の後に
//!   `BackendOps::activation_forward_device_*`（forward）、backward は ReLU マスクと同じ位置で
//!   `activation_backward_device_*`（`g` は転置格納、`src` は Sigmoid／Tanh では前層の forward 出力、
//!   Gelu では前層の前活性値 `pre`。`gelu_tanh` は種別選択子を持たず表現できない）を呼ぶ。部品番号は
//!   種別・方向ごとに分け、前活性値 `pre` は専用バッファで保持する。
//!   末尾活性化（最終層が ReLU／Sigmoid／Tanh／Gelu。#4373）は、forward は中間層と同じ。backward は
//!   dPred（`[m, n_last]` 行優先）へ同じ部品を `g_layout = RowMajor`・`src` = 最終層の forward 出力（Gelu は最終層の前活性値 `pre[last]`）で
//!   1 回掛け、結果を専用スロット `dact` に置いて最終層の dW・d_input の入力にする（最初の dW 書き込みより
//!   前に走るため、この段の `Unsupported` は書き込み前の `Unsupported`＝フォールバック条件のまま返し poison
//!   しない）。**公開入口 `Sequential::train_step_resident` の範囲は変えない**（末尾 ReLU は
//!   `validate_train_step_device_chain` の層ループ〈`allow_final_activation = false`〉、末尾 Sigmoid／Tanh は
//!   facade の `build_device_chain_steps` が拒否する〈決定記録 §5・§14〉。SGD／MSE の実行入口
//!   `train_step_device_chain` も同じ false で、事前検証と実行の許容範囲は一致する。損失・optimizer 指定の
//!   内部入口は事前検証・実行とも true。本モジュールは生の `Tape` を取るため facade 利用者から直接は到達
//!   できず、P5 の「同一バックエンドの Tape 経路と bit 一致」契約は facade の境界が守る）。Sigmoid／Tanh／Gelu を含むチェーンと末尾が活性化のチェーンは Graph capture の対象外
//!   （`try_captured_train_step` を呼ばない。capture 本体は dPred にマスクを掛けない）
//! - 損失は MSE の mean 固定、または CrossEntropy の mean（イシュー #4363。内部入口
//!   `optim::resident_train_chain` の損失引数からだけ選べる。既存の公開入口は MSE 固定のまま）。CE の y は
//!   `upload_class_targets`（フリー関数）が検証して置いた
//!   クラス添字（f32 符号化）のハンドルに限り、事前検証がクラス数 C と最終層の幅の一致を要求する
//!   （生の f32 入力は `InvalidArgument`）。CE は Graph capture の対象外（capture の部品は MSE 専用の
//!   ため、別の損失を再生しないよう `try_captured_train_step` を呼ばない）。
//!   更新は SGD（`step()` と同じ前提条件を通す）、または内部入口 `train_chain_optim` 経由の
//!   Adam／AdamW（`step_adam_impl` と同じ検証・状態種別ガードを共有。イシュー #4368。Adam 系は
//!   capture を試さず、`Unsupported`・capture 衝突は poison しない）
//! - **LayerNorm ノード（イシュー #4387）**: 内部入口 `optim::resident_train_chain::
//!   train_step_device_chain_nodes_with_loss`（ノード列 [`ResidentChainNode`]）だけが `Linear` に加えて
//!   LayerNorm（最終軸・γ／β は独立に省略可）を積める。`ChainStep`（公開メソッドの引数型）は変えず、
//!   既存入口は Linear だけのノード列へ写して同じ本体を通る（部品を呼ぶ順・確保・capture の可否は不変）。
//!   更新は SGD 固定（Adam 系のノード版入口は facade の結線と一緒に後続で足す）。
//!   - 位置: 先頭・中間・末尾のいずれにも置け、連続してもよい。**直後が LayerNorm の Linear は活性化なし
//!     （`None`）を許す**（LayerNorm の backward が行優先の dx を返すため dW が転置格納を受けない）。
//!     直後に活性化は置けない（ReLU 等の単体 forward フックが無い）。位置述語は純粋関数
//!     `check_node_activation` に 1 か所で持つ（Linear だけの列では従来の述語と判定が一致）
//!   - 部品: `layer_norm_forward_device_*`・`layer_norm_backward_device_*`（`PART_LN`・`PART_LN_BWD`）。
//!     backward は dγ・dβ を勾配連結バッファの offset へ**上書き**し、行優先の dx を返す。最初の勾配書き込み
//!     より前（末尾 LayerNorm の backward・forward）の `Unsupported` は書き込み前のまま返り poison しない。
//!     書き込み後の LayerNorm backward の `Unsupported` は入口を問わず `KernelLaunchFailed` へ変換する
//!   - **対応バックエンドは CPU・CUDA・Metal**（CUDA は #4505 で実装。承認済み移設 CU-3〜CU-5 の起動を使う。
//!     `fit_on` の CUDA 解放は #4510。Metal は #4516 で実装し、`_into` を持たず確保版へ落ちる。承認済みの
//!     MT-3・MT-8〜MT-10 を使い、`fit_on` の Metal 解放は #4521 で済み）。ROCm は既定の `Unsupported`（決定記録 §14）。Graph capture は試さない
//!     （capture 本体は LayerNorm 部品を持たない）。対応外: LayerNorm 直後の活性化・rank 3 入力
//! - **MultiheadAttention ノード（イシュー #4390・#4536）**: 同じ内部入口が `ResidentChainNode::MultiheadAttention`
//!   を受ける。MHA（rank 3 の `[B, L, E]`）に加え、Linear・LayerNorm・Embedding・Flatten(1, 2) との**混在列**
//!   （系列の領域は行空間 `[B*L, d]` で行優先に通し、Flatten 後は `[B, L*d]`。MSE・SGD。Conv2d・MaxPool2d との
//!   混在・CE は `Unsupported`／`InvalidArgument`。**Residual との混在は #4497 から受ける**。
//!   `TransformerEncoderLayer` の内部合成〈MHA → 残差 → LayerNorm → Linear(ReLU) → Linear → 残差 → LayerNorm〉
//!   を学習できる。残差の規則・失敗の境界は `mha_train.rs` のモジュール doc）。経路は本体と独立の専用モジュール
//!   （`train_chain/mha_train.rs`）に置き、確保再利用・Graph capture・`PART_*` の能力ラッチは使わない。
//!   部品は CPU が基準で、CUDA は Residual 以外を実装済み（#4579・#4580）。失敗の境界は LayerNorm と同じ（最初の勾配書き込みまでの `Unsupported` は書き込み前・
//!   以降は `KernelLaunchFailed` へ変換して poison）
//! - **Embedding ノード（イシュー #4388）**: 同じ内部入口で、ノード 0 にだけ [`ResidentChainNode::Embedding`]
//!   （重み `[V, D]`・`padding_idx` 任意）を置ける（ノード 1 以降は `Unsupported`）。入力 `x` は
//!   `upload_embedding_ids` が検証して置いた `[m]` の ids ハンドルだけ（生の f32 入力・CE 目標・別の語彙数で
//!   検証したハンドルは `InvalidArgument`）。直後に Linear・LayerNorm を置け、Embedding だけの 1 ノード列
//!   （出力 `[m, D]` をそのまま予測にする）も許す。
//!   - 部品: `embedding_forward_device_*`（`PART_EMB`）・`embedding_backward_device_tracked`。backward は
//!     重み勾配を勾配連結バッファの範囲へ**上書き**する（ids の行優先順の `f64` 蓄積・`padding_idx` 行は 0）。
//!     dx は作らない。書き込み前（Embedding だけのチェーンの backward・forward）の `Unsupported` は poison せず、
//!     書き込み後の Embedding backward の `Unsupported` は `KernelLaunchFailed` へ変換する
//!   - **対応バックエンドは CPU・CUDA（#4506）・Metal（#4517）**（ROCm は未実装で `Unsupported`。Metal の不正 id は
//!     書き込み前の拒否ではなく、カーネルが NaN にして同期完了時に `token` で伝わる）。Graph capture は試さない（`capturable` が
//!     Linear 以外を含む列を除く）。対応外: weight tying
//! - **系列入力（イシュー #4491）**: ids `[B, L]`（`upload_embedding_ids_seq`）の Embedding 先頭列と、
//!   先頭 LayerNorm の rank 3 の x `[B, L, D]` を受ける。行優先で `[B, L, d]` と `[B*L, d]` は同じ
//!   メモリ配置なので、内部バッファ・backend の部品は変えず行空間 `[B*L, d]` で通し、view を取る部品へ
//!   平坦化 shape を渡す。MSE の `y` は `[B, L, n_last]` を要求し、shape 完全一致を要求する損失の 2 部品へは
//!   所有している `pred` を `reshape_in_place` で `y` の shape へ付け替えて渡し、dPred は直後に行空間へ戻す。
//!   系列入力 × CrossEntropy・先頭 Linear の rank 3 の x は encode 前に `InvalidArgument`。Graph capture は
//!   試さない。P5 の公開入口は Linear だけの列なので系列分岐に入らない
//! - **残差ノード（イシュー #4496）**: `ResidentChainNode::Residual { start }`。`out[r] = in(start) + out[r-1]`
//!   （`in(start)` は `start == 0` ならチェーン入力 x、それ以外は `out[start-1]`。skip が左辺で Tape の
//!   `input.add(&block)` と同じ順）。backward は同形状の加算の VJP として上流勾配 `g_R` を 2 経路へそのまま流し、
//!   skip 元（`start` の反復）でブロック先頭ノードの d_input と `g_R + g_prev` に合流する（Tape の `accumulate`
//!   と同じオペランド順。`Op::Add` の bias 縮約とは別物で縮約はしない）。
//!   - 範囲: 直後が LayerNorm か列末尾の残差だけ（post-norm の encoder 形）。各 skip 元への合流がちょうど 1 回に
//!     なるよう、`start` は直前の残差の位置より大きくなければならない（入れ子・重なり・同じ skip 元の共有は
//!     `Unsupported`）。`start >= 自分の位置`・先頭ノードの残差は `InvalidArgument`、2 経路の幅の不一致は
//!     `ShapeMismatch`、Conv2d との混在は `Unsupported`（MHA との混在は #4497 から `mha_train.rs` が受ける）。すべて
//!     encode 前・`self` 不変。直前の Linear の
//!     `None` は直後が残差でも許す（`check_node_activation`。勾配が行優先で dW へ入るため）
//!   - 部品: `residual_add_device_*`（forward は `PART_RES`、合流は `PART_RES_MERGE` で能力のラッチを分ける）。
//!     CPU は `CpuBackendOps::add` を呼ぶので Tape と bit 一致。合流バッファは `ChainKey` が `start` を含まない
//!     ので step を跨いで再利用せず、成否に依らず `hold` へ退避する。forward の `Unsupported` は書き込み前で
//!     poison せず、合流の `Unsupported` は書き込み後なので `KernelLaunchFailed`（poison）。Graph capture は試さない
//!   - backward の上流勾配の所在は [`out_grad_loc`] に 1 か所へまとめる（位置規則: 最終ノード→dPred、skip 元→
//!     合流バッファ、直後が Linear→`t`、LayerNorm→dx、残差→その残差の出力勾配）。残差が受けた `g_R` は添字
//!     ([`GradLoc`]) で skip 元の反復まで控える
//! - **Conv2d ノード（イシュー #4381）**: 同じノード列入口で `ResidentChainNode::Conv2d` を受ける。Conv2d の
//!   検証・encode は子モジュール `conv_train`。範囲は **Conv2d・MaxPool2d の並び（＋Flatten 1 回＋Linear の並び。
//!   #4385）**（Flatten なしの Linear・LayerNorm との混在は `Unsupported`）・損失は MSE、または CE（#4489。最終出力が
//!   rank 2 の Flatten→Linear で終わる列に限り、rank 4 の最終出力は `InvalidArgument`）・活性化は `None`・`Relu`
//!   だけ・更新は SGD 固定。部品は `conv2d_forward_device_tracked`・`conv2d_backward_weight_device_tracked`
//!   （dW と db を勾配連結バッファへ上書き）・`conv2d_backward_input_device_tracked`（CPU・CUDA〈#4503〉・Metal〈#4514〉が実装。CUDA・Metal の実機 bit 比較は未検証。
//!   ROCm は既定の `Unsupported`）。バッファ再利用（`_into`）と Graph capture は使わず、生成したバッファは
//!   すべて次の step の確定まで `train_chain_hold` で保持する。失敗の境界は LayerNorm と同じ（最初の dW より前の
//!   `Unsupported` はそのまま返り poison しない・後の `Unsupported` は `KernelLaunchFailed`）
//! - **MaxPool2d ノード（イシュー #4384）**: `ResidentChainNode::MaxPool2d` を Conv2d と同じ `conv_train` で受ける。
//!   範囲は **Conv2d の直後（または MaxPool2d の連続の後）**で、先頭ノードは Conv2d でなければならない（先頭の
//!   MaxPool2d・MaxPool2d だけの列・Linear・LayerNorm との混在は `Unsupported`）。部品は
//!   `max_pool2d_forward_device_tracked`（値だけ）・`max_pool2d_backward_device_tracked`（入力と g から dX。索引は
//!   入力から再計算する）で CPU だけ実装。再利用鍵の種別コードは 4。失敗の境界は Conv2d と同じ
//! - `steps` が store の全パラメータをちょうど 1 回ずつ覆うこと（勾配バッファの
//!   取りこぼし・weight tying を拒否する）
//! - バッチが空（`m == 0`）・最終層の出力幅 0（`n == 0`）は `Unsupported`
//!
//! # 失敗の境界（決定記録 §5 の 2 段目）
//! - 最初の dW を勾配バッファへ書く前に部品が `Unsupported` を返した場合は、そのまま返し
//!   poison しない。params・velocity・`step_count`・`sgd_used` は不変
//! - 書き込み前の `DeviceContextCaptureInProgress`（一時的な capture 衝突）も params 未変更のため
//!   poison せずそのまま返す（`predict_device_chain` と同じ扱い）
//! - 内部入口 `train_chain_optim`（optimizer 選択。#4368）だけ: 勾配書き込み後の `Unsupported`
//!   （dW 以降の部品・SGD 段・Adam 段）は書き込み前の `Unsupported`（Tape 経路への全体フォールバック
//!   条件。決定記録 §6・§17 項目 2）と区別するため `KernelLaunchFailed` へ変換する。既存の SGD・CE 入口は
//!   変換せず従来どおり返す。Adam 段の `Unsupported` は trait の契約で params・`m`・`v` が未変更の
//!   ため poison しない（`adam_state`・`step_count` も不変）
//! - それ以外の `Err`（書き込み後の失敗・SGD の失敗）は `step()` と同じく store を poison する
//!   （SGD 段の `DeviceContextCaptureInProgress` だけは params 未変更のため poison しない）
//! - どの失敗経路でも、encode 済みの中間バッファは drop せず `train_chain_hold` へ退避する
//!   （encode-only の GPU 処理が実行中でも同じデバイスメモリを再利用させないため）
//! - 成功時は encode 成功の時点で `step_count`・`sgd_used`・世代を確定する
//! - **loss ハンドルの寿命（P5 記録。MSE・CE 共通）**: 上記の「不変」は params・velocity・
//!   `step_count`・`sgd_used` を指し、直前の loss ハンドルの可読性は含まない。loss バッファは 1 本を
//!   再利用し、再利用する step の開始時に世代を進めるため、事前検証を通った試行は、書き込み前の
//!   `Unsupported` で失敗しても直前の `TrainStepLoss` を失効させうる（読むと stale エラー）
//!
//! # 失敗トークン（A08）
//! 全部品を `_tracked` 版で呼び、store の `failure_token` へ登録する。loss を読んだ後に
//! トークンを再検査し、セット済みなら poison して `StorePoisoned` を返す。
//!
//! # 確保について（イシュー #3252）
//! 勾配連結バッファ・loss スカラー・層出力・dPred・層ごとの d_input と mask 後勾配・LayerNorm の dx は store が
//! step を跨いで保持する（[`TrainChainBufs`]。鍵は `(m, 各ノードの出力幅, 各ノードの種別)`。変わったら作り直す。古い組は drop せず代替スロット 1 組と退避組〈上限 2〉へ回し、同期の観測後に解放する。#4457。
//! 種別列は Linear だけのチェーンでは全て 0 で、従来の鍵と同値）。
//! 層ごとの活性化列（ReLU／Sigmoid／Tanh）は鍵に含めない（#4371）。列だけが変わった step は、形状が
//! 合う共通バッファを引き継ぎ、前活性値は層ごとのスロットで再利用する（使わない層のスロットは解放せず
//! 残す。CUDA managed 配置の drop はイベント完了待ちを伴うため、encode-only の契約を保つ）。
//! 部品ごとに `BackendOps::*_into_tracked`（出力先を受け取る版）を先に試し、`Unsupported` を返す
//! 部品だけが確保版の `*_tracked` を使う（`Unsupported` はここで消費し、チェーン全体の
//! `Unsupported` としては表に出さない。能力は [`TrainChainCaps`] へラッチする）。
//! - CUDA: 全部品が `_into` 対応のため、定常状態（2 step 目以降）の区間内の確保は 0
//!   （永続ワークスペースは初回だけ grow）。ストリーム順序契約により、前 step の読み出しより
//!   今回の書き込みが後になるためホスト同期なしで再利用しても競合しない
//! - Metal: `_into` 未対応のため従来どおり step ごとに確保する（pool 再利用で同期は起きない）。CPU は
//!   `_into` 対応（9 部品。facade の切替 bit 一致テストは引き継いだバッファへの書き込みを実際に通る）
//! - 初回 step は確保した出力へ `_into` を 1 回試して能力を確定する（同じ結果の上書き）
//! - 失敗経路のバッファは再利用せず `train_chain_hold` へ退避する
//! - 古い loss ハンドルは世代検査が拒否する（loss バッファを再利用する step の開始時に世代を進める）
//!
//! # 一括再生機構（Graph capture。イシュー #3260。opt-in・既定 OFF）
//! 2 step 目以降で、部品ごとの encode の**前**に `BackendOps::train_chain_captured` を 1 回試す
//! （[`DeviceParamStore::try_captured_train_step`]）。CUDA は opt-in（環境変数
//! `FANDHE_AI_CUDA_GRAPH_TRAIN`）が ON のとき step 全体を 1 本の graph へ capture・再生し、それ以外の
//! バックエンドと既定の CUDA は `Ok(None)` で、従来のチェーンがそのまま走る（出力も経路も不変）。
//! - 適用条件: 成功 step を 1 回以上経ている・前 step の永続バッファ一式を鍵つきで再利用できる・
//!   勾配バッファと velocity を新規確保していない・使う部品の `_into` 対応が確定済み
//! - `Ok(None)` なら store もバッファも変えていないので、同じ step を従来のチェーンで実行する
//!   （Tape 経路へは落とさない。`Unsupported` はバックエンドが外へ返さない契約）
//! - `Err(DeviceContextCaptureInProgress)` は launch 前の一過性の衝突で poison しない。外側の
//!   [`DeviceParamStore::train_step_device_chain`] が待ち上限つきで step 全体をやり直す
//! - それ以外の `Err` は書き込み後の可能性があるため store を poison する
//! - **非 capture チェーンの排他（イシュー #3596）**: capture 試行が `Ok(false)` のあと、チェーン
//!   （encode ＋ SGD）の間 `BackendOps::begin_device_chain_scope` のスコープを関数末尾まで持つ。
//!   CUDA では別スレッドの capture 開始がチェーンの完走を待ち、capture 開始後の新しいチェーンは
//!   **書き込み前**（スコープ取得）に `DeviceContextCaptureInProgress` を受けるため、書き込み後に
//!   この衝突で poison される経路はない（SGD 段の同エラー分岐は防御として残す）。スコープは capture
//!   試行・待機の外で取る（持ったまま capture すると開始が拒否される）
//! - capture 区間の本体は `backend-cuda/src/graph.rs::launch_train_chain` にあり、**`encode_train_chain`
//!   ＋ SGD と同じ順・同じ引数**で部品を呼ぶ（bit 一致のため）。ここの順序を変えたらそちらも直す

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{
    Activation, BackendOps, Conv2dParams, DeviceMatrixLayout, EmbeddingGradTarget, MseReduction,
    Pool2dParams, SgdStepConfig, TrainChainCaptureLayer, TrainChainCapturePlan,
};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;

use crate::grad::{cross_entropy_loss_scale, mse_loss_scale};
use crate::optim::resident_input::{ResidentInput, TrainStepLoss};
use crate::optim::sgd::SgdConfig;
use crate::tape::Tape;
use crate::var::Reduction;

use super::train_chain_optim::ResidentChainOptimizer;
use super::{ChainStep, DeviceParamStore, ResidentLeaf};

mod mha_train;

mod conv_train;
use conv_train::ConvTrainLayer;

/// 別スレッドの Graph capture と衝突した step を待って再試行する際の待ち上限（全体）。
/// `predict_device_chain` の `PREDICT_CAPTURE_WAIT_TIMEOUT` と同じ値（イシュー #3205・#3260）。
/// テストでは mock の待機が即時に返るため、busy-loop を避けて短くする。
#[cfg(not(test))]
const TRAIN_CAPTURE_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(1000);
#[cfg(test)]
const TRAIN_CAPTURE_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(30);

/// 検証済みの Linear（＋直後の活性化）1 層分の計画。
#[derive(Debug, Clone, Copy)]
struct LinearLayer {
    w_slot: usize,
    b_slot: Option<usize>,
    act: Activation,
}

/// 検証済みの LayerNorm 1 層分の計画（イシュー #4387）。`hidden` は最終軸の幅（直前ノードの出力幅）。
/// affine（`weight`＝γ・`bias`＝β）は独立に省略できる（facade の `add_layer_norm` は両方持つが、
/// ノード型の契約としては両方 `None` も通す）。
#[derive(Debug, Clone, Copy)]
struct LnLayer {
    w_slot: Option<usize>,
    b_slot: Option<usize>,
    eps: f32,
    hidden: usize,
}

/// 検証済みの Embedding 1 層分の計画（イシュー #4388）。重みは `[num_embeddings, dim]`。先頭ノードにだけ置け、
/// 入力は検証済みの ids ハンドル（`upload_embedding_ids`）なので dx を作らない。
#[derive(Debug, Clone, Copy)]
struct EmbLayer {
    w_slot: usize,
    num_embeddings: usize,
    dim: usize,
    padding_idx: Option<usize>,
}

/// 検証済みの残差（skip 接続）1 ノード分の計画（イシュー #4496）。`start` は skip 元の入力を持つノード
/// の位置（`out = in(start) + out[r-1]`。`start == 0` ならチェーン入力 x）、`width` は加算する 2 経路に
/// 共通の最終軸の幅。パラメータは持たない。
#[derive(Debug, Clone, Copy)]
struct ResLayer {
    start: usize,
    width: usize,
}

/// 検証済みの 1 ノード分の計画。Linear は従来どおり、LayerNorm（#4387）・Embedding（#4388）・残差（#4496）は
/// 別種のノード。
#[derive(Debug, Clone, Copy)]
enum ChainLayer {
    Linear(LinearLayer),
    LayerNorm(LnLayer),
    Embedding(EmbLayer),
    Residual(ResLayer),
}

impl ChainLayer {
    /// Linear の活性化（LayerNorm は活性化を持たないので `None`）。
    fn act(&self) -> Activation {
        match self {
            ChainLayer::Linear(l) => l.act,
            ChainLayer::LayerNorm(_) | ChainLayer::Embedding(_) | ChainLayer::Residual(_) => {
                Activation::None
            }
        }
    }

    fn linear_plan(&self) -> Option<&LinearLayer> {
        match self {
            ChainLayer::Linear(l) => Some(l),
            ChainLayer::LayerNorm(_) | ChainLayer::Embedding(_) | ChainLayer::Residual(_) => None,
        }
    }
}

/// 内部入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_loss` が受ける 1 ノード
/// （イシュー #4387）。`ChainStep`（`(weight, bias, act)` のタプル。`DeviceParamStore` の公開メソッドの
/// 引数型で、形を変えると SemVer 破壊になる）はそのままにし、層の種別を持つ列はこの型で別に表す。
/// `Activation` に LayerNorm を相乗りさせない（活性化は Linear ノードが持つ）。facade は再エクスポート
/// しない（`ResidentChainLoss` と同じ内部入口の一員）。
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum ResidentChainNode<'a, 't> {
    /// `y = act(x · W + b)`。`ChainStep` と同じ意味。
    Linear {
        weight: &'a ResidentLeaf<'t>,
        bias: Option<&'a ResidentLeaf<'t>>,
        act: Activation,
    },
    /// 最終軸の LayerNorm（`weight`＝γ・`bias`＝β は shape `[hidden]`。`eps` は有限かつ 0 以上）。
    /// 直後に活性化は置けない（ReLU 等の単体 forward フックが無い）。
    LayerNorm {
        weight: Option<&'a ResidentLeaf<'t>>,
        bias: Option<&'a ResidentLeaf<'t>>,
        eps: f32,
    },
    /// MultiheadAttention（self-attention。`batch_first = true`・マスクなし・非 causal・kdim = vdim = E。
    /// イシュー #4390）。入力は `[B, L, E]`（rank 3）で、weight は `[E, E]`・bias は `[E]`。bias は 4 つとも
    /// `Some` か 4 つとも `None`。連続可で、**Linear・LayerNorm・Embedding・Flatten(1, 2) との混在も受ける**
    /// （#4536。Flatten の後ろには MHA を置けない。Conv2d・MaxPool2d との混在は対象外。Residual との混在は
    /// #4497 から受ける）。
    /// 損失は MSE（mean）・更新は SGD に限る。部品は
    /// `multihead_attention_{forward,backward}_device_tracked`（CPU・CUDA〈#4579・#4580〉・Metal が実装）。
    MultiheadAttention {
        q_weight: &'a ResidentLeaf<'t>,
        q_bias: Option<&'a ResidentLeaf<'t>>,
        k_weight: &'a ResidentLeaf<'t>,
        k_bias: Option<&'a ResidentLeaf<'t>>,
        v_weight: &'a ResidentLeaf<'t>,
        v_bias: Option<&'a ResidentLeaf<'t>>,
        out_weight: &'a ResidentLeaf<'t>,
        out_bias: Option<&'a ResidentLeaf<'t>>,
        num_heads: usize,
    },
    /// 行 gather の Embedding（イシュー #4388。`weight` は `[V, D]`）。**ノード 0 にだけ置ける**
    /// （入力が ids のため。ノード 1 以降は `Unsupported`）。このとき `x` は `upload_embedding_ids` が置いた
    /// 検証済み ids ハンドルだけを受ける。`padding_idx` の行は勾配を 0 にする（`Var::embedding` と同じ）。
    Embedding {
        weight: &'a ResidentLeaf<'t>,
        padding_idx: Option<usize>,
    },
    /// `y = act(conv2d(x, weight) + bias)`（イシュー #4381。`x` は `[N, Cin, H, W]`）。`weight` は
    /// `[Cout, Cin/groups, kH, kW]`・`bias` は `[Cout]`、`params` の `kernel_size` は weight の `kH, kW` と
    /// 一致しなければならない。`act` は `None`・`Relu` のみ。**Conv2d・MaxPool2d の並び（＋Flatten 後の
    /// Linear。#4385）**だけで、Flatten なしの Linear・LayerNorm との混在は `Unsupported`・損失は MSE または
    /// CE（#4489。最終出力が rank 2 の列のみ）・更新は SGD だけ。`Conv2dParams` は
    /// `Clone` のみなので参照で持ち、この型の `Copy` を保つ。
    Conv2d {
        weight: &'a ResidentLeaf<'t>,
        bias: Option<&'a ResidentLeaf<'t>>,
        params: &'a Conv2dParams,
        act: Activation,
    },
    /// 2 次元 max pooling（イシュー #4384。`ceil_mode = false` 相当。`Pool2dParams` は `Clone` のみなので
    /// 参照で持ち、この型の `Copy` を保つ）。**Conv2d の直後（または MaxPool2d の連続の後）にだけ置ける**
    /// （先頭ノードは Conv2d。先頭の MaxPool2d・Linear・LayerNorm との混在は `Unsupported`）。損失は MSE または CE（#4489。
    /// 最終出力が rank 2 の列のみ）・更新は SGD だけ。部品は `max_pool2d_{forward,backward}_device_tracked`（CPU のみ実装。勝者の索引は
    /// 持たず backward が入力から再計算する）。
    MaxPool2d { params: &'a Pool2dParams },
    /// Conv・Pool 領域（rank 4）と Linear 領域（rank 2）をつなぐ Flatten（イシュー #4385）。受けるのは
    /// `start_dim == 1`・`end_dim == 3`（`[N, C, H, W]` → `[N, C·H·W]`）だけで、Conv2d・MaxPool2d の直後に
    /// 列内で 1 回だけ置け、直後に Linear を 1 つ以上置く（それ以外の位置・次元は `Unsupported`）。
    /// MHA を含む列では `(1, 2)`（`[B, L, d]` → `[B, L*d]`）だけを系列の領域で 1 回受ける（#4536。直後に
    /// Linear か LayerNorm が要る）。
    /// 出力 shape は Tape の `Var::flatten` と同じ `flatten_out_shape` で求める。metadata だけの reshape で
    /// 専用の部品を持たず、直後の Linear が入力 shape `[N, F]` として吸収する。損失は MSE または CE（#4489）。
    Flatten { start_dim: usize, end_dim: usize },
    /// 残差（skip 接続。イシュー #4496）。ノードの位置を `r` として `out[r] = in(start) + out[r-1]`
    /// （`in(start)` はノード `start` の入力。`start == 0` ならチェーン入力 x、それ以外は `out[start-1]`。
    /// 加算の左辺を skip にするのは Tape の `input.add(&block_out)` と同じ順）。backward は同形状の加算の
    /// VJP として上流勾配を 2 経路へそのまま流し、skip 元で 2 つの経路の勾配を足し合わせる（`Op::Add` の
    /// bias 縮約とは別物で縮約はしない）。パラメータは持たない。
    ///
    /// 計画段階で次を型付きエラーで拒否する（`self` は不変・デバイス演算の発行前）: `start >= r`（空ブロック）・
    /// 先頭ノードが Embedding のときの `start == 0`・直前の残差の位置以下の `start`（入れ子・重なり・同じ
    /// skip 元の共有）・2 経路の幅の不一致・直後が LayerNorm でも列末尾でもない配置（post-norm の
    /// `Residual → LayerNorm`、または残差で終わる列だけ）。Conv2d との混在は `Unsupported`。MHA を含む列の残差は
    /// `mha_train.rs` が受ける（#4497。Flatten より後ろの残差は `Unsupported`）。
    Residual { start: usize },
    /// 系列軸の平均（`Mean(dim = 1, keepdim = false)`。`[B, L, D]` → `[B, D]`。イシュー #4499）。受けるのは
    /// **MHA を含む列だけ**（`mha_train`。MHA・TransformerEncoderLayer の後ろの系列プーリング）で、
    /// `dim == 1 && !keepdim` 以外・先頭・列内 2 回目・Flatten との同居・直後が MHA／Residual・MHA を含まない
    /// 列（dense・conv の計画）は `Unsupported`（書き込み前・`self` 不変）。直後は Linear・LayerNorm か列末尾。
    /// 部品は `mean_seq_{forward,backward}_device_tracked`（CPU のみ実装。Tape の `mean_dims` と bit 一致）。
    /// パラメータは持たない。損失は MSE（mean）・更新は SGD に限る。
    Mean { dim: usize, keepdim: bool },
}

/// 事前検証が返す計画（イシュー #4381）。Linear・LayerNorm の列は従来の [`ChainLayer`] 列、Conv2d の列は
/// [`ConvTrainLayer`] 列（`conv_train` が検証・encode を持つ）。両者を混ぜることはできない。
enum ChainPlan {
    Dense {
        layers: Vec<ChainLayer>,
        io: DenseIo,
    },
    Conv(Vec<ConvTrainLayer>),
}

/// Linear・LayerNorm・Embedding の列の入出力の形（イシュー #4491）。
///
/// 系列入力（ids `[B, L]`、先頭 LayerNorm の x `[B, L, D]`）は、行優先で同じメモリ配置の行空間
/// `[B*L, d]` へ平坦化して通す。内部バッファ・backend の部品は変えず、view を取る部品へ渡す shape と、
/// shape 完全一致を要求する MSE の `y` との橋渡しだけをここで持つ。rank 2 の既存列では
/// `x_view_shape == x.shape()`・`loss_shape == None`・`rows == x.shape()[0]` で従来と同値。
struct DenseIo {
    /// 行数（`B*L`。rank 2 の入力では `x.shape()[0]`）。再利用鍵・CE の scale に使う。
    rows: usize,
    /// 先頭ノードが x を view で受けるときの平坦化 shape（Embedding: `[rows]`、LayerNorm: `[rows, hidden]`）。
    x_view_shape: Vec<usize>,
    /// `y` の shape が `[rows, n_last]` と異なるとき（系列入力の MSE）だけ `Some(y.shape())`。
    loss_shape: Option<Vec<usize>>,
    /// 系列入力か（capture の対象外にする防御用）。
    seq: bool,
}

/// `ChainStep` 列を Linear だけのノード列へ写す（既存入口の薄い変換。数値・確保・検査は変えない）。
fn steps_as_nodes<'a, 't>(steps: &[ChainStep<'a, 't>]) -> Vec<ResidentChainNode<'a, 't>> {
    steps
        .iter()
        .map(|&(weight, bias, act)| ResidentChainNode::Linear { weight, bias, act })
        .collect()
}

/// encode 中の失敗。`written` は勾配バッファへ 1 回以上書いたか。
type EncodeFailure = (BackendError, bool);

/// 部品の番号（[`TrainChainCaps`] の添字）。
const PART_FORWARD: usize = 0;
const PART_MSE: usize = 1;
const PART_MSE_BWD: usize = 2;
const PART_MASK: usize = 3;
const PART_LHS: usize = 4;
/// CrossEntropy 部品（#4363）。`PART_MSE` を流用しない（能力のラッチは部品ごと・バックエンドごと）。
const PART_CE: usize = 5;
const PART_CE_BWD: usize = 6;
/// 中間層活性化の部品（イシュー #4371）。**種別ごと・方向ごとに分ける**（能力のラッチが種別を
/// またいで汚染しないため。`PART_MSE` を CE に流用しないのと同じ理由）。
const PART_SIGMOID: usize = 7;
const PART_SIGMOID_BWD: usize = 8;
const PART_TANH: usize = 9;
const PART_TANH_BWD: usize = 10;
/// GELU（誤差関数版。イシュー #4372）。Sigmoid／Tanh と同じく種別ごと・方向ごとに分ける。
const PART_GELU: usize = 11;
const PART_GELU_BWD: usize = 12;
/// LayerNorm 部品（イシュー #4387）。forward・backward は別部品として能力をラッチする。
const PART_LN: usize = 13;
const PART_LN_BWD: usize = 14;
/// Embedding forward 部品（イシュー #4388）。backward は出力バッファを確保しない（`grad` へ上書きするだけ）
/// ので能力のラッチは要らない。
const PART_EMB: usize = 15;
/// 残差加算部品（イシュー #4496）。forward の `skip + block` と backward の勾配の合流は、部品は同じ
/// `residual_add_device_*` でも**能力のラッチを分ける**（forward だけ実装するバックエンドが合流で
/// 書き込み後に `Unsupported` を出すのを、ラッチ越しに forward の判定へ持ち込まないため）。
const PART_RES: usize = 16;
const PART_RES_MERGE: usize = 17;
const N_PARTS: usize = 18;

/// チェーンの層が受ける活性化（中間層・末尾共通。#4371・#4372・#4373）。中間層は常にこの述語、末尾は `None` またはこの述語を満たすこと。
fn chain_act_supported(act: Activation) -> bool {
    matches!(
        act,
        Activation::Relu | Activation::Sigmoid | Activation::Tanh | Activation::Gelu
    )
}

/// チェーンの層 1 つの活性化が位置規則を満たすかの静的検査（データ・デバイスバッファに触れない純粋関数。
/// イシュー #4375）。`plan_train_chain` が層ごとに呼び、facade の `fit_on` の静的事前検査（E1）も
/// 同じ関数を呼ぶ（述語を 1 か所に保ち食い違いを防ぐ。決定記録 `docs/compat-gpu-fit-entry-decision.md`
/// §4 E1・§6）。
///
/// 中間層は活性化必須（`None` の中間 Linear は dW が Metal で `Unsupported`）で、許す種別は
/// [`chain_act_supported`]（Relu・Sigmoid・Tanh・Gelu）。最終層は `None` に加えて同じ 4 種別を許す
/// （#4373・#4372。位置を問わず述語は 1 か所。活性化フック `activation_*_device_tracked` が受け付けるのは
/// Sigmoid・Tanh・Gelu だけで、Relu はフックを通さず Linear の活性化融合と ReLU マスク部品で処理する）。
/// 末尾活性化を許さない入口（公開の事前検証）は `allow_final_activation = false` で末尾の非 `None` を
/// `Unsupported` にする。
fn check_chain_layer_activation(
    index: usize,
    act: Activation,
    is_last: bool,
    allow_final_activation: bool,
) -> Result<(), BackendError> {
    let act_ok = if is_last {
        act == Activation::None || (allow_final_activation && chain_act_supported(act))
    } else {
        chain_act_supported(act)
    };
    if act_ok {
        return Ok(());
    }
    let final_rule = if allow_final_activation {
        "None, Relu, Sigmoid, Tanh or Gelu"
    } else {
        "None"
    };
    Err(BackendError::Unsupported(format!(
        "DeviceParamStore::train_step_device_chain: layer {index} activation {act:?} is \
         unsupported (non-final layers must be Relu, Sigmoid, Tanh or Gelu and the final \
         layer {final_rule})"
    )))
}

/// 最終層の出力幅の静的検査（純粋関数。[`check_chain_layer_activation`] と同じ位置づけ）。出力幅 0 は
/// `mse_loss_scale(1.0, 0, Mean)` が inf になり、backward / SGD が非有限の更新値を書き込むため、
/// scale 計算より前に型付きエラーで拒否する。
fn check_chain_output_width(n_last: usize) -> Result<(), BackendError> {
    if n_last == 0 {
        return Err(BackendError::Unsupported(
            "DeviceParamStore::train_step_device_chain: zero-width output (n == 0) is unsupported"
                .to_string(),
        ));
    }
    Ok(())
}

/// モデル構造だけで決まる静的検査を、層の `(活性化, 出力幅)` 列にまとめて掛ける（純粋関数）。
/// `plan_train_chain` と同じ 2 つの述語を同じ順（活性化 → 最終出力幅）で呼ぶ。facade の E1 が呼ぶ入口。
/// 内部入口 `optim::resident_train_chain` の一員で、facade の公開面には出さない（#4375）。
pub fn check_chain_static_layout(
    layers: &[(Activation, usize)],
    allow_final_activation: bool,
) -> Result<(), BackendError> {
    let last = layers.len().saturating_sub(1);
    for (i, (act, _)) in layers.iter().enumerate() {
        check_chain_layer_activation(i, *act, i == last, allow_final_activation)?;
    }
    check_chain_output_width(layers.last().map_or(0, |(_, n)| *n))
}

/// ノード列版の Linear 活性化の位置規則（データ・バッファに触れない純粋関数。イシュー #4387）。
/// [`check_chain_layer_activation`] を一般化したもので、**直後が LayerNorm または残差（#4496）の Linear は
/// `None` を許す**（どちらも Linear の dW へ行優先の勾配を渡すため、Linear の dW が転置格納の勾配を受けず、
/// Metal の dW が `Unsupported` になる問題が起きない）。それ以外は従来の規則をそのまま呼ぶので、Linear
/// だけの列（`next_is_layer_norm` が常に `false`）では [`check_chain_layer_activation`] と判定が一致する
/// （テストで固定）。`is_last` は「ノード列の最後」を指す。`next_is_layer_norm` の名は #4387 以来のまま
/// （残差もここへ含める）。
fn check_node_activation(
    index: usize,
    act: Activation,
    is_last: bool,
    next_is_layer_norm: bool,
    allow_final_activation: bool,
) -> Result<(), BackendError> {
    if next_is_layer_norm && act == Activation::None {
        return Ok(());
    }
    check_chain_layer_activation(index, act, is_last, allow_final_activation)
}

/// 各ノードの種別コード（[`ChainKey`] の第 3 要素）。バッファ再利用の添字・個数を決める構造だけを
/// 表す: 0 = 「勾配の活性化 backward を持つ Linear、または最終ノードの Linear」、1 = 「活性化なしで
/// 直後が LayerNorm または残差の Linear（mask 後勾配を作らない）」、2 = LayerNorm（dx を作る）、3 = Embedding
/// （出力だけを持ち dx を作らない。#4388）、6 = 残差（出力 1 本だけを持つ。#4496。conv の 3・4 と
/// 衝突しないよう 5 を飛ばす〈5 は #4385 の Flatten 後の Linear〉）。Linear だけの
/// 正しいチェーンでは全て 0（従来と同値の鍵）。
fn node_kinds(layers: &[ChainLayer]) -> Vec<u8> {
    let last = layers.len().saturating_sub(1);
    layers
        .iter()
        .enumerate()
        .map(|(i, l)| match l {
            ChainLayer::LayerNorm(_) => 2,
            ChainLayer::Embedding(_) => 3,
            ChainLayer::Residual(_) => 6,
            ChainLayer::Linear(lin) if i != last && lin.act == Activation::None => 1,
            ChainLayer::Linear(_) => 0,
        })
        .collect()
}

/// SGD の更新が速度バッファ（velocity）を使うか（`momentum != 0.0`）。チェーンの更新段・事前検証と
/// facade の E1（呼び出し間で速度をホストの SGD へ書き戻す経路が無いため拒否する。決定記録 §4）が
/// 同じ述語を使う。
pub fn chain_sgd_uses_velocity(config: &SgdConfig) -> bool {
    config.momentum != 0.0
}

/// 層の活性化 `act`（中間層・末尾共通。末尾の backward は dPred に `RowMajor` で掛ける。#4373）の forward／backward 部品番号。Sigmoid／Tanh／Gelu 以外は `None`
/// （ReLU は従来のマスク部品・`None` は活性化部品なし）。
fn act_part(act: Activation, backward: bool) -> Option<usize> {
    match (act, backward) {
        (Activation::Sigmoid, false) => Some(PART_SIGMOID),
        (Activation::Sigmoid, true) => Some(PART_SIGMOID_BWD),
        (Activation::Tanh, false) => Some(PART_TANH),
        (Activation::Tanh, true) => Some(PART_TANH_BWD),
        (Activation::Gelu, false) => Some(PART_GELU),
        (Activation::Gelu, true) => Some(PART_GELU_BWD),
        _ => None,
    }
}

/// チェーンの損失種別（内部）。公開入口は MSE 固定の `train_step_device_chain` で、CE は内部入口
/// `optim::resident_train_chain`（[`ResidentChainLoss`]）からだけ選べる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChainLoss {
    Mse,
    CrossEntropy,
}

/// 内部入口 `optim::resident_train_chain` が受ける損失種別（イシュー #4363）。CrossEntropy は mean 固定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResidentChainLoss {
    /// 平均二乗誤差（mean）。y は `[m, n_last]` の常駐入力。
    Mse,
    /// CrossEntropy（mean）。y は `upload_class_targets` が置いた `[m]` のクラス添字ハンドル。
    CrossEntropyMean,
}

impl From<ResidentChainLoss> for ChainLoss {
    fn from(l: ResidentChainLoss) -> Self {
        match l {
            ResidentChainLoss::Mse => ChainLoss::Mse,
            ResidentChainLoss::CrossEntropyMean => ChainLoss::CrossEntropy,
        }
    }
}

/// チェーン 1 step の実行モード（損失種別・更新段・入口種別）。`train_step_device_chain_with`・
/// `precheck_train_chain` へ直交する 3 軸を 1 つにまとめて渡す（引数数の抑制）。
#[derive(Debug, Clone, Copy)]
pub(super) struct ChainMode<'o> {
    /// 更新段（SGD／Adam／AdamW。#4368）。
    pub(super) optimizer: &'o ResidentChainOptimizer,
    /// 損失種別（MSE／CE。#4363）。
    pub(super) loss_kind: ChainLoss,
    /// 内部入口 `train_chain_optim`（optimizer 選択入口）経由なら true。既存の SGD・CE 入口は
    /// false で、従来の検証・失敗の型（書き込み後の `Unsupported` もそのまま返す）を保つ。
    /// true のときだけ、Adam 履歴つき store への SGD を拒否し、勾配書き込み後の `Unsupported` を
    /// 書き込み前のものと区別できる `KernelLaunchFailed` へ変換する（設計記録 §6・§17 項目 2）。
    pub(super) optimizer_entry: bool,
}

/// 部品ごとの `_into_tracked` 対応状況（バックエンド固有。一度確定したら変わらない）。
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct TrainChainCaps {
    /// `Unsupported` を返した部品。以後その部品は確保版だけを使う。
    unsupported: [bool; N_PARTS],
    /// `_into` が成功した部品（初回の能力判定の省略に使う）。
    probed: [bool; N_PARTS],
}

/// [`TrainChainBufs`] の再利用鍵 `(m, 各ノードの出力幅, 各ノードの種別)`（種別は [`node_kinds`]）。
/// Linear だけのチェーンでは種別列が全て 0 になるため、従来の `(m, 幅)` と同値の比較になる（#4387）。
type ChainKey = (usize, Vec<usize>, Vec<u8>);

/// step を跨いで保持する学習チェーンの出力バッファ群。`key`（`m` と各層の出力幅）が変わったら
/// 作り直す（古い組は破棄せず代替スロット 1 組＋退避組へ回す。#4457）。成功した step の分だけを戻す（失敗した step のバッファは残さない）。
/// 活性化列だけが変わった step では破棄しない（形状が合う `outs`・`t`・`gm`・`dpred` は引き継ぎ、
/// 前活性値 `pre` は層ごとのスロットで引き継ぐ。#4371 PR #4454 Codex P1）。
#[derive(Debug)]
pub(super) struct TrainChainBufs {
    key: ChainKey,
    /// この組を作った step の層ごとの活性化列。再利用の条件には使わない（変わっても形状が合う
    /// バッファは引き継ぐ）。Graph capture の適用条件（前 step と同じ列のときだけ試す）にだけ使う。
    acts: Vec<Activation>,
    outs: Vec<DeviceBuffer<f32>>,
    /// 前活性値 `[m, n_i]` の層ごとのスロット（長さは層数。#4371）。その step で Sigmoid／Tanh だった層は
    /// その step の値、それ以外の層は過去に確保した分を解放せず保持する（`key` が同じ間は形状が変わらず、
    /// 再び Sigmoid／Tanh になった step で書き込み前に全要素を上書きする。層数で有界）。
    pre: Vec<Option<DeviceBuffer<f32>>>,
    dpred: Option<DeviceBuffer<f32>>,
    /// 末尾活性化の backward 結果 `[m, n_last]`（#4373）。末尾が `None` の step では使わず、過去に確保した
    /// 分を解放せず保持する（`pre` と同じ。CUDA managed 配置の drop 待ちを encode 区間に入れない）。
    dact: Option<DeviceBuffer<f32>>,
    /// 層 `n-1`, `n-2`, .., `1` の順（生成順）の d_input（`[k, m]`）。
    t: Vec<DeviceBuffer<f32>>,
    /// 同順の mask 後勾配（`[m, k]`）。
    gm: Vec<DeviceBuffer<f32>>,
    /// LayerNorm ノードの dx（`[m, hidden]`・行優先）。LayerNorm ノードを後ろから数えた生成順（#4387）。
    ln_dx: Vec<DeviceBuffer<f32>>,
}

/// 退避組の上限（#4457）。同期なしに続く鍵の種類数がこれを超えたときだけ最古の組をその場で解放する。
pub(super) const TRAIN_CHAIN_RETIRED_MAX_SETS: usize = 2;

/// 代替スロットから追い出され、GPU 処理の完了がまだ観測できていない組（#4457）。
/// `sync_epoch` は退避時点の `device_sync_epoch`。これより epoch が進めば解放してよい。
#[derive(Debug)]
pub(super) struct RetiredChainBufs {
    sync_epoch: u64,
    /// 保持して drop を遅らせることだけが役割（読まない）。
    _bufs: Vec<DeviceBuffer<f32>>,
}

impl TrainChainBufs {
    fn into_vec(self) -> Vec<DeviceBuffer<f32>> {
        let mut v = self.outs;
        v.extend(self.pre.into_iter().flatten());
        v.extend(self.dpred);
        v.extend(self.dact);
        v.extend(self.t);
        v.extend(self.gm);
        v.extend(self.ln_dx);
        v
    }
}

/// 前 step から引き継いだ再利用バッファ（生成順に取り出す）。
#[derive(Default)]
struct ReuseQueues {
    outs: VecDeque<DeviceBuffer<f32>>,
    /// 層ごとのスロット（層番号で引く。取り出した後は `None`）。
    pre: Vec<Option<DeviceBuffer<f32>>>,
    dpred: Option<DeviceBuffer<f32>>,
    dact: Option<DeviceBuffer<f32>>,
    t: VecDeque<DeviceBuffer<f32>>,
    gm: VecDeque<DeviceBuffer<f32>>,
    ln_dx: VecDeque<DeviceBuffer<f32>>,
    loss: Option<DeviceBuffer<f32>>,
}

/// encode 中に生成した GPU バッファの置き場。成功・失敗どちらの経路でも、encode-only の GPU 処理が
/// 完了するまでバッファを解放しないよう、呼び出し側が [`Self::into_held`]／[`Self::finish`] で
/// store へ退避する。
#[derive(Default)]
struct ChainScratch {
    outs: Vec<DeviceBuffer<f32>>,
    /// 層ごとの前活性値（Sigmoid／Tanh 以外の層は `None`。失敗経路でも GPU 完了まで解放しない。#4371）。
    pre: Vec<Option<DeviceBuffer<f32>>>,
    loss: Option<DeviceBuffer<f32>>,
    dpred: Option<DeviceBuffer<f32>>,
    /// 末尾活性化の backward 結果（末尾が `None` なら `None`。#4373）。
    dact: Option<DeviceBuffer<f32>>,
    t: Vec<DeviceBuffer<f32>>,
    gm: Vec<DeviceBuffer<f32>>,
    /// LayerNorm ノードの dx（生成順。#4387）。
    ln_dx: Vec<DeviceBuffer<f32>>,
    /// Conv2d ノードの dX（後ろの層から生成順。#4381）。再利用せず、成否に依らず `hold` へ退避する。
    conv_dx: Vec<DeviceBuffer<f32>>,
    /// 残差の skip 元で合流した勾配 `[m, n]`・行優先（後ろの層から生成順。#4496）。`ChainKey` は `start` を
    /// 含まない（幅と種別が同じでも skip 元の位置が違う列で個数が変わる）ので step を跨いで再利用せず、
    /// `conv_dx` と同じく成否に依らず `hold` へ退避する。
    res_g: Vec<DeviceBuffer<f32>>,
    /// 再利用できず捨てるバッファ（世代切れ・`Unsupported` 確定後・未消費分）。実行中の GPU 処理が
    /// 触れうるため解放せず退避する。
    hold: Vec<DeviceBuffer<f32>>,
    reuse: ReuseQueues,
    /// 部品ごとの `_into` 対応状況（encode 中に更新し、呼び出し側が store へ書き戻す）。
    caps: TrainChainCaps,
}

impl ChainScratch {
    fn with_reuse(
        bufs: Option<TrainChainBufs>,
        loss: Option<DeviceBuffer<f32>>,
        caps: TrainChainCaps,
    ) -> Self {
        let mut reuse = ReuseQueues {
            loss,
            ..ReuseQueues::default()
        };
        if let Some(b) = bufs {
            reuse.outs = b.outs.into();
            reuse.pre = b.pre;
            reuse.dpred = b.dpred;
            reuse.dact = b.dact;
            reuse.t = b.t.into();
            reuse.gm = b.gm.into();
            reuse.ln_dx = b.ln_dx.into();
        }
        Self {
            reuse,
            caps,
            ..Self::default()
        }
    }

    /// 未消費の再利用バッファを `hold` へ移す。
    fn drain_reuse_into_hold(&mut self) {
        let r = std::mem::take(&mut self.reuse);
        self.hold.extend(r.outs);
        self.hold.extend(r.pre.into_iter().flatten());
        self.hold.extend(r.dpred);
        self.hold.extend(r.dact);
        self.hold.extend(r.t);
        self.hold.extend(r.gm);
        self.hold.extend(r.ln_dx);
        self.hold.extend(r.loss);
    }

    /// 失敗経路: loss を除く全バッファを 1 本の Vec へ集約し、loss と共に返す。
    fn into_held(mut self) -> (Option<DeviceBuffer<f32>>, Vec<DeviceBuffer<f32>>) {
        self.drain_reuse_into_hold();
        let mut hold = self.hold;
        hold.extend(self.dpred);
        hold.extend(self.dact);
        hold.extend(self.outs);
        hold.extend(self.pre.into_iter().flatten());
        hold.extend(self.t);
        hold.extend(self.gm);
        hold.extend(self.ln_dx);
        hold.extend(self.conv_dx);
        hold.extend(self.res_g);
        (self.loss, hold)
    }

    /// 成功経路: loss・次 step へ引き継ぐバッファ群・捨てるバッファに分けて返す。
    fn finish(
        mut self,
        key: ChainKey,
        acts: Vec<Activation>,
    ) -> (
        Option<DeviceBuffer<f32>>,
        TrainChainBufs,
        Vec<DeviceBuffer<f32>>,
    ) {
        // 前活性値は層ごとのスロットで引き継ぐ。この step で使わなかった層（活性化列の変更で
        // Sigmoid／Tanh でなくなった層）の持ち越し分は hold へ移さず次 step の再利用元に残す
        // （hold は次の step の確定で置き換わり drop されるため、移すと待機が 1 step ずれるだけになる）。
        let mut reuse_pre = std::mem::take(&mut self.reuse.pre);
        let mut pre = std::mem::take(&mut self.pre);
        let slots = pre.len().max(reuse_pre.len());
        pre.resize_with(slots, || None);
        reuse_pre.resize_with(slots, || None);
        for (slot, carried) in pre.iter_mut().zip(reuse_pre) {
            match (slot.is_some(), carried) {
                (false, carried) => *slot = carried,
                // 通常は到達しない（使う層は持ち越し分を取り出し済み）。取り違えず退避する。
                (true, Some(extra)) => self.hold.push(extra),
                (true, None) => {}
            }
        }
        // 末尾活性化の勾配スロットも同じ扱い。この step で使わなかった（末尾が `None`）場合の持ち越し分は
        // 再利用元に残し、使った場合に持ち越し分が残っていれば退避する（通常は到達しない。#4373）。
        let mut dact = self.dact.take();
        if let Some(carried) = self.reuse.dact.take() {
            if dact.is_none() {
                dact = Some(carried);
            } else {
                self.hold.push(carried);
            }
        }
        self.drain_reuse_into_hold();
        // Conv2d の dX は次 step で再利用しない（#4381）。GPU 処理の完了まで解放しないよう hold へ退避する。
        let conv_dx = std::mem::take(&mut self.conv_dx);
        self.hold.extend(conv_dx);
        // 残差の合流バッファも次 step で再利用しない（#4496）。
        let res_g = std::mem::take(&mut self.res_g);
        self.hold.extend(res_g);
        (
            self.loss,
            TrainChainBufs {
                key,
                acts,
                outs: self.outs,
                pre,
                dpred: self.dpred,
                dact,
                t: self.t,
                gm: self.gm,
                ln_dx: self.ln_dx,
            },
            self.hold,
        )
    }
}

/// backward で「あるノードの出力についての勾配」が置かれているバッファの所在（イシュー #4496）。
/// 参照ではなく添字で持つので、残差の上流勾配 `g_R` を skip 元の反復（`g_R` を作った反復より後）まで
/// 控えておける（その間に `ln_dx` 等へバッファが積まれても添字は変わらない）。
#[derive(Debug, Clone, Copy)]
enum GradLoc {
    Dpred,
    Dact,
    /// `scratch.t[i]`（Linear の d_input。転置格納）。
    T(usize),
    /// `scratch.gm[i]`（活性化つき Linear の mask 後勾配）。
    Gm(usize),
    /// `scratch.ln_dx[i]`（LayerNorm の dx。行優先）。
    LnDx(usize),
    /// `scratch.res_g[i]`（skip 元で合流した勾配。行優先）。
    ResG(usize),
}

/// [`GradLoc`] を `ChainScratch` のフィールドから引く。関数にせずマクロにするのは、返した参照が
/// `scratch` 全体の借用にならず、呼び出し側が `scratch.caps`・`scratch.hold`・`scratch.reuse` を
/// 同時に可変借用できるようにするため（フィールド単位の借用）。
macro_rules! grad_ref {
    ($scratch:expr, $loc:expr) => {
        match $loc {
            GradLoc::Dpred => $scratch.dpred.as_ref(),
            GradLoc::Dact => $scratch.dact.as_ref(),
            GradLoc::T(i) => $scratch.t.get(i),
            GradLoc::Gm(i) => $scratch.gm.get(i),
            GradLoc::LnDx(i) => $scratch.ln_dx.get(i),
            GradLoc::ResG(i) => $scratch.res_g.get(i),
        }
    };
}

/// ノード `j` の**出力**についての勾配の所在と格納（イシュー #4496）。backward のノード腕が上流勾配を選ぶ
/// 位置規則を 1 か所にまとめたもの。判定順:
/// 1. 最終ノードなら末尾活性化の backward 結果（あれば）か dPred（行優先）。
/// 2. `j` の出力が残差の skip 入力（`Residual { start == j + 1 }`）なら、その合流バッファ（行優先。
///    合流は `start` の反復で済んでいる）。
/// 3. それ以外は直後 `j + 1` の種別: Linear なら d_input `t`（転置格納）、LayerNorm なら dx（行優先）、
///    残差ならその残差の出力についての勾配（残差は 2 経路へ上流勾配をそのまま流す）。
///
/// 添字は「最後に積んだバッファ」を指す（直後のノードの反復が積んだ直後に呼ぶ前提）。呼び出しの時点で
/// 対象が積まれていなければ参照解決（[`grad_ref`]）が `None` になり、呼び出し側が内部矛盾として拒否する。
fn out_grad_loc(
    layers: &[ChainLayer],
    j: usize,
    s: &ChainScratch,
) -> (GradLoc, DeviceMatrixLayout) {
    let last_of = |n: usize| n.saturating_sub(1);
    if j + 1 == layers.len() {
        return if s.dact.is_some() {
            (GradLoc::Dact, DeviceMatrixLayout::RowMajor)
        } else {
            (GradLoc::Dpred, DeviceMatrixLayout::RowMajor)
        };
    }
    if layers
        .iter()
        .any(|l| matches!(l, ChainLayer::Residual(r) if r.start == j + 1))
    {
        return (
            GradLoc::ResG(last_of(s.res_g.len())),
            DeviceMatrixLayout::RowMajor,
        );
    }
    match &layers[j + 1] {
        ChainLayer::Linear(_) => (
            GradLoc::T(last_of(s.t.len())),
            DeviceMatrixLayout::Transposed,
        ),
        ChainLayer::Residual(_) => out_grad_loc(layers, j + 1, s),
        ChainLayer::LayerNorm(_) | ChainLayer::Embedding(_) => (
            GradLoc::LnDx(last_of(s.ln_dx.len())),
            DeviceMatrixLayout::RowMajor,
        ),
    }
}

/// 層の活性化 `act`（Sigmoid／Tanh／ReLU）の backward 部品を 1 回呼ぶ（末尾・中間層共通。#4373）。
/// 呼ぶのは 1 回だが、`produce_part` の初回の能力プローブ（未確定の部品で確保版の成功後に `_into_tracked`
/// を 1 回試し、同じ結果を再計算する）は別に走る。`_into_tracked` 対応のバックエンドでは初回 step だけ
/// 実呼び出しが確保版 1 + `_into_tracked` 1 になり、確定後の step は再利用バッファへの `_into_tracked` 1 回になる。
/// 部品の選択（Sigmoid／Tanh は `activation_backward_*`、ReLU は `relu_backward_mask_*`）と、
/// `_into_tracked`（再利用）／確保版の呼び分けをここへ集約する。`g_layout` は勾配 `g` の格納
/// （末尾は dPred の `RowMajor`、中間層は d_input の `Transposed`）、`v` は層の forward 出力。
/// 書き込み前後で異なる `Unsupported` の扱いは呼び出し元に残す（ここでは変換しない）。
#[allow(clippy::too_many_arguments)]
fn produce_act_backward(
    ops: &dyn BackendOps,
    token: &fandhe_ai_tensor_core::DispatchFailureCell,
    scratch_caps: &mut TrainChainCaps,
    hold: &mut Vec<DeviceBuffer<f32>>,
    reuse: Option<DeviceBuffer<f32>>,
    act: Activation,
    g: DeviceBufferView<'_>,
    g_layout: DeviceMatrixLayout,
    v: DeviceBufferView<'_>,
) -> Result<DeviceBuffer<f32>, BackendError> {
    if let Some(part) = act_part(act, true) {
        produce_part(
            part,
            scratch_caps,
            reuse,
            hold,
            &mut |o| ops.activation_backward_device_into_tracked(act, g, g_layout, v, o, token),
            &mut || ops.activation_backward_device_tracked(act, g, g_layout, v, token),
        )
    } else {
        produce_part(
            PART_MASK,
            scratch_caps,
            reuse,
            hold,
            &mut |o| ops.relu_backward_mask_device_into_tracked(g, g_layout, v, o, token),
            &mut || ops.relu_backward_mask_device_tracked(g, g_layout, v, token),
        )
    }
}

/// 1 部品の出力を得る。再利用バッファがあれば `into`（`_into_tracked`）で書き込み、なければ
/// `alloc`（確保版 `_tracked`）で確保する。`into` の `Unsupported` は部品単位のフォールバックの
/// 合図として消費し（チェーン全体には伝播させない）、`caps` へラッチして以後は `_into` を試さない。
/// 世代切れ（古いバッファ）は捨てて確保し直す。初回（再利用バッファなし）は確保した出力へ
/// `into` を 1 回試して能力を確定する（同じ結果の上書き。`predict_device_chain` と同じ方式）。
/// 捨てるバッファは実行中の GPU 処理が触れうるため `hold` へ退避する（drop しない）。
fn produce_part(
    part: usize,
    caps: &mut TrainChainCaps,
    reuse: Option<DeviceBuffer<f32>>,
    hold: &mut Vec<DeviceBuffer<f32>>,
    into: &mut dyn FnMut(&mut DeviceBuffer<f32>) -> Result<(), BackendError>,
    alloc: &mut dyn FnMut() -> Result<DeviceBuffer<f32>, BackendError>,
) -> Result<DeviceBuffer<f32>, BackendError> {
    let non_empty = |b: &DeviceBuffer<f32>| b.shape().iter().product::<usize>() != 0;
    if let Some(mut out) = reuse {
        if caps.unsupported[part] || !non_empty(&out) {
            hold.push(out);
        } else {
            match into(&mut out) {
                Ok(()) => {
                    // 再利用バッファへの `_into` 成功も能力の確定（活性化列の変更で初めて使う部品が
                    // 引き継いだバッファへ書く場合に、確保経路の判定を待たず capture 条件を満たせる）。
                    caps.probed[part] = true;
                    return Ok(out);
                }
                Err(BackendError::Unsupported(_)) => {
                    caps.unsupported[part] = true;
                    hold.push(out);
                }
                Err(BackendError::StaleDeviceGeneration { .. }) => hold.push(out),
                Err(e) => {
                    hold.push(out);
                    return Err(e);
                }
            }
        }
    }
    let mut out = alloc()?;
    if !caps.unsupported[part] && !caps.probed[part] && non_empty(&out) {
        match into(&mut out) {
            Ok(()) => caps.probed[part] = true,
            Err(BackendError::Unsupported(_)) => caps.unsupported[part] = true,
            Err(BackendError::StaleDeviceGeneration { .. }) => {}
            Err(e) => {
                hold.push(out);
                return Err(e);
            }
        }
    }
    Ok(out)
}

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(format!("DeviceParamStore::train_step_device_chain: {msg}"))
}

/// CrossEntropy の目標ハンドル `y` の事前検査（形状 `[rows]` → 検証済みハンドルかつ C == 最終層の幅
/// の順）。学習の事前検証（`plan_train_chain`）と検証の読み取り専用入口（`evaluate_device_chain_loss`。
/// イシュー #4376・PR #4470 レビュー指摘）が共有し、同じ検査・同じエラー本文でデバイス演算の発行前に
/// 拒否する（生の f32 入力・C 違いは損失部品へ届く前に止める。A03/A08）。
pub(super) fn check_class_target_handle(
    rows: usize,
    y: &ResidentInput,
    n_last: usize,
) -> Result<(), BackendError> {
    let ys = y.shape();
    if ys != [rows] {
        return Err(BackendError::ShapeMismatch(
            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                lhs: ys.to_vec(),
                rhs: vec![rows],
            },
        ));
    }
    match y.class_targets() {
        Some(c) if c == n_last => Ok(()),
        Some(c) => Err(invalid(format!(
            "class targets were validated for {c} classes but the final layer outputs {n_last}"
        ))),
        None => Err(invalid(
            "CrossEntropy needs class targets uploaded by upload_class_targets \
             (a raw resident input is not accepted)"
                .to_string(),
        )),
    }
}

impl DeviceParamStore {
    /// 検証（読み取り専用。`evaluate_device_chain_loss`）の CrossEntropy 目標ハンドル検査。最終層の幅
    /// `n_last` は最後の step の weight 形状 `[k, n]` から取り、学習の事前検証と同じ
    /// [`check_class_target_handle`] に通す。forward の発行前に呼ぶ（デバイス演算を 1 つも積まずに拒否する）。
    pub(super) fn check_eval_class_targets<'t>(
        &self,
        x: &ResidentInput,
        y: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
    ) -> Result<(), BackendError> {
        let Some((weight, _, _)) = steps.last() else {
            return Err(invalid("steps must not be empty".to_string()));
        };
        let w = self.checked_resident_buffer(weight.store_id, weight.slot)?;
        let n_last = match w.shape() {
            [_, n] => *n,
            other => {
                return Err(invalid(format!(
                    "last layer: weight must be rank 2, got shape {other:?}"
                )));
            }
        };
        let rows = x.shape().first().copied().unwrap_or(0);
        check_class_target_handle(rows, y, n_last)
    }

    /// forward・MSE（mean）・backward（dW・bias 勾配・ReLU マスク・L2 以降の d_input）・
    /// SGD を encode-only で 1 区間に積み、loss ハンドルを返す。この区間に同期は無い
    /// （モジュール doc 参照）。
    ///
    /// `x`・`y` は [`Self::upload_resident_input`] が窓の外で upload したハンドル。
    /// `steps` は `predict_device_chain` と同じ `(weight, bias, act)` の列。
    ///
    /// 別スレッドの Graph capture と衝突した場合（`DeviceContextCaptureInProgress`。書き込み前、
    /// または SGD 段の衝突で params は未変更）は、待ち上限（`TRAIN_CAPTURE_WAIT_TIMEOUT`）の範囲で
    /// capture の終了を待って step 全体をやり直す（`predict_device_chain` と同型。イシュー #3260・
    /// 決定記録 `docs/backend-cuda-graph-step-capture-design.md` §8.5）。やり直しで部分結果は
    /// 漏れない（勾配バッファと loss は次の試行が全要素を上書きする）。capture が 1 つも無ければ
    /// このエラーは起きず、ループは 1 回で抜ける。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。`fandhe_ai::compat::Sequential::train_step_resident`（事前検証・フォールバック・loss 記録を含む学習ステップ全体）を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn train_step_device_chain<'t>(
        &mut self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        // 公開入口は末尾活性化を拒否する（`validate_train_step_device_chain` と同じ範囲。決定記録 §5・§14）。
        self.train_step_device_chain_loss(tape, x, y, steps, config, (ChainLoss::Mse, false))
    }

    /// [`Self::train_step_device_chain`] の損失種別付き本体（待機・再試行ループを含む）。MSE の公開入口と
    /// 内部入口 `optim::resident_train_chain`（CE。#4363）が共有する。`pub(crate)` で、
    /// `DeviceParamStore` の公開面は増やさない。
    pub(crate) fn train_step_device_chain_loss<'t>(
        &mut self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
        config: &SgdConfig,
        // （損失種別, 末尾活性化を許すか）。引数数の抑制のため 1 つにまとめる。
        (loss_kind, allow_final_activation): (ChainLoss, bool),
    ) -> Result<TrainStepLoss, BackendError> {
        let mode = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(*config),
            loss_kind,
            optimizer_entry: false,
        };
        self.train_step_device_chain_with(tape, x, y, steps, mode, allow_final_activation)
    }

    /// 損失種別・optimizer 選択つきの本体（待機・再試行ループ。イシュー #4368）。SGD の既存入口
    /// （[`Self::train_step_device_chain_loss`] 経由）と内部入口
    /// `train_chain_optim::train_step_device_chain_with_optimizer` の両方から呼ばれる。
    /// `DeviceParamStore` の inherent は facade が型ごと再エクスポートして公開面になるため
    /// `pub(super)` に留める。
    pub(super) fn train_step_device_chain_with<'t>(
        &mut self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<TrainStepLoss, BackendError> {
        // `ChainStep` 列は Linear だけのノード列へ写して同じ本体へ渡す（挙動・確保は不変）。
        let nodes = steps_as_nodes(steps);
        self.train_step_device_chain_nodes_with(tape, x, y, &nodes, mode, allow_final_activation)
    }

    /// [`Self::train_step_device_chain_with`] のノード列版（待機・再試行ループ。イシュー #4387）。
    /// LayerNorm を含むノード列を受ける内部入口 `train_step_device_chain_nodes_with_loss` の本体。
    pub(super) fn train_step_device_chain_nodes_with<'t>(
        &mut self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<TrainStepLoss, BackendError> {
        let deadline = std::time::Instant::now() + TRAIN_CAPTURE_WAIT_TIMEOUT;
        loop {
            match self.train_step_device_chain_nodes_once(
                tape,
                x,
                y,
                nodes,
                mode,
                allow_final_activation,
            ) {
                Err(BackendError::DeviceContextCaptureInProgress { ordinal })
                    if !self.poisoned.load(Ordering::SeqCst) =>
                {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
                    }
                    tape.ops().wait_device_capture_idle(remaining)?;
                }
                other => return other,
            }
        }
    }

    /// [`Self::train_step_device_chain`] の 1 回分（待機・再試行なし）。テストが `ChainStep` 列で
    /// 直接呼ぶための薄い入口（実体は [`Self::train_step_device_chain_nodes_once`]）。
    #[cfg(test)]
    fn train_step_device_chain_once<'t>(
        &mut self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<TrainStepLoss, BackendError> {
        let nodes = steps_as_nodes(steps);
        self.train_step_device_chain_nodes_once(tape, x, y, &nodes, mode, allow_final_activation)
    }

    /// 1 回分（待機・再試行なし）の本体。ノード列（Linear・LayerNorm）を受ける。
    fn train_step_device_chain_nodes_once<'t>(
        &mut self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<TrainStepLoss, BackendError> {
        // 勾配の鮮度は試行の開始時に無効化し（事前検証より前。以降の `Err` は全部 `false` のまま）、
        // 成功の確定時にだけ立てる（`read_train_chain_grads`）。
        self.train_chain_grad_fresh = false;
        // MultiheadAttention ノード（#4390）を含む列は専用の学習経路（`mha_train`）へ渡す。Linear・LayerNorm
        // だけの列の経路・検査順・確保は一切変えない。
        if nodes
            .iter()
            .any(|n| matches!(n, ResidentChainNode::MultiheadAttention { .. }))
        {
            return self.train_step_mha_chain_once(tape, x, y, nodes, mode, allow_final_activation);
        }
        let plan =
            self.precheck_train_chain_nodes(tape, x, y, nodes, mode, allow_final_activation)?;
        // Conv2d の列（#4381）は専用の計画・encode を通る。尾部（SGD・状態確定）は Linear・LayerNorm と共有する。
        let (layers, dense_io, conv_layers) = match plan {
            ChainPlan::Dense { layers, io } => (layers, Some(io), None),
            ChainPlan::Conv(conv) => (Vec::new(), None, Some(conv)),
        };
        let ChainMode {
            optimizer,
            loss_kind,
            optimizer_entry,
        } = mode;
        // groups ありはチェーン非対応。最初の確保・書き込み・capture 試行より前に
        // `Unsupported` を返し、facade の第 2 段が Tape 経路へ全体フォールバックして
        // そこで group が効く（イシュー #3837・設計 §19.5。共有の precheck には置かない:
        // facade 第 1 段の validate はフォールバックしないため）。
        if self.has_slot_groups() {
            return Err(BackendError::Unsupported(
                "DeviceParamStore::train_step_device_chain: param groups are not supported on the chain path"
                    .to_string(),
            ));
        }
        // 更新段の種別（#4368）。SGD は従来どおり（velocity・capture を持つ）。Adam／AdamW は
        // `m`／`v`（`adam_m`／`adam_v`）を使い、capture の plan が SGD 専用のため capture は試さない。
        let sgd = match optimizer {
            ResidentChainOptimizer::Sgd(config) => Some(config),
            _ => None,
        };
        // 次の Adam 状態は書き込み前に導出する（`self` は変えない。成功が確定してから反映する。
        // capture 衝突の再試行・失敗で `t` が進まないため）。
        let adam_next = optimizer
            .adam_hyperparams()
            .map(|hp| self.next_adam_state(&hp));
        let use_momentum = sgd.is_some_and(|c| c.momentum != 0.0);
        let is_first_step = !self.sgd_used;
        let ops = tape.ops();
        // MaxPool2d backward の形状データは、最初の起動・capture 試行より前（step の外）で用意する
        // （#4504。step 中の転送を作らない。冪等で、同じ shape の 2 step 目以降は何もしない）。
        if let Some(conv) = conv_layers.as_deref() {
            for l in conv {
                if let conv_train::ConvTrainOp::MaxPool { params } = &l.op {
                    ops.prepare_max_pool2d_device(&l.in_shape, params)?;
                }
            }
        }
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::train_step_device_chain: backend does not implement MemoryOps"
                    .to_string(),
            )
        })?;
        // 行数（系列入力は `B*L`。Conv2d は従来どおり先頭軸）。
        let m = dense_io.as_ref().map_or(x.shape()[0], |io| io.rows);
        // 式は Tape 経路（`grad.rs` の `Op::MseLoss`／`Op::CrossEntropyLoss` の VJP）と同じ関数を
        // 共有する（二重に書かない）。CE の mean の分母は `m`（`m × C` ではない）。
        let scale = match loss_kind {
            // 分母は y の全要素数（rank 2 では `m * n_last` と同じ値。Conv2d の rank 4 でも同じ式。#4381）。
            ChainLoss::Mse => mse_loss_scale(1.0, y.shape().iter().product(), Reduction::Mean),
            ChainLoss::CrossEntropy => cross_entropy_loss_scale(1.0, m, Reduction::Mean),
        };

        // 勾配バッファを先に確保し、そのあとで velocity を確定する。この呼び出しで新規確保した
        // velocity は、poison せず戻る失敗経路（velocity 自身・勾配バッファの確保失敗を含む）で
        // `None` へ戻す（残すと `sgd_used == false` のまま velocity だけ在り、次回以降の
        // momentum 構成検査が「途中変更」と誤判定してストアが固着する）。
        let (mut grad, grad_is_new) = match self.train_chain_grad.take() {
            Some(g) if g.shape() == [self.total_numel] => (g, false),
            _ => (mem.alloc_zeroed(&[self.total_numel])?, true),
        };
        if adam_next.is_some()
            && let Err(e) = self.ensure_adam_moments(mem)
        {
            // 確保済みのゼロバッファが残っても意味は変わらない（Tape 経路と同じ）。poison しない。
            self.train_chain_grad = Some(grad);
            return Err(e);
        }
        let velocity_is_new = use_momentum && self.velocity.is_none();
        if velocity_is_new {
            match mem.alloc_zeroed(&[self.total_numel]) {
                Ok(v) => self.velocity = Some(v),
                Err(e) => {
                    self.train_chain_grad = Some(grad);
                    return Err(e);
                }
            }
        }

        // 前 step のバッファを引き継ぐ（鍵が違えば破棄する。この drop は呼び出しスレッドで走り、CUDA
        // managed 配置ではイベント完了待ちを伴いうる。鍵の変更はこの変更の対象外）。loss バッファを
        // 再利用する step では、書き込み後の失敗で古いハンドルが新 step の途中値を読めないよう、
        // 取り出した時点で世代を進める。
        let key: ChainKey = match &conv_layers {
            // Conv2d の鍵: 層ごとの出力 numel と種別コード（Conv2d は 3・MaxPool2d は 4。#4384）。
            Some(conv) => (
                m,
                conv.iter()
                    .map(|l| l.out_shape.iter().product::<usize>())
                    .collect(),
                conv.iter().map(|l| l.op.kind_code()).collect(),
            ),
            None => {
                let widths: Vec<usize> = layers.iter().map(|l| self.chain_layer_width(l)).collect();
                (m, widths, node_kinds(&layers))
            }
        };
        let step_config = sgd.map(|config| SgdStepConfig {
            lr: config.lr,
            momentum: config.momentum,
            dampening: config.dampening,
            weight_decay: config.weight_decay,
            nesterov: config.nesterov,
            is_first_step,
        });

        // opt-in の一括再生機構（CUDA Graph。イシュー #3260）。バックエンドが `Ok(None)` を返す
        // （既定・不適用・capture 失敗の抑止）か、適用条件を満たさなければ、以降の既存チェーンへ進む。
        let steady = !grad_is_new && !velocity_is_new;
        // CE は capture の対象外（capture の部品集合は MSE 専用。別の損失を再生しない。#4363）。
        // Sigmoid／Tanh／Gelu を含むチェーンも対象外（capture の部品集合は ReLU／None 専用。#4371・#4372）。
        // 末尾が活性化のチェーンも対象外（capture 本体 `launch_train_chain` は dPred にマスクを掛けず、
        // 再生すると誤った勾配になるため。#4373）。
        // LayerNorm を含むチェーンも対象外（capture 本体 `launch_train_chain` は LayerNorm 部品を持たない。#4387）。
        let capturable = layers.iter().all(|l| {
            matches!(l, ChainLayer::Linear(lin) if matches!(lin.act, Activation::Relu | Activation::None))
        }) && layers.last().is_some_and(|l| l.act() == Activation::None)
            && conv_layers.is_none()
            && dense_io
                .as_ref()
                .is_some_and(|io| !io.seq && io.loss_shape.is_none());
        // 同期が観測された退避組は、capture 経路で step が完結する場合（`take_train_chain_bufs_for` に
        // 到達しない）でもここで解放する（#4457 の契約「同期後の次の step 入口で解放」。完了済みなので
        // 待たない）。
        self.release_synced_retired();
        // Adam 系も試さない（capture の plan が SGD 専用。#4368）。
        let captured = match step_config {
            Some(step_config) if loss_kind == ChainLoss::Mse && capturable => self
                .try_captured_train_step(
                    ops,
                    (x, y),
                    &layers,
                    &key,
                    scale,
                    step_config,
                    &mut grad,
                    steady,
                ),
            _ => Ok(false),
        };
        match captured {
            Ok(false) => {}
            Ok(true) => {
                self.train_chain_grad = Some(grad);
                // capture 経路の成功も、復元した勾配バッファが更新に使われた確定。
                self.train_chain_grad_fresh = true;
                return Ok(TrainStepLoss::new(
                    self.store_id,
                    self.train_chain_generation,
                ));
            }
            Err(e) => {
                self.train_chain_grad = Some(grad);
                // launch 前の capture 衝突だけが「何も変わっていない」ことを保証できる。
                if !matches!(e, BackendError::DeviceContextCaptureInProgress { .. }) {
                    self.poisoned.store(true, Ordering::SeqCst);
                }
                return Err(e);
            }
        }

        // 非 capture チェーン（encode ＋ SGD）の実行区間を、同じ ordinal の別スレッド capture と
        // 排他する（イシュー #3596。決定記録 `docs/backend-cuda-graph-step-capture-design.md`
        // §8.11）。**capture 試行（上の `try_captured_train_step`）の後**で取る: スコープを持つ
        // スレッドは capture を開始できない。関数を抜けるまで保持する（RAII。`?`・panic でも解放）。
        // 取得は書き込み前なので、一過性の衝突・未対応は何も変えずに返す（再試行は呼び出し元の
        // `train_step_device_chain` が待機して行う）。それ以外の失敗は従来どおり poison する。
        let _chain_scope = match ops.begin_device_chain_scope() {
            Ok(scope) => scope,
            Err(e) => {
                self.train_chain_grad = Some(grad);
                if matches!(
                    e,
                    BackendError::Unsupported(_)
                        | BackendError::DeviceContextCaptureInProgress { .. }
                ) {
                    if velocity_is_new {
                        self.velocity = None;
                    }
                } else {
                    self.poisoned.store(true, Ordering::SeqCst);
                }
                return Err(e);
            }
        };

        let acts: Vec<Activation> = layers.iter().map(ChainLayer::act).collect();
        // 再利用の条件は鍵（バッチ・各層の幅）だけ。活性化列の変更では破棄せず、形状が合う共通
        // バッファと前活性値のスロットを引き継ぐ（PR #4454 Codex P1。CUDA managed 配置では drop が
        // イベント完了待ちを伴い、encode-only の契約に反するため）。鍵が変わったときも古い組をその場で
        // drop せず、代替スロット／退避組へ回す（#4457。`take_train_chain_bufs_for` 参照）。
        let reuse_bufs = self.take_train_chain_bufs_for(&key);
        // loss バッファは 1 本を再利用する（main の契約。#4363 P5 記録）。再利用する step の開始時に
        // 世代を進めるので、失敗しても直前の `TrainStepLoss` は失効しうる。
        let reuse_loss = self.train_chain_loss.take();
        if reuse_loss.is_some() {
            self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
        }
        let mut scratch = ChainScratch::with_reuse(reuse_bufs, reuse_loss, self.train_chain_caps);
        let encoded = match &conv_layers {
            Some(conv) => self.encode_conv_train_chain(
                ops,
                (x, y),
                conv,
                &mut grad,
                (loss_kind, scale),
                &mut scratch,
            ),
            None => self.encode_train_chain(
                ops,
                (x, y, dense_io.as_ref()),
                &layers,
                &mut grad,
                (loss_kind, scale),
                &mut scratch,
            ),
        };
        self.train_chain_caps = scratch.caps;
        self.train_chain_grad = Some(grad);
        if let Err((e, written)) = encoded {
            let (loss_opt, hold) = scratch.into_held();
            // 成功経路と同様、中間バッファは GPU 処理の完了まで store が保持する（loss も含む）。
            let mut keep = hold;
            keep.extend(loss_opt);
            self.train_chain_hold = keep;
            // 書き込み前の `Unsupported`・一時的な capture 衝突だけが「何も変わっていない」ことを
            // 保証できる。
            let unchanged = !written
                && matches!(
                    e,
                    BackendError::Unsupported(_)
                        | BackendError::DeviceContextCaptureInProgress { .. }
                );
            if !unchanged {
                self.poisoned.store(true, Ordering::SeqCst);
            } else if velocity_is_new {
                self.velocity = None;
            }
            // 内部入口（optimizer 選択。#4368）だけ: 勾配書き込み後の `Unsupported` は実行途中の
            // 失敗（store は poison 済み）であり、書き込み前の `Unsupported`（facade の Tape 経路への
            // 全体フォールバック条件。設計記録 §6・§17 項目 2）と区別するため `KernelLaunchFailed`
            // へ変換する。既存入口（SGD・CE）は main の挙動のまま `Unsupported` を返す。
            if optimizer_entry
                && written
                && let BackendError::Unsupported(msg) = &e
            {
                return Err(BackendError::KernelLaunchFailed(format!(
                    "DeviceParamStore::train_step_device_chain: a component reported Unsupported \
                     after the gradient write (not a pre-write Unsupported; do not fall back): \
                     {msg}"
                )));
            }
            return Err(e);
        }
        let (loss_opt, bufs, mut hold) = scratch.finish(key, acts);
        let Some(loss) = loss_opt else {
            hold.extend(bufs.into_vec());
            self.train_chain_hold = hold;
            self.poisoned.store(true, Ordering::SeqCst);
            return Err(invalid(
                "loss buffer is missing (internal error)".to_string(),
            ));
        };

        // `train_chain_grad` は直前に `Some` を入れたため常に在る。None は内部矛盾として拒否する。
        let grad_ref = self
            .train_chain_grad
            .as_ref()
            .ok_or_else(|| invalid("gradient workspace is missing (internal error)".to_string()))?;
        if let Some(step_config) = step_config.as_ref() {
            let velocity_ref = if use_momentum {
                self.velocity.as_mut()
            } else {
                None
            };
            if let Err(e) = ops.sgd_step_device_tracked(
                &mut self.params,
                grad_ref,
                velocity_ref,
                step_config,
                &self.failure_token,
            ) {
                // `step()` と同じ: capture 競合は params 未変更の一過性エラーで poison しない。
                // encode 済みの GPU 処理が実行中でありうるため、中間バッファ・loss は解放せず退避する。
                hold.push(loss);
                hold.extend(bufs.into_vec());
                self.train_chain_hold = std::mem::take(&mut hold);
                if !matches!(e, BackendError::DeviceContextCaptureInProgress { .. }) {
                    self.poisoned.store(true, Ordering::SeqCst);
                } else if velocity_is_new {
                    self.velocity = None;
                }
                // 勾配ワークスペースは書き込み済みのため、`Unsupported` をそのまま返すと
                // 「書き込み前の `Unsupported`」（Tape 経路への全体フォールバック条件。設計記録
                // §6・§17 項目 2）と区別できない。実行時エラーへ変換する（Adam 段と同じ）。
                if optimizer_entry && let BackendError::Unsupported(msg) = &e {
                    return Err(BackendError::KernelLaunchFailed(format!(
                        "DeviceParamStore::train_step_device_chain: SGD update is unsupported \
                         after the gradient write (not a pre-write Unsupported; do not fall \
                         back): {msg}"
                    )));
                }
                return Err(e);
            }
            self.sgd_used = true;
        } else if let Some((next_state, adam_cfg, _)) = adam_next {
            let (Some(m), Some(v)) = (self.adam_m.as_mut(), self.adam_v.as_mut()) else {
                hold.push(loss);
                hold.extend(bufs.into_vec());
                self.train_chain_hold = std::mem::take(&mut hold);
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(invalid(
                    "adam_m/adam_v was None despite being allocated earlier in this call \
                     (internal error)"
                        .to_string(),
                ));
            };
            if let Err(e) = ops.adam_step_device_tracked(
                &mut self.params,
                grad_ref,
                m,
                v,
                &adam_cfg,
                &self.failure_token,
            ) {
                hold.push(loss);
                hold.extend(bufs.into_vec());
                self.train_chain_hold = std::mem::take(&mut hold);
                // `step_adam_impl` と同じ: `Unsupported`（trait の契約で params・m・v は未変更）と
                // capture 競合は poison しない。`adam_state`・`step_count` も不変のまま返す
                // （外側ループが capture 競合を待機して再試行する。再試行で `t` は 1 だけ進む）。
                //
                // ただしこの時点で勾配ワークスペースは書き込み済みのため、`Unsupported` を
                // そのまま返すと「書き込み前の副作用なし `Unsupported`」（facade の Tape 経路への
                // 全体フォールバック条件。設計記録 §6・§17 項目 2）と区別できない。別の型付き
                // エラー（`KernelLaunchFailed`）へ包んで返す（poison はしない: params・m・v 不変）。
                if let BackendError::Unsupported(msg) = &e {
                    return Err(BackendError::KernelLaunchFailed(format!(
                        "DeviceParamStore::train_step_device_chain: Adam update is unsupported \
                         after the gradient write (not a pre-write Unsupported; do not fall back): \
                         {msg}"
                    )));
                }
                if !matches!(e, BackendError::DeviceContextCaptureInProgress { .. }) {
                    self.poisoned.store(true, Ordering::SeqCst);
                }
                return Err(e);
            }
            // 成功時だけ確定する。`sgd_used` は立てない（Adam 系の履歴は `adam_state`）。
            self.adam_state = Some(next_state);
        }

        self.step_count += 1;
        self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
        // この step の勾配ワークスペースは更新に使われた（`read_train_chain_grads` が返してよい）。
        self.train_chain_grad_fresh = true;
        self.train_chain_loss = Some(loss);
        self.train_chain_host_loss = None;
        // 成功した step のバッファを次 step の再利用元として保持する。再利用できず捨てた分だけを
        // hold へ残す（`_into` 対応済みで鍵が同じ定常では空。hold は次の step の確定で置き換わって
        // drop されるため、managed 配置では hold に入れた分の解放に待ちが伴いうる）。
        // Conv2d の列は次 step で再利用しない（#4381）。全バッファを hold へ退避し、次の step の確定まで保持する。
        self.train_chain_bufs = if conv_layers.is_some() {
            hold.extend(bufs.into_vec());
            None
        } else {
            Some(bufs)
        };
        self.train_chain_hold = std::mem::take(&mut hold);
        Ok(TrainStepLoss::new(
            self.store_id,
            self.train_chain_generation,
        ))
    }

    /// 鍵 `key` に合う再利用組を取り出す（イシュー #4457。`train_step_device_chain_once` から、
    /// capture 試行の後・encode の前に呼ばれる）。鍵が合わない古い組をその場で drop せず保持し、
    /// CUDA managed 配置の drop（イベント完了待ち）が encode 区間に入らないようにする。
    ///
    /// 1. 同期が観測された退避組だけを解放する（完了済みなので待たない）。
    /// 2. 現行の組の鍵が一致すれば返す。一致しなければ代替スロットを見て、一致すれば入れ替える。
    /// 3. どちらも一致しなければ、現行の組を代替スロットへ移し、旧代替を退避組へ積む（`None` を返し
    ///    呼び出し側が確保版で作る）。
    ///
    /// 唯一の残余ケース: 同期なしに 3 種類以上の鍵が続き、退避組が上限
    /// `TRAIN_CHAIN_RETIRED_MAX_SETS` を超えると最古の組をその場で drop する（managed 配置では
    /// 待ちうる）。保持量は最大「この step 1 + 代替 1 + 退避 2」組。
    /// 前提: 同じ store の仕事は in-order のキューに積まれる（CUDA 単一ストリーム・Metal 直列 queue・
    /// CPU 同期実行）ため、退避後に成功した同期は退避前に積んだ仕事の完了を意味する。
    fn take_train_chain_bufs_for(&mut self, key: &ChainKey) -> Option<TrainChainBufs> {
        self.release_synced_retired();
        let cur = self.train_chain_bufs.take();
        match cur {
            Some(b) if b.key == *key => return Some(b),
            _ => {}
        }
        if self
            .train_chain_bufs_alt
            .as_ref()
            .is_some_and(|b| b.key == *key)
        {
            let alt = self.train_chain_bufs_alt.take();
            self.train_chain_bufs_alt = cur;
            return alt;
        }
        if let Some(cur) = cur
            && let Some(old) = self.train_chain_bufs_alt.replace(cur)
        {
            {
                let sync_epoch = self.device_sync_epoch.load(Ordering::SeqCst);
                self.train_chain_retired.push_back(RetiredChainBufs {
                    sync_epoch,
                    _bufs: old.into_vec(),
                });
                while self.train_chain_retired.len() > TRAIN_CHAIN_RETIRED_MAX_SETS {
                    // 残余ケース（doc 参照）。最古の組をその場で解放する。
                    self.train_chain_retired.pop_front();
                }
            }
        }
        None
    }

    /// 退避後に同期が観測された組（`sync_epoch < 現在の epoch`）だけを解放する。
    fn release_synced_retired(&mut self) {
        let now = self.device_sync_epoch.load(Ordering::SeqCst);
        self.train_chain_retired.retain(|r| r.sync_epoch >= now);
    }

    /// opt-in の一括再生機構（`BackendOps::train_chain_captured`。CUDA では学習 step 全体の
    /// Graph capture・replay。イシュー #3260）で 1 step を実行する。`Ok(true)` は 1 step 分
    /// （SGD の更新を含む）を実行済みで、`step_count`・`sgd_used`・世代・loss を成功 step と
    /// 同じに確定済み。`Ok(false)` は不適用で **store もバッファも変えていない**ので、呼び出し元は
    /// 既存の encode ループを実行する。`Err` はバックエンドの契約どおり（launch 前の
    /// `DeviceContextCaptureInProgress` か、書き込み後の可能性がある失敗）。
    ///
    /// 適用条件（決定記録 §8.2 のウォームアップ）: 既存チェーンの成功 step を 1 回以上経ており
    /// （`!is_first_step`。モジュールロード・永続ワークスペースの grow は済んでいる）、前 step の
    /// 永続バッファ一式を鍵つきで再利用でき、勾配バッファと velocity を新規確保しておらず、
    /// 使う部品の `_into` 対応が確定済みで、配列の本数が層数とそろっていること。
    #[allow(clippy::too_many_arguments)]
    fn try_captured_train_step(
        &mut self,
        ops: &dyn BackendOps,
        io: (&ResidentInput, &ResidentInput),
        layers: &[ChainLayer],
        key: &ChainKey,
        scale: f32,
        sgd: SgdStepConfig,
        grad: &mut DeviceBuffer<f32>,
        steady: bool,
    ) -> Result<bool, BackendError> {
        let n_layers = layers.len();
        let caps = &self.train_chain_caps;
        let needed: &[usize] = if n_layers > 1 {
            &[PART_FORWARD, PART_MSE, PART_MSE_BWD, PART_MASK, PART_LHS]
        } else {
            &[PART_FORWARD, PART_MSE, PART_MSE_BWD]
        };
        let caps_ready = needed
            .iter()
            .all(|&p| caps.probed[p] && !caps.unsupported[p]);
        let use_momentum = sgd.momentum != 0.0;
        let shapes_fit = self.train_chain_bufs.as_ref().is_some_and(|b| {
            b.key == *key
                && b.acts
                    .iter()
                    .copied()
                    .eq(layers.iter().map(ChainLayer::act))
                && b.outs.len() == n_layers
                && b.dpred.is_some()
                && b.t.len() == n_layers - 1
                && b.gm.len() == n_layers - 1
        });
        if sgd.is_first_step
            || !steady
            || !caps_ready
            || !shapes_fit
            || self.train_chain_loss.is_none()
            || self.total_numel == 0
            || (use_momentum && self.velocity.is_none())
        {
            return Ok(false);
        }
        // capture は Linear だけのチェーンに限る（呼び出し側の `capturable`）。LayerNorm が混ざっていれば
        // 不適用として従来のチェーンへ戻す（#4387。ここへ来ない想定の防御）。
        let Some(descs) = layers
            .iter()
            .map(|l| {
                let l = l.linear_plan()?;
                let w = &self.layout[l.w_slot];
                Some(TrainChainCaptureLayer {
                    w_offset: w.offset,
                    k: w.shape.first().copied().unwrap_or(0),
                    n: w.shape.get(1).copied().unwrap_or(0),
                    bias_offset: l.b_slot.map(|s| self.layout[s].offset),
                    act: l.act,
                })
            })
            .collect::<Option<Vec<TrainChainCaptureLayer>>>()
        else {
            return Ok(false);
        };

        // loss バッファを書き換える step では、書き込み後の失敗で古いハンドルが新 step の途中値を
        // 読めないよう、先に世代を進める（既存チェーンの `reuse_loss` と同じ）。`Ok(None)` で従来の
        // チェーンへ進む場合は世代がもう一度進むが、古いハンドルの拒否は変わらず観測差は無い。
        self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
        let (Some(bufs), Some(loss)) = (
            self.train_chain_bufs.as_mut(),
            self.train_chain_loss.as_mut(),
        ) else {
            return Ok(false);
        };
        let Some(dpred) = bufs.dpred.as_mut() else {
            return Ok(false);
        };
        let plan = TrainChainCapturePlan {
            x: io.0.buffer(),
            y: io.1.buffer(),
            params: &mut self.params,
            layers: &descs,
            grad,
            velocity: if use_momentum {
                self.velocity.as_mut()
            } else {
                None
            },
            outs: &mut bufs.outs,
            dpred,
            d_input: &mut bufs.t,
            masked: &mut bufs.gm,
            loss,
            mse_scale: scale,
            sgd,
            token: &self.failure_token,
        };
        match ops.train_chain_captured(plan)? {
            None => Ok(false),
            Some(_) => {
                self.step_count += 1;
                self.sgd_used = true;
                self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
                self.train_chain_host_loss = None;
                Ok(true)
            }
        }
    }

    /// [`Self::train_step_device_chain`] の事前検証だけを行う（副作用なし。イシュー #3254）。
    ///
    /// facade の `Sequential::train_step_resident` が「モデル構成・損失・最適化が範囲外（型付き
    /// エラーで止める）」と「バックエンドが部品を持たない（Tape 経路へ全体フォールバックしてよい）」を
    /// 判別するために、チェーンを積む前に呼ぶ。ここを通った後にチェーンが返す `Unsupported` は
    /// 後者（最初の dW の前の失敗は store を変えない。モジュール doc「失敗の境界」）に限られる。
    /// 生の `&Tape` を取るため facade の利用者からは到達できない。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。事前検証は `fandhe_ai::compat::Sequential::train_step_resident` が内部で行う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn validate_train_step_device_chain<'t>(
        &self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
        config: &SgdConfig,
    ) -> Result<(), BackendError> {
        let mode = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(*config),
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        // 公開入口（facade の `Sequential::train_step_resident`）の範囲は末尾活性化を含まない
        // （決定記録 §5・§14）。従来と同じ検査位置（層ループ内）で拒否し、エラーの優先順位を保つ。
        self.validate_train_step_device_chain_with(tape, x, y, steps, mode, false)
    }

    /// [`Self::validate_train_step_device_chain`] の損失種別・optimizer 選択つきの本体（イシュー
    /// #4368。副作用なし）。内部入口 `train_chain_optim::validate_train_step_device_chain_with_optimizer`
    /// から呼ばれる。
    pub(super) fn validate_train_step_device_chain_with<'t>(
        &self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<(), BackendError> {
        self.precheck_train_chain_nodes(
            tape,
            x,
            y,
            &steps_as_nodes(steps),
            mode,
            allow_final_activation,
        )
        .map(|_| ())
    }

    /// 常駐入力をホストへ download する（イシュー #3254。Tape 経路フォールバック専用。D2H が入る
    /// ため通常のチェーン経路では呼ばない）。別 store・別デバイスのハンドルは拒否する。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。`fandhe_ai::compat::Sequential::train_step_resident` が内部で使う（任意の常駐入力をホストへ戻す入口ではない）。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn download_resident_input(
        &self,
        tape: &Tape,
        input: &ResidentInput,
    ) -> Result<fandhe_ai_tensor_core::Tensor<f32>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        if input.store_id() != self.store_id {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::download_resident_input: input belongs to a different \
                 DeviceParamStore (store_id mismatch)"
                    .to_string(),
            ));
        }
        if input.device() != self.device {
            return Err(BackendError::DeviceMismatch);
        }
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::download_resident_input: backend does not implement MemoryOps"
                    .to_string(),
            )
        })?;
        mem.download(input.buffer())
    }

    /// Tape 経路へフォールバックした step の loss（ホスト `f32`）を記録し、新しい世代の
    /// ハンドルを返す（イシュー #3254）。世代を進めるため、それ以前のハンドル（チェーン・
    /// フォールバックのどちらのものも）は `InvalidArgument` になる。読み出し
    /// （[`Self::read_train_step_loss`]）は同期なしでこの値を返す。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。`fandhe_ai::compat::Sequential::train_step_resident` が内部で loss を記録する。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn record_host_train_step_loss(
        &mut self,
        tape: &Tape,
        loss: f32,
    ) -> Result<TrainStepLoss, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
        self.train_chain_host_loss = Some(loss);
        Ok(TrainStepLoss::new(
            self.store_id,
            self.train_chain_generation,
        ))
    }

    /// このバックエンドへ積まれた仕事の完了を D2H なしで待つ（イシュー #3254 P7。facade の
    /// `Tape::wait_device_param_store` の実体）。poison 済み・別デバイスは拒否し、待機後に失敗
    /// トークンを再検査してセット済みなら poison して `StorePoisoned`（A08）。ops が同期の部品を
    /// 持たない（`Unsupported`）場合は store の状態を変えずにそのまま返す。待機自体が失敗した
    /// 場合は積んだ GPU 仕事の失敗が表面化したとみなして poison する。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::wait_device_param_store` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn wait_device(&self, tape: &Tape) -> Result<(), BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        match tape.ops().synchronize_device() {
            Ok(()) => {
                // 待機の成功＝それまでに積んだ仕事の完了（#4457。退避組の解放可否の根拠）。
                self.device_sync_epoch.fetch_add(1, Ordering::SeqCst);
            }
            Err(e @ BackendError::Unsupported(_)) => return Err(e),
            // 別スレッドの capture 中は driver に触れる前に返る一過性エラー。積んだ GPU 仕事の
            // 失敗ではないため poison せず、store を変えずに返す（step 系と同じ再試行可能な契約）。
            Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => return Err(e),
            Err(e) => {
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        }
        if self.failure_token.is_set() {
            self.poisoned.store(true, Ordering::SeqCst);
            return Err(BackendError::StorePoisoned);
        }
        Ok(())
    }

    /// [`Self::train_step_device_chain`] が積んだ step の loss を `f32` で読む。D2H と同期は
    /// ここ 1 回だけ。ハンドルが別 store・古い世代なら `InvalidArgument`。download の後に
    /// 失敗トークンを再検査し、セット済みなら poison して `StorePoisoned`。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::ResidentLoss::read` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn read_train_step_loss(
        &self,
        tape: &Tape,
        loss: &TrainStepLoss,
    ) -> Result<f32, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        if loss.store_id() != self.store_id {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::read_train_step_loss: loss belongs to a different \
                 DeviceParamStore (store_id mismatch)"
                    .to_string(),
            ));
        }
        if loss.generation() != self.train_chain_generation {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::read_train_step_loss: stale loss handle (a newer train step \
                 has replaced this loss)"
                    .to_string(),
            ));
        }
        // Tape 経路フォールバックの step（`record_host_train_step_loss`）はホストで確定済みの値を
        // 同期なしで返す（poison・失敗トークンは上の `check_not_poisoned` が検査済み）。
        if let Some(v) = self.train_chain_host_loss {
            return Ok(v);
        }
        let buf = self.train_chain_loss.as_ref().ok_or_else(|| {
            BackendError::InvalidArgument(
                "DeviceParamStore::read_train_step_loss: no train step has been issued".to_string(),
            )
        })?;
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::read_train_step_loss: backend does not implement MemoryOps"
                    .to_string(),
            )
        })?;
        let host = match mem.download(buf) {
            Ok(t) => {
                // download の復帰＝それまでに積んだ仕事の完了（#4457。退避組の解放可否の根拠）。
                self.device_sync_epoch.fetch_add(1, Ordering::SeqCst);
                t
            }
            // capture 競合は GPU 仕事の失敗ではない一過性エラー。poison せず再試行可能にする。
            Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => return Err(e),
            Err(e) => {
                // 積んだ GPU 仕事の失敗がここで表面化しうるため、store を隔離する。
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        };
        if self.failure_token.is_set() {
            self.poisoned.store(true, Ordering::SeqCst);
            return Err(BackendError::StorePoisoned);
        }
        let host = host.contiguous();
        host.as_slice()
            .and_then(|s| s.first())
            .copied()
            .ok_or_else(|| {
                BackendError::InvalidArgument(
                    "DeviceParamStore::read_train_step_loss: loss buffer is empty".to_string(),
                )
            })
    }

    /// Adam／AdamW の `m`／`v` を未確保なら `alloc_zeroed` する（`step_adam_impl` と同じ遅延確保。
    /// ホスト `Adam`／`AdamW` の `vec![0.0; numel]` 初期化と同じ意味論。イシュー #4368）。
    fn ensure_adam_moments(
        &mut self,
        mem: &dyn fandhe_ai_tensor_core::buffer::MemoryOps,
    ) -> Result<(), BackendError> {
        if self.adam_m.is_none() {
            self.adam_m = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }
        if self.adam_v.is_none() {
            self.adam_v = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }
        Ok(())
    }

    /// encode より前の事前検証一式（poison・デバイス・pending・入力の束縛・SGD 設定・optimizer
    /// 状態・[`Self::plan_train_chain`]）。`self` を変更しない。[`Self::train_step_device_chain`] と
    /// [`Self::validate_train_step_device_chain`] が共有する（検査を二重に書かない）。
    fn precheck_train_chain<'t>(
        &self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<Vec<ChainLayer>, BackendError> {
        match self.precheck_train_chain_nodes(
            tape,
            x,
            y,
            &steps_as_nodes(steps),
            mode,
            allow_final_activation,
        )? {
            ChainPlan::Dense { layers, .. } => Ok(layers),
            // `ChainStep` は Linear のタプルなので Conv2d の計画は生じない（内部矛盾）。
            ChainPlan::Conv(_) => Err(invalid(
                "a ChainStep list produced a Conv2d plan (internal error)".to_string(),
            )),
        }
    }

    /// [`Self::precheck_train_chain`] のノード列版（LayerNorm を含む列を受ける。#4387）。
    fn precheck_train_chain_nodes<'t>(
        &self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<ChainPlan, BackendError> {
        self.precheck_train_chain_common(tape, x, y, mode)?;
        self.plan_train_chain(tape, x, y, nodes, mode.loss_kind, allow_final_activation)
    }

    /// ノード列の中身に依らない事前検証（poison・step_count・デバイス・pending・入力の store・optimizer の
    /// 前提条件）。[`Self::precheck_train_chain_nodes`] と MultiheadAttention 専用経路（`mha_train`。#4390）が
    /// 共有する。`self` を変更しない。
    pub(super) fn precheck_train_chain_common(
        &self,
        tape: &Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        mode: ChainMode<'_>,
    ) -> Result<(), BackendError> {
        let ChainMode {
            optimizer,
            optimizer_entry,
            ..
        } = mode;
        self.check_not_poisoned()?;
        // `step_count` を更新後に 1 進めるため、折り返し・panic を書き込み前に型付きエラーで拒否する
        // （`import_adam_state` は `u64::MAX` までの値を復元しうる）。
        if self.step_count == u64::MAX {
            return Err(invalid(
                "step_count is u64::MAX; the step counter would overflow".to_string(),
            ));
        }
        self.check_device(tape)?;
        if self.pending.is_some() {
            return Err(BackendError::PendingForwardUnconsumed);
        }
        for (name, r) in [("x", x), ("y", y)] {
            if r.store_id() != self.store_id {
                return Err(invalid(format!(
                    "{name} belongs to a different DeviceParamStore (store_id mismatch)"
                )));
            }
            if r.device() != self.device {
                return Err(BackendError::DeviceMismatch);
            }
        }
        match optimizer {
            ResidentChainOptimizer::Sgd(config) => {
                // `step()` と同じ SGD の前提条件（有限値・非負・nesterov 条件、他 optimizer 状態の
                // 拒否、momentum 構成の途中変更の拒否）を encode より前に通す。
                config
                    .validate()
                    .map_err(|e| BackendError::InvalidArgument(e.to_string()))?;
                // 既存の SGD 入口は従来どおり RmsProp／Adagrad／LAMB 履歴だけを拒否する（main と同じ。
                // 従来受理した Adam 履歴を新たに拒否しない）。Adam 履歴つき store の拒否は新入口
                // （optimizer 選択入口）だけ。
                if self.rmsprop_state.is_some()
                    || self.adagrad_state.is_some()
                    || self.lamb_state.is_some()
                {
                    return Err(invalid(
                        "this store already has RmsProp/Adagrad/LAMB step history; reconstruct the \
                         store to switch optimizers"
                            .to_string(),
                    ));
                }
                if optimizer_entry && self.adam_state.is_some() {
                    return Err(invalid(
                        "this store already has Adam/AdamW step history; reconstruct the store to \
                         switch optimizers"
                            .to_string(),
                    ));
                }
                let use_momentum = chain_sgd_uses_velocity(config);
                let momentum_state_exists = self.velocity.is_some();
                if self.sgd_used && momentum_state_exists != use_momentum {
                    return Err(invalid(format!(
                        "momentum configuration changed mid-training (previously \
                         {momentum_state_exists}, now {use_momentum}); reconstruct the store to \
                         change momentum settings"
                    )));
                }
            }
            // Adam／AdamW（#4368）: `step_adam_impl` と同じ検証・状態種別ガードを共有する。
            _ => {
                if let Some(hp) = optimizer.adam_hyperparams() {
                    const WHO: &str = "DeviceParamStore::train_step_device_chain";
                    Self::validate_adam_hyperparams(WHO, &hp)?;
                    self.check_adam_state_guard(WHO, &hp)?;
                }
            }
        }
        Ok(())
    }

    /// ノードの出力幅（Linear は weight の列数、LayerNorm は `hidden`）。
    fn chain_layer_width(&self, l: &ChainLayer) -> usize {
        match l {
            ChainLayer::Linear(lin) => self.layout[lin.w_slot].shape.get(1).copied().unwrap_or(0),
            ChainLayer::LayerNorm(ln) => ln.hidden,
            ChainLayer::Embedding(e) => e.dim,
            ChainLayer::Residual(r) => r.width,
        }
    }

    /// ノードの入力幅（Linear は weight の行数、LayerNorm は `hidden`）。
    fn chain_layer_in_width(&self, l: &ChainLayer) -> usize {
        match l {
            ChainLayer::Linear(lin) => self
                .layout
                .get(lin.w_slot)
                .and_then(|l| l.shape.first().copied())
                .unwrap_or(0),
            ChainLayer::LayerNorm(ln) => ln.hidden,
            // Embedding の入力は ids（`[m]`）で幅を持たない。呼び出し側（`plan_train_chain`）は
            // 先頭が Embedding のとき x の検査を別に分岐し、この値を使わない。
            ChainLayer::Embedding(_) => 0,
            ChainLayer::Residual(r) => r.width,
        }
    }

    /// encode より前の事前検証。`self` を変更しない。ノード列は Linear（＋活性化）と LayerNorm
    /// （イシュー #4387）で、Linear だけの列では従来と同じ検査順・エラーを返す。
    fn plan_train_chain<'t>(
        &self,
        tape: &Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        loss_kind: ChainLoss,
        allow_final_activation: bool,
    ) -> Result<ChainPlan, BackendError> {
        if nodes.is_empty() {
            return Err(invalid("steps must not be empty".to_string()));
        }
        // Conv2d を含む列は専用の検証へ委譲する（#4381。Linear・LayerNorm との混在はそこで拒否する）。
        if nodes.iter().any(|n| {
            matches!(
                n,
                ResidentChainNode::Conv2d { .. }
                    | ResidentChainNode::MaxPool2d { .. }
                    | ResidentChainNode::Flatten { .. }
            )
        }) {
            return self
                .plan_conv_train_chain(tape, x, y, nodes, loss_kind, allow_final_activation)
                .map(ChainPlan::Conv);
        }
        let mut seen = vec![false; self.layout.len()];
        let mut layers = Vec::with_capacity(nodes.len());
        let mut prev_n: Option<usize> = None;
        // 直前の残差ノードの位置（入れ子・重なり・同じ skip 元の共有の検出に使う。#4496）。
        let mut last_res: Option<usize> = None;
        let last = nodes.len() - 1;
        for (i, node) in nodes.iter().enumerate() {
            // 直後が LayerNorm または残差のとき、この Linear の dW は行優先の勾配を受ける（#4387・#4496）。
            let next_is_ln = matches!(
                nodes.get(i + 1),
                Some(ResidentChainNode::LayerNorm { .. } | ResidentChainNode::Residual { .. })
            );
            let planned = match node {
                ResidentChainNode::Linear { weight, bias, act } => {
                    if weight.tape_id != tape.id {
                        return Err(BackendError::TapeMismatch);
                    }
                    if let Some(b) = bias
                        && b.tape_id != tape.id
                    {
                        return Err(BackendError::TapeMismatch);
                    }
                    let w = self.checked_resident_buffer(weight.store_id, weight.slot)?;
                    let (k, n) = match w.shape() {
                        [k, n] => (*k, *n),
                        other => {
                            return Err(invalid(format!(
                                "layer {i}: weight must be rank 2, got shape {other:?}"
                            )));
                        }
                    };
                    if let Some(b) = bias {
                        let bv = self.checked_resident_buffer(b.store_id, b.slot)?;
                        if bv.shape() != [n] {
                            return Err(BackendError::ShapeMismatch(
                                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                    lhs: bv.shape().to_vec(),
                                    rhs: vec![n],
                                },
                            ));
                        }
                    }
                    if let Some(pn) = prev_n
                        && pn != k
                    {
                        return Err(BackendError::ShapeMismatch(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: vec![pn],
                                rhs: vec![k, n],
                            },
                        ));
                    }
                    prev_n = Some(n);
                    // 活性化の位置規則（中間層は活性化必須・末尾は `None` または同じ述語。直後が
                    // LayerNorm の Linear だけは `None` も許す）は、データ・バッファに触れない純粋な検査
                    // `check_node_activation`（Linear だけの列では `check_chain_layer_activation` と一致）に
                    // 1 か所で持つ（facade の `fit_on` の静的事前検査〈E1〉も同じ述語を呼び、両者が
                    // 食い違わない。#4375）。
                    check_node_activation(i, *act, i == last, next_is_ln, allow_final_activation)?;
                    ChainLayer::Linear(LinearLayer {
                        w_slot: weight.slot,
                        b_slot: bias.map(|b| b.slot),
                        act: *act,
                    })
                }
                ResidentChainNode::Mean { .. } => {
                    // Mean は MHA 系列チェーン（`mha_train`）だけが受ける（#4499）。MHA を含まない列では
                    // 系列の領域がなく意味論を持たないので、書き込み前の型付きエラーで拒否する。
                    return Err(BackendError::Unsupported(
                        "DeviceParamStore::train_step_device_chain: a Mean node is supported only in \
                         a MultiheadAttention chain"
                            .to_string(),
                    ));
                }
                ResidentChainNode::MultiheadAttention { .. } => {
                    // MHA を含む列は `train_step_device_chain_nodes_once` が専用経路へ渡すため通常は届かない
                    // （混在列の受理・拒否は専用経路が決める。#4536）。防御として書き込み前の型付きエラーにする。
                    return Err(BackendError::Unsupported(
                        "DeviceParamStore::train_step_device_chain: a MultiheadAttention node \
                         reached the dense planner (internal error)"
                            .to_string(),
                    ));
                }
                ResidentChainNode::Embedding {
                    weight,
                    padding_idx,
                } => {
                    // 入力が ids のため先頭にだけ置ける（構造上の未対応。書き込み前の純粋な検査なので
                    // poison しない）。
                    if i != 0 {
                        return Err(BackendError::Unsupported(format!(
                            "DeviceParamStore::train_step_device_chain: layer {i}: Embedding is \
                             supported only as the first node (its input is ids)"
                        )));
                    }
                    if weight.tape_id != tape.id {
                        return Err(BackendError::TapeMismatch);
                    }
                    let w = self.checked_resident_buffer(weight.store_id, weight.slot)?;
                    let (v, d) = match w.shape() {
                        [v, d] => (*v, *d),
                        other => {
                            return Err(invalid(format!(
                                "layer {i}: Embedding weight must be rank 2, got shape {other:?}"
                            )));
                        }
                    };
                    if let Some(p) = padding_idx
                        && *p >= v
                    {
                        return Err(invalid(format!(
                            "layer {i}: Embedding padding_idx {p} is outside [0, {v})"
                        )));
                    }
                    if v == 0 || d == 0 {
                        return Err(BackendError::Unsupported(
                            "DeviceParamStore::train_step_device_chain: Embedding with zero rows \
                             or zero width is unsupported"
                                .to_string(),
                        ));
                    }
                    prev_n = Some(d);
                    ChainLayer::Embedding(EmbLayer {
                        w_slot: weight.slot,
                        num_embeddings: v,
                        dim: d,
                        padding_idx: *padding_idx,
                    })
                }
                ResidentChainNode::LayerNorm { weight, bias, eps } => {
                    for leaf in [weight, bias].into_iter().flatten() {
                        if leaf.tape_id != tape.id {
                            return Err(BackendError::TapeMismatch);
                        }
                    }
                    // 最終軸の幅 `hidden` は直前ノードの出力幅（先頭なら `x` の列数）。
                    let hidden = match prev_n {
                        Some(n) => n,
                        // rank 3（`[B, L, D]`。#4491）は最終軸が `hidden`、行は先頭 2 軸の積。
                        None => match x.shape() {
                            [_, cols] | [_, _, cols] => *cols,
                            other => {
                                return Err(invalid(format!(
                                    "x must be rank 2 or 3 when the first node is LayerNorm, got \
                                     shape {other:?}"
                                )));
                            }
                        },
                    };
                    if !eps.is_finite() || *eps < 0.0 {
                        return Err(invalid(format!(
                            "layer {i}: LayerNorm eps must be finite and non-negative, got {eps}"
                        )));
                    }
                    if hidden == 0 {
                        return Err(BackendError::Unsupported(
                            "DeviceParamStore::train_step_device_chain: zero-width LayerNorm \
                             (hidden == 0) is unsupported"
                                .to_string(),
                        ));
                    }
                    for leaf in [weight, bias].into_iter().flatten() {
                        let v = self.checked_resident_buffer(leaf.store_id, leaf.slot)?;
                        if v.shape() != [hidden] {
                            return Err(BackendError::ShapeMismatch(
                                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                    lhs: v.shape().to_vec(),
                                    rhs: vec![hidden],
                                },
                            ));
                        }
                    }
                    prev_n = Some(hidden);
                    ChainLayer::LayerNorm(LnLayer {
                        w_slot: weight.map(|l| l.slot),
                        b_slot: bias.map(|l| l.slot),
                        eps: *eps,
                        hidden,
                    })
                }
                ResidentChainNode::Residual { start } => {
                    // 残差（#4496）。検査はすべてデバイス演算の発行前・`self` 不変の型付きエラー。
                    if i == 0 {
                        return Err(invalid(
                            "layer 0: Residual needs a preceding node (it adds the block output to \
                             its skip input)"
                                .to_string(),
                        ));
                    }
                    if *start >= i {
                        return Err(invalid(format!(
                            "layer {i}: Residual start {start} must be smaller than its own position \
                             (the block would be empty)"
                        )));
                    }
                    if *start == 0 && matches!(layers[0], ChainLayer::Embedding(_)) {
                        return Err(BackendError::Unsupported(format!(
                            "DeviceParamStore::train_step_device_chain: layer {i}: a Residual whose \
                             skip input is the chain input is unsupported when the first node is an \
                             Embedding (the input is ids)"
                        )));
                    }
                    // 各 skip 元への合流がちょうど 1 回になる条件（入れ子・重なり・同じ skip 元の共有を拒否）。
                    if let Some(p) = last_res
                        && *start <= p
                    {
                        return Err(BackendError::Unsupported(format!(
                            "DeviceParamStore::train_step_device_chain: layer {i}: Residual start \
                             {start} must be greater than the previous Residual's position {p} \
                             (nested, overlapping or shared skip sources are unsupported)"
                        )));
                    }
                    // 直後は LayerNorm（post-norm）か列末尾だけ。直後が Linear 等だと、残差出力の勾配が
                    // 転置格納になり直前の `Linear(None)` の dW が (Transposed, Transposed) を拒否する。
                    if !matches!(
                        nodes.get(i + 1),
                        None | Some(ResidentChainNode::LayerNorm { .. })
                    ) {
                        return Err(BackendError::Unsupported(format!(
                            "DeviceParamStore::train_step_device_chain: layer {i}: a Residual must \
                             be followed by a LayerNorm or end the chain"
                        )));
                    }
                    let block_w = prev_n.ok_or_else(|| {
                        invalid(format!("layer {i}: Residual has no preceding output width"))
                    })?;
                    // skip 側の幅: `start == 0` はチェーン入力 x の最終軸（= 先頭ノードの入力幅。x 自体の
                    // 形は後段の検査で先頭ノードの入力幅と照合される）、それ以外は `out[start-1]` の幅。
                    let skip_w = if *start == 0 {
                        self.chain_layer_in_width(&layers[0])
                    } else {
                        self.chain_layer_width(&layers[*start - 1])
                    };
                    if skip_w != block_w {
                        return Err(BackendError::ShapeMismatch(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: vec![skip_w],
                                rhs: vec![block_w],
                            },
                        ));
                    }
                    last_res = Some(i);
                    ChainLayer::Residual(ResLayer {
                        start: *start,
                        width: block_w,
                    })
                }
                // Conv2d を含む列は上で委譲済み（ここへは来ない）。
                ResidentChainNode::Conv2d { .. }
                | ResidentChainNode::MaxPool2d { .. }
                | ResidentChainNode::Flatten { .. } => {
                    return Err(invalid(
                        "Conv2d/MaxPool2d/Flatten node reached the dense planner (internal error)"
                            .to_string(),
                    ));
                }
            };
            let slots: Vec<usize> = match &planned {
                ChainLayer::Linear(l) => std::iter::once(l.w_slot).chain(l.b_slot).collect(),
                ChainLayer::LayerNorm(l) => l.w_slot.into_iter().chain(l.b_slot).collect(),
                ChainLayer::Embedding(e) => vec![e.w_slot],
                ChainLayer::Residual(_) => Vec::new(),
            };
            for slot in slots {
                match seen.get_mut(slot) {
                    Some(flag) if !*flag => *flag = true,
                    Some(_) => {
                        return Err(invalid(format!(
                            "parameter slot {slot} is used more than once (weight tying is \
                             unsupported)"
                        )));
                    }
                    None => {
                        return Err(invalid(format!("parameter slot {slot} is out of range")));
                    }
                }
            }
            layers.push(planned);
        }
        if seen.iter().any(|s| !s) {
            return Err(BackendError::Unsupported(
                "DeviceParamStore::train_step_device_chain: steps do not cover every parameter \
                 of the store (the gradient workspace would keep stale values)"
                    .to_string(),
            ));
        }
        // 入力の形状: x は rank 2 で列数が第 1 ノードの入力幅、y は [m, n_last]。系列入力（#4491。先頭が
        // Embedding の ids `[B, L]`、または先頭 LayerNorm の x `[B, L, D]`）は行空間 `[B*L, d]` へ平坦化して
        // 通し、y は `[B, L, n_last]` を要求する。
        let first_k = self.chain_layer_in_width(&layers[0]);
        let (xs, ys) = (x.shape(), y.shape());
        // 系列入力のときだけ `Some([B, L])`。
        let mut seq_lead: Option<[usize; 2]> = None;
        let x_view_shape: Vec<usize>;
        if let ChainLayer::Embedding(e) = &layers[0] {
            // 先頭が Embedding（#4388）: x は `[m]`（#4491 から `[B, L]` も）の検証済み ids ハンドルだけ。
            // 生の f32 入力・CE 目標ハンドル・別の語彙数で検証したハンドルは、部品へ届く前にここで拒否する
            // （A03/A08）。
            match xs {
                [m] => x_view_shape = vec![*m],
                [b, l] => {
                    seq_lead = Some([*b, *l]);
                    x_view_shape = vec![b.checked_mul(*l).ok_or_else(|| {
                        invalid(format!("ids shape {xs:?} has an overflowing element count"))
                    })?];
                }
                _ => {
                    return Err(invalid(format!(
                        "x must be rank 1 or 2 (ids) when the first node is Embedding, got shape \
                         {xs:?}"
                    )));
                }
            }
            match (x.embedding_ids(), x.class_targets()) {
                (Some(v), None) if v == e.num_embeddings => {}
                (Some(v), None) => {
                    return Err(invalid(format!(
                        "embedding ids were validated for {v} rows but the weight has {}",
                        e.num_embeddings
                    )));
                }
                _ => {
                    return Err(invalid(
                        "Embedding needs ids uploaded by upload_embedding_ids (a raw resident \
                         input or class targets are not accepted)"
                            .to_string(),
                    ));
                }
            }
        } else if matches!(layers[0], ChainLayer::LayerNorm(_)) && xs.len() == 3 {
            // 先頭 LayerNorm の rank 3 入力（#4491）。最終軸が `hidden`、行は先頭 2 軸の積。
            if xs[2] != first_k {
                return Err(BackendError::ShapeMismatch(
                    fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                        lhs: xs.to_vec(),
                        rhs: vec![first_k],
                    },
                ));
            }
            seq_lead = Some([xs[0], xs[1]]);
            let rows = xs[0].checked_mul(xs[1]).ok_or_else(|| {
                invalid(format!("x shape {xs:?} has an overflowing element count"))
            })?;
            x_view_shape = vec![rows, first_k];
        } else {
            if xs.len() != 2 {
                return Err(invalid(format!("x must be rank 2, got shape {xs:?}")));
            }
            if xs[1] != first_k {
                return Err(BackendError::ShapeMismatch(
                    fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                        lhs: xs.to_vec(),
                        rhs: vec![first_k],
                    },
                ));
            }
            x_view_shape = xs.to_vec();
        }
        let rows = x_view_shape[0];
        let n_last = prev_n.unwrap_or(0);
        // MSE の `y` が `[rows, n_last]` と異なる（系列入力）ときだけ、loss 段で所有バッファの shape を
        // 付け替える。
        let mut loss_shape: Option<Vec<usize>> = None;
        match loss_kind {
            ChainLoss::Mse => {
                if let Some([b, l]) = seq_lead {
                    let want = vec![b, l, n_last];
                    if ys != want.as_slice() {
                        return Err(BackendError::ShapeMismatch(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: ys.to_vec(),
                                rhs: want,
                            },
                        ));
                    }
                    loss_shape = Some(ys.to_vec());
                } else if ys != [xs[0], n_last] {
                    return Err(BackendError::ShapeMismatch(
                        fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                            lhs: ys.to_vec(),
                            rhs: vec![xs[0], n_last],
                        },
                    ));
                }
            }
            ChainLoss::CrossEntropy => {
                // トークン単位の CE は対象外（#4491）。encode より前に型付きエラーで拒否する。
                if seq_lead.is_some() {
                    return Err(invalid(
                        "CrossEntropy needs rank-2 logits; sequence input ([batch, seq]) is \
                         unsupported on the resident chain"
                            .to_string(),
                    ));
                }
                check_class_target_handle(xs[0], y, n_last)?
            }
        }
        if rows == 0 {
            return Err(BackendError::Unsupported(
                "DeviceParamStore::train_step_device_chain: empty batch (m == 0) is unsupported"
                    .to_string(),
            ));
        }
        let io = DenseIo {
            rows,
            x_view_shape,
            loss_shape,
            seq: seq_lead.is_some(),
        };
        // 最終層の出力幅 0 は `mse_loss_scale(1.0, 0, Mean)` が inf になり、backward / SGD が
        // 非有限の更新値を書き込むため、scale 計算より前に型付きエラーで拒否する。
        check_chain_output_width(n_last)?;
        Ok(ChainPlan::Dense { layers, io })
    }

    /// forward → loss → MSE backward →（末尾活性化の backward）→ 層ごとの dW（と L2 以降の d_input・活性化 backward）を
    /// encode のみで積む。SGD は呼ばない。生成したバッファ（loss 含む）は成否に依らず `scratch` へ置く。
    ///
    /// 部品を呼ぶ順・引数は `backend-cuda/src/graph.rs::launch_train_chain`（Graph capture の本体。
    /// イシュー #3260）と同一に保つこと（capture あり／なしの bit 一致のため）。
    fn encode_train_chain(
        &self,
        ops: &dyn BackendOps,
        io: (&ResidentInput, &ResidentInput, Option<&DenseIo>),
        layers: &[ChainLayer],
        grad: &mut DeviceBuffer<f32>,
        loss: (ChainLoss, f32),
        scratch: &mut ChainScratch,
    ) -> Result<(), EncodeFailure> {
        let (x, y, dio) = io;
        let (loss_kind, scale) = loss;
        let token = &self.failure_token;
        let mut written = false;
        let n_layers = layers.len();
        let x_buf = x.buffer();
        let y_buf = y.buffer();
        // 先頭ノードが view で受ける x の shape（系列入力は行空間へ平坦化した shape。#4491。rank 2 の列では
        // `x_buf.shape()` と同じ）。
        let x_shape: &[usize] = dio.map_or(x_buf.shape(), |d| d.x_view_shape.as_slice());

        // forward: 層出力は ReLU マスク元・次層の dW 入力として全部保持する。
        scratch.outs.reserve(n_layers);
        for (i, node) in layers.iter().enumerate() {
            let l = match node {
                ChainLayer::Linear(l) => l,
                ChainLayer::Embedding(e) => {
                    // Embedding（#4388）。先頭ノードで、入力 `x_buf` は検証済み ids `[m]`。前活性値は持たない。
                    let w = self
                        .checked_resident_buffer(self.store_id, e.w_slot)
                        .map_err(|er| (er, written))?;
                    scratch.pre.push(None);
                    let ids_view =
                        DeviceBufferView::new(x_buf, 0, x_shape).map_err(|e| (e, written))?;
                    let reuse = scratch.reuse.outs.pop_front();
                    let out = produce_part(
                        PART_EMB,
                        &mut scratch.caps,
                        reuse,
                        &mut scratch.hold,
                        &mut |o| ops.embedding_forward_device_into_tracked(ids_view, w, o, token),
                        &mut || ops.embedding_forward_device_tracked(ids_view, w, token),
                    )
                    .map_err(|e| (e, written))?;
                    scratch.outs.push(out);
                    continue;
                }
                ChainLayer::Residual(res) => {
                    // 残差（#4496）。`out = in(start) + out[i-1]`（skip が左辺。Tape の `input.add(&block)` と
                    // 同じ順）。前活性値は持たない。skip 側は `start == 0` ならチェーン入力 x（view の shape は
                    // 先頭ノードが受ける shape）、それ以外は `out[start-1]`。view の構築に成功してから再利用
                    // バッファを取り出す（失敗経路で `into_held` が回収できなくなるのを避ける）。
                    scratch.pre.push(None);
                    let (skip, skip_shape) = if res.start == 0 {
                        (x_buf, x_shape)
                    } else {
                        let b = &scratch.outs[res.start - 1];
                        (b, b.shape())
                    };
                    let blk = &scratch.outs[i - 1];
                    let skip_view =
                        DeviceBufferView::new(skip, 0, skip_shape).map_err(|e| (e, written))?;
                    let blk_view =
                        DeviceBufferView::new(blk, 0, blk.shape()).map_err(|e| (e, written))?;
                    let reuse = scratch.reuse.outs.pop_front();
                    let rm = DeviceMatrixLayout::RowMajor;
                    let out = produce_part(
                        PART_RES,
                        &mut scratch.caps,
                        reuse,
                        &mut scratch.hold,
                        &mut |o| {
                            ops.residual_add_device_into_tracked(
                                skip_view, rm, blk_view, rm, o, token,
                            )
                        },
                        &mut || ops.residual_add_device_tracked(skip_view, rm, blk_view, rm, token),
                    )
                    .map_err(|e| (e, written))?;
                    scratch.outs.push(out);
                    continue;
                }
                ChainLayer::LayerNorm(ln) => {
                    // LayerNorm（#4387）。前活性値は持たない（スロットの添字を層番号とそろえるため `None`）。
                    let w = self.ln_param_view(ln.w_slot).map_err(|e| (e, written))?;
                    let b = self.ln_param_view(ln.b_slot).map_err(|e| (e, written))?;
                    scratch.pre.push(None);
                    let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    // view の構築に成功してから再利用バッファを取り出す（失敗経路で `into_held` が回収できなくなるのを避ける）。
                    let src_shape = if i == 0 { x_shape } else { src.shape() };
                    let src_view =
                        DeviceBufferView::new(src, 0, src_shape).map_err(|e| (e, written))?;
                    let reuse = scratch.reuse.outs.pop_front();
                    let out = produce_part(
                        PART_LN,
                        &mut scratch.caps,
                        reuse,
                        &mut scratch.hold,
                        &mut |o| {
                            ops.layer_norm_forward_device_into_tracked(
                                src_view, w, b, ln.eps, o, token,
                            )
                        },
                        &mut || {
                            ops.layer_norm_forward_device_tracked(src_view, w, b, ln.eps, token)
                        },
                    )
                    .map_err(|e| (e, written))?;
                    scratch.outs.push(out);
                    continue;
                }
            };
            let w = self
                .checked_resident_buffer(self.store_id, l.w_slot)
                .map_err(|e| (e, written))?;
            let b = match l.b_slot {
                Some(s) => Some(
                    self.checked_resident_buffer(self.store_id, s)
                        .map_err(|e| (e, written))?,
                ),
                None => None,
            };
            if let Some(part) = act_part(l.act, false) {
                // Sigmoid／Tanh: `Linear(None)` で前活性値を作り、続けて活性化部品で出力を作る
                // （epilogue 融合は未対応。#4371）。前活性値は encode 済みの GPU 作業が触れるため、
                // 成功直後に scratch へ移す（後続の失敗でも完了前に drop しない）。
                let reuse_pre = scratch.reuse.pre.get_mut(i).and_then(Option::take);
                let pre = {
                    let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    produce_part(
                        PART_FORWARD,
                        &mut scratch.caps,
                        reuse_pre,
                        &mut scratch.hold,
                        &mut |o| {
                            ops.linear_forward_device_into_tracked(
                                src,
                                w,
                                b,
                                Activation::None,
                                o,
                                token,
                            )
                        },
                        &mut || {
                            ops.linear_forward_device_tracked(src, w, b, Activation::None, token)
                        },
                    )
                    .map_err(|e| (e, written))?
                };
                scratch.pre.push(Some(pre));
                let reuse = scratch.reuse.outs.pop_front();
                let out = {
                    let pre_buf = scratch.pre.last().and_then(Option::as_ref).ok_or_else(|| {
                        (
                            invalid(
                                "pre-activation buffer is missing (internal error)".to_string(),
                            ),
                            written,
                        )
                    })?;
                    let pre_view = DeviceBufferView::new(pre_buf, 0, pre_buf.shape())
                        .map_err(|e| (e, written))?;
                    produce_part(
                        part,
                        &mut scratch.caps,
                        reuse,
                        &mut scratch.hold,
                        &mut |o| {
                            ops.activation_forward_device_into_tracked(l.act, pre_view, o, token)
                        },
                        &mut || ops.activation_forward_device_tracked(l.act, pre_view, token),
                    )
                    .map_err(|e| (e, written))?
                };
                scratch.outs.push(out);
                continue;
            }
            // 前活性値を持たない層もスロットの添字を層番号とそろえるため `None` を置く。
            scratch.pre.push(None);
            let reuse = scratch.reuse.outs.pop_front();
            let out = {
                let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                produce_part(
                    PART_FORWARD,
                    &mut scratch.caps,
                    reuse,
                    &mut scratch.hold,
                    &mut |o| ops.linear_forward_device_into_tracked(src, w, b, l.act, o, token),
                    &mut || ops.linear_forward_device_tracked(src, w, b, l.act, token),
                )
                .map_err(|e| (e, written))?
            };
            scratch.outs.push(out);
        }

        // 系列入力の MSE（#4491）: shape 完全一致を要求する損失の 2 部品へ渡す間だけ、所有している `pred`
        // （と再利用する dPred）を `y` の shape へメタデータ上で付け替える（データは動かさない）。dPred は
        // `y` の shape で返るので、作った直後に行空間へ戻す。rank 2 の列（`loss_shape == None`）は通らない。
        let loss_shape = dio.and_then(|d| d.loss_shape.as_deref());
        if let Some(ls) = loss_shape {
            scratch.outs[n_layers - 1]
                .reshape_in_place(ls)
                .map_err(|e| (e, written))?;
            if let Some(d) = scratch.reuse.dpred.as_mut() {
                d.reshape_in_place(ls).map_err(|e| (e, written))?;
            }
        }
        let pred = &scratch.outs[n_layers - 1];
        let reuse_loss = scratch.reuse.loss.take();
        let (loss_part, bwd_part) = match loss_kind {
            ChainLoss::Mse => (PART_MSE, PART_MSE_BWD),
            ChainLoss::CrossEntropy => (PART_CE, PART_CE_BWD),
        };
        let mut into_loss = |o: &mut DeviceBuffer<f32>| match loss_kind {
            ChainLoss::Mse => {
                ops.mse_loss_device_into_tracked(pred, y_buf, MseReduction::Mean, o, token)
            }
            ChainLoss::CrossEntropy => {
                ops.cross_entropy_loss_device_into_tracked(pred, y_buf, o, token)
            }
        };
        let mut alloc_loss = || match loss_kind {
            ChainLoss::Mse => ops.mse_loss_device_tracked(pred, y_buf, MseReduction::Mean, token),
            ChainLoss::CrossEntropy => ops.cross_entropy_loss_device_tracked(pred, y_buf, token),
        };
        scratch.loss = Some(
            produce_part(
                loss_part,
                &mut scratch.caps,
                reuse_loss,
                &mut scratch.hold,
                &mut into_loss,
                &mut alloc_loss,
            )
            .map_err(|e| (e, written))?,
        );
        let reuse_dpred = scratch.reuse.dpred.take();
        scratch.dpred = Some(
            produce_part(
                bwd_part,
                &mut scratch.caps,
                reuse_dpred,
                &mut scratch.hold,
                &mut |o| match loss_kind {
                    ChainLoss::Mse => {
                        ops.mse_loss_backward_device_into_tracked(pred, y_buf, scale, o, token)
                    }
                    ChainLoss::CrossEntropy => ops.cross_entropy_loss_backward_device_into_tracked(
                        pred, y_buf, scale, o, token,
                    ),
                },
                &mut || match loss_kind {
                    ChainLoss::Mse => {
                        ops.mse_loss_backward_device_tracked(pred, y_buf, scale, token)
                    }
                    ChainLoss::CrossEntropy => {
                        ops.cross_entropy_loss_backward_device_tracked(pred, y_buf, scale, token)
                    }
                },
            )
            .map_err(|e| (e, written))?,
        );
        if let (Some(d), Some(ls)) = (dio, loss_shape) {
            let flat = [d.rows, ls.last().copied().unwrap_or(0)];
            scratch.outs[n_layers - 1]
                .reshape_in_place(&flat)
                .map_err(|e| (e, written))?;
            if let Some(dp) = scratch.dpred.as_mut() {
                dp.reshape_in_place(&flat).map_err(|e| (e, written))?;
            }
        }

        // 末尾活性化（#4373）: dPred（`[m, n_last]` 行優先）へ層の活性化の backward を 1 回掛ける。
        // 中間層と同じ部品・同じ `src`（最終層の forward 出力）で、`g` の格納だけが行優先。この段は
        // 最初の dW 書き込みより前（`written == false`）なので、部品の `Unsupported` は書き込み前の
        // フォールバック条件のまま返る（中間層用の「書き込み後の変換」は `written` で条件付け済み）。
        // 末尾が LayerNorm のチェーンは活性化を持たない（`act()` が `None`）ので、この段は通らない。
        let last_act = layers[n_layers - 1].act();
        if last_act != Activation::None {
            // `src`: Sigmoid／Tanh は最終層の forward 出力、Gelu は最終層の前活性値 `pre[last]`
            // （中間層と同じ規約。forward が Gelu 層の `pre` を保持する。#4372）。
            let last_src = if last_act == Activation::Gelu {
                scratch.pre.get(n_layers - 1).and_then(Option::as_ref)
            } else {
                scratch.outs.get(n_layers - 1)
            };
            let (dpred, last_out) = (scratch.dpred.as_ref(), last_src);
            let (Some(dpred), Some(last_out)) = (dpred, last_out) else {
                return Err((
                    invalid("dPred or last output is missing (internal error)".to_string()),
                    written,
                ));
            };
            let g_view =
                DeviceBufferView::new(dpred, 0, dpred.shape()).map_err(|e| (e, written))?;
            let v_view =
                DeviceBufferView::new(last_out, 0, last_out.shape()).map_err(|e| (e, written))?;
            // 両ビューの構築に成功してから take する（失敗経路で再利用バッファを drop すると
            // `into_held` が回収できず、前 step の GPU 処理が参照中でも解放されてしまう）。
            let reuse_a = scratch.reuse.dact.take();
            let dact = produce_act_backward(
                ops,
                token,
                &mut scratch.caps,
                &mut scratch.hold,
                reuse_a,
                last_act,
                g_view,
                DeviceMatrixLayout::RowMajor,
                v_view,
            )
            .map_err(|e| (e, written))?;
            scratch.dact = Some(dact);
        }

        // 残差（#4496）: 後ろから回る間に各 Residual が受けた上流勾配 `g_R` の所在を、skip 元の位置
        // `start`（= 合流する反復）で引けるよう控える。`start` は残差ごとに異なる（計画段階で保証）。
        let mut res_pending: Vec<(usize, GradLoc)> = Vec::new();
        for i in (0..n_layers).rev() {
            let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
            let (mut g_prev_loc, mut g_prev_layout) = match &layers[i] {
                ChainLayer::Linear(l) => {
                    // 現在の勾配（`z_i` についての `[m, n]` 行優先）: 活性化つき Linear（最終層を除く）は
                    // 最後に作った mask 後勾配、それ以外は [`out_grad_loc`]（最終層は末尾活性化の backward
                    // 結果〈なければ dPred〉、skip 元は合流バッファ、直後が LayerNorm・残差ならその行優先の勾配）。
                    let (g_loc, g_loc_layout) = if i != n_layers - 1 && l.act != Activation::None {
                        (
                            GradLoc::Gm(scratch.gm.len().saturating_sub(1)),
                            DeviceMatrixLayout::RowMajor,
                        )
                    } else {
                        out_grad_loc(layers, i, scratch)
                    };
                    if g_loc_layout != DeviceMatrixLayout::RowMajor {
                        return Err((
                            invalid(
                                "Linear backward expects a row-major gradient (internal error)"
                                    .to_string(),
                            ),
                            written,
                        ));
                    }
                    let g_cur = grad_ref!(scratch, g_loc).ok_or_else(|| {
                        (
                            invalid(
                                "gradient chain buffer is missing (internal error)".to_string(),
                            ),
                            written,
                        )
                    })?;
                    let w_off = self.layout[l.w_slot].offset;
                    let n = self.layout[l.w_slot].shape.get(1).copied().unwrap_or(0);
                    let bias = l.b_slot.map(|s| (self.layout[s].offset, n));

                    let src_view =
                        DeviceBufferView::new(src, 0, src.shape()).map_err(|e| (e, written))?;
                    let g_view =
                        DeviceBufferView::new(g_cur, 0, g_cur.shape()).map_err(|e| (e, written))?;
                    let bias_filled = ops
                        .gemm_fp32_strict_into_device_tracked(
                            src_view,
                            DeviceMatrixLayout::Transposed,
                            g_view,
                            DeviceMatrixLayout::RowMajor,
                            grad,
                            w_off,
                            bias,
                            token,
                        )
                        .map_err(|e| (e, written))?;
                    written = true;
                    if bias.is_some() && !bias_filled {
                        return Err((
                            invalid(
                                "backend did not fuse the bias gradient reduction (contract \
                                 violation: bias gradient would be missing)"
                                    .to_string(),
                            ),
                            written,
                        ));
                    }
                    if i == 0 {
                        // 第 1 層の d_input は使わないので計算しない（#3245）。
                        continue;
                    }
                    let w = self
                        .checked_resident_buffer(self.store_id, l.w_slot)
                        .map_err(|e| (e, written))?;
                    // 格納 `[k, m]` で中身は d_out_{i-1} の転置。
                    let reuse_t = scratch.reuse.t.pop_front();
                    let t = produce_part(
                        PART_LHS,
                        &mut scratch.caps,
                        reuse_t,
                        &mut scratch.hold,
                        &mut |o| {
                            ops.gemm_resident_lhs_device_into_tracked(
                                w,
                                g_view,
                                DeviceMatrixLayout::Transposed,
                                o,
                                token,
                            )
                        },
                        &mut || {
                            ops.gemm_resident_lhs_device_tracked(
                                w,
                                g_view,
                                DeviceMatrixLayout::Transposed,
                                token,
                            )
                        },
                    )
                    .map_err(|e| (e, written))?;
                    // gemm は `t` へ書く GPU 作業を積み済み。後続の view 設定・mask encode が失敗
                    // しても完了前に drop されプールが再利用しないよう、成功直後に scratch へ移す。
                    scratch.t.push(t);
                    (
                        GradLoc::T(scratch.t.len() - 1),
                        DeviceMatrixLayout::Transposed,
                    )
                }
                ChainLayer::Embedding(e) => {
                    // Embedding の backward（#4388）。先頭ノードなので dx は作らない（入力は ids）。
                    // 勾配の出所: [`out_grad_loc`]（最終ノードなら dPred、skip 元なら合流バッファ、
                    // 直後が Linear ならその d_input `t`〈転置格納〉、LayerNorm ならその dx〈行優先〉）。
                    let (g_loc, g_layout) = out_grad_loc(layers, i, scratch);
                    let g_buf = grad_ref!(scratch, g_loc).ok_or_else(|| {
                        (
                            invalid(
                                "gradient chain buffer is missing (internal error)".to_string(),
                            ),
                            written,
                        )
                    })?;
                    let g_view =
                        DeviceBufferView::new(g_buf, 0, g_buf.shape()).map_err(|e| (e, written))?;
                    let ids_view =
                        DeviceBufferView::new(src, 0, x_shape).map_err(|e| (e, written))?;
                    let target = EmbeddingGradTarget {
                        offset: self.layout[e.w_slot].offset,
                        num_embeddings: e.num_embeddings,
                        padding_idx: e.padding_idx,
                    };
                    ops.embedding_backward_device_tracked(
                        ids_view, g_view, g_layout, target, grad, token,
                    )
                    // 最初の書き込みより後の `Unsupported` は書き込み前のフォールバック条件ではないため
                    // `KernelLaunchFailed` へ変換する（LayerNorm backward と同じ扱い）。Embedding だけの
                    // チェーンは書き込み前なので、そのまま返って poison しない。
                    .map_err(|er| match er {
                        BackendError::Unsupported(msg) if written => {
                            BackendError::KernelLaunchFailed(format!(
                                "DeviceParamStore::train_step_device_chain: Embedding backward \
                                 reported Unsupported after the gradient write (do not fall \
                                 back): {msg}"
                            ))
                        }
                        other => other,
                    })
                    .map_err(|er| (er, written))?;
                    written = true;
                    continue;
                }
                ChainLayer::LayerNorm(ln) => {
                    // LayerNorm の backward（#4387）。勾配の出所は [`out_grad_loc`]（最終ノードなら dPred、
                    // skip 元なら合流バッファ〈#4496〉、直後が Linear ならその d_input `t`〈転置格納〉、
                    // LayerNorm・残差なら行優先の dx）。
                    let (g_loc, g_layout) = out_grad_loc(layers, i, scratch);
                    let g_buf = grad_ref!(scratch, g_loc).ok_or_else(|| {
                        (
                            invalid(
                                "gradient chain buffer is missing (internal error)".to_string(),
                            ),
                            written,
                        )
                    })?;
                    let g_view =
                        DeviceBufferView::new(g_buf, 0, g_buf.shape()).map_err(|e| (e, written))?;
                    let x_view_shape = if i == 0 { x_shape } else { src.shape() };
                    let x_view =
                        DeviceBufferView::new(src, 0, x_view_shape).map_err(|e| (e, written))?;
                    let w = self.ln_param_view(ln.w_slot).map_err(|e| (e, written))?;
                    let dw_off = ln.w_slot.map(|s| self.layout[s].offset);
                    let db_off = ln.b_slot.map(|s| self.layout[s].offset);
                    let reuse_dx = scratch.reuse.ln_dx.pop_front();
                    // 確保版と `_into` 版のクロージャが同じ `grad` を可変で借りるため RefCell を介する
                    // （同時に走らない。`produce_part` は一方ずつ呼ぶ）。
                    let gcell = std::cell::RefCell::new(&mut *grad);
                    let dx = produce_part(
                        PART_LN_BWD,
                        &mut scratch.caps,
                        reuse_dx,
                        &mut scratch.hold,
                        &mut |o| {
                            ops.layer_norm_backward_device_into_tracked(
                                x_view,
                                w,
                                g_view,
                                g_layout,
                                ln.eps,
                                &mut gcell.borrow_mut(),
                                dw_off,
                                db_off,
                                o,
                                token,
                            )
                        },
                        &mut || {
                            ops.layer_norm_backward_device_tracked(
                                x_view,
                                w,
                                g_view,
                                g_layout,
                                ln.eps,
                                &mut gcell.borrow_mut(),
                                dw_off,
                                db_off,
                                token,
                            )
                        },
                    )
                    // 最初の書き込み（dW か LayerNorm の dγ・dβ）より後の `Unsupported` は書き込み前の
                    // フォールバック条件ではないため、入口を問わず `KernelLaunchFailed` へ変換する
                    // （store は呼び出し側で poison される。活性化 backward と同じ扱い）。
                    .map_err(|e| match e {
                        BackendError::Unsupported(msg) if written => {
                            BackendError::KernelLaunchFailed(format!(
                                "DeviceParamStore::train_step_device_chain: LayerNorm backward \
                                 reported Unsupported after the gradient write (do not fall \
                                 back): {msg}"
                            ))
                        }
                        other => other,
                    })
                    .map_err(|e| (e, written))?;
                    // dγ・dβ の上書きは encode 済み（部品の契約）。affine なし（`dw_off`・`db_off` とも
                    // `None`）の LayerNorm は勾配バッファへ何も書かないため、書いたことにしない
                    // （後続の失敗を書き込み後の失敗と誤判定して poison・再試行省略を招かない）。
                    written |= dw_off.is_some() || db_off.is_some();
                    scratch.ln_dx.push(dx);
                    if i == 0 {
                        // 先頭の dx は使わないが、部品の契約上は計算する。
                        continue;
                    }
                    (
                        GradLoc::LnDx(scratch.ln_dx.len() - 1),
                        DeviceMatrixLayout::RowMajor,
                    )
                }
                ChainLayer::Residual(res) => {
                    // 残差の backward（#4496）は部品を呼ばない: 同形状の加算の VJP は上流勾配 `g_R` を
                    // ブロック出力側と skip 側の両方へそのまま流す。ブロック出力側は直前ノードがこの勾配を
                    // 自分の出力勾配として使い（[`out_grad_loc`] の規則 3）、skip 側は `start` の反復で
                    // ブロック先頭ノードの d_input と合流する。ここでは `g_R` の所在を控えるだけ。
                    let (loc, layout) = out_grad_loc(layers, i, scratch);
                    res_pending.push((res.start, loc));
                    (loc, layout)
                }
            };

            // skip 元（`start == i`。`start == 0` は x の勾配を作らないので合流しない）での勾配の合流
            // （#4496）: ノード `i` の d_input（ブロック経路。`g_prev`）に、残差が受けた上流勾配 `g_R`
            // （skip 経路）を足す。オペランドの順は Tape の `accumulate(existing = g_R, contribution =
            // g_prev)` と同じ。結果は行優先の新しいバッファで、直前ノードの出力についての勾配になる
            // （[`out_grad_loc`] の規則 2）。書き込み後の `Unsupported` は書き込み前のフォールバック条件では
            // ないので `KernelLaunchFailed` へ変換する（LayerNorm backward と同じ扱い）。
            if let Some(&(_, g_r_loc)) = res_pending.iter().find(|(start, _)| *start == i) {
                let b_layout = g_prev_layout;
                let missing = || {
                    (
                        invalid(
                            "residual merge gradient buffer is missing (internal error)"
                                .to_string(),
                        ),
                        written,
                    )
                };
                let a_buf = grad_ref!(scratch, g_r_loc).ok_or_else(missing)?;
                let b_buf = grad_ref!(scratch, g_prev_loc).ok_or_else(missing)?;
                let a_view =
                    DeviceBufferView::new(a_buf, 0, a_buf.shape()).map_err(|e| (e, written))?;
                let b_view =
                    DeviceBufferView::new(b_buf, 0, b_buf.shape()).map_err(|e| (e, written))?;
                let rm = DeviceMatrixLayout::RowMajor;
                let merged = produce_part(
                    PART_RES_MERGE,
                    &mut scratch.caps,
                    None,
                    &mut scratch.hold,
                    &mut |o| {
                        ops.residual_add_device_into_tracked(a_view, rm, b_view, b_layout, o, token)
                    },
                    &mut || ops.residual_add_device_tracked(a_view, rm, b_view, b_layout, token),
                )
                .map_err(|e| match e {
                    BackendError::Unsupported(msg) if written => {
                        BackendError::KernelLaunchFailed(format!(
                            "DeviceParamStore::train_step_device_chain: residual merge reported \
                             Unsupported after the gradient write (do not fall back): {msg}"
                        ))
                    }
                    other => other,
                })
                .map_err(|e| (e, written))?;
                scratch.res_g.push(merged);
                g_prev_loc = GradLoc::ResG(scratch.res_g.len() - 1);
                g_prev_layout = DeviceMatrixLayout::RowMajor;
            }
            let g_prev_buf = grad_ref!(scratch, g_prev_loc).ok_or_else(|| {
                (
                    invalid("d_input buffer is missing (internal error)".to_string()),
                    written,
                )
            })?;
            // 直前ノードが活性化つき Linear のときだけ、その活性化の backward を掛けて mask 後勾配にする。
            // 直前が LayerNorm なら勾配をそのまま次の反復が使う。活性化なしの Linear は直後が LayerNorm の
            // ときだけ許され（計画段階で検査済み）、その dx を dW の入力にそのまま使う。
            let prev_act = layers[i - 1].act();
            if !matches!(layers[i - 1], ChainLayer::Linear(_)) || prev_act == Activation::None {
                continue;
            }
            let t_view = DeviceBufferView::new(g_prev_buf, 0, g_prev_buf.shape())
                .map_err(|e| (e, written))?;
            // backward の `src`: Sigmoid／Tanh は前層の forward 出力 `v`、Gelu は前活性値 `x`
            // （係数 `gelu_erf_grad(x)` は出力値から作れない。#4372）。Gelu 層の `pre` は forward で
            // 必ず保持される（`act_part` が `Some`）ので、欠けていれば内部矛盾として拒否する。
            let prev_out = if prev_act == Activation::Gelu {
                scratch
                    .pre
                    .get(i - 1)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        (
                            invalid(
                                "GELU pre-activation buffer is missing (internal error)"
                                    .to_string(),
                            ),
                            written,
                        )
                    })?
            } else {
                &scratch.outs[i - 1]
            };
            let prev_view =
                DeviceBufferView::new(prev_out, 0, prev_out.shape()).map_err(|e| (e, written))?;
            let reuse_g = scratch.reuse.gm.pop_front();
            // Sigmoid／Tanh: `g * factor(v)`（`v` は前層の forward 出力。#4371）、Gelu: `g * factor(x)`
            // （`x` は前活性値。#4372）、ReLU: マスク。
            let g_prev = produce_act_backward(
                ops,
                token,
                &mut scratch.caps,
                &mut scratch.hold,
                reuse_g,
                prev_act,
                t_view,
                g_prev_layout,
                prev_view,
            )
            // 活性化 backward は最初の dW 書き込みより後に走る。ここでの `Unsupported` は
            // 書き込み前のフォールバック条件（Tape 経路へ全体で戻る合図）ではないため、入口を問わず
            // `KernelLaunchFailed` へ変換して区別する（store は呼び出し側で poison される）。
            .map_err(|e| match e {
                BackendError::Unsupported(msg) if written && act_part(prev_act, true).is_some() => {
                    BackendError::KernelLaunchFailed(format!(
                        "DeviceParamStore::train_step_device_chain: activation backward \
                         reported Unsupported after the gradient write (do not fall back): {msg}"
                    ))
                }
                other => other,
            })
            .map_err(|e| (e, written))?;
            scratch.gm.push(g_prev);
        }
        Ok(())
    }

    /// LayerNorm の γ／β のビュー（省略されていれば `None`）。
    fn ln_param_view(
        &self,
        slot: Option<usize>,
    ) -> Result<Option<DeviceBufferView<'_>>, BackendError> {
        slot.map(|s| self.checked_resident_buffer(self.store_id, s))
            .transpose()
    }
}

/// 内部入口 `optim::resident_train_chain::train_step_device_chain_with_loss` の本体（イシュー #4363）。
/// [`DeviceParamStore::train_step_device_chain`]（MSE 固定の公開入口）と同じループを、損失種別つきで
/// 呼ぶ。`DeviceParamStore` の inherent `pub fn` にせず、facade が再エクスポートしないモジュールの
/// フリー関数にしている（`optim::resident_param_groups` と同じ前例。決定記録
/// `docs/compat-gpu-fit-entry-decision.md` §17 項目 1）。
///
/// # 失敗時の loss ハンドル（MSE と同じ契約。P5 記録・決定記録 §9）
/// 事前検証を通った試行は、失敗しても直前の loss ハンドルを失効させうる（読むと stale エラー）。
/// 書き込み前の `Unsupported`・capture 衝突で poison せず、params・velocity・`step_count`・
/// `sgd_used` が不変なことは維持する。
pub fn train_step_device_chain_with_loss<'t>(
    store: &mut DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[ChainStep<'_, 't>],
    config: &SgdConfig,
    loss: ResidentChainLoss,
) -> Result<TrainStepLoss, BackendError> {
    // 損失指定入口は事前検証 `validate_train_step_device_chain_with_loss` と同じく末尾活性化を許す。
    store.train_step_device_chain_loss(tape, x, y, steps, config, (loss.into(), true))
}

/// 内部入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_loss`（イシュー #4387）。
/// [`train_step_device_chain_with_loss`] のノード列版で、Linear（＋活性化）に加えて LayerNorm
/// （[`ResidentChainNode::LayerNorm`]）を含む列を 1 step 積む。更新は SGD 固定（Adam 系は
/// `train_chain_optim::train_step_device_chain_nodes_with_optimizer`〈#4490〉が受ける）。`DeviceParamStore` の inherent `pub fn`
/// にはせず、facade が再エクスポートしないモジュールのフリー関数にする（§17 項目 1 と同じ形）。
///
/// 失敗の境界・loss ハンドルの寿命は [`train_step_device_chain_with_loss`] と同じ。LayerNorm 部品が
/// `Unsupported` のバックエンド（CUDA・Metal・ROCm。本イシューでは CPU だけが実装）では、forward か
/// 末尾 LayerNorm の backward（どちらも最初の勾配書き込みより前）の `Unsupported` がそのまま返り
/// （poison しない）、書き込み後の LayerNorm backward の `Unsupported` は `KernelLaunchFailed` になる。
pub fn train_step_device_chain_nodes_with_loss<'t>(
    store: &mut DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    nodes: &[ResidentChainNode<'_, 't>],
    config: &SgdConfig,
    loss: ResidentChainLoss,
) -> Result<TrainStepLoss, BackendError> {
    let mode = ChainMode {
        optimizer: &ResidentChainOptimizer::Sgd(*config),
        loss_kind: loss.into(),
        optimizer_entry: false,
    };
    // 損失指定入口と同じく末尾活性化を許す。
    store.train_step_device_chain_nodes_with(tape, x, y, nodes, mode, true)
}

/// クラス添字 `Tensor<i32>`（shape `[m]`）を検証し、f32 に符号化して **1 回だけ** H2D する
/// （イシュー #4363。決定記録 `docs/compat-gpu-fit-entry-decision.md` §4 E5・§9）。
/// 戻りのハンドルは `num_classes`（logits の class 軸の長さ。`Var::cross_entropy_loss` の
/// `logits_shape[class_dim]` と同じ値。呼び出し側が最終 Linear の出力幅から渡す）を覚え、チェーンの
/// 事前検証が最終層の幅との一致を強制する。
///
/// # 判定順（H2D より前にすべて済ませる）
/// 1. shape が `[batch]` と完全一致すること（rank・長さの不一致はいずれも `require_same_shape` の
///    `ShapeError::ShapeMismatch`。E5 や転送より先に、既存の `Var::cross_entropy_loss` と同じ形状
///    エラーで返す。§4 の優先順位）
/// 2. 既存のクラス範囲検証（`check_class_targets_in_range`。範囲外は E5 ではなく従来の
///    `InvalidArgument` のまま返す）
/// 3. E5: 有効な添字が 2^24 を超えるとき（f32 で厳密に表せない）だけ
///    `AutodiffError::Backend(BackendError::Unsupported)`。このとき H2D は起きない
/// 4. 符号化（`t as f32`）して upload
pub fn upload_class_targets(
    store: &DeviceParamStore,
    tape: &Tape,
    targets: &fandhe_ai_tensor_core::Tensor<i32>,
    num_classes: usize,
    batch: usize,
) -> Result<ResidentInput, crate::AutodiffError> {
    use crate::AutodiffError;
    store.check_not_poisoned()?;
    store.check_device(tape)?;
    // rank・長さの不一致は `Var::cross_entropy_loss` と同じく `require_same_shape` が返す
    // `ShapeMismatch { lhs: targets, rhs: [batch] }` に揃える（rank 不一致も同じ型。§4・§9）。
    fandhe_ai_tensor_core::require_same_shape(targets.shape(), &[batch])?;
    // 取り出しは 1 回だけ行い、範囲検証・E5 判定・符号化で使い回す（確保とコピーの二重化を避ける）。
    let values = crate::eval::dense_vec_i32(targets);
    crate::var::check_class_targets_in_range(&values, num_classes)?;
    // f32 で厳密に表せる整数の上限（2^24）。範囲検証済みなので `t >= 0`。
    const F32_EXACT_MAX: i64 = 1 << 24;
    if let Some(t) = values.iter().find(|&&t| i64::from(t) > F32_EXACT_MAX) {
        return Err(AutodiffError::Backend(BackendError::Unsupported(format!(
            "upload_class_targets: class index {t} exceeds 2^24 and cannot be encoded exactly \
             as f32"
        ))));
    }
    let mem = tape.ops().memory_ops().ok_or_else(|| {
        AutodiffError::Backend(BackendError::Unsupported(
            "upload_class_targets: backend does not implement MemoryOps".to_string(),
        ))
    })?;
    let encoded: Vec<f32> = values.iter().map(|&t| t as f32).collect();
    let host = fandhe_ai_tensor_core::Tensor::new(encoded, targets.shape())?;
    let buf = mem.upload(&host)?;
    Ok(ResidentInput::new_class_targets(
        buf,
        store.store_id,
        store.device,
        num_classes,
    ))
}

/// Embedding の ids（`Tensor<i32>`・shape `[batch]`）を検証し、f32 に符号化して **1 回だけ** H2D する
/// （イシュー #4388。決定記録 `docs/compat-gpu-fit-entry-decision.md` §17）。常駐チェーンの先頭 Embedding
/// ノードはこのハンドルだけを `x` として受ける（生の f32 入力・CE 目標を ids として受けない。A03/A08）。
/// 戻りのハンドルは `num_embeddings`（重みの行数 `V`）を覚え、チェーンの事前検証が weight の行数との
/// 一致を強制する。
///
/// # 判定順（H2D より前にすべて済ませる）
/// 1. shape が `[batch]` と完全一致すること（rank・長さの不一致は `require_same_shape` の
///    `ShapeError::ShapeMismatch`）
/// 2. 全 id が `0 <= id < num_embeddings`（`Var::embedding` と同じ `InvalidArgument`）
/// 3. id が 2^24 を超えるとき（f32 で厳密に表せない）だけ `Unsupported`（H2D は起きない）
/// 4. 符号化（`id as f32`）して upload
pub fn upload_embedding_ids(
    store: &DeviceParamStore,
    tape: &Tape,
    ids: &fandhe_ai_tensor_core::Tensor<i32>,
    num_embeddings: usize,
    batch: usize,
) -> Result<ResidentInput, crate::AutodiffError> {
    upload_embedding_ids_checked(store, tape, ids, num_embeddings, &[batch])
}

/// [`upload_embedding_ids`] の系列版（イシュー #4491）。ids の shape は `[batch, seq]` と完全一致を要求する。
/// 判定順・符号化・H2D 1 回・戻りのハンドルは [`upload_embedding_ids`] と同じ（本体を共有する）。系列の ids を
/// 受けるのは、ノード列の内部入口（`train_step_device_chain_nodes_with_loss`）の先頭 Embedding だけ。
pub fn upload_embedding_ids_seq(
    store: &DeviceParamStore,
    tape: &Tape,
    ids: &fandhe_ai_tensor_core::Tensor<i32>,
    num_embeddings: usize,
    batch: usize,
    seq: usize,
) -> Result<ResidentInput, crate::AutodiffError> {
    upload_embedding_ids_checked(store, tape, ids, num_embeddings, &[batch, seq])
}

/// 上 2 関数の共有本体。`expected` は ids に要求する shape。
fn upload_embedding_ids_checked(
    store: &DeviceParamStore,
    tape: &Tape,
    ids: &fandhe_ai_tensor_core::Tensor<i32>,
    num_embeddings: usize,
    expected: &[usize],
) -> Result<ResidentInput, crate::AutodiffError> {
    use crate::AutodiffError;
    store.check_not_poisoned()?;
    store.check_device(tape)?;
    fandhe_ai_tensor_core::require_same_shape(ids.shape(), expected)?;
    let values = crate::eval::dense_vec_i32(ids);
    for &v in &values {
        if v < 0 || (v as usize) >= num_embeddings {
            return Err(AutodiffError::InvalidArgument(format!(
                "Var::embedding: index 添字 {v} が範囲 [0, {num_embeddings}) を外れている"
            )));
        }
    }
    // f32 で厳密に表せる整数の上限（2^24）。範囲検証済みなので `v >= 0`。
    const F32_EXACT_MAX: i64 = 1 << 24;
    if let Some(v) = values.iter().find(|&&v| i64::from(v) > F32_EXACT_MAX) {
        return Err(AutodiffError::Backend(BackendError::Unsupported(format!(
            "upload_embedding_ids: id {v} exceeds 2^24 and cannot be encoded exactly as f32"
        ))));
    }
    let mem = tape.ops().memory_ops().ok_or_else(|| {
        AutodiffError::Backend(BackendError::Unsupported(
            "upload_embedding_ids: backend does not implement MemoryOps".to_string(),
        ))
    })?;
    let encoded: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    let host = fandhe_ai_tensor_core::Tensor::new(encoded, ids.shape())?;
    let buf = mem.upload(&host)?;
    Ok(ResidentInput::new_embedding_ids(
        buf,
        store.store_id,
        store.device,
        num_embeddings,
    ))
}

/// [`train_step_device_chain_with_loss`] の事前検証だけ（副作用なし）。
pub fn validate_train_step_device_chain_with_loss<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    steps: &[ChainStep<'_, 't>],
    config: &SgdConfig,
    loss: ResidentChainLoss,
) -> Result<(), BackendError> {
    let mode = ChainMode {
        optimizer: &ResidentChainOptimizer::Sgd(*config),
        loss_kind: loss.into(),
        optimizer_entry: false,
    };
    store
        // 対応する実行入口（`train_step_device_chain_with_loss`）は末尾活性化を許すため、事前検証も
        // 同じ範囲（`true`）で行う。末尾活性化を拒否するのは公開入口の
        // `validate_train_step_device_chain`（SGD／MSE の facade 経路）だけ。
        .precheck_train_chain(tape, x, y, steps, mode, true)
        .map(|_| ())
}

#[cfg(test)]
mod tests {
    //! 記録型モックによる CI テスト（イシュー #3251）。数値は検証しない（Metal 実機の bit 一致は
    //! facade の `#[ignore]` テストが担う）。ここでは呼び出しの構造・失敗トークンの受け渡し・
    //! 失敗時の store 状態・事前検証を固定する。
    use super::*;
    use crate::nn::optim::{AdamConfig, AdamWConfig};
    use fandhe_ai_tensor_core::buffer::{BufferHandle, MemoryOps};
    use fandhe_ai_tensor_core::{
        AdamStepConfig, AdamStepKind, Device, DispatchFailureCell, SegmentRun, Tensor,
    };
    use std::any::Any;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Mutex};

    /// 部品が受けた shape の記録 1 件（部品名, 受けた view・buffer の shape 列）。
    type ShapeLogEntry = (&'static str, Vec<Vec<usize>>);

    /// 確保版の残差加算が受けた `(a の shape, a のレイアウト, b の shape, b のレイアウト)`（#4496）。
    type ResCall = (
        Vec<usize>,
        DeviceMatrixLayout,
        Vec<usize>,
        DeviceMatrixLayout,
    );

    #[derive(Default)]
    struct Counters {
        forward: AtomicUsize,
        mse: AtomicUsize,
        mse_bwd: AtomicUsize,
        /// CrossEntropy 部品の呼び出し回数（イシュー #4363）。
        ce: AtomicUsize,
        ce_bwd: AtomicUsize,
        dw: AtomicUsize,
        lhs: AtomicUsize,
        mask: AtomicUsize,
        /// 活性化部品（Sigmoid／Tanh）の確保版 forward／backward の呼び出し回数（イシュー #4371）。
        act_fwd: AtomicUsize,
        act_bwd: AtomicUsize,
        /// 確保版の活性化 backward が受けた `(種別, src の先頭要素)`（#4372）。前活性値は 1.0（Linear の出力）・
        /// 活性化出力は 2.0（活性化 forward の出力）で埋まるので、`src` が pre か outs かを区別できる。
        act_bwd_src: Mutex<Vec<(Activation, f32)>>,
        /// 活性化 backward の `_into_tracked` 版の呼び出し回数（末尾活性化の能力プローブ・定常の検査用）。
        act_bwd_into: AtomicUsize,
        /// LayerNorm 部品の確保版 forward／backward の呼び出し回数（イシュー #4387）。
        ln_fwd: AtomicUsize,
        ln_bwd: AtomicUsize,
        /// LayerNorm 部品の `_into_tracked` 版の呼び出し回数（forward・backward の合計）。
        ln_into: AtomicUsize,
        /// 確保版 LayerNorm backward が受けた `(g のレイアウト, dγ の offset, dβ の offset)`。
        ln_bwd_log: Mutex<Vec<LnBwdRecord>>,
        /// `true` なら LayerNorm backward の部品（確保版・`_into` 版とも）が、呼び出し回数 `k` に対し
        /// `k + 0.5` を dγ・dβ の範囲へ**上書き**する（CU-5 の上書き契約の検査用。#4563）。既定の `false` は
        /// 勾配バッファへ何も書かない（既存テストの挙動は不変）。
        ln_overwrite: std::sync::atomic::AtomicBool,
        /// 上書きモードでの LayerNorm backward 部品の書き込み回数（`k` の採番）。
        ln_writes: AtomicUsize,
        /// 上書きモードで SGD が受けた `(その時点の書き込み回数, 勾配バッファのスナップショット)`（step ごとに 1 要素）。
        sgd_grads: Mutex<Vec<(usize, Vec<f32>)>>,
        /// Embedding 部品の確保版 forward／backward の呼び出し回数（イシュー #4388）。
        emb_fwd: AtomicUsize,
        emb_bwd: AtomicUsize,
        /// Embedding forward の `_into_tracked` 版の呼び出し回数。
        emb_into: AtomicUsize,
        /// Embedding backward が受けた `(g のレイアウト, 勾配の置き場)`。
        emb_bwd_log: Mutex<Vec<(DeviceMatrixLayout, EmbeddingGradTarget)>>,
        /// 確保版の残差加算の呼び出し記録（forward と勾配の合流の両方。#4496）。
        res_calls: Mutex<Vec<ResCall>>,
        /// 残差加算の `_into_tracked` 版の呼び出し回数。
        res_into: AtomicUsize,
        /// 系列入力（#4491）で部品が受けた shape の記録 `(部品名, shape...)`。MSE は pred・target、Embedding は ids、
        /// LayerNorm forward は src、dW は `(src, g)`。
        shape_log: Mutex<Vec<ShapeLogEntry>>,
        /// Conv2d 部品（forward・dW〈db 込み〉・dX）の呼び出し回数（イシュー #4381）。
        conv_fwd: AtomicUsize,
        conv_dw: AtomicUsize,
        conv_dx: AtomicUsize,
        /// MaxPool2d 部品（forward・backward）の呼び出し回数（イシュー #4384）。
        pool_fwd: AtomicUsize,
        pool_bwd: AtomicUsize,
        sgd: AtomicUsize,
        /// `adam_step_device_tracked` の呼び出し回数（イシュー #4368）。
        adam: AtomicUsize,
        /// 各 `adam_step_device_tracked` が受けた設定（`step_size` 等の検証用）。
        adam_cfgs: Mutex<Vec<AdamStepConfig>>,
        /// 各 `adam_step_device_tracked` 呼び出し時点の保持中スコープ数（1 でなければならない）。
        live_at_adam: Mutex<Vec<usize>>,
        download: AtomicUsize,
        upload: AtomicUsize,
        /// `synchronize_device` の呼び出し回数（イシュー #3254）。
        sync: AtomicUsize,
        /// `MemoryOps::alloc_zeroed` の呼び出し回数。
        alloc: AtomicUsize,
        /// `*_into_tracked` が成功した回数（部品の合計）。
        into_ok: AtomicUsize,
        /// `*_into_tracked` の呼び出し回数（`Unsupported` を返した分を含む）。
        into_calls: AtomicUsize,
        /// 各 `_tracked` 呼び出しが受け取ったトークンのアドレス。
        tokens: Mutex<Vec<usize>>,
        /// `sgd_step_device_tracked` が受けた `is_first_step` の列。
        first_flags: Mutex<Vec<bool>>,
        /// `train_chain_captured` の挙動（`CAP_*`）。
        cap_mode: AtomicUsize,
        /// `train_chain_captured` の呼び出し回数。
        cap_calls: AtomicUsize,
        /// 各 `train_chain_captured` 呼び出しが受けた永続バッファのアドレス（params・grad・loss・outs 先頭）。
        cap_ptrs: Mutex<Vec<[usize; 4]>>,
        /// `begin_device_chain_scope` の呼び出し回数（イシュー #3596）。
        scope_opens: AtomicUsize,
        /// いま保持中のスコープの個数（drop で減る）。
        scope_live: Arc<AtomicUsize>,
        /// スコープ取得の挙動（`SCOPE_*`）。
        scope_mode: AtomicUsize,
        /// 各 `train_chain_captured` 呼び出し時点の保持中スコープ数（0 でなければならない）。
        live_at_cap: Mutex<Vec<usize>>,
        /// 各 `sgd_step_device_tracked` 呼び出し時点の保持中スコープ数（1 でなければならない）。
        live_at_sgd: Mutex<Vec<usize>>,
        /// 設定されていれば、次の `download` 中（読み出しの最中）にこのセルへ失敗を立てる
        /// （download 後の失敗トークン再検査の検証用。#4368）。
        late_token: Mutex<Option<DispatchFailureCell>>,
        /// 設定されていれば、次の `upload` 中にこのセルへ失敗を立てる（復元中の失敗トークン再検査の
        /// 検証用。#4368）。
        upload_token: Mutex<Option<DispatchFailureCell>>,
    }

    // スコープ取得は既定（0）で常に成功する。
    /// 最初の 1 回だけ capture 衝突（書き込み前）。
    const SCOPE_BUSY_ONCE: usize = 1;
    /// 常に実行時エラー。
    const SCOPE_FAILS: usize = 2;

    /// 保持中の個数を drop で戻すモックのスコープ実体。
    struct ScopeGuard(Arc<AtomicUsize>);
    impl Drop for ScopeGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// `train_chain_captured` を実装しない（既定の `Ok(None)`）。
    const CAP_NONE: usize = 0;
    /// 常に `Ok(Some(Replayed))`（部品も SGD も積まない）。
    const CAP_REPLAY: usize = 1;
    /// 最初の 1 回だけ capture 衝突、以後 `Replayed`。
    const CAP_BUSY_ONCE: usize = 2;
    /// 常に capture 衝突。
    const CAP_BUSY_ALWAYS: usize = 3;
    /// 常に実行時エラー（書き込み後の失敗を模擬）。
    const CAP_FAILS: usize = 4;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Fault {
        None,
        /// forward で `Unsupported`（どの書き込みよりも前）。
        ForwardUnsupported,
        /// 最初の dW が `Unsupported`（書き込み前）。
        FirstDwUnsupported,
        /// d_input（`gemm_resident_lhs`）が `Unsupported`（最初の dW の後）。
        LhsUnsupported,
        SgdFails,
        /// `synchronize_device` が一時的な capture 衝突を返す。
        SyncCaptureBusy,
        /// dW が `bias_filled == false` を返す。
        BiasNotFilled,
        /// forward が一時的な capture 衝突を返す（どの書き込みよりも前）。
        ForwardCaptureBusy,
        /// 最初の dW が一時的な capture 衝突を返す（書き込み前・forward 出力は生成済み）。
        FirstDwCaptureBusy,
        /// ReLU マスク encode が失敗（d_input の `gemm_resident_lhs` 出力は生成・encode 済み）。
        MaskUnsupported,
        /// `synchronize_device` が `Unsupported`（既定実装と同じ。イシュー #3254）。
        SyncUnsupported,
        /// `synchronize_device` が実行時エラー。
        SyncFails,
        /// Adam 段が `Unsupported`（trait の契約で params・m・v は未変更。イシュー #4368）。
        AdamUnsupported,
        /// Adam 段が実行時エラー（書き込み後の失敗を模擬）。
        AdamFails,
        /// Adam 段が最初の 1 回だけ capture 衝突（params・m・v は未変更）。
        AdamCaptureBusyOnce,
        /// SGD 段が `Unsupported`（勾配書き込み後）。
        SgdUnsupported,
        /// 2 step 目の最初の forward（通算 4 回目）だけ `Unsupported`（書き込み前。loss ハンドルの
        /// 寿命の契約〈事前検証を通った試行は直前の loss ハンドルを失効させうる〉の検証用。3 step 目は成功）。
        ForwardUnsupportedOnSecondStep,
        /// CrossEntropy forward が `Unsupported`（どの書き込みよりも前。#4363）。
        CeUnsupported,
        /// 活性化 forward が `Unsupported`（どの書き込みよりも前。前活性値は encode 済み。#4371）。
        ActFwdUnsupported,
        /// 活性化 backward が `Unsupported`（最初の dW の後。#4371）。
        ActBwdUnsupported,
        /// LayerNorm forward が `Unsupported`（どの勾配書き込みよりも前。#4387）。
        LnFwdUnsupported,
        /// LayerNorm backward が `Unsupported`（末尾なら書き込み前・中間なら最初の dW の後。#4387）。
        LnBwdUnsupported,
        /// 残差の forward 加算が `Unsupported`（どの勾配書き込みよりも前。#4496）。
        ResFwdUnsupported,
        /// 残差の勾配合流が `Unsupported`（最初の dW の後。#4496）。
        ResMergeUnsupported,
        /// Embedding forward が `Unsupported`（どの勾配書き込みよりも前。#4388）。
        EmbFwdUnsupported,
        /// Embedding backward が `Unsupported`（単体なら書き込み前・直後にノードがあれば最初の dW の後。#4388）。
        EmbBwdUnsupported,
        /// Conv2d 部品を実装する（#4381）。これ以外の fault では Conv2d 部品は既定どおり `Unsupported`
        /// （#4380 の検証入口のテストが前提とする挙動）。
        ConvOk,
        /// Conv2d forward が `Unsupported`（どの勾配書き込みよりも前。#4381）。
        ConvFwdUnsupported,
        /// 最終層の Conv2d dW が `Unsupported`（最初の勾配書き込みの前。#4381）。
        ConvFirstDwUnsupported,
        /// 2 回目以降の Conv2d dW が `Unsupported`（最初の dW の後。#4381）。
        ConvLaterDwUnsupported,
        /// Conv2d dX が `Unsupported`（最初の dW の後。#4381）。
        ConvDxUnsupported,
        /// MaxPool2d forward が `Unsupported`（どの勾配書き込みよりも前。#4384）。
        PoolFwdUnsupported,
        /// 1 回目の MaxPool2d backward が `Unsupported`（末尾の Pool なら最初の dW の前。#4384）。
        PoolFirstBwdUnsupported,
        /// 2 回目以降の MaxPool2d backward が `Unsupported`（最初の dW の後。#4384）。
        PoolLaterBwdUnsupported,
        /// Conv2d 系の部品を実装し、Linear forward が `Unsupported`（どの書き込みよりも前。#4385）。
        FlatFwdUnsupported,
        /// Conv2d 系の部品を実装し、最初の Linear dW（最終 Linear）が `Unsupported`（書き込み前。#4385）。
        FlatFirstDwUnsupported,
        /// Conv2d 系の部品を実装し、Linear の d_input `gemm_resident_lhs` が `Unsupported`（最終 Linear の
        /// dW の後。#4385）。
        FlatLhsUnsupported,
    }

    impl Fault {
        /// Conv2d 部品を実装する fault か（#4381）。
        fn implements_conv(self) -> bool {
            matches!(
                self,
                Fault::ConvOk
                    | Fault::ConvFwdUnsupported
                    | Fault::ConvFirstDwUnsupported
                    | Fault::ConvLaterDwUnsupported
                    | Fault::ConvDxUnsupported
                    | Fault::MaskUnsupported
                    | Fault::PoolFwdUnsupported
                    | Fault::PoolFirstBwdUnsupported
                    | Fault::PoolLaterBwdUnsupported
                    | Fault::FlatFwdUnsupported
                    | Fault::FlatFirstDwUnsupported
                    | Fault::FlatLhsUnsupported
            )
        }
    }

    struct Rec {
        c: Arc<Counters>,
        fault: Fault,
        /// `true` なら `*_into_tracked` を実装する（CUDA 相当）。`false` は既定の `Unsupported`。
        into_supported: bool,
        /// `true` なら `*_into_tracked` が世代切れ（`StaleDeviceGeneration`）を返す。
        into_stale: bool,
    }

    struct H(std::cell::RefCell<Vec<f32>>);
    thread_local! {
        /// mock バッファ（`H`）の drop 回数（#4457。スレッドごとに独立。区間の差分で使う）。
        static H_DROPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    impl Drop for H {
        fn drop(&mut self) {
            H_DROPS.with(|c| c.set(c.get() + 1));
        }
    }
    /// `f` の区間で drop された mock バッファの数。
    fn drops_in<R>(f: impl FnOnce() -> R) -> (R, usize) {
        let before = H_DROPS.with(|c| c.get());
        let r = f();
        (r, H_DROPS.with(|c| c.get()) - before)
    }
    impl std::fmt::Debug for H {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("H")
        }
    }
    impl BufferHandle for H {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn buf(shape: &[usize], fill: f32) -> DeviceBuffer<f32> {
        let numel: usize = shape.iter().product();
        let h: Box<dyn BufferHandle> = Box::new(H(std::cell::RefCell::new(vec![fill; numel])));
        DeviceBuffer::new(Device::Cpu, shape.to_vec(), h)
    }

    impl Rec {
        /// 全 `_into` 部品の共通挙動（呼び出し回数を数え、設定に応じて成功・`Unsupported`・世代切れ）。
        fn run_into_part(&self, t: &DispatchFailureCell) -> Result<(), BackendError> {
            self.c.into_calls.fetch_add(1, Ordering::SeqCst);
            if !self.into_supported {
                return Err(BackendError::Unsupported("mock: no into".into()));
            }
            self.note(t);
            if self.into_stale {
                return Err(BackendError::StaleDeviceGeneration {
                    ordinal: 0,
                    resource_generation: 0,
                    current_generation: 1,
                });
            }
            self.c.into_ok.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        /// 上書きモード（`ln_overwrite`）のとき、dγ・dβ の範囲 `[off, off + hidden)` を `k + 0.5` で**上書き**する
        /// （カーネルの `dw[col] = …` と同じ。`k` は呼び出し回数。#4563）。`+=` ではない点が検査の要。
        fn overwrite_ln_grads(
            &self,
            grad: &mut DeviceBuffer<f32>,
            hidden: usize,
            dw_offset: Option<usize>,
            db_offset: Option<usize>,
        ) {
            if !self.c.ln_overwrite.load(Ordering::SeqCst) {
                return;
            }
            let k = self.c.ln_writes.fetch_add(1, Ordering::SeqCst);
            let v = k as f32 + 0.5;
            if let Some(h) = grad.downcast_handle_mut::<H>() {
                let mut data = h.0.borrow_mut();
                for off in [dw_offset, db_offset].into_iter().flatten() {
                    for e in &mut data[off..off + hidden] {
                        *e = v;
                    }
                }
            }
        }

        fn note(&self, t: &DispatchFailureCell) {
            self.c
                .tokens
                .lock()
                .unwrap()
                .push(t as *const DispatchFailureCell as usize);
        }
    }

    impl MemoryOps for Rec {
        fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.alloc.fetch_add(1, Ordering::SeqCst);
            Ok(buf(shape, 0.0))
        }
        fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.upload.fetch_add(1, Ordering::SeqCst);
            if let Some(cell) = self.c.upload_token.lock().unwrap().take() {
                cell.set(BackendError::KernelLaunchFailed("late in upload".into()));
            }
            let d = t.contiguous().as_slice().unwrap_or(&[]).to_vec();
            let h: Box<dyn BufferHandle> = Box::new(H(std::cell::RefCell::new(d)));
            Ok(DeviceBuffer::new(Device::Cpu, t.shape().to_vec(), h))
        }
        fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
            if let Some(cell) = self.c.late_token.lock().unwrap().take() {
                cell.set(BackendError::KernelLaunchFailed("late in download".into()));
            }
            self.c.download.fetch_add(1, Ordering::SeqCst);
            let h = b
                .downcast_handle::<H>()
                .ok_or(BackendError::DeviceMismatch)?;
            let d = h.0.borrow().clone();
            Tensor::new(d, b.shape()).map_err(BackendError::ShapeMismatch)
        }
    }

    impl BackendOps for Rec {
        fn device(&self) -> Device {
            Device::Cpu
        }
        fn memory_ops(&self) -> Option<&dyn MemoryOps> {
            Some(self)
        }
        fn train_chain_captured(
            &self,
            plan: TrainChainCapturePlan<'_>,
        ) -> Result<Option<SegmentRun>, BackendError> {
            let calls = self.c.cap_calls.fetch_add(1, Ordering::SeqCst) + 1;
            self.c
                .live_at_cap
                .lock()
                .unwrap()
                .push(self.c.scope_live.load(Ordering::SeqCst));
            self.note(plan.token);
            self.c.cap_ptrs.lock().unwrap().push([
                &*plan.params as *const DeviceBuffer<f32> as usize,
                &*plan.grad as *const DeviceBuffer<f32> as usize,
                &*plan.loss as *const DeviceBuffer<f32> as usize,
                plan.outs.as_ptr() as usize,
            ]);
            match self.c.cap_mode.load(Ordering::SeqCst) {
                CAP_REPLAY => Ok(Some(SegmentRun::Replayed)),
                CAP_BUSY_ONCE if calls == 1 => {
                    Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 })
                }
                CAP_BUSY_ONCE => Ok(Some(SegmentRun::Replayed)),
                CAP_BUSY_ALWAYS => Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 }),
                CAP_FAILS => Err(BackendError::KernelLaunchFailed("mock capture".into())),
                _ => Ok(None),
            }
        }
        fn begin_device_chain_scope(
            &self,
        ) -> Result<fandhe_ai_tensor_core::DeviceChainScope, BackendError> {
            let opens = self.c.scope_opens.fetch_add(1, Ordering::SeqCst) + 1;
            match self.c.scope_mode.load(Ordering::SeqCst) {
                SCOPE_BUSY_ONCE if opens == 1 => {
                    Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 })
                }
                SCOPE_FAILS => Err(BackendError::KernelLaunchFailed("mock scope".into())),
                _ => {
                    self.c.scope_live.fetch_add(1, Ordering::SeqCst);
                    Ok(fandhe_ai_tensor_core::DeviceChainScope::holding(Box::new(
                        ScopeGuard(Arc::clone(&self.c.scope_live)),
                    )))
                }
            }
        }
        fn synchronize_device(&self) -> Result<(), BackendError> {
            self.c.sync.fetch_add(1, Ordering::SeqCst);
            match self.fault {
                Fault::SyncUnsupported => Err(BackendError::Unsupported("mock sync".into())),
                Fault::SyncFails => Err(BackendError::KernelLaunchFailed("mock sync".into())),
                Fault::SyncCaptureBusy => {
                    Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 })
                }
                _ => Ok(()),
            }
        }
        fn sgd_step_device(
            &self,
            _p: &mut DeviceBuffer<f32>,
            _g: &DeviceBuffer<f32>,
            _v: Option<&mut DeviceBuffer<f32>>,
            _c: &SgdStepConfig,
        ) -> Result<(), BackendError> {
            Ok(())
        }
        fn sgd_step_device_tracked(
            &self,
            _p: &mut DeviceBuffer<f32>,
            g: &DeviceBuffer<f32>,
            _v: Option<&mut DeviceBuffer<f32>>,
            c: &SgdStepConfig,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.sgd.fetch_add(1, Ordering::SeqCst);
            if self.c.ln_overwrite.load(Ordering::SeqCst)
                && let Some(h) = g.downcast_handle::<H>()
            {
                let writes = self.c.ln_writes.load(Ordering::SeqCst);
                self.c
                    .sgd_grads
                    .lock()
                    .unwrap()
                    .push((writes, h.0.borrow().clone()));
            }
            self.c
                .live_at_sgd
                .lock()
                .unwrap()
                .push(self.c.scope_live.load(Ordering::SeqCst));
            self.c.first_flags.lock().unwrap().push(c.is_first_step);
            self.note(t);
            if self.fault == Fault::SgdFails {
                return Err(BackendError::KernelLaunchFailed("mock sgd".into()));
            }
            if self.fault == Fault::SgdUnsupported {
                return Err(BackendError::Unsupported("mock sgd".into()));
            }
            Ok(())
        }
        fn adam_step_device_tracked(
            &self,
            _p: &mut DeviceBuffer<f32>,
            _g: &DeviceBuffer<f32>,
            _m: &mut DeviceBuffer<f32>,
            _v: &mut DeviceBuffer<f32>,
            c: &AdamStepConfig,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            let n = self.c.adam.fetch_add(1, Ordering::SeqCst) + 1;
            self.c
                .live_at_adam
                .lock()
                .unwrap()
                .push(self.c.scope_live.load(Ordering::SeqCst));
            self.c.adam_cfgs.lock().unwrap().push(*c);
            self.note(t);
            match self.fault {
                Fault::AdamUnsupported => Err(BackendError::Unsupported("mock adam".into())),
                Fault::AdamFails => Err(BackendError::KernelLaunchFailed("mock adam".into())),
                Fault::AdamCaptureBusyOnce if n == 1 => {
                    Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 })
                }
                _ => Ok(()),
            }
        }
        fn linear_forward_device_tracked(
            &self,
            a: &DeviceBuffer<f32>,
            w: DeviceBufferView<'_>,
            _b: Option<DeviceBufferView<'_>>,
            _act: Activation,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.forward.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::ForwardUnsupported
                || self.fault == Fault::FlatFwdUnsupported
                || (self.fault == Fault::ForwardUnsupportedOnSecondStep
                    && self.c.forward.load(Ordering::SeqCst) == 4)
            {
                return Err(BackendError::Unsupported("mock fwd".into()));
            }
            // 一時的な衝突は最初の 1 回だけ（再試行で解消する想定）。
            if self.fault == Fault::ForwardCaptureBusy && self.c.forward.load(Ordering::SeqCst) == 1
            {
                return Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 });
            }
            Ok(buf(&[a.shape()[0], w.shape()[1]], 1.0))
        }
        fn mse_loss_device_tracked(
            &self,
            p: &DeviceBuffer<f32>,
            tg: &DeviceBuffer<f32>,
            _r: MseReduction,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c
                .shape_log
                .lock()
                .unwrap()
                .push(("mse", vec![p.shape().to_vec(), tg.shape().to_vec()]));
            self.c.mse.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            Ok(buf(&[], 0.5))
        }
        fn mse_loss_backward_device_tracked(
            &self,
            p: &DeviceBuffer<f32>,
            tg: &DeviceBuffer<f32>,
            _s: f32,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c
                .shape_log
                .lock()
                .unwrap()
                .push(("mse_bwd", vec![p.shape().to_vec(), tg.shape().to_vec()]));
            self.c.mse_bwd.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            Ok(buf(p.shape(), 1.0))
        }
        fn cross_entropy_loss_device_tracked(
            &self,
            _l: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.ce.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::CeUnsupported {
                return Err(BackendError::Unsupported("mock ce".into()));
            }
            Ok(buf(&[], 0.5))
        }
        fn cross_entropy_loss_backward_device_tracked(
            &self,
            l: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _s: f32,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.ce_bwd.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            Ok(buf(l.shape(), 1.0))
        }
        fn cross_entropy_loss_device_into_tracked(
            &self,
            _l: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.run_into_part(t)
        }
        fn cross_entropy_loss_backward_device_into_tracked(
            &self,
            _l: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _s: f32,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.run_into_part(t)
        }
        fn gemm_fp32_strict_into_device_tracked(
            &self,
            a: DeviceBufferView<'_>,
            _al: DeviceMatrixLayout,
            b: DeviceBufferView<'_>,
            _bl: DeviceMatrixLayout,
            _out: &mut DeviceBuffer<f32>,
            _off: usize,
            bias: Option<(usize, usize)>,
            t: &DispatchFailureCell,
        ) -> Result<bool, BackendError> {
            self.c
                .shape_log
                .lock()
                .unwrap()
                .push(("dw", vec![a.shape().to_vec(), b.shape().to_vec()]));
            self.c.dw.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::FirstDwUnsupported
                || self.fault == Fault::FlatFirstDwUnsupported
            {
                return Err(BackendError::Unsupported("mock dw".into()));
            }
            if self.fault == Fault::FirstDwCaptureBusy && self.c.dw.load(Ordering::SeqCst) == 1 {
                return Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 });
            }
            Ok(bias.is_some() && self.fault != Fault::BiasNotFilled)
        }
        fn gemm_resident_lhs_device_tracked(
            &self,
            w: DeviceBufferView<'_>,
            b: DeviceBufferView<'_>,
            _l: DeviceMatrixLayout,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.lhs.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::LhsUnsupported || self.fault == Fault::FlatLhsUnsupported {
                return Err(BackendError::Unsupported("mock lhs".into()));
            }
            Ok(buf(&[w.shape()[0], b.shape()[0]], 1.0))
        }
        fn relu_backward_mask_device_tracked(
            &self,
            _g: DeviceBufferView<'_>,
            _l: DeviceMatrixLayout,
            m: DeviceBufferView<'_>,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.mask.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::MaskUnsupported {
                return Err(BackendError::Unsupported("mock mask".into()));
            }
            Ok(buf(m.shape(), 1.0))
        }
        fn activation_forward_device_tracked(
            &self,
            _act: Activation,
            src: DeviceBufferView<'_>,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.act_fwd.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::ActFwdUnsupported {
                return Err(BackendError::Unsupported("mock act fwd".into()));
            }
            Ok(buf(src.shape(), 2.0))
        }
        fn activation_forward_device_into_tracked(
            &self,
            _act: Activation,
            _src: DeviceBufferView<'_>,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.run_into_part(t)
        }
        fn activation_backward_device_tracked(
            &self,
            act: Activation,
            _g: DeviceBufferView<'_>,
            _l: DeviceMatrixLayout,
            src: DeviceBufferView<'_>,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.act_bwd.fetch_add(1, Ordering::SeqCst);
            let first = src
                .buffer()
                .downcast_handle::<H>()
                .and_then(|h| h.0.borrow().first().copied())
                .unwrap_or(f32::NAN);
            self.c.act_bwd_src.lock().unwrap().push((act, first));
            self.note(t);
            if self.fault == Fault::ActBwdUnsupported {
                return Err(BackendError::Unsupported("mock act bwd".into()));
            }
            Ok(buf(src.shape(), 1.0))
        }
        fn activation_backward_device_into_tracked(
            &self,
            _act: Activation,
            _g: DeviceBufferView<'_>,
            _l: DeviceMatrixLayout,
            _src: DeviceBufferView<'_>,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.act_bwd_into.fetch_add(1, Ordering::SeqCst);
            self.run_into_part(t)
        }
        fn layer_norm_forward_device_tracked(
            &self,
            src: DeviceBufferView<'_>,
            _w: Option<DeviceBufferView<'_>>,
            _b: Option<DeviceBufferView<'_>>,
            _eps: f32,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.ln_fwd.fetch_add(1, Ordering::SeqCst);
            self.c
                .shape_log
                .lock()
                .unwrap()
                .push(("ln_fwd", vec![src.shape().to_vec()]));
            self.note(t);
            if self.fault == Fault::LnFwdUnsupported {
                return Err(BackendError::Unsupported("mock ln fwd".into()));
            }
            Ok(buf(src.shape(), 3.0))
        }
        fn layer_norm_forward_device_into_tracked(
            &self,
            _src: DeviceBufferView<'_>,
            _w: Option<DeviceBufferView<'_>>,
            _b: Option<DeviceBufferView<'_>>,
            _eps: f32,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.ln_into.fetch_add(1, Ordering::SeqCst);
            self.run_into_part(t)
        }
        fn layer_norm_backward_device_tracked(
            &self,
            x: DeviceBufferView<'_>,
            _w: Option<DeviceBufferView<'_>>,
            _g: DeviceBufferView<'_>,
            g_layout: DeviceMatrixLayout,
            _eps: f32,
            grad: &mut DeviceBuffer<f32>,
            dw_offset: Option<usize>,
            db_offset: Option<usize>,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.ln_bwd.fetch_add(1, Ordering::SeqCst);
            self.overwrite_ln_grads(grad, x.shape()[1], dw_offset, db_offset);
            self.c
                .ln_bwd_log
                .lock()
                .unwrap()
                .push((g_layout, dw_offset, db_offset));
            self.note(t);
            if self.fault == Fault::LnBwdUnsupported {
                return Err(BackendError::Unsupported("mock ln bwd".into()));
            }
            Ok(buf(x.shape(), 4.0))
        }
        fn layer_norm_backward_device_into_tracked(
            &self,
            x: DeviceBufferView<'_>,
            _w: Option<DeviceBufferView<'_>>,
            _g: DeviceBufferView<'_>,
            _g_layout: DeviceMatrixLayout,
            _eps: f32,
            grad: &mut DeviceBuffer<f32>,
            dw_offset: Option<usize>,
            db_offset: Option<usize>,
            _out_dx: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.ln_into.fetch_add(1, Ordering::SeqCst);
            // 能力プローブ（`into_supported == false` の `Unsupported`）では書かない。
            if self.into_supported {
                self.overwrite_ln_grads(grad, x.shape()[1], dw_offset, db_offset);
            }
            self.run_into_part(t)
        }
        fn embedding_forward_device_tracked(
            &self,
            ids: DeviceBufferView<'_>,
            w: DeviceBufferView<'_>,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.emb_fwd.fetch_add(1, Ordering::SeqCst);
            self.c
                .shape_log
                .lock()
                .unwrap()
                .push(("emb_fwd", vec![ids.shape().to_vec()]));
            self.note(t);
            if self.fault == Fault::EmbFwdUnsupported {
                return Err(BackendError::Unsupported("mock emb fwd".into()));
            }
            Ok(buf(&[ids.shape()[0], w.shape()[1]], 5.0))
        }
        fn embedding_forward_device_into_tracked(
            &self,
            _ids: DeviceBufferView<'_>,
            _w: DeviceBufferView<'_>,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.emb_into.fetch_add(1, Ordering::SeqCst);
            self.run_into_part(t)
        }
        fn residual_add_device_tracked(
            &self,
            a: DeviceBufferView<'_>,
            a_layout: DeviceMatrixLayout,
            b: DeviceBufferView<'_>,
            b_layout: DeviceMatrixLayout,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.res_calls.lock().unwrap().push((
                a.shape().to_vec(),
                a_layout,
                b.shape().to_vec(),
                b_layout,
            ));
            self.note(t);
            // forward は最初の dW より前、合流はその後（勾配書き込み済み）に呼ばれる。
            let is_merge = count(&self.c.dw) > 0;
            if (self.fault == Fault::ResFwdUnsupported && !is_merge)
                || (self.fault == Fault::ResMergeUnsupported && is_merge)
            {
                return Err(BackendError::Unsupported("mock residual".into()));
            }
            let s = a.shape();
            let logical = if a_layout == DeviceMatrixLayout::Transposed {
                [s[1], s[0]]
            } else {
                [s[0], s[1]]
            };
            Ok(buf(&logical, 6.0))
        }
        fn residual_add_device_into_tracked(
            &self,
            _a: DeviceBufferView<'_>,
            _a_layout: DeviceMatrixLayout,
            _b: DeviceBufferView<'_>,
            _b_layout: DeviceMatrixLayout,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.res_into.fetch_add(1, Ordering::SeqCst);
            self.run_into_part(t)
        }
        fn embedding_backward_device_tracked(
            &self,
            _ids: DeviceBufferView<'_>,
            _g: DeviceBufferView<'_>,
            g_layout: DeviceMatrixLayout,
            target: EmbeddingGradTarget,
            _grad: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.emb_bwd.fetch_add(1, Ordering::SeqCst);
            self.c.emb_bwd_log.lock().unwrap().push((g_layout, target));
            self.note(t);
            if self.fault == Fault::EmbBwdUnsupported {
                return Err(BackendError::Unsupported("mock emb bwd".into()));
            }
            Ok(())
        }
        fn conv2d_forward_device_tracked(
            &self,
            input: &DeviceBuffer<f32>,
            weight: DeviceBufferView<'_>,
            _bias: Option<DeviceBufferView<'_>>,
            params: &fandhe_ai_tensor_core::Conv2dParams,
            _act: Activation,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            if !self.fault.implements_conv() {
                return Err(BackendError::Unsupported("mock: no conv fwd".into()));
            }
            self.c.conv_fwd.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::ConvFwdUnsupported {
                return Err(BackendError::Unsupported("mock conv fwd".into()));
            }
            let out =
                fandhe_ai_tensor_core::conv2d_out_shape(input.shape(), weight.shape(), params)
                    .map_err(BackendError::ShapeMismatch)?;
            Ok(buf(&out, 1.0))
        }
        fn conv2d_backward_weight_device_tracked(
            &self,
            _input: DeviceBufferView<'_>,
            _g: DeviceBufferView<'_>,
            _params: &fandhe_ai_tensor_core::Conv2dParams,
            _grad: &mut DeviceBuffer<f32>,
            _offsets: (usize, Option<usize>),
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            if !self.fault.implements_conv() {
                return Err(BackendError::Unsupported("mock: no conv dw".into()));
            }
            let n = self.c.conv_dw.fetch_add(1, Ordering::SeqCst) + 1;
            self.note(t);
            if (self.fault == Fault::ConvFirstDwUnsupported && n == 1)
                || (self.fault == Fault::ConvLaterDwUnsupported && n >= 2)
            {
                return Err(BackendError::Unsupported("mock conv dw".into()));
            }
            Ok(())
        }
        fn conv2d_backward_input_device_tracked(
            &self,
            _weight: DeviceBufferView<'_>,
            _g: DeviceBufferView<'_>,
            input_shape: &[usize],
            _params: &fandhe_ai_tensor_core::Conv2dParams,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            if !self.fault.implements_conv() {
                return Err(BackendError::Unsupported("mock: no conv dx".into()));
            }
            self.c.conv_dx.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::ConvDxUnsupported {
                return Err(BackendError::Unsupported("mock conv dx".into()));
            }
            Ok(buf(input_shape, 1.0))
        }
        fn max_pool2d_forward_device_tracked(
            &self,
            input: &DeviceBuffer<f32>,
            params: &fandhe_ai_tensor_core::Pool2dParams,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            if !self.fault.implements_conv() {
                return Err(BackendError::Unsupported("mock: no pool fwd".into()));
            }
            self.c.pool_fwd.fetch_add(1, Ordering::SeqCst);
            self.note(t);
            if self.fault == Fault::PoolFwdUnsupported {
                return Err(BackendError::Unsupported("mock pool fwd".into()));
            }
            let out = fandhe_ai_tensor_core::pool2d_out_shape(input.shape(), params)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(buf(&out, 1.0))
        }
        fn max_pool2d_backward_device_tracked(
            &self,
            input: DeviceBufferView<'_>,
            _g: DeviceBufferView<'_>,
            _params: &fandhe_ai_tensor_core::Pool2dParams,
            t: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            if !self.fault.implements_conv() {
                return Err(BackendError::Unsupported("mock: no pool bwd".into()));
            }
            let n = self.c.pool_bwd.fetch_add(1, Ordering::SeqCst) + 1;
            self.note(t);
            if (self.fault == Fault::PoolFirstBwdUnsupported && n == 1)
                || (self.fault == Fault::PoolLaterBwdUnsupported && n >= 2)
            {
                return Err(BackendError::Unsupported("mock pool bwd".into()));
            }
            Ok(buf(input.shape(), 1.0))
        }
        fn linear_forward_device_into_tracked(
            &self,
            _a: &DeviceBuffer<f32>,
            _w: DeviceBufferView<'_>,
            _b: Option<DeviceBufferView<'_>>,
            _act: Activation,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.run_into_part(t)
        }
        fn mse_loss_device_into_tracked(
            &self,
            _p: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _r: MseReduction,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.run_into_part(t)
        }
        fn mse_loss_backward_device_into_tracked(
            &self,
            _p: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _s: f32,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.run_into_part(t)
        }
        fn relu_backward_mask_device_into_tracked(
            &self,
            _g: DeviceBufferView<'_>,
            _l: DeviceMatrixLayout,
            _m: DeviceBufferView<'_>,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.run_into_part(t)
        }
        fn gemm_resident_lhs_device_into_tracked(
            &self,
            _w: DeviceBufferView<'_>,
            _b: DeviceBufferView<'_>,
            _l: DeviceMatrixLayout,
            _out: &mut DeviceBuffer<f32>,
            t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.run_into_part(t)
        }
        fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::matmul(a, b))
        }
        fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::add(a, b))
        }
        fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::mul(a, b))
        }
        fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::relu(a))
        }
        fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::exp(a))
        }
        fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::tanh(a))
        }
        fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            let s = fandhe_ai_tensor_core::reduce_out_shape(a.shape(), dim)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(crate::eval::sum(a, dim, &s))
        }
        fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            let s = fandhe_ai_tensor_core::reduce_out_shape(a.shape(), dim)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(crate::eval::max(a, dim, &s))
        }
    }

    const M: usize = 4;
    const D_IN: usize = 3;
    const D_HID: usize = 5;
    const D_OUT: usize = 2;

    fn t(shape: &[usize]) -> Tensor<f32> {
        let numel: usize = shape.iter().product();
        Tensor::new(vec![0.25; numel], shape).unwrap()
    }

    /// 3 層 MLP（bias あり）の tape・store・カウンタ。
    fn setup(fault: Fault) -> (Tape, DeviceParamStore, Arc<Counters>) {
        setup_with(fault, false, false)
    }

    fn setup_with(
        fault: Fault,
        into_supported: bool,
        into_stale: bool,
    ) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault,
            into_supported,
            into_stale,
        }));
        let ps = [
            t(&[D_IN, D_HID]),
            t(&[D_HID]),
            t(&[D_HID, D_HID]),
            t(&[D_HID]),
            t(&[D_HID, D_OUT]),
            t(&[D_OUT]),
        ];
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    fn cfg(momentum: f32) -> SgdConfig {
        SgdConfig {
            lr: 0.1,
            momentum,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        }
    }

    const ACTS: [Activation; 3] = [Activation::Relu, Activation::Relu, Activation::None];

    fn run_with(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        acts: &[Activation],
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = acts
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        let mode = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(*config),
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        store.train_step_device_chain_once(tape, x, y, &steps, mode, true)
    }

    fn run_ce_with(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = ACTS
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        train_step_device_chain_with_loss(
            store,
            tape,
            x,
            y,
            &steps,
            config,
            ResidentChainLoss::CrossEntropyMean,
        )
    }

    fn class_targets(
        tape: &Tape,
        store: &DeviceParamStore,
        classes: usize,
    ) -> Result<ResidentInput, crate::AutodiffError> {
        let t =
            Tensor::<i32>::new((0..M as i32).map(|i| i % classes as i32).collect(), &[M]).unwrap();
        upload_class_targets(store, tape, &t, classes, M)
    }

    fn run(
        tape: &Tape,
        store: &mut DeviceParamStore,
        acts: &[Activation],
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        let x = store.upload_resident_input(tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(tape, &t(&[M, D_OUT])).unwrap();
        run_with(tape, store, &x, &y, acts, config)
    }

    fn count(c: &AtomicUsize) -> usize {
        c.load(Ordering::SeqCst)
    }

    #[test]
    fn chain_issues_every_part_once_per_layer_and_reads_loss_with_one_download() {
        let (tape, mut store, c) = setup(Fault::None);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, D_OUT])).unwrap();
        let downloads_before = count(&c.download);
        let uploads_before = count(&c.upload);
        let loss = run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        // チェーン区間は download 0・upload 0（x・y は窓の外で upload 済み）。
        assert_eq!(count(&c.download), downloads_before);
        assert_eq!(count(&c.upload), uploads_before);
        assert_eq!(count(&c.forward), 3);
        assert_eq!(count(&c.mse), 1);
        assert_eq!(count(&c.mse_bwd), 1);
        assert_eq!(count(&c.dw), 3);
        // L1 の d_input は計算しない（層数 − 1 回）。
        assert_eq!(count(&c.lhs), 2);
        assert_eq!(count(&c.mask), 2);
        assert_eq!(count(&c.sgd), 1);
        // loss を読む D2H が step 内で唯一。
        assert_eq!(store.read_train_step_loss(&tape, &loss).unwrap(), 0.5);
        assert_eq!(count(&c.download), downloads_before + 1);
        // 全部品が同じ store の failure_token を受け取る。
        let toks = c.tokens.lock().unwrap();
        let expected = &store.failure_token as *const DispatchFailureCell as usize;
        assert!(!toks.is_empty());
        assert!(toks.iter().all(|&a| a == expected));
        assert_eq!(store.step_count, 1);
        assert!(store.sgd_used);
    }

    #[test]
    fn first_step_flag_follows_sgd_used_and_momentum_change_is_rejected() {
        let (tape, mut store, c) = setup(Fault::None);
        run(&tape, &mut store, &ACTS, &cfg(0.9)).unwrap();
        run(&tape, &mut store, &ACTS, &cfg(0.9)).unwrap();
        assert_eq!(*c.first_flags.lock().unwrap(), vec![true, false]);
        let err = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
        assert_eq!(store.step_count, 2);
        store.check_not_poisoned().unwrap();
    }

    #[test]
    fn stale_or_foreign_loss_handles_are_rejected() {
        let (tape, mut store, _c) = setup(Fault::None);
        let l1 = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        let l2 = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        assert!(matches!(
            store.read_train_step_loss(&tape, &l1),
            Err(BackendError::InvalidArgument(_))
        ));
        store.read_train_step_loss(&tape, &l2).unwrap();
        let (tape2, mut store2, _c2) = setup(Fault::None);
        let other = run(&tape2, &mut store2, &ACTS, &cfg(0.0)).unwrap();
        assert!(matches!(
            store.read_train_step_loss(&tape, &other),
            Err(BackendError::InvalidArgument(_))
        ));
    }

    #[test]
    fn token_set_after_the_chain_poisons_the_store_on_read() {
        let (tape, mut store, _c) = setup(Fault::None);
        let loss = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        store
            .failure_token
            .set(BackendError::KernelLaunchFailed("late".into()));
        // `check_not_poisoned` が遅延トークンを検出して自己 poison する前に読むと
        // 入口で StorePoisoned になる。いずれにせよ以後の入口はすべて拒否される。
        let err = store.read_train_step_loss(&tape, &loss).unwrap_err();
        assert!(matches!(err, BackendError::StorePoisoned), "{err:?}");
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        // 入口（poison の検査は steps の検証より先）も拒否する。
        let x = ResidentInput::new(buf(&[M, D_IN], 0.0), store.store_id, Device::Cpu);
        let y = ResidentInput::new(buf(&[M, D_OUT], 0.0), store.store_id, Device::Cpu);
        let err = store
            .train_step_device_chain(&tape, &x, &y, &[], &cfg(0.0))
            .unwrap_err();
        assert!(matches!(err, BackendError::StorePoisoned), "{err:?}");
    }

    #[test]
    fn unsupported_before_any_gradient_write_does_not_poison_or_change_state() {
        for fault in [Fault::ForwardUnsupported, Fault::FirstDwUnsupported] {
            let (tape, mut store, c) = setup(fault);
            let err = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
            assert!(!store.sgd_used);
            assert_eq!(count(&c.sgd), 0);
            assert!(store.train_chain_loss.is_none());
        }
    }

    /// 新入口（optimizer 選択入口）の SGD 段の `Unsupported` は勾配書き込み後のため、フォールバック
    /// 可能な `Unsupported` と区別できる `KernelLaunchFailed` へ変換する（#4368 レビュー）。既存の SGD
    /// 入口は main と同じく `Unsupported` のまま返す。
    #[test]
    fn sgd_stage_unsupported_is_converted_only_on_the_optimizer_entry() {
        let (tape, mut store, _c) = setup(Fault::SgdUnsupported);
        let (x, y) = io(&tape, &store);
        let err = run_opt(
            &tape,
            &mut store,
            &x,
            &y,
            &ResidentChainOptimizer::Sgd(cfg(0.0)),
        )
        .unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        let (tape, mut store, _c) = setup(Fault::SgdUnsupported);
        let err = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
    }

    /// loss ハンドルの寿命（P5 記録・main の契約）: 事前検証を通った試行が書き込み前の
    /// `Unsupported` で失敗しても poison せず、params・`step_count`・`sgd_used` は不変。直前の loss
    /// ハンドルは失効し（読むと stale）、次の step は成功して新しいハンドルが読める。
    #[test]
    fn pre_write_unsupported_invalidates_previous_loss_handle_but_keeps_state() {
        let (tape, mut store, _c) = setup(Fault::ForwardUnsupportedOnSecondStep);
        let first = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(store.step_count, 1);
        let err = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 1);
        assert!(store.sgd_used);
        let stale = store.read_train_step_loss(&tape, &first).unwrap_err();
        assert!(
            matches!(stale, BackendError::InvalidArgument(_)),
            "{stale:?}"
        );
        let next = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(store.step_count, 2);
        store.read_train_step_loss(&tape, &next).unwrap();
        assert!(store.read_train_step_loss(&tape, &first).is_err());
    }

    #[test]
    fn mask_failure_keeps_d_input_buffer_held_until_gpu_work_completes() {
        let (tape, mut store, c) = setup(Fault::MaskUnsupported);
        let err = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        assert_eq!(count(&c.lhs), 1);
        assert_eq!(count(&c.mask), 1);
        // forward 出力 3 + g_cur 1 + gemm_resident_lhs の出力 1 + loss 1。
        // gemm の出力を mask 成功後にしか hold へ置かないと 1 本欠けて GPU 実行中に解放される。
        assert_eq!(store.train_chain_hold.len(), 6);
    }

    /// 新入口でも、書き込み前の `Unsupported`（直前の loss がある状態の 2 step 目の forward）は
    /// `Unsupported` のまま返す（`KernelLaunchFailed` へ変換しない。Tape 経路へのフォールバック条件を
    /// 保つ）。poison せず、`step_count`・`adam_state` は不変。loss ハンドルの寿命は main の契約
    /// （直前のハンドルは失効〈stale〉・次の step は成功して `step_count` が 1 進む）。
    #[test]
    fn optimizer_entry_keeps_pre_write_unsupported_and_follows_the_loss_handle_contract() {
        for opt in [
            ResidentChainOptimizer::Sgd(cfg(0.0)),
            adam_cfg(1e-2, 0.0),
            adamw_cfg(1e-2, 1e-2),
        ] {
            let is_adam = opt.adam_hyperparams().is_some();
            let (tape, mut store, c) = setup(Fault::ForwardUnsupportedOnSecondStep);
            let (x, y) = io(&tape, &store);
            let first = run_opt(&tape, &mut store, &x, &y, &opt).unwrap();
            let pows = |st: &DeviceParamStore| {
                st.adam_state
                    .map(|a| (a.beta1_pow_t.to_bits(), a.beta2_pow_t.to_bits()))
            };
            let adam_pows = pows(&store);
            let err = run_opt(&tape, &mut store, &x, &y, &opt).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 1);
            assert_eq!(pows(&store), adam_pows, "beta_pow_t・t を進めない");
            assert_eq!(count(&c.adam), usize::from(is_adam));
            let stale = store.read_train_step_loss(&tape, &first).unwrap_err();
            assert!(
                matches!(stale, BackendError::InvalidArgument(_)),
                "{stale:?}"
            );
            let next = run_opt(&tape, &mut store, &x, &y, &opt).unwrap();
            assert_eq!(store.step_count, 2);
            assert_eq!(count(&c.adam), 2 * usize::from(is_adam));
            store.read_train_step_loss(&tape, &next).unwrap();
            assert!(store.read_train_step_loss(&tape, &first).is_err());
        }
    }

    /// 新入口（optimizer 選択入口）では、最初の dW の書き込み後の `Unsupported`（ReLU マスク）は
    /// 実行途中の失敗として `KernelLaunchFailed` で返す（書き込み前の `Unsupported` と区別する。
    /// 設計記録 §6・§17 項目 2。store は poison 済み）。
    #[test]
    fn optimizer_entry_converts_unsupported_after_the_gradient_write() {
        for opt in [
            ResidentChainOptimizer::Sgd(cfg(0.0)),
            adam_cfg(1e-2, 0.0),
            adamw_cfg(1e-2, 1e-2),
        ] {
            let (tape, mut store, _c) = setup(Fault::MaskUnsupported);
            let (x, y) = io(&tape, &store);
            let err = run_opt(&tape, &mut store, &x, &y, &opt).unwrap_err();
            assert!(
                matches!(err, BackendError::KernelLaunchFailed(_)),
                "{err:?}"
            );
            assert!(store.check_not_poisoned().is_err());
            assert_eq!(store.step_count, 0);
        }
    }

    /// `read_train_chain_grads` は「直近の step 試行が成功したときだけ」勾配を返す（#4367 PR #4458 の
    /// Codex P2）。`Err` を返す試行の後は、勾配ワークスペースが残っていても `Ok(None)`（poison 済みなら
    /// 型付きエラー）。
    #[test]
    fn read_train_chain_grads_returns_none_after_a_failed_update() {
        use super::super::train_chain_optim::read_train_chain_grads;
        // 書き込み前の `Unsupported`（poison しない）。Adam・AdamW・SGD とも `Ok(None)`。
        for opt in [
            ResidentChainOptimizer::Sgd(cfg(0.0)),
            adam_cfg(1e-2, 0.0),
            adamw_cfg(1e-2, 1e-2),
        ] {
            let (tape, mut store, _c) = setup(Fault::FirstDwUnsupported);
            let (x, y) = io(&tape, &store);
            assert!(run_opt(&tape, &mut store, &x, &y, &opt).is_err());
            store.check_not_poisoned().unwrap();
            assert!(read_train_chain_grads(&store, &tape).unwrap().is_none());
        }
        // Adam 更新フックの `Unsupported`（書き込み後。poison しない）。勾配は更新に使われていない。
        for opt in [adam_cfg(1e-2, 0.0), adamw_cfg(1e-2, 1e-2)] {
            let (tape, mut store, _c) = setup(Fault::AdamUnsupported);
            let (x, y) = io(&tape, &store);
            let err = run_opt(&tape, &mut store, &x, &y, &opt).unwrap_err();
            assert!(
                matches!(err, BackendError::KernelLaunchFailed(_)),
                "{err:?}"
            );
            store.check_not_poisoned().unwrap();
            assert!(store.train_chain_grad.is_some(), "ワークスペース自体は残る");
            assert!(!store.train_chain_grad_fresh);
            assert!(read_train_chain_grads(&store, &tape).unwrap().is_none());
        }
        // 逆伝播中の失敗（poison する）。型付きエラーで、勾配は返らない。
        let (tape, mut store, _c) = setup(Fault::MaskUnsupported);
        let (x, y) = io(&tape, &store);
        assert!(run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).is_err());
        assert!(store.check_not_poisoned().is_err());
        assert!(read_train_chain_grads(&store, &tape).is_err());
    }

    /// 成功した step の後は勾配が読め、次の試行が**事前検証で**拒否されたら（`Err`）前回の値は返らない。
    /// 成功すれば再び読める。`validate_*`（副作用なし）は鮮度を変えない。
    #[test]
    fn read_train_chain_grads_is_invalidated_by_a_rejected_next_attempt() {
        use super::super::train_chain_optim::read_train_chain_grads;
        let (tape, mut store, _c) = setup(Fault::None);
        let (x, y) = io(&tape, &store);
        assert!(read_train_chain_grads(&store, &tape).unwrap().is_none());
        run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap();
        let grads = read_train_chain_grads(&store, &tape).unwrap().unwrap();
        assert_eq!(grads.len(), store.layout.len());
        // 事前検証の拒否（`step_count` が上限）は書き込み前の `Err`。前回の勾配は返さない。
        let kept = store.step_count;
        store.step_count = u64::MAX;
        let err = run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert!(read_train_chain_grads(&store, &tape).unwrap().is_none());
        // 回復して成功すれば再び読める。
        store.step_count = kept;
        run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap();
        assert!(read_train_chain_grads(&store, &tape).unwrap().is_some());
    }

    /// CUDA Graph capture 経路（`Ok(true)`）で成功した SGD step も、使った勾配バッファを読める。
    #[test]
    fn read_train_chain_grads_works_after_a_captured_step() {
        use super::super::train_chain_optim::read_train_chain_grads;
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        let sgd = count(&c.sgd);
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(
            count(&c.sgd),
            sgd,
            "capture 経路で成功した（通常の SGD 部品は呼ばれない）"
        );
        let grads = read_train_chain_grads(&store, &tape).unwrap().unwrap();
        assert_eq!(grads.len(), store.layout.len());
    }

    #[test]
    fn unsupported_before_write_with_momentum_leaves_no_velocity_behind() {
        for fault in [Fault::ForwardUnsupported, Fault::FirstDwUnsupported] {
            let (tape, mut store, _c) = setup(fault);
            let err = run(&tape, &mut store, &ACTS, &cfg(0.9)).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            assert!(store.velocity.is_none(), "新規 velocity は残さない");
            assert!(!store.sgd_used);
            // momentum なしへ切り替えて繰り返しても「途中変更」で拒否されず、
            // 毎回部品の Unsupported がそのまま返る（ストアは固着しない）。
            for _ in 0..2 {
                let err = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap_err();
                assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
                assert!(store.velocity.is_none());
            }
            store.check_not_poisoned().unwrap();
        }
    }

    #[test]
    fn wait_device_capture_conflict_does_not_poison_the_store() {
        let (tape, store, _c) = setup(Fault::SyncCaptureBusy);
        let err = store.wait_device(&tape).unwrap_err();
        assert!(
            matches!(err, BackendError::DeviceContextCaptureInProgress { .. }),
            "{err:?}"
        );
        store.check_not_poisoned().unwrap();
        // 衝突解消後の再試行は poison されずに到達する（失敗トークンも未設定）。
        let err2 = store.wait_device(&tape).unwrap_err();
        assert!(matches!(
            err2,
            BackendError::DeviceContextCaptureInProgress { .. }
        ));
        store.check_not_poisoned().unwrap();
    }

    #[test]
    fn transient_capture_conflict_before_write_does_not_poison_the_store() {
        for fault in [Fault::ForwardCaptureBusy, Fault::FirstDwCaptureBusy] {
            let (tape, mut store, c) = setup(fault);
            let err = run(&tape, &mut store, &ACTS, &cfg(0.9)).unwrap_err();
            assert!(
                matches!(err, BackendError::DeviceContextCaptureInProgress { .. }),
                "{err:?}"
            );
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
            assert!(!store.sgd_used);
            assert!(store.velocity.is_none(), "新規 velocity は残さない");
            assert_eq!(count(&c.sgd), 0);
            // 衝突が解消した後の step は成功する（同じストアを使い続けられる）。
            let loss = run(&tape, &mut store, &ACTS, &cfg(0.9)).unwrap();
            assert_eq!(store.step_count, 1);
            assert!(store.sgd_used);
            assert_eq!(count(&c.sgd), 1);
            store.read_train_step_loss(&tape, &loss).unwrap();
        }
    }

    #[test]
    fn failure_paths_keep_in_flight_buffers_alive_in_the_store() {
        // 成功経路と同様、Err でも encode 済みの中間バッファを drop せず store が保持する。
        for fault in [
            Fault::FirstDwUnsupported,
            Fault::FirstDwCaptureBusy,
            Fault::LhsUnsupported,
            Fault::SgdFails,
        ] {
            let (tape, mut store, _c) = setup(fault);
            assert!(run(&tape, &mut store, &ACTS, &cfg(0.0)).is_err());
            assert!(
                !store.train_chain_hold.is_empty(),
                "Err 経路でも中間バッファを train_chain_hold へ退避するはず"
            );
        }
    }

    #[test]
    fn failure_after_a_gradient_write_poisons_the_store() {
        for fault in [Fault::LhsUnsupported, Fault::SgdFails, Fault::BiasNotFilled] {
            let (tape, mut store, _c) = setup(fault);
            assert!(run(&tape, &mut store, &ACTS, &cfg(0.0)).is_err());
            assert!(
                matches!(store.check_not_poisoned(), Err(BackendError::StorePoisoned)),
                "書き込み後の失敗は poison するはず"
            );
            assert_eq!(store.step_count, 0);
        }
    }

    #[test]
    fn invalid_configurations_are_rejected_before_encode_and_keep_the_store_usable() {
        let (tape, mut store, c) = setup(Fault::None);
        // 中間層に活性化が無い（`None`）は Unsupported（末尾活性化は #4373 で許可）。
        for bad in [
            [Activation::Relu, Activation::None, Activation::None],
            [Activation::None, Activation::Relu, Activation::None],
        ] {
            let err = run(&tape, &mut store, &bad, &cfg(0.0)).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        }
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, D_OUT])).unwrap();
        // y の形状不一致。
        let y_bad = store
            .upload_resident_input(&tape, &t(&[M, D_OUT + 1]))
            .unwrap();
        let err = run_with(&tape, &mut store, &x, &y_bad, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)), "{err:?}");
        // x の列数不一致。
        let x_bad = store
            .upload_resident_input(&tape, &t(&[M, D_IN + 1]))
            .unwrap();
        let err = run_with(&tape, &mut store, &x_bad, &y, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)), "{err:?}");
        // 空バッチ。
        let x0 = store.upload_resident_input(&tape, &t(&[0, D_IN])).unwrap();
        let y0 = store.upload_resident_input(&tape, &t(&[0, D_OUT])).unwrap();
        let err = run_with(&tape, &mut store, &x0, &y0, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        // 別 store のハンドル。
        let (tape2, store2, _c2) = setup(Fault::None);
        let foreign = store2
            .upload_resident_input(&tape2, &t(&[M, D_IN]))
            .unwrap();
        let err = run_with(&tape, &mut store, &foreign, &y, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
        // 層がパラメータを覆わない（先頭 2 層だけ。最終層が ReLU でも先に拒否される）。
        assert!(run(&tape, &mut store, &ACTS[..2], &cfg(0.0)).is_err());
        // どれも encode には進まず、store は使い続けられる。
        assert_eq!(count(&c.forward), 0);
        store.check_not_poisoned().unwrap();
        run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(store.step_count, 1);
    }

    #[test]
    fn pending_forward_blocks_the_chain() {
        let (tape, mut store, _c) = setup(Fault::None);
        let _leaves = store.register_resident_params(&tape).unwrap();
        let err = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap_err();
        assert!(
            matches!(err, BackendError::PendingForwardUnconsumed),
            "{err:?}"
        );
    }

    /// 3 層（forward 3・MSE 1・dPred 1・d_input 2・mask 2）の `_into` 部品の合計回数。
    const INTO_PARTS_PER_STEP: usize = 3 + 1 + 1 + 2 + 2;

    #[test]
    fn into_supported_backend_allocates_nothing_in_steady_state() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, D_OUT])).unwrap();
        // 初回 step: 確保版で作り、能力判定のため `_into` を 1 回ずつ試す。
        let l1 = run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.9)).unwrap();
        assert_eq!(count(&c.forward), 3);
        // 能力判定は部品ごとに 1 回（MSE チェーンが使う 5 部品。CE の 2 部品は #4363 で別番号）。
        assert_eq!(count(&c.into_ok), 5);
        let (fwd, mse, bwd, lhs, mask) = (
            count(&c.forward),
            count(&c.mse),
            count(&c.mse_bwd),
            count(&c.lhs),
            count(&c.mask),
        );
        let (alloc, up, down) = (count(&c.alloc), count(&c.upload), count(&c.download));
        let into_before = count(&c.into_ok);
        // 2・3 step 目（定常状態）: 確保版の部品呼び出し 0・alloc_zeroed 0・upload／download 0。
        for _ in 0..2 {
            run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.9)).unwrap();
        }
        assert_eq!(count(&c.forward), fwd);
        assert_eq!(count(&c.mse), mse);
        assert_eq!(count(&c.mse_bwd), bwd);
        assert_eq!(count(&c.lhs), lhs);
        assert_eq!(count(&c.mask), mask);
        assert_eq!(count(&c.alloc), alloc);
        assert_eq!(count(&c.upload), up);
        assert_eq!(count(&c.download), down);
        assert_eq!(count(&c.into_ok), into_before + 2 * INTO_PARTS_PER_STEP);
        // dW・SGD は従来どおり step ごとに 1 セット。L1 の d_input は計算しない（#3245）。
        assert_eq!(count(&c.dw), 9);
        assert_eq!(count(&c.sgd), 3);
        // 古いハンドルは世代検査が拒否し、最新は読める。
        assert!(store.read_train_step_loss(&tape, &l1).is_err());
        let l4 = run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.9)).unwrap();
        assert_eq!(store.read_train_step_loss(&tape, &l4).unwrap(), 0.5);
    }

    #[test]
    fn into_unsupported_backend_falls_back_per_part_without_surfacing_unsupported() {
        let (tape, mut store, c) = setup_with(Fault::None, false, false);
        for _ in 0..3 {
            run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        }
        // 毎 step 確保版の部品を使う（結果は従来と同じ）。`_into` は初回の能力判定で 1 回ずつ
        // 試されて以後ラッチされる（5 部品）。
        assert_eq!(count(&c.forward), 9);
        assert_eq!(count(&c.mse), 3);
        assert_eq!(count(&c.lhs), 6);
        assert_eq!(count(&c.mask), 6);
        assert_eq!(count(&c.into_calls), 5);
        assert_eq!(count(&c.into_ok), 0);
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 3);
    }

    #[test]
    fn changed_batch_or_width_rebuilds_the_scratch() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        let into_before = count(&c.into_ok);
        let fwd_before = count(&c.forward);
        // バッチ行数が変わる → 鍵不一致で再利用せず確保版で作り直す（以後はまた再利用）。
        let x2 = store
            .upload_resident_input(&tape, &t(&[M + 2, D_IN]))
            .unwrap();
        let y2 = store
            .upload_resident_input(&tape, &t(&[M + 2, D_OUT]))
            .unwrap();
        run_with(&tape, &mut store, &x2, &y2, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.forward), fwd_before + 3);
        // 能力は確定済み（probed）のため再判定の `_into` は呼ばれない。loss（shape `[]`）だけは
        // 鍵に依らず再利用される。
        assert_eq!(count(&c.into_ok), into_before + 1);
        run_with(&tape, &mut store, &x2, &y2, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.forward), fwd_before + 3);
        assert_eq!(count(&c.into_ok), into_before + 1 + INTO_PARTS_PER_STEP);
    }

    /// m 行の入力・教師でチェーンを 1 step 積み、その区間の drop 数を返す（#4457）。
    fn step_rows(tape: &Tape, store: &mut DeviceParamStore, m: usize) -> (TrainStepLoss, usize) {
        let x = store.upload_resident_input(tape, &t(&[m, D_IN])).unwrap();
        let y = store.upload_resident_input(tape, &t(&[m, D_OUT])).unwrap();
        // 入力の確保は区間外。区間は `run_with`（スナップショット含む）だけ。
        let (r, d) = drops_in(|| run_with(tape, store, &x, &y, &ACTS, &cfg(0.0)));
        (r.unwrap(), d)
    }

    #[test]
    fn fractional_batch_alternation_neither_allocates_nor_releases_after_warmup() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        // 対照: 同じ鍵の 2 step 目も 0（計測が空振りしていない確認は下の退避側テストで行う）。
        let rows = [4usize, 4, 3, 4, 4, 3, 4];
        let mut fwd_after_warm = None;
        for (i, m) in rows.iter().enumerate() {
            let (_l, d) = step_rows(&tape, &mut store, *m);
            assert_eq!(d, 0, "step {i} (m={m}) で解放が起きた");
            // 両方の鍵が一巡した後（step 2 まで）は確保版が増えない。
            if i == 2 {
                fwd_after_warm = Some(count(&c.forward));
            }
        }
        assert_eq!(count(&c.forward), fwd_after_warm.unwrap());
        assert!(store.train_chain_retired.is_empty());
        assert!(store.train_chain_bufs_alt.is_some());
    }

    #[test]
    fn third_key_retires_until_a_sync_and_releases_after_it() {
        let (tape, mut store, _c) = setup_with(Fault::None, true, false);
        for m in [4usize, 3, 5] {
            let (_l, d) = step_rows(&tape, &mut store, m);
            assert_eq!(d, 0);
        }
        assert_eq!(store.train_chain_retired.len(), 1);
        // 同期なしの同じ鍵は退避組に触れない。
        let (loss, d) = step_rows(&tape, &mut store, 5);
        assert_eq!(d, 0);
        assert_eq!(store.train_chain_retired.len(), 1);
        // 同期（loss の download）後の次の step で退避組が解放される。
        store.read_train_step_loss(&tape, &loss).unwrap();
        let (_l, d) = step_rows(&tape, &mut store, 5);
        assert!(d > 0, "同期後の step で退避組が解放される");
        assert!(store.train_chain_retired.is_empty());
        // wait_device でも同じ。
        for m in [6usize, 7] {
            step_rows(&tape, &mut store, m);
        }
        assert_eq!(store.train_chain_retired.len(), 2);
        store.wait_device(&tape).unwrap();
        let (_l, d) = step_rows(&tape, &mut store, 7);
        assert!(d > 0);
        assert!(store.train_chain_retired.is_empty());
    }

    #[test]
    fn captured_steady_state_releases_retired_sets_after_a_sync() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        for m in [4usize, 3, 5] {
            step_rows(&tape, &mut store, m);
        }
        assert_eq!(store.train_chain_retired.len(), 1);
        // 同じ鍵（m=5）の定常状態で capture 再生に入る。同期前は退避組を保持する。
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        let sgd = count(&c.sgd);
        let (loss, _d) = step_rows(&tape, &mut store, 5);
        assert_eq!(count(&c.sgd), sgd, "capture 経路で完結している");
        assert_eq!(store.train_chain_retired.len(), 1);
        // 同期後の capture step 入口で、take_train_chain_bufs_for を通らずに解放される。
        store.read_train_step_loss(&tape, &loss).unwrap();
        step_rows(&tape, &mut store, 5);
        assert_eq!(count(&c.sgd), sgd, "capture 経路で完結している");
        assert!(store.train_chain_retired.is_empty());
        // wait_device でも同じ。
        c.cap_mode.store(CAP_NONE, Ordering::SeqCst);
        for m in [6usize, 7] {
            step_rows(&tape, &mut store, m);
        }
        assert_eq!(store.train_chain_retired.len(), 2);
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        step_rows(&tape, &mut store, 7);
        store.wait_device(&tape).unwrap();
        step_rows(&tape, &mut store, 7);
        assert!(store.train_chain_retired.is_empty());
    }

    #[test]
    fn retired_sets_are_bounded_without_sync() {
        let (tape, mut store, _c) = setup_with(Fault::None, true, false);
        let mut released_steps = 0;
        for m in 2..=10usize {
            let (_l, d) = step_rows(&tape, &mut store, m);
            assert!(store.train_chain_retired.len() <= TRAIN_CHAIN_RETIRED_MAX_SETS);
            if d > 0 {
                released_steps += 1;
            }
        }
        // 上限を超えた step だけが最古の組を解放する（残余ケースの固定）。
        assert!(released_steps > 0);
        assert_eq!(
            store.train_chain_retired.len(),
            TRAIN_CHAIN_RETIRED_MAX_SETS
        );
    }

    #[test]
    fn alt_slot_survives_repeated_key_changes() {
        let (tape, mut store, _c) = setup_with(Fault::None, true, false);
        step_rows(&tape, &mut store, 4);
        step_rows(&tape, &mut store, 3);
        assert!(store.train_chain_bufs_alt.is_some());
        // 失敗 step の mock は新ストアでしか作れないため、代替スロットが失敗に影響されない点は
        // 成功経路の入れ替え後も alt が 1 組だけ残ることで確認する。
        step_rows(&tape, &mut store, 4);
        assert!(store.train_chain_bufs_alt.is_some());
        assert!(store.train_chain_bufs.is_some());
        assert!(store.train_chain_retired.is_empty());
    }

    #[test]
    fn stale_scratch_is_dropped_and_reallocated() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        // 世代切れを返す設定へ差し替える代わりに、新しい mock で 2 step 目から stale を返す。
        let (tape2, mut store2, c2) = setup_with(Fault::None, true, true);
        run(&tape2, &mut store2, &ACTS, &cfg(0.0)).unwrap();
        run(&tape2, &mut store2, &ACTS, &cfg(0.0)).unwrap();
        // 初回は能力判定の `_into` が世代切れ（確定せず）、2 step 目も再利用に失敗して確保版へ進む。
        assert_eq!(count(&c2.forward), 6);
        assert_eq!(count(&c2.mse), 2);
        assert_eq!(count(&c2.into_ok), 0);
        store2.check_not_poisoned().unwrap();
        assert_eq!(store2.step_count, 2);
        // 対照: 世代切れでない mock は 2 step 目で確保版を呼ばない。
        run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.forward), 3);
    }

    #[test]
    fn failed_step_buffers_are_held_and_not_reused() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        assert!(store.train_chain_bufs.is_some());
        // 2 step 目を最初の dW 後の失敗にする（Rec の fault は固定のため新ストアで検証）。
        let (tape2, mut store2, _c2) = setup_with(Fault::LhsUnsupported, true, false);
        assert!(run(&tape2, &mut store2, &ACTS, &cfg(0.0)).is_err());
        assert!(
            store2.train_chain_bufs.is_none(),
            "失敗 step のバッファは再利用しない"
        );
        assert!(!store2.train_chain_hold.is_empty());
        let _ = c;
    }

    // ---- イシュー #3254: facade 公開入口のための内部入口 ----

    /// 事前検証は store を変えない（pending・世代・step_count・params・確保・encode なし）。
    #[test]
    fn validate_does_not_touch_store_or_encode() {
        let (tape, store, c) = setup(Fault::None);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, D_OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = ACTS
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        let gen_before = store.train_chain_generation;
        store
            .validate_train_step_device_chain(&tape, &x, &y, &steps, &cfg(0.9))
            .unwrap();
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        assert!(store.velocity.is_none());
        assert_eq!(store.train_chain_generation, gen_before);
        assert_eq!(count(&c.forward) + count(&c.sgd) + count(&c.dw), 0);
        // 範囲外（中間層 None）は encode 前に Unsupported。
        let bad: Vec<ChainStep<'_, '_>> = [Activation::Relu, Activation::None, Activation::Relu]
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        let r = store.validate_train_step_device_chain(&tape, &x, &y, &bad, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_eq!(count(&c.forward), 0);
    }

    /// フォールバックの loss は同期なしで読め、世代が進むと古いデバイスハンドルは拒否される。
    #[test]
    fn host_loss_handle_reads_without_download_and_invalidates_older_handles() {
        let (tape, mut store, c) = setup(Fault::None);
        let dev = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        let host = store.record_host_train_step_loss(&tape, 1.25).unwrap();
        let before = count(&c.download);
        assert_eq!(store.read_train_step_loss(&tape, &host).unwrap(), 1.25);
        assert_eq!(count(&c.download), before, "host loss は download しない");
        let r = store.read_train_step_loss(&tape, &dev);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    }

    /// チェーンが成功すると古い host ハンドルは拒否され、新しいデバイスハンドルが読める。
    #[test]
    fn chain_after_host_loss_invalidates_host_handle() {
        let (tape, mut store, _c) = setup(Fault::None);
        let host = store.record_host_train_step_loss(&tape, 9.0).unwrap();
        let dev = run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        let r = store.read_train_step_loss(&tape, &host);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        assert_eq!(store.read_train_step_loss(&tape, &dev).unwrap(), 0.5);
    }

    #[test]
    fn download_resident_input_checks_store_and_returns_host_copy() {
        let (tape, store, _c) = setup(Fault::None);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let host = store.download_resident_input(&tape, &x).unwrap();
        assert_eq!(host.shape(), &[M, D_IN]);
        let (tape2, store2, _c2) = setup(Fault::None);
        let other = store2
            .upload_resident_input(&tape2, &t(&[M, D_IN]))
            .unwrap();
        let r = store.download_resident_input(&tape, &other);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    }

    #[test]
    fn wait_device_syncs_without_download_and_rejects_poisoned_store() {
        let (tape, store, c) = setup(Fault::None);
        let before = count(&c.download);
        store.wait_device(&tape).unwrap();
        assert_eq!(count(&c.sync), 1);
        assert_eq!(count(&c.download), before, "D2H なし");
        store.poisoned.store(true, Ordering::SeqCst);
        let r = store.wait_device(&tape);
        assert!(matches!(r, Err(BackendError::StorePoisoned)), "{r:?}");
        assert_eq!(count(&c.sync), 1, "poison 済みは待たずに拒否");
    }

    #[test]
    fn wait_device_rejects_set_failure_token_and_poisons() {
        let (tape, store, _c) = setup(Fault::None);
        store
            .failure_token
            .set(BackendError::KernelLaunchFailed("mock".into()));
        let r = store.wait_device(&tape);
        assert!(matches!(r, Err(BackendError::StorePoisoned)), "{r:?}");
        assert!(store.poisoned.load(Ordering::SeqCst));
    }

    /// `Unsupported` は状態を変えない（poison しない）。実行時エラーは poison する。
    #[test]
    fn wait_device_unsupported_keeps_store_usable_and_runtime_error_poisons() {
        let (tape, store, _c) = setup(Fault::SyncUnsupported);
        let r = store.wait_device(&tape);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert!(!store.poisoned.load(Ordering::SeqCst));
        let (tape, store, _c) = setup(Fault::SyncFails);
        assert!(store.wait_device(&tape).is_err());
        assert!(store.poisoned.load(Ordering::SeqCst));
    }

    /// 待機・再試行つきの公開入口（`train_step_device_chain`）で 1 step 実行する。
    fn run_retrying(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = ACTS
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        store.train_step_device_chain(tape, x, y, &steps, &cfg(0.0))
    }

    fn io(tape: &Tape, store: &DeviceParamStore) -> (ResidentInput, ResidentInput) {
        (
            store.upload_resident_input(tape, &t(&[M, D_IN])).unwrap(),
            store.upload_resident_input(tape, &t(&[M, D_OUT])).unwrap(),
        )
    }

    /// 既定（`Ok(None)`）では capture 経路を 2 step 目以降だけ試し、結果は従来と同じ（R1・D3）。
    #[test]
    fn default_none_tries_capture_from_the_second_step_and_keeps_every_part_count() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        for step in 1..=3usize {
            run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
            // 1 step 目はウォームアップ（試さない）。2 step 目以降は 1 回ずつ試す。
            assert_eq!(count(&c.cap_calls), step - 1);
            // `Ok(None)` なら部品・SGD は従来どおり step ごとに全部積む。
            assert_eq!(count(&c.sgd), step);
            assert_eq!(store.step_count as usize, step);
        }
    }

    /// `into` 未対応のバックエンド（Metal・CPU 相当）では capture 経路を呼ばない。
    #[test]
    fn capture_is_not_tried_without_into_support() {
        let (tape, mut store, c) = setup_with(Fault::None, false, false);
        let (x, y) = io(&tape, &store);
        for _ in 0..3 {
            run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        }
        assert_eq!(count(&c.cap_calls), 0);
    }

    /// `Replayed` なら部品も SGD も積まず、状態・世代・loss 読み出しは成功 step と同じ。
    /// 渡す永続バッファは step をまたいで同じアドレス。
    #[test]
    fn replayed_step_skips_parts_and_sgd_and_updates_state() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        let (fwd, sgd, gen_before) = (
            count(&c.forward),
            count(&c.sgd),
            store.train_chain_generation,
        );
        let mut losses = Vec::new();
        for _ in 0..2 {
            let downloads = count(&c.download);
            let allocs = count(&c.alloc);
            let loss = run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
            // 区間内の確保・download は 0。
            assert_eq!(count(&c.alloc), allocs);
            assert_eq!(count(&c.download), downloads);
            losses.push(loss);
        }
        assert_eq!(count(&c.forward), fwd);
        assert_eq!(count(&c.sgd), sgd);
        assert_eq!(store.step_count, 3);
        assert!(store.sgd_used);
        assert!(store.train_chain_generation > gen_before);
        // 古いハンドルは拒否され、最新は download 1 回で読める。
        assert!(store.read_train_step_loss(&tape, &losses[0]).is_err());
        let downloads = count(&c.download);
        assert_eq!(store.read_train_step_loss(&tape, &losses[1]).unwrap(), 0.5);
        assert_eq!(count(&c.download), downloads + 1);
        let ptrs = c.cap_ptrs.lock().unwrap();
        assert_eq!(ptrs.len(), 2);
        assert_eq!(
            ptrs[0], ptrs[1],
            "永続バッファは step をまたいで同じアドレス"
        );
        // 全バッファが store の failure_token を受ける。
        let expected = &store.failure_token as *const DispatchFailureCell as usize;
        assert!(c.tokens.lock().unwrap().contains(&expected));
    }

    /// バッチ形状が変わった直後は鍵が合わないので capture 経路を呼ばない。
    #[test]
    fn changed_batch_does_not_try_capture() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        let x2 = store
            .upload_resident_input(&tape, &t(&[M + 2, D_IN]))
            .unwrap();
        let y2 = store
            .upload_resident_input(&tape, &t(&[M + 2, D_OUT]))
            .unwrap();
        run_with(&tape, &mut store, &x2, &y2, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.cap_calls), 0);
        // 同じ形状が続けば次の step から試す。
        run_with(&tape, &mut store, &x2, &y2, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.cap_calls), 1);
    }

    /// 一過性の capture 衝突は poison せず、待って再試行して成功する（R6・D6）。
    #[test]
    fn capture_conflict_is_retried_without_poisoning() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_retrying(&tape, &mut store, &x, &y).unwrap();
        c.cap_mode.store(CAP_BUSY_ONCE, Ordering::SeqCst);
        run_retrying(&tape, &mut store, &x, &y).unwrap();
        assert_eq!(count(&c.cap_calls), 2, "衝突 1 回 + 再試行 1 回");
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 2);
    }

    /// 衝突が続けば待ち上限でエラーを返すが、poison せず状態も変えない。解消後は続けられる。
    #[test]
    fn persistent_capture_conflict_returns_error_without_poison_or_state_change() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_retrying(&tape, &mut store, &x, &y).unwrap();
        c.cap_mode.store(CAP_BUSY_ALWAYS, Ordering::SeqCst);
        let err = run_retrying(&tape, &mut store, &x, &y).unwrap_err();
        assert!(
            matches!(err, BackendError::DeviceContextCaptureInProgress { .. }),
            "{err:?}"
        );
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 1);
        c.cap_mode.store(CAP_NONE, Ordering::SeqCst);
        run_retrying(&tape, &mut store, &x, &y).unwrap();
        assert_eq!(store.step_count, 2);
    }

    /// 排他スコープは 1 step に 1 回だけ、capture 試行の後・SGD の前から関数を抜けるまで保持し、
    /// 成功でも各エラー分岐でも解放される（イシュー #3596）。
    #[test]
    fn chain_scope_is_held_once_across_encode_and_sgd_and_released_on_every_path() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.scope_opens), 1);
        assert_eq!(count(&c.scope_live), 0);
        assert_eq!(*c.live_at_sgd.lock().unwrap(), vec![1]);
        // 2 step 目は capture 試行（スコープの外）→ 不適用なので通常チェーン（スコープ内）。
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.scope_opens), 2);
        assert_eq!(count(&c.scope_live), 0);
        assert!(c.live_at_cap.lock().unwrap().iter().all(|&n| n == 0));
        for fault in [
            Fault::ForwardUnsupported,
            Fault::LhsUnsupported,
            Fault::SgdFails,
        ] {
            let (tape, mut store, c) = setup_with(fault, true, false);
            let (x, y) = io(&tape, &store);
            let _ = run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0));
            assert_eq!(
                count(&c.scope_live),
                0,
                "エラー分岐でもスコープは解放される"
            );
        }
    }

    /// capture が成功した step（`Replayed`）ではスコープを取らない。
    #[test]
    fn replayed_step_does_not_open_a_chain_scope() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        let opens = count(&c.scope_opens);
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.scope_opens), opens);
    }

    /// スコープ取得が capture 衝突を返しても（書き込み前）store は poison されず、新規確保した
    /// velocity は戻り、再試行で成功する。
    #[test]
    fn scope_acquisition_conflict_does_not_poison_and_is_retried() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        c.scope_mode.store(SCOPE_BUSY_ONCE, Ordering::SeqCst);
        let err = run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.9)).unwrap_err();
        assert!(matches!(
            err,
            BackendError::DeviceContextCaptureInProgress { .. }
        ));
        store.check_not_poisoned().unwrap();
        assert!(store.velocity.is_none(), "新規確保した velocity は戻る");
        assert_eq!(count(&c.forward), 0, "書き込み前に拒否される");
        run_retrying(&tape, &mut store, &x, &y).unwrap();
        assert_eq!(store.step_count, 1);
        assert_eq!(count(&c.scope_live), 0);
    }

    /// スコープ取得の実行時エラー（poison 済み等）は従来どおり store を poison する。
    #[test]
    fn scope_acquisition_hard_failure_poisons_the_store() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        c.scope_mode.store(SCOPE_FAILS, Ordering::SeqCst);
        assert!(run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).is_err());
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
    }

    /// capture 経路の実行時エラーは書き込み後の可能性があるため store を poison する。
    #[test]
    fn capture_runtime_failure_poisons_the_store() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_retrying(&tape, &mut store, &x, &y).unwrap();
        c.cap_mode.store(CAP_FAILS, Ordering::SeqCst);
        assert!(run_retrying(&tape, &mut store, &x, &y).is_err());
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
    }

    /// capture 経路の後でも、失敗トークンがセット済みなら読み出し時に poison になる（A08）。
    #[test]
    fn token_set_after_a_replayed_step_poisons_the_store_on_read() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_retrying(&tape, &mut store, &x, &y).unwrap();
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        let loss = run_retrying(&tape, &mut store, &x, &y).unwrap();
        store
            .failure_token
            .set(BackendError::KernelLaunchFailed("late".into()));
        let err = store.read_train_step_loss(&tape, &loss).unwrap_err();
        assert!(matches!(err, BackendError::StorePoisoned), "{err:?}");
    }

    // ---- イシュー #4368: Adam／AdamW の更新段 ----

    fn adam_cfg(lr: f32, weight_decay: f32) -> ResidentChainOptimizer {
        ResidentChainOptimizer::Adam(AdamConfig {
            lr,
            weight_decay,
            ..AdamConfig::default()
        })
    }

    fn adamw_cfg(lr: f32, weight_decay: f32) -> ResidentChainOptimizer {
        ResidentChainOptimizer::AdamW(AdamWConfig {
            lr,
            weight_decay,
            ..AdamWConfig::default()
        })
    }

    /// 内部入口（optimizer 選択入口）相当の実行モード（MSE・`optimizer_entry == true`）。
    fn entry_mode(opt: &ResidentChainOptimizer) -> ChainMode<'_> {
        ChainMode {
            optimizer: opt,
            loss_kind: ChainLoss::Mse,
            optimizer_entry: true,
        }
    }

    /// 1 回の encode（待機・再試行なし）。
    fn run_opt(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        opt: &ResidentChainOptimizer,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = ACTS
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        store.train_step_device_chain_once(tape, x, y, &steps, entry_mode(opt), true)
    }

    /// 待機・再試行つきの本体（`train_step_device_chain_with`）で 1 step 実行する。
    fn run_opt_retrying(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        opt: &ResidentChainOptimizer,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = ACTS
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        store.train_step_device_chain_with(tape, x, y, &steps, entry_mode(opt), true)
    }

    #[test]
    fn adam_chain_issues_one_adam_part_without_sgd_capture_or_transfers() {
        for opt in [adam_cfg(1e-2, 0.0), adamw_cfg(1e-2, 1e-2)] {
            let (tape, mut store, c) = setup_with(Fault::None, true, false);
            // capture が有効でも Adam 系は試さない（plan が SGD 専用）。
            c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
            let (x, y) = io(&tape, &store);
            let downloads = count(&c.download);
            let uploads = count(&c.upload);
            for step in 1..=3usize {
                run_opt(&tape, &mut store, &x, &y, &opt).unwrap();
                assert_eq!(count(&c.adam), step);
            }
            assert_eq!(count(&c.sgd), 0);
            assert_eq!(count(&c.cap_calls), 0, "Adam 系は capture を試さない");
            assert_eq!(count(&c.download), downloads, "チェーン区間の D2H は 0");
            assert_eq!(count(&c.upload), uploads, "チェーン区間の H2D は 0");
            assert_eq!(count(&c.sync), 0);
            // forward・dW 等の部品は SGD と同じ（`_into` 対応の backend では `_into` 版が呼ばれる）。
            assert!(count(&c.into_ok) > 0);
            // Adam 呼び出し時にチェーンのスコープを 1 つ保持している。
            assert_eq!(*c.live_at_adam.lock().unwrap(), vec![1, 1, 1]);
            // 失敗トークンは Adam 部品へも渡る。
            let expected = &store.failure_token as *const DispatchFailureCell as usize;
            assert!(c.tokens.lock().unwrap().iter().all(|&a| a == expected));
            assert_eq!(store.step_count, 3);
            assert!(!store.sgd_used, "Adam 系は sgd_used を立てない");
            assert!(store.velocity.is_none());
            assert!(store.adam_m.is_some() && store.adam_v.is_some());
            assert!(store.adam_state.is_some());
            store.check_not_poisoned().unwrap();
        }
    }

    /// epoch ごとに lr を変えると、更新に渡る値は各呼び出しの lr から独立に計算した値と
    /// bit 一致する（チェーンは lr を保持せず、epoch 途中の外部更新も混ざらない）。
    #[test]
    fn adam_chain_passes_the_lr_of_each_call_to_the_update() {
        let (tape, mut store, c) = setup(Fault::None);
        let (x, y) = io(&tape, &store);
        // 2 epoch × 2 step。epoch 開始時の lr を epoch 内の全 step に使う。
        let lrs = [1e-2f32, 1e-2, 1e-3, 1e-3];
        let wd = 1e-2f32;
        for &lr in &lrs {
            run_opt(&tape, &mut store, &x, &y, &adamw_cfg(lr, wd)).unwrap();
        }
        let cfgs = c.adam_cfgs.lock().unwrap();
        let (b1, b2) = (0.9f32, 0.999f32);
        let (mut p1, mut p2) = (1.0f64, 1.0f64);
        for (i, (got, &lr)) in cfgs.iter().zip(&lrs).enumerate() {
            p1 *= b1 as f64;
            p2 *= b2 as f64;
            let step_size = (lr as f64 / (1.0 - p1)) as f32;
            let bc2_sqrt = (1.0 - p2).sqrt() as f32;
            assert_eq!(got.step_size.to_bits(), step_size.to_bits(), "step {i}");
            assert_eq!(got.decay_factor.to_bits(), (1.0 - lr * wd).to_bits());
            assert_eq!(got.bias_correction2_sqrt.to_bits(), bc2_sqrt.to_bits());
            assert_eq!(got.kind, AdamStepKind::Decoupled);
        }
        // epoch 末に計算した次回 lr は次 epoch の最初の step から効く（呼び出しごとの値が全て）。
        assert_ne!(cfgs[1].step_size.to_bits(), cfgs[2].step_size.to_bits());
    }

    #[test]
    fn adam_chain_rejects_invalid_or_conflicting_settings_before_any_part() {
        // 不正なハイパーパラメータ。
        for opt in [
            adam_cfg(-1.0, 0.0),
            adam_cfg(f32::NAN, 0.0),
            adam_cfg(1e-2, -1.0),
            ResidentChainOptimizer::Adam(AdamConfig {
                beta1: 1.0,
                ..AdamConfig::default()
            }),
            ResidentChainOptimizer::AdamW(AdamWConfig {
                beta2: -0.1,
                ..AdamWConfig::default()
            }),
            ResidentChainOptimizer::Adam(AdamConfig {
                eps: 0.0,
                ..AdamConfig::default()
            }),
        ] {
            let (tape, mut store, c) = setup(Fault::None);
            let (x, y) = io(&tape, &store);
            let err = run_opt(&tape, &mut store, &x, &y, &opt).unwrap_err();
            assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
            assert_eq!(count(&c.forward), 0);
            assert_eq!(count(&c.adam), 0);
            assert_eq!(store.step_count, 0);
            assert!(store.adam_state.is_none() && store.adam_m.is_none());
            store.check_not_poisoned().unwrap();
        }
        // SGD 使用後・kind／beta の途中変更・RmsProp 等の履歴は拒否。lr だけの変更は成功。
        let (tape, mut store, c) = setup(Fault::None);
        let (x, y) = io(&tape, &store);
        run_with(&tape, &mut store, &x, &y, &ACTS, &cfg(0.0)).unwrap();
        let err = run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
        assert_eq!(count(&c.adam), 0);

        let (tape, mut store, c) = setup(Fault::None);
        let (x, y) = io(&tape, &store);
        run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap();
        let forwards = count(&c.forward);
        for bad in [
            adamw_cfg(1e-2, 0.0),
            ResidentChainOptimizer::Adam(AdamConfig {
                beta1: 0.8,
                ..AdamConfig::default()
            }),
        ] {
            let err = run_opt(&tape, &mut store, &x, &y, &bad).unwrap_err();
            assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
            assert_eq!(count(&c.forward), forwards, "部品を呼ばない");
            assert_eq!(store.step_count, 1);
        }
        run_opt(&tape, &mut store, &x, &y, &adam_cfg(5e-3, 0.0)).unwrap();
        assert_eq!(store.step_count, 2);

        // validate は副作用なしで同じ検査を通す。
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = ACTS
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        let adam_before = count(&c.adam);
        assert!(
            store
                .validate_train_step_device_chain_with(
                    &tape,
                    &x,
                    &y,
                    &steps,
                    entry_mode(&adamw_cfg(1e-2, 0.0)),
                    true,
                )
                .is_err()
        );
        store
            .validate_train_step_device_chain_with(
                &tape,
                &x,
                &y,
                &steps,
                entry_mode(&adam_cfg(1e-3, 0.0)),
                true,
            )
            .unwrap();
        assert_eq!(count(&c.adam), adam_before);
        assert_eq!(store.step_count, 2);
    }

    #[test]
    fn adam_unsupported_does_not_poison_or_advance_the_adam_state() {
        let (tape, mut store, c) = setup(Fault::AdamUnsupported);
        let (x, y) = io(&tape, &store);
        let err = run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap_err();
        // 勾配の書き込み後の失敗は、書き込み前の `Unsupported`（Tape 経路へのフォールバック条件）と
        // 区別できる別の型で返す。
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        store.check_not_poisoned().unwrap();
        assert!(store.adam_state.is_none(), "beta_pow_t・t を進めない");
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        assert_eq!(count(&c.adam), 1);
        // encode 済みの中間バッファは GPU 処理の完了まで store が保持する。
        assert!(!store.train_chain_hold.is_empty());
    }

    #[test]
    fn adam_runtime_failure_poisons_the_store() {
        let (tape, mut store, _c) = setup(Fault::AdamFails);
        let (x, y) = io(&tape, &store);
        let err = run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(store.check_not_poisoned().is_err());
        assert!(store.adam_state.is_none());
        assert!(!store.train_chain_hold.is_empty());
    }

    /// capture 衝突は poison せず待機後に再試行され、`t` は成功した 1 回分だけ進む。
    #[test]
    fn adam_capture_conflict_is_retried_and_advances_t_once() {
        let (tape, mut store, c) = setup(Fault::AdamCaptureBusyOnce);
        let (x, y) = io(&tape, &store);
        // 最初から待機・再試行つきの入口を呼ぶ。1 回目の Adam 呼び出しは衝突し、capture の終了を
        // 待って step 全体をやり直す（Adam 呼び出しは 2 回・`t` は成功した 1 回分だけ進む）。
        let loss = run_opt_retrying(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap();
        store.check_not_poisoned().unwrap();
        assert_eq!(count(&c.adam), 2, "衝突 1 回 + 再試行 1 回");
        assert_eq!(store.step_count, 1);
        let cfgs = c.adam_cfgs.lock().unwrap();
        let expected = (1e-2f32 as f64 / (1.0 - 0.9f32 as f64)) as f32;
        assert_eq!(cfgs.last().unwrap().step_size.to_bits(), expected.to_bits());
        drop(cfgs);
        store.read_train_step_loss(&tape, &loss).unwrap();
    }

    /// 復元した `step_count` が `u64::MAX` の store は、書き込み前に型付きエラーで拒否する。
    #[test]
    fn step_count_at_u64_max_is_rejected_before_any_write() {
        let (tape, mut store, c) = setup(Fault::None);
        let (x, y) = io(&tape, &store);
        store.step_count = u64::MAX;
        let err = run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
        assert_eq!(count(&c.adam), 0);
        assert_eq!(store.step_count, u64::MAX);
        assert!(store.adam_state.is_none());
        store.check_not_poisoned().unwrap();
    }

    /// 既存の SGD 入口（`validate_train_step_device_chain`）は Adam 履歴つき store を従来どおり
    /// 受理し、新入口（optimizer 選択入口）だけが拒否する。
    #[test]
    fn legacy_sgd_entry_keeps_accepting_adam_history_but_new_entry_rejects() {
        let (tape, mut store, _c) = setup(Fault::None);
        let (x, y) = io(&tape, &store);
        run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = ACTS
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        store
            .validate_train_step_device_chain(&tape, &x, &y, &steps, &cfg(0.0))
            .unwrap();
        let strict = store.validate_train_step_device_chain_with(
            &tape,
            &x,
            &y,
            &steps,
            entry_mode(&ResidentChainOptimizer::Sgd(cfg(0.0))),
            true,
        );
        assert!(
            matches!(strict, Err(BackendError::InvalidArgument(_))),
            "{strict:?}"
        );
    }

    /// 勾配バッファ確保後の `m`／`v` 確保は 1 回だけ（再利用）で、SGD 経路は velocity を使わない。
    #[test]
    fn adam_chain_allocates_moments_once_and_leaves_sgd_state_untouched() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (x, y) = io(&tape, &store);
        run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap();
        let after_first = count(&c.alloc);
        run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap();
        assert_eq!(count(&c.alloc), after_first, "定常状態の確保は 0");
        assert!(store.velocity.is_none());
    }
    /// `import_adam_state` は 2 回の upload の最中に失敗トークンが立つと、確定の直前の再検査で
    /// `StorePoisoned` を返し、store（`adam_state`・`adam_m`・`adam_v`・`step_count`）を変えない。
    #[test]
    fn import_rechecks_the_failure_token_before_committing() {
        use crate::nn::optim::state_dict::{
            BETA1_POW_T_KEY, BETA2_POW_T_KEY, FORMAT_VERSION, NUM_SLOTS_KEY, STEP_COUNT_KEY,
            encode_f64_tensor, encode_u16x4_tensor, marker_key, slot_key,
        };
        use crate::optim::resident_train_chain::import_adam_state;
        let (tape, mut store, c) = setup(Fault::None);
        let mut st = std::collections::HashMap::new();
        st.insert(
            marker_key("adam"),
            Tensor::new(vec![FORMAT_VERSION], &[1]).unwrap(),
        );
        st.insert(STEP_COUNT_KEY.to_string(), encode_u16x4_tensor(1).unwrap());
        let n = store.layout.len();
        st.insert(
            NUM_SLOTS_KEY.to_string(),
            encode_u16x4_tensor(n as u64).unwrap(),
        );
        let hp = AdamConfig::default();
        st.insert(
            BETA1_POW_T_KEY.to_string(),
            encode_f64_tensor(hp.beta1 as f64).unwrap(),
        );
        st.insert(
            BETA2_POW_T_KEY.to_string(),
            encode_f64_tensor(hp.beta2 as f64).unwrap(),
        );
        for (i, l) in store.layout.iter().enumerate() {
            let zeros = Tensor::new(vec![0.0f32; l.numel], &l.shape).unwrap();
            st.insert(slot_key(i, "m"), zeros.clone());
            st.insert(slot_key(i, "v"), zeros);
        }
        let opt = ResidentChainOptimizer::Adam(hp);
        // upload の最中に失敗トークンが立つ。
        *c.upload_token.lock().unwrap() = Some(store.failure_token.clone());
        let err = import_adam_state(&mut store, &tape, &opt, &st).unwrap_err();
        assert!(
            matches!(
                err,
                crate::AutodiffError::Backend(BackendError::StorePoisoned)
            ),
            "{err:?}"
        );
        assert!(store.adam_state.is_none());
        assert!(store.adam_m.is_none() && store.adam_v.is_none());
        assert_eq!(store.step_count, 0);
    }

    /// 書き出しは download 後に失敗トークンを再検査し、セット済みなら poison して `StorePoisoned`
    /// （A08）。未 step は `Ok(None)`、poison 済みは先に拒否する。
    #[test]
    fn export_adam_state_rechecks_the_failure_token_after_download() {
        use crate::optim::resident_train_chain::export_adam_state;
        let (tape, mut store, c) = setup(Fault::None);
        assert!(export_adam_state(&store, &tape).unwrap().is_none());
        let (x, y) = io(&tape, &store);
        run_opt(&tape, &mut store, &x, &y, &adam_cfg(1e-2, 0.0)).unwrap();
        let state = export_adam_state(&store, &tape).unwrap().unwrap();
        // マーカー・step_count・num_slots・beta1/beta2 の pow と 6 スロット × (m, v)。
        assert_eq!(state.len(), 5 + 6 * 2);
        // download の最中に失敗トークンが立つ（事前には立てない）。download 後の再検査で拾う。
        *c.late_token.lock().unwrap() = Some(store.failure_token.clone());
        let err = export_adam_state(&store, &tape).unwrap_err();
        assert!(
            matches!(
                err,
                crate::AutodiffError::Backend(BackendError::StorePoisoned)
            ),
            "{err:?}"
        );
        assert!(store.check_not_poisoned().is_err());
        assert!(export_adam_state(&store, &tape).is_err());
    }

    // ---- イシュー #4363: CrossEntropy ----

    #[test]
    fn ce_chain_issues_ce_parts_only_and_reads_loss_with_one_download() {
        let (tape, mut store, c) = setup(Fault::None);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = class_targets(&tape, &store, D_OUT).unwrap();
        let downloads_before = count(&c.download);
        let uploads_before = count(&c.upload);
        let loss = run_ce_with(&tape, &mut store, &x, &y, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.download), downloads_before);
        assert_eq!(count(&c.upload), uploads_before);
        assert_eq!((count(&c.ce), count(&c.ce_bwd)), (1, 1));
        assert_eq!((count(&c.mse), count(&c.mse_bwd)), (0, 0));
        assert_eq!((count(&c.forward), count(&c.dw), count(&c.sgd)), (3, 3, 1));
        assert_eq!(store.read_train_step_loss(&tape, &loss).unwrap(), 0.5);
        assert_eq!(count(&c.download), downloads_before + 1);
    }

    /// CE と Adam／AdamW の組み合わせ（#4363 × #4368）: 本体は損失種別と更新段を直交に扱う。CE 部品
    /// だけが呼ばれ、更新は Adam 部品 1 回（SGD 部品・capture は呼ばない）。
    #[test]
    fn ce_chain_composes_with_adam_without_sgd_or_capture() {
        for opt in [adam_cfg(1e-2, 0.0), adamw_cfg(1e-2, 1e-2)] {
            let (tape, mut store, c) = setup(Fault::None);
            c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
            let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
            let y = class_targets(&tape, &store, D_OUT).unwrap();
            let leaves = store.snapshot_resident_params(&tape).unwrap();
            let steps: Vec<ChainStep<'_, '_>> = ACTS
                .iter()
                .enumerate()
                .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
                .collect();
            let mode = ChainMode {
                optimizer: &opt,
                loss_kind: ChainLoss::CrossEntropy,
                optimizer_entry: true,
            };
            for step in 1..=2usize {
                let loss = store
                    .train_step_device_chain_once(&tape, &x, &y, &steps, mode, true)
                    .unwrap();
                assert_eq!((count(&c.ce), count(&c.ce_bwd)), (step, step));
                assert_eq!((count(&c.mse), count(&c.mse_bwd)), (0, 0));
                assert_eq!((count(&c.adam), count(&c.sgd)), (step, 0));
                assert_eq!(store.read_train_step_loss(&tape, &loss).unwrap(), 0.5);
            }
            assert_eq!(count(&c.cap_calls), 0, "CE・Adam は capture を試さない");
            assert_eq!(store.step_count, 2);
            assert!(store.adam_state.is_some() && !store.sgd_used);
            store.check_not_poisoned().unwrap();
        }
    }

    #[test]
    fn ce_unsupported_before_any_write_does_not_poison_or_change_state() {
        let (tape, mut store, c) = setup(Fault::CeUnsupported);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = class_targets(&tape, &store, D_OUT).unwrap();
        let steps_before = store.step_count;
        let r = run_ce_with(&tape, &mut store, &x, &y, &cfg(0.9));
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_eq!(count(&c.dw), 0, "CE は最初の dW より前");
        assert!(!store.poisoned.load(Ordering::SeqCst));
        assert_eq!(store.step_count, steps_before);
        assert!(!store.sgd_used);
        assert!(store.velocity.is_none());
    }

    #[test]
    fn ce_rejects_raw_input_or_class_count_mismatch_before_encode() {
        let (tape, mut store, c) = setup(Fault::None);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        // 生の f32 入力（形状は [M] でも検証を経ていない）。
        let raw = store.upload_resident_input(&tape, &t(&[M])).unwrap();
        let r = run_ce_with(&tape, &mut store, &x, &raw, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // C が最終層の幅と違う。
        let wrong_c = class_targets(&tape, &store, D_OUT + 1).unwrap();
        let r = run_ce_with(&tape, &mut store, &x, &wrong_c, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // MSE 形状の y は形状不一致。
        let y2 = store.upload_resident_input(&tape, &t(&[M, D_OUT])).unwrap();
        let r = run_ce_with(&tape, &mut store, &x, &y2, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        assert_eq!(count(&c.forward), 0, "encode に到達しない");
        assert!(!store.poisoned.load(Ordering::SeqCst));
        // クラス target は MSE 入口へ渡しても形状不一致で拒否される。
        let good = class_targets(&tape, &store, D_OUT).unwrap();
        let r = run_with(&tape, &mut store, &x, &good, &ACTS, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    }

    /// 検証（読み取り専用）の入口 `evaluate_device_chain_loss` も、CrossEntropy の目標ハンドルを学習側と同じ
    /// 検査（検証済みハンドルか・クラス数が最終層の幅に一致するか・形状 `[m]`）に通し、**デバイス演算を
    /// 1 つも積む前に**型付きエラーで拒否する（PR #4470 レビュー指摘。生の f32 入力や幅違いのハンドルが
    /// 損失部品へ届くと、CUDA では不正な添字が NaN の損失になりうる）。
    #[test]
    fn evaluate_ce_rejects_raw_input_or_class_count_mismatch_before_any_device_op() {
        use crate::optim::device_store::evaluate_device_chain_loss;
        let (tape, store, c) = setup(Fault::None);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = ACTS
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        let eval = |y: &ResidentInput| {
            evaluate_device_chain_loss(
                &store,
                &tape,
                &x,
                y,
                &steps,
                ResidentChainLoss::CrossEntropyMean,
                true,
            )
        };
        // 生の f32 入力（形状は [M] でも検証を経ていない）。
        let raw = store.upload_resident_input(&tape, &t(&[M])).unwrap();
        let r = eval(&raw);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // C が最終層の幅と違う検証済みハンドル。
        let wrong_c = class_targets(&tape, &store, D_OUT + 1).unwrap();
        let r = eval(&wrong_c);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // MSE 形状の y は形状不一致。
        let y2 = store.upload_resident_input(&tape, &t(&[M, D_OUT])).unwrap();
        let r = eval(&y2);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        assert_eq!(count(&c.forward), 0, "forward を積む前に拒否する");
        assert_eq!(count(&c.ce), 0, "損失部品へ届かない");
        assert!(!store.poisoned.load(Ordering::SeqCst));
    }

    /// MSE で capture 可能（部品の能力確定・再生成功）にしてから CE へ切り替えても、CE は capture を
    /// 試さない（`loss_kind == Mse` の条件を外すと `cap_calls` が増える。#4363 codex P2）。
    #[test]
    fn ce_never_tries_capture_even_when_replay_is_available() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        // 1 step 目でウォームアップ（能力確定）、2〜3 step 目は再生される。
        run_with(&tape, &mut store, &mx, &my, &ACTS, &cfg(0.0)).unwrap();
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        run_with(&tape, &mut store, &mx, &my, &ACTS, &cfg(0.0)).unwrap();
        run_with(&tape, &mut store, &mx, &my, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.cap_calls), 2, "MSE は capture を試す");
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = class_targets(&tape, &store, D_OUT).unwrap();
        for _ in 0..3 {
            run_ce_with(&tape, &mut store, &x, &y, &cfg(0.0)).unwrap();
        }
        assert_eq!(count(&c.cap_calls), 2, "CE は capture を試さない");
    }

    /// main の契約（P5 記録）: 事前検証を通った CE 試行が書き込み前の `Unsupported` で失敗しても poison せず、
    /// params 系の状態（velocity・`step_count`・`sgd_used`）は不変。直前の loss ハンドルの可読性は保証せず、
    /// loss バッファの再利用 step が世代を進めるため stale エラーになる。次の step は成功する（MSE と同じ）。
    #[test]
    fn ce_unsupported_after_mse_success_invalidates_previous_loss_handle_only() {
        let (tape, mut store, _c) = setup(Fault::CeUnsupported);
        let prev = run(&tape, &mut store, &ACTS, &cfg(0.9)).unwrap();
        let steps_before = store.step_count;
        let velocity_before = store.velocity.is_some();
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = class_targets(&tape, &store, D_OUT).unwrap();
        let r = run_ce_with(&tape, &mut store, &x, &y, &cfg(0.9));
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert!(!store.poisoned.load(Ordering::SeqCst));
        assert_eq!(store.step_count, steps_before);
        assert!(store.sgd_used);
        assert_eq!(store.velocity.is_some(), velocity_before);
        assert!(store.read_train_step_loss(&tape, &prev).is_err());
        let next = run(&tape, &mut store, &ACTS, &cfg(0.9)).unwrap();
        assert_eq!(store.step_count, steps_before + 1);
        assert_eq!(store.read_train_step_loss(&tape, &next).unwrap(), 0.5);
    }

    #[test]
    fn upload_class_targets_rejects_wrong_batch_length_before_e5_and_h2d() {
        let (tape, store, c) = setup(Fault::None);
        let before = count(&c.upload);
        let tg = Tensor::<i32>::new(vec![0, (1 << 24) + 1], &[2]).unwrap();
        let r = upload_class_targets(&store, &tape, &tg, (1 << 24) + 2, 3);
        assert!(matches!(r, Err(crate::AutodiffError::Shape(_))), "{r:?}");
        assert_eq!(count(&c.upload), before);
    }

    #[test]
    fn upload_class_targets_checks_range_before_e5_and_skips_h2d_on_error() {
        let (tape, store, c) = setup(Fault::None);
        let up = |vals: Vec<i32>, classes: usize| {
            let n = vals.len();
            let tg = Tensor::<i32>::new(vals, &[n]).unwrap();
            upload_class_targets(&store, &tape, &tg, classes, n)
        };
        let before = count(&c.upload);
        // 範囲外（負・t == C）は既存の InvalidArgument で、E5 では置き換えない。
        for (vals, classes) in [(vec![-1], 4), (vec![4], 4), (vec![(1 << 24) + 1], 1 << 24)] {
            let r = up(vals, classes);
            assert!(
                matches!(r, Err(crate::AutodiffError::InvalidArgument(_))),
                "{r:?}"
            );
        }
        // 範囲内でも 2^24 を超える添字は E5（Unsupported）。
        let r = up(vec![(1 << 24) + 1], (1 << 24) + 2);
        assert!(
            matches!(
                r,
                Err(crate::AutodiffError::Backend(BackendError::Unsupported(_)))
            ),
            "{r:?}"
        );
        assert_eq!(count(&c.upload), before, "エラーでは H2D しない");
        // ちょうど 2^24 は通り、upload は 1 回。
        let ok = up(vec![1 << 24, 0], (1 << 24) + 1).unwrap();
        assert_eq!(count(&c.upload), before + 1);
        assert_eq!(ok.shape(), [2]);
        assert_eq!(ok.class_targets(), Some((1 << 24) + 1));
        // rank 2 は拒否。
        let t2 = Tensor::<i32>::new(vec![0, 1], &[1, 2]).unwrap();
        assert!(matches!(
            upload_class_targets(&store, &tape, &t2, 4, 2),
            Err(crate::AutodiffError::Shape(_))
        ));
        assert_eq!(count(&c.upload), before + 1);
    }

    /// target の rank・長さの不一致は、Tape（`Var::cross_entropy_loss`）と同じ
    /// `ShapeError::ShapeMismatch`（値も同じ）を、クラス範囲検証・E5・H2D より先に返す（#4363 codex P1）。
    #[test]
    fn upload_class_targets_shape_errors_equal_the_tape_reference() {
        use crate::AutodiffError;
        let (tape, store, c) = setup(Fault::None);
        let before = count(&c.upload);
        let reference = Tape::new();
        let classes = (1 << 24) + 2;
        // いずれも範囲外・E5 級の値を含め、形状エラーが先に返ることを確かめる。
        let cases: [(Vec<i32>, Vec<usize>); 3] = [
            (vec![-1, (1 << 24) + 1], vec![1, 2]),
            (vec![0, 1], vec![2, 1]),
            (vec![0, (1 << 24) + 1], vec![2]),
        ];
        for (vals, shape) in cases {
            let tg = Tensor::<i32>::new(vals, &shape).unwrap();
            let got = upload_class_targets(&store, &tape, &tg, classes, 3).unwrap_err();
            let logits = reference.var(&Tensor::new(vec![0.0; 3 * 2], &[3, 2]).unwrap());
            let want = logits
                .cross_entropy_loss(&tg, 1, crate::var::Reduction::Mean)
                .map(|_| ())
                .unwrap_err();
            assert!(matches!(got, AutodiffError::Shape(_)), "{got:?}");
            assert_eq!(format!("{got:?}"), format!("{want:?}"));
        }
        assert_eq!(count(&c.upload), before, "形状エラーでは H2D しない");
    }

    /// 空バッチ（m == 0）の CE はチェーン入口で `Unsupported`（CPU 部品も両入口で対象外。
    /// 契約は `BackendOps::cross_entropy_loss_device_tracked` の「空形状」節）。encode せず poison もしない。
    #[test]
    fn ce_empty_batch_is_unsupported_at_the_chain_entry_without_encode() {
        let (tape, mut store, c) = setup(Fault::None);
        let x0 = store.upload_resident_input(&tape, &t(&[0, D_IN])).unwrap();
        let tg = Tensor::<i32>::new(vec![], &[0]).unwrap();
        let y0 = upload_class_targets(&store, &tape, &tg, D_OUT, 0).unwrap();
        let r = run_ce_with(&tape, &mut store, &x0, &y0, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_eq!(count(&c.forward), 0);
        store.check_not_poisoned().unwrap();
    }

    // --- Sigmoid／Tanh（イシュー #4371） ---

    const SIG_TANH: [Activation; 3] = [Activation::Sigmoid, Activation::Tanh, Activation::None];

    #[test]
    fn sigmoid_tanh_layers_call_activation_parts_instead_of_the_relu_mask() {
        let (tape, mut store, c) = setup(Fault::None);
        run(&tape, &mut store, &SIG_TANH, &cfg(0.0)).unwrap();
        // Linear は層数ぶん、活性化 forward／backward は中間層ぶん。ReLU マスクは呼ばれない。
        assert_eq!(count(&c.forward), 3);
        assert_eq!((count(&c.act_fwd), count(&c.act_bwd)), (2, 2));
        assert_eq!(count(&c.mask), 0);
        assert_eq!((count(&c.lhs), count(&c.dw), count(&c.sgd)), (2, 3, 1));
        // 全部品が store の failure_token を受け取る。
        let expected = &store.failure_token as *const DispatchFailureCell as usize;
        assert!(c.tokens.lock().unwrap().iter().all(|&a| a == expected));
        // 混在（Relu・Sigmoid・None）: 層ごとに正しい部品が呼ばれる。
        let (tape, mut store, c) = setup(Fault::None);
        let mixed = [Activation::Relu, Activation::Sigmoid, Activation::None];
        run(&tape, &mut store, &mixed, &cfg(0.0)).unwrap();
        assert_eq!(
            (count(&c.act_fwd), count(&c.act_bwd), count(&c.mask)),
            (1, 1, 1)
        );
    }

    // --- Gelu（イシュー #4372） ---

    /// Gelu 層の backward は前活性値 `pre`（mock では 1.0）を `src` に渡し、Sigmoid／Tanh は forward 出力
    /// （同 2.0）を渡す。種別ごとに `src` が違う契約（`BackendOps::activation_backward_device_tracked`）の固定。
    #[test]
    fn gelu_backward_receives_pre_activation_while_sigmoid_tanh_receive_outputs() {
        let (tape, mut store, c) = setup(Fault::None);
        let acts = [Activation::Gelu, Activation::Tanh, Activation::None];
        run(&tape, &mut store, &acts, &cfg(0.0)).unwrap();
        assert_eq!((count(&c.act_fwd), count(&c.act_bwd)), (2, 2));
        assert_eq!(count(&c.mask), 0);
        let seen = c.act_bwd_src.lock().unwrap().clone();
        // backward は後ろの層（Tanh = outs[1]）から先に呼ばれる。
        assert_eq!(seen, vec![(Activation::Tanh, 2.0), (Activation::Gelu, 1.0)]);
        // Gelu を ReLU・Sigmoid と混在させても、各層に正しい部品が使われる。
        let (tape, mut store, c) = setup(Fault::None);
        let mixed = [Activation::Gelu, Activation::Relu, Activation::None];
        run(&tape, &mut store, &mixed, &cfg(0.0)).unwrap();
        assert_eq!(
            (count(&c.act_fwd), count(&c.act_bwd), count(&c.mask)),
            (1, 1, 1)
        );
        assert_eq!(
            c.act_bwd_src.lock().unwrap().clone(),
            vec![(Activation::Gelu, 1.0)]
        );
    }

    /// Gelu は GPU 後の `Unsupported`（backward）を `KernelLaunchFailed` へ変え、capture も試さない。
    #[test]
    fn gelu_chain_poisons_on_backward_unsupported_and_never_tries_capture() {
        let acts = [Activation::Gelu, Activation::Gelu, Activation::None];
        let (tape, mut store, _c) = setup(Fault::ActBwdUnsupported);
        let err = run(&tape, &mut store, &acts, &cfg(0.0)).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(store.check_not_poisoned().is_err());
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        run_with(&tape, &mut store, &mx, &my, &acts, &cfg(0.0)).unwrap();
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        for _ in 0..3 {
            run_with(&tape, &mut store, &mx, &my, &acts, &cfg(0.0)).unwrap();
        }
        assert_eq!(count(&c.cap_calls), 0, "Gelu は capture を試さない");
        // 活性化列を Gelu ↔ Sigmoid ↔ ReLU で切り替えても動く（再利用経路。pre スロットは層ごと）。
        for a in [
            [Activation::Sigmoid, Activation::Gelu, Activation::None],
            [Activation::Relu, Activation::Relu, Activation::None],
            [Activation::Gelu, Activation::Relu, Activation::None],
        ] {
            run_with(&tape, &mut store, &mx, &my, &a, &cfg(0.0)).unwrap();
        }
    }

    #[test]
    fn relu_only_chain_never_touches_activation_parts() {
        let (tape, mut store, c) = setup(Fault::None);
        run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        assert_eq!((count(&c.act_fwd), count(&c.act_bwd)), (0, 0));
        assert_eq!(count(&c.mask), 2);
        assert!(
            store
                .train_chain_bufs
                .as_ref()
                .unwrap()
                .pre
                .iter()
                .all(Option::is_none)
        );
    }

    #[test]
    fn activation_forward_unsupported_before_write_keeps_store_and_holds_pre() {
        let (tape, mut store, c) = setup(Fault::ActFwdUnsupported);
        let err = run(&tape, &mut store, &SIG_TANH, &cfg(0.9)).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        assert!(store.velocity.is_none());
        assert_eq!(count(&c.sgd), 0);
        // encode 済みの前活性値は GPU 完了まで解放せず保持する。
        assert_eq!(store.train_chain_hold.len(), 1);
    }

    #[test]
    fn activation_backward_failure_poisons_and_holds_every_buffer() {
        let (tape, mut store, c) = setup(Fault::ActBwdUnsupported);
        let err = run(&tape, &mut store, &SIG_TANH, &cfg(0.0)).unwrap_err();
        // SGD 入口でも書き込み後の `Unsupported` はフォールバック条件と区別する。
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.sgd), 0);
        // forward 出力 3 + 前活性値 2 + dPred 1 + d_input 1 + loss 1。
        assert_eq!(store.train_chain_hold.len(), 8);
    }

    /// Adam 系入口（#4368）と Sigmoid／Tanh（#4371）の合流。活性化 backward は最初の dW の後に走るため、
    /// その `Unsupported` は書き込み前のフォールバック条件ではなく実行途中の失敗である。optimizer 選択入口は
    /// これを `KernelLaunchFailed` へ変換し（facade が Tape 経路へ戻って二重更新しないため）、store は
    /// poison される。Adam 段には到達せず、Adam 状態も進まない。
    #[test]
    fn adam_entry_with_activation_backward_unsupported_is_converted_to_a_launch_failure() {
        let (tape, mut store, c) = setup(Fault::ActBwdUnsupported);
        let (x, y) = io(&tape, &store);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = SIG_TANH
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        let err = store
            .train_step_device_chain_once(
                &tape,
                &x,
                &y,
                &steps,
                entry_mode(&adam_cfg(1e-2, 0.0)),
                true,
            )
            .unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.adam), 0);
        assert!(store.adam_state.is_none());
    }

    #[test]
    fn activation_chain_into_supported_backend_allocates_nothing_in_steady_state() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        run_with(&tape, &mut store, &mx, &my, &SIG_TANH, &cfg(0.9)).unwrap();
        // 能力判定は部品ごとに 1 回（forward・Sigmoid・Tanh・MSE・MSE bwd・lhs・Sigmoid bwd・Tanh bwd）。
        assert_eq!(count(&c.into_ok), 8);
        let (fwd, af, ab, alloc) = (
            count(&c.forward),
            count(&c.act_fwd),
            count(&c.act_bwd),
            count(&c.alloc),
        );
        let before = count(&c.into_ok);
        for _ in 0..2 {
            run_with(&tape, &mut store, &mx, &my, &SIG_TANH, &cfg(0.9)).unwrap();
        }
        assert_eq!(
            (
                count(&c.forward),
                count(&c.act_fwd),
                count(&c.act_bwd),
                count(&c.alloc)
            ),
            (fwd, af, ab, alloc)
        );
        // 3 forward + 2 活性化 forward + MSE 2 + lhs 2 + 活性化 backward 2。
        assert_eq!(count(&c.into_ok), before + 2 * 11);
    }

    #[test]
    fn activation_chain_falls_back_per_part_without_surfacing_unsupported() {
        let (tape, mut store, c) = setup_with(Fault::None, false, false);
        for _ in 0..3 {
            run(&tape, &mut store, &SIG_TANH, &cfg(0.0)).unwrap();
        }
        assert_eq!((count(&c.act_fwd), count(&c.act_bwd)), (6, 6));
        // `_into` は初回の能力判定で部品ごとに 1 回だけ試されてラッチされる（8 部品）。
        assert_eq!(count(&c.into_calls), 8);
        assert_eq!(store.step_count, 3);
    }

    /// 永続バッファ一式の同一性（ハンドルのアドレス）。`outs`・`dpred`・`t`・`gm` と、層ごとの前活性値
    /// スロット（`None` は `0`）。解放・再確保されていないことを確かめる観測手段（モックの確保回数と併用）。
    fn buf_ids(store: &DeviceParamStore) -> (Vec<usize>, Vec<usize>) {
        let id = |b: &DeviceBuffer<f32>| b.downcast_handle::<H>().unwrap() as *const H as usize;
        let b = store.train_chain_bufs.as_ref().unwrap();
        let mut common: Vec<usize> = b.outs.iter().map(id).collect();
        common.extend(b.dpred.iter().map(id));
        common.extend(b.dact.iter().map(id));
        common.extend(b.t.iter().map(id));
        common.extend(b.gm.iter().map(id));
        let pre = b.pre.iter().map(|p| p.as_ref().map_or(0, id)).collect();
        (common, pre)
    }

    /// 活性化列だけを変える step（ReLU→Sigmoid→Tanh→ReLU→…）は、同じバッチ・層幅なら永続バッファを
    /// 解放も再確保もしない。形状が合う共通バッファは引き継ぎ、前活性値は層ごとのスロットで再利用し、
    /// 使わない層のスロットは解放せず（hold にも移さず）残す（PR #4454 Codex P1・encode-only 契約）。
    #[test]
    fn changing_only_the_activation_sequence_reuses_the_buffers_without_dropping() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        let swapped = [Activation::Tanh, Activation::Sigmoid, Activation::None];
        let seqs: [&[Activation]; 5] = [&SIG_TANH, &swapped, &ACTS, &SIG_TANH, &ACTS];
        run_with(&tape, &mut store, &mx, &my, &SIG_TANH, &cfg(0.0)).unwrap();
        let (common0, pre0) = buf_ids(&store);
        assert!(pre0[0] != 0 && pre0[1] != 0 && pre0[2] == 0);
        let allocs = count(&c.alloc);
        // 確保版（`_tracked`）の呼び出し回数。再確保・作り直しがあればどれかが増える。
        let alloc_calls = || {
            [
                &c.forward, &c.mse, &c.mse_bwd, &c.lhs, &c.mask, &c.act_fwd, &c.act_bwd,
            ]
            .map(count)
        };
        let alloc_calls0 = alloc_calls();
        for acts in seqs {
            run_with(&tape, &mut store, &mx, &my, acts, &cfg(0.0)).unwrap();
            let (common, pre) = buf_ids(&store);
            assert_eq!(common, common0, "{acts:?}: 共通バッファが作り直された");
            // 前活性値のスロットは解放・移動されず、使わない step でも残る。
            assert_eq!(
                pre, pre0,
                "{acts:?}: 前活性値のスロットが解放・再確保された"
            );
            assert!(
                store.train_chain_hold.is_empty(),
                "{acts:?}: hold へ退避した"
            );
        }
        // 確保版（`_tracked`）も `alloc_zeroed` も追加で呼ばれていない。
        assert_eq!(count(&c.alloc), allocs);
        assert_eq!(
            alloc_calls(),
            alloc_calls0,
            "確保版の部品が呼ばれた（作り直し）"
        );
        assert_eq!(count(&c.act_fwd), 2, "初回 step の確保版のみ");
    }

    /// ReLU のみの step から Sigmoid／Tanh へ切り替えると、前活性値だけを新規に確保し（共通バッファは
    /// 引き継ぐ）、何も解放しない。
    #[test]
    fn switching_from_relu_allocates_only_the_missing_pre_slots() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        run_with(&tape, &mut store, &mx, &my, &ACTS, &cfg(0.0)).unwrap();
        let (common0, pre0) = buf_ids(&store);
        assert!(pre0.iter().all(|&p| p == 0));
        // アドレスの一致は解放・再確保でも起きうるため、共通バッファ側の確保版の呼び出し回数も併用する。
        // `act_fwd`／`act_bwd` の確保版も含める（`outs`・`gm` の再確保はそこに記録される）。この切替では
        // 前活性値の確保は `forward` の確保版で行われ、`act_*` の確保版は呼ばれないので増分は 0。
        let common_calls =
            || [&c.mse, &c.mse_bwd, &c.lhs, &c.mask, &c.act_fwd, &c.act_bwd].map(count);
        let common_calls0 = common_calls();
        let forward0 = count(&c.forward);
        run_with(&tape, &mut store, &mx, &my, &SIG_TANH, &cfg(0.0)).unwrap();
        let (common1, pre1) = buf_ids(&store);
        assert_eq!(common1, common0);
        assert_eq!(
            common_calls(),
            common_calls0,
            "共通バッファが作り直された（確保版の部品が呼ばれた）"
        );
        // 前活性値は Sigmoid／Tanh の 2 層分だけ確保版 forward で新規に確保される。
        assert_eq!(
            count(&c.forward),
            forward0 + 2,
            "前活性値が確保されていない"
        );
        assert!(pre1[0] != 0 && pre1[1] != 0 && pre1[2] == 0);
        assert!(store.train_chain_hold.is_empty());
    }

    /// 幅（鍵）が変わるときの解放は従来どおり（この PR の対象外）で、前活性値も作り直される。
    /// 再確保の証拠はハンドルのアドレス（解放後に同じアドレスが返りうる）ではなく、確保版部品の
    /// 呼び出し回数と、新しいバッチサイズに合うバッファ形状で確かめる。
    #[test]
    fn changed_width_still_rebuilds_the_pre_slots() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        run_with(&tape, &mut store, &mx, &my, &SIG_TANH, &cfg(0.0)).unwrap();
        let before = (count(&c.forward), count(&c.act_fwd), count(&c.act_bwd));
        let x2 = store
            .upload_resident_input(&tape, &t(&[M + 1, D_IN]))
            .unwrap();
        let y2 = store
            .upload_resident_input(&tape, &t(&[M + 1, D_OUT]))
            .unwrap();
        run_with(&tape, &mut store, &x2, &y2, &SIG_TANH, &cfg(0.0)).unwrap();
        let after = (count(&c.forward), count(&c.act_fwd), count(&c.act_bwd));
        assert!(after.0 > before.0, "forward の確保版が再度呼ばれていない");
        assert!(
            after.1 > before.1,
            "活性化 forward の確保版が再度呼ばれていない"
        );
        assert!(
            after.2 > before.2,
            "活性化 backward の確保版が再度呼ばれていない"
        );
        let b = store.train_chain_bufs.as_ref().unwrap();
        assert_eq!(b.key.0, M + 1);
        // 前活性値は新しいバッチサイズ `[M + 1, 層幅]`（Sigmoid／Tanh の層のみ。最終層は ReLU 系で空き）。
        assert_eq!(b.pre[0].as_ref().unwrap().shape(), &[M + 1, D_HID]);
        assert_eq!(b.pre[1].as_ref().unwrap().shape(), &[M + 1, D_HID]);
        assert!(b.pre[2].is_none());
        for (i, o) in b.outs.iter().enumerate() {
            assert_eq!(o.shape()[0], M + 1, "outs[{i}] の行数が古いバッチサイズ");
        }
    }

    #[test]
    fn activation_chain_never_tries_capture_even_when_replay_is_available() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        run_with(&tape, &mut store, &mx, &my, &SIG_TANH, &cfg(0.0)).unwrap();
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        for _ in 0..3 {
            run_with(&tape, &mut store, &mx, &my, &SIG_TANH, &cfg(0.0)).unwrap();
        }
        assert_eq!(
            count(&c.cap_calls),
            0,
            "Sigmoid／Tanh は capture を試さない"
        );
        // ReLU チェーンへ戻すと（前 step が別の活性化列のため 1 step は試さず、次の step から）試行が再開する。
        for _ in 0..3 {
            run_with(&tape, &mut store, &mx, &my, &ACTS, &cfg(0.0)).unwrap();
        }
        assert!(count(&c.cap_calls) >= 1);
    }

    // ---- イシュー #4373: 末尾活性化（最終層が ReLU／Sigmoid／Tanh） ----

    const FINAL_RELU: [Activation; 3] = [Activation::Relu, Activation::Relu, Activation::Relu];
    const FINAL_SIGMOID: [Activation; 3] =
        [Activation::Relu, Activation::Relu, Activation::Sigmoid];
    const ALL_ACT: [Activation; 3] = [Activation::Sigmoid, Activation::Tanh, Activation::Sigmoid];

    /// 末尾活性化の backward は dPred へ 1 回だけ掛かる（中間層の d_input とは別に）。
    #[test]
    fn final_activation_adds_exactly_one_backward_part() {
        // 末尾 ReLU: マスクは中間 2 層 + 末尾 1 回。
        let (tape, mut store, c) = setup(Fault::None);
        run(&tape, &mut store, &FINAL_RELU, &cfg(0.0)).unwrap();
        assert_eq!(
            (count(&c.mask), count(&c.act_fwd), count(&c.act_bwd)),
            (3, 0, 0)
        );
        assert_eq!(count(&c.dw), 3);
        // 末尾 Sigmoid: マスクは中間 2 層、活性化は forward 1・backward 1（末尾）。
        let (tape, mut store, c) = setup(Fault::None);
        run(&tape, &mut store, &FINAL_SIGMOID, &cfg(0.0)).unwrap();
        assert_eq!(
            (count(&c.mask), count(&c.act_fwd), count(&c.act_bwd)),
            (2, 1, 1)
        );
        // 全層が Sigmoid／Tanh／Sigmoid: backward は中間 2 層 + 末尾 1 回。
        let (tape, mut store, c) = setup(Fault::None);
        run(&tape, &mut store, &ALL_ACT, &cfg(0.0)).unwrap();
        assert_eq!(
            (count(&c.mask), count(&c.act_fwd), count(&c.act_bwd)),
            (0, 3, 3)
        );
        assert_eq!(store.step_count, 1);
    }

    /// `_into_tracked` 対応のバックエンドでは、末尾の backward 部品は初回だけ確保版の成功後に能力プローブとして
    /// `_into_tracked` をもう 1 回呼び（同じ結果の再計算）、確定後の step は再利用バッファへの `_into_tracked`
    /// 1 回だけになる（確保版は呼ばれない）。
    #[test]
    fn final_activation_backward_probe_counts_first_step_and_steady_state() {
        // 末尾 Sigmoid・全層 Sigmoid／Tanh／Sigmoid ではなく、末尾だけが活性化部品の FINAL_SIGMOID（中間は ReLU マスク）で
        // act_bwd（確保版）と into_calls（`_into_tracked` の全部品合計）の増分を見る。
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        run_with(&tape, &mut store, &mx, &my, &FINAL_SIGMOID, &cfg(0.0)).unwrap();
        // 初回: 末尾の backward は確保版 1 回 + プローブの `_into_tracked`（into_calls に含まれる）。
        assert_eq!(count(&c.act_bwd), 1, "初回は確保版 1 回");
        assert_eq!(
            count(&c.act_bwd_into),
            1,
            "初回はプローブの `_into_tracked` が 1 回"
        );
        let (alloc1, into1) = (count(&c.act_bwd), count(&c.into_calls));
        let act_into1 = count(&c.act_bwd_into);
        run_with(&tape, &mut store, &mx, &my, &FINAL_SIGMOID, &cfg(0.0)).unwrap();
        // 定常: 確保版は増えず、`_into_tracked` は末尾 backward の 1 回を含めて呼ばれる。
        assert_eq!(count(&c.act_bwd), alloc1, "確定後は確保版を呼ばない");
        assert!(
            count(&c.into_calls) > into1,
            "確定後は `_into_tracked` で書く"
        );
        assert_eq!(
            count(&c.act_bwd_into) - act_into1,
            1,
            "定常は末尾の backward が `_into_tracked` 1 回"
        );
        // 定常の 1 step あたりの `_into_tracked` 呼び出し数は step によらず一定。
        let i2 = count(&c.into_calls);
        run_with(&tape, &mut store, &mx, &my, &FINAL_SIGMOID, &cfg(0.0)).unwrap();
        let i3 = count(&c.into_calls);
        run_with(&tape, &mut store, &mx, &my, &FINAL_SIGMOID, &cfg(0.0)).unwrap();
        assert_eq!(i3 - i2, count(&c.into_calls) - i3);
        assert_eq!(count(&c.act_bwd), alloc1);
    }

    /// 末尾の段は最初の dW 書き込みより前なので、部品の `Unsupported` は書き込み前の `Unsupported` の
    /// まま返り（Tape 経路へのフォールバック条件）、store を poison せず dW・SGD も呼ばない。
    #[test]
    fn final_activation_unsupported_is_a_pre_write_failure_and_does_not_poison() {
        for (fault, acts) in [
            (Fault::ActBwdUnsupported, FINAL_SIGMOID),
            (
                Fault::MaskUnsupported,
                [Activation::Sigmoid, Activation::Sigmoid, Activation::Relu],
            ),
        ] {
            let (tape, mut store, c) = setup(fault);
            let err = run(&tape, &mut store, &acts, &cfg(0.9)).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
            assert!(!store.sgd_used);
            assert!(store.velocity.is_none());
            assert_eq!(count(&c.dw), 0);
            assert_eq!(count(&c.sgd), 0);
        }
    }

    /// optimizer 選択入口（SGD・Adam）でも末尾の段の `Unsupported` は変換せず（書き込み前）、poison せず、
    /// Adam 状態も進めない。
    #[test]
    fn final_activation_unsupported_through_the_optimizer_entry_stays_unsupported() {
        for opt in [ResidentChainOptimizer::Sgd(cfg(0.0)), adam_cfg(1e-2, 0.0)] {
            let (tape, mut store, c) = setup(Fault::ActBwdUnsupported);
            let (x, y) = io(&tape, &store);
            let leaves = store.snapshot_resident_params(&tape).unwrap();
            let steps: Vec<ChainStep<'_, '_>> = FINAL_SIGMOID
                .iter()
                .enumerate()
                .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
                .collect();
            let err = store
                .train_step_device_chain_once(&tape, &x, &y, &steps, entry_mode(&opt), true)
                .unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
            assert!(store.adam_state.is_none());
            assert_eq!(count(&c.dw), 0);
            assert_eq!(count(&c.adam), 0);
        }
    }

    /// optimizer 選択の事前検証入口 `validate_train_step_device_chain_with_optimizer` も末尾活性化を許す
    /// （実行入口と同じ steps で成功する。事前検証側だけ許可が戻ると、実行可能な構成を `Unsupported` で
    /// 拒否してしまうため固定する）。部品が未対応の構成は事前検証を通り、実行入口が書き込み前に
    /// `Unsupported` で失敗する（store・dW・更新は不変）。
    #[test]
    fn optimizer_validate_entry_accepts_final_activation_and_execute_fails_before_write() {
        use super::super::train_chain_optim::{
            train_step_device_chain_with_optimizer, validate_train_step_device_chain_with_optimizer,
        };
        for opt in [ResidentChainOptimizer::Sgd(cfg(0.0)), adam_cfg(1e-2, 0.0)] {
            for acts in [FINAL_RELU, FINAL_SIGMOID, ALL_ACT] {
                let (tape, store, _c) = setup(Fault::None);
                let (x, y) = io(&tape, &store);
                let leaves = store.snapshot_resident_params(&tape).unwrap();
                let steps: Vec<ChainStep<'_, '_>> = acts
                    .iter()
                    .enumerate()
                    .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
                    .collect();
                validate_train_step_device_chain_with_optimizer(
                    &store,
                    &tape,
                    &x,
                    &y,
                    &steps,
                    &opt,
                    ResidentChainLoss::Mse,
                )
                .unwrap();
            }
            // 部品未対応: 同じ steps で事前検証は成功し、実行は書き込み前に失敗する。
            let (tape, mut store, c) = setup(Fault::ActBwdUnsupported);
            let (x, y) = io(&tape, &store);
            let leaves = store.snapshot_resident_params(&tape).unwrap();
            let steps: Vec<ChainStep<'_, '_>> = FINAL_SIGMOID
                .iter()
                .enumerate()
                .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
                .collect();
            validate_train_step_device_chain_with_optimizer(
                &store,
                &tape,
                &x,
                &y,
                &steps,
                &opt,
                ResidentChainLoss::Mse,
            )
            .unwrap();
            let err = train_step_device_chain_with_optimizer(
                &mut store,
                &tape,
                &x,
                &y,
                &steps,
                &opt,
                ResidentChainLoss::Mse,
            )
            .unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
            assert_eq!(count(&c.dw), 0);
            assert_eq!(count(&c.sgd), 0);
            assert_eq!(count(&c.adam), 0);
        }
    }

    /// 末尾が活性化のチェーンは capture を試さない（capture 本体は dPred にマスクを掛けないため、
    /// 再生すると誤った勾配になる）。対照として、末尾 `None` の同構成は従来どおり試す。
    #[test]
    fn final_activation_chain_never_tries_capture() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        run_with(&tape, &mut store, &mx, &my, &FINAL_RELU, &cfg(0.0)).unwrap();
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        for _ in 0..3 {
            run_with(&tape, &mut store, &mx, &my, &FINAL_RELU, &cfg(0.0)).unwrap();
        }
        assert_eq!(count(&c.cap_calls), 0, "末尾活性化は capture を試さない");
        // 末尾 None へ戻すと（前 step が別の活性化列のため 1 step は試さず、次の step から）試行が再開する。
        for _ in 0..3 {
            run_with(&tape, &mut store, &mx, &my, &ACTS, &cfg(0.0)).unwrap();
        }
        assert!(count(&c.cap_calls) >= 1);
    }

    /// 同じ鍵のまま末尾活性化の有無・種別だけを切り替えても、永続バッファ（`dact` 含む）を解放も
    /// 再確保もしない（暖機の 1 周の後は確保版の部品・`alloc_zeroed` が増えず、`hold` も空）。
    #[test]
    fn switching_final_activation_reuses_the_dact_slot_without_reallocating() {
        let (tape, mut store, c) = setup_with(Fault::None, true, false);
        let (mx, my) = io(&tape, &store);
        let seq: [[Activation; 3]; 6] = [
            ACTS,
            FINAL_RELU,
            FINAL_SIGMOID,
            ACTS,
            [Activation::Relu, Activation::Relu, Activation::Tanh],
            FINAL_RELU,
        ];
        for acts in &seq {
            run_with(&tape, &mut store, &mx, &my, acts, &cfg(0.0)).unwrap();
        }
        let ids0 = buf_ids(&store);
        assert!(
            store.train_chain_bufs.as_ref().unwrap().dact.is_some(),
            "dact スロットが残る"
        );
        let allocs = || {
            [
                &c.forward, &c.mse, &c.mse_bwd, &c.lhs, &c.mask, &c.act_fwd, &c.act_bwd, &c.alloc,
            ]
            .map(count)
        };
        let allocs0 = allocs();
        for acts in seq.iter().rev().chain(seq.iter()) {
            run_with(&tape, &mut store, &mx, &my, acts, &cfg(0.0)).unwrap();
        }
        // 末尾 None の step を挟んでも dact は持ち越される。
        assert_eq!(buf_ids(&store), ids0, "永続バッファのアドレスが変わった");
        assert_eq!(allocs(), allocs0, "暖機後に確保版の部品・alloc が呼ばれた");
        assert!(store.train_chain_hold.is_empty());
    }

    #[test]
    fn activation_chain_accepts_both_losses_and_rejects_bad_layouts_before_encode() {
        // CE 損失でも通る。
        let (tape, mut store, c) = setup(Fault::None);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = class_targets(&tape, &store, D_OUT).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let steps: Vec<ChainStep<'_, '_>> = SIG_TANH
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        train_step_device_chain_with_loss(
            &mut store,
            &tape,
            &x,
            &y,
            &steps,
            &cfg(0.0),
            ResidentChainLoss::CrossEntropyMean,
        )
        .unwrap();
        assert_eq!(
            (count(&c.ce), count(&c.act_fwd), count(&c.act_bwd)),
            (1, 2, 2)
        );
        // 事前検証も実行入口と同じ範囲（末尾活性化を許す）。末尾が非 `None`（FINAL_SIGMOID）の同じ
        // steps を両入口へ渡し、事前検証の成功を確認してから実行する（許可フラグが片方だけ false に
        // 戻ると食い違いを検出できる。#4464 レビュー）。
        let fsteps: Vec<ChainStep<'_, '_>> = FINAL_SIGMOID
            .iter()
            .enumerate()
            .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
            .collect();
        validate_train_step_device_chain_with_loss(
            &store,
            &tape,
            &x,
            &y,
            &fsteps,
            &cfg(0.0),
            ResidentChainLoss::CrossEntropyMean,
        )
        .unwrap();
        let acts_before = count(&c.act_fwd);
        train_step_device_chain_with_loss(
            &mut store,
            &tape,
            &x,
            &y,
            &fsteps,
            &cfg(0.0),
            ResidentChainLoss::CrossEntropyMean,
        )
        .unwrap();
        assert!(
            count(&c.act_fwd) > acts_before,
            "末尾活性化つきで実行された"
        );
        // 公開の SGD／MSE の事前検証と実行入口は、同じ steps を両方とも拒否する（食い違わない）。
        // 拒否は書き込み前で、store は不変。メッセージは末尾 `None` のみと出し分ける。
        let step_count = store.step_count;
        let err = store
            .validate_train_step_device_chain(&tape, &x, &x, &fsteps, &cfg(0.0))
            .unwrap_err();
        assert!(
            matches!(&err, BackendError::Unsupported(m) if m.contains("final layer None)")),
            "{err:?}"
        );
        let err = store
            .train_step_device_chain(&tape, &x, &x, &fsteps, &cfg(0.0))
            .map(|_| ())
            .unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        assert_eq!(store.step_count, step_count);
        store.check_not_poisoned().unwrap();
        // 中間層の None は encode 前に拒否され store は不変（末尾の Sigmoid／Tanh／Gelu は #4373・#4372 で許可）。
        let (tape, mut store, c) = setup(Fault::None);
        for bad in [
            [Activation::Sigmoid, Activation::None, Activation::None],
            [Activation::Gelu, Activation::None, Activation::None],
            [Activation::None, Activation::Tanh, Activation::Tanh],
        ] {
            let err = run(&tape, &mut store, &bad, &cfg(0.0)).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        }
        assert_eq!(count(&c.forward), 0);
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
    }

    // ---- イシュー #4369: Adam 系の転送・同期回数（`docs/compat-gpu-fit-entry-decision.md` §12） ----
    //
    // §12 の上限（P = パラメータ配列数、S = 2P = Adam 系の状態配列数）を、mock の計数 ops で確かめる。
    // 「ホスト待ち」は `synchronize_device` + `download`（`MemoryOps::download` は契約上 1 回ごとに
    // 同期点。mock の `download` は `sync` を加算しないため、`sync == 0` だけの検査は空振りになる）。

    /// 転送・待ちの計数（`upload`・`download`・待ち = `sync` + `download`）。
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Xfer {
        h2d: usize,
        d2h: usize,
        waits: usize,
    }

    fn xfer(c: &Counters) -> Xfer {
        Xfer {
            h2d: count(&c.upload),
            d2h: count(&c.download),
            waits: count(&c.sync) + count(&c.download),
        }
    }

    fn since(c: &Counters, base: Xfer) -> Xfer {
        let now = xfer(c);
        Xfer {
            h2d: now.h2d - base.h2d,
            d2h: now.d2h - base.d2h,
            waits: now.waits - base.waits,
        }
    }

    /// 与えたパラメータ列の store（bias なし 1 層など、上限が緩くならない構成の検査用）。
    fn setup_params(ps: &[Tensor<f32>]) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault: Fault::None,
            into_supported: true,
            into_stale: false,
        }));
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    /// 1 step（x・y の upload → チェーン → 損失の読み出し）の転送・待ちを返す。
    fn one_step_xfer(
        tape: &Tape,
        store: &mut DeviceParamStore,
        c: &Counters,
        opt: &ResidentChainOptimizer,
        steps_of: &dyn Fn() -> Vec<(usize, Option<usize>, Activation)>,
        d_out: usize,
        ce: bool,
    ) -> (Xfer, Xfer) {
        let base = xfer(c);
        let x = store.upload_resident_input(tape, &t(&[M, D_IN])).unwrap();
        let y = if ce {
            class_targets(tape, store, d_out).unwrap()
        } else {
            store.upload_resident_input(tape, &t(&[M, d_out])).unwrap()
        };
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let spec = steps_of();
        let steps: Vec<ChainStep<'_, '_>> = spec
            .iter()
            .map(|&(w, b, a)| (&leaves[w], b.map(|i| &leaves[i]), a))
            .collect();
        let mode = ChainMode {
            optimizer: opt,
            loss_kind: if ce {
                ChainLoss::CrossEntropy
            } else {
                ChainLoss::Mse
            },
            optimizer_entry: true,
        };
        let mid_base = xfer(c);
        let loss = store
            .train_step_device_chain_once(tape, &x, &y, &steps, mode, true)
            .unwrap();
        let chain_only = since(c, mid_base);
        store.read_train_step_loss(tape, &loss).unwrap();
        (since(c, base), chain_only)
    }

    fn mlp_steps() -> Vec<(usize, Option<usize>, Activation)> {
        ACTS.iter()
            .enumerate()
            .map(|(i, a)| (2 * i, Some(2 * i + 1), *a))
            .collect()
    }

    /// §12 の学習中の上限（1 step あたり H2D <= 2・D2H <= 1・ホスト待ち <= 1。チェーン区間は 0）を、
    /// Adam／AdamW × MSE／CE の全組み合わせで等値まで固定する。0 のまま通らないよう、不等式と等値の
    /// 両方を検査する。
    #[test]
    fn adam_training_steps_stay_within_the_section_12_transfer_budget() {
        for opt in [adam_cfg(1e-2, 0.0), adamw_cfg(1e-2, 1e-2)] {
            for ce in [false, true] {
                let (tape, mut store, c) = setup_with(Fault::None, true, false);
                let epochs_total = Xfer {
                    h2d: 0,
                    d2h: 0,
                    waits: 0,
                };
                let mut sum = epochs_total;
                // E = 2・B_t = 3 の合計（x・y の upload は 1 step あたり 2、loss 読み出しは 1）。
                for _ in 0..6 {
                    let (step, chain) =
                        one_step_xfer(&tape, &mut store, &c, &opt, &mlp_steps, D_OUT, ce);
                    assert_eq!(
                        chain,
                        Xfer {
                            h2d: 0,
                            d2h: 0,
                            waits: 0
                        },
                        "チェーン区間は転送・待ち 0"
                    );
                    assert!(
                        step.h2d <= 2 && step.d2h <= 1 && step.waits <= 1,
                        "{step:?}"
                    );
                    assert_eq!(
                        step,
                        Xfer {
                            h2d: 2,
                            d2h: 1,
                            waits: 1
                        },
                        "ce {ce}"
                    );
                    sum.h2d += step.h2d;
                    sum.d2h += step.d2h;
                    sum.waits += step.waits;
                }
                assert_eq!(
                    sum,
                    Xfer {
                        h2d: 12,
                        d2h: 6,
                        waits: 6
                    }
                );
            }
        }
    }

    /// 開始時（新規・持ち越し）と終了時の上限（H2D <= P + S・D2H 0 / D2H <= P + S）。`layers` が 3 層 MLP
    /// （P = 6・S = 12）と bias なし 1 層（P = 1・S = 2。P + S = 3 で上限ちょうど）の両方で検査する。
    #[test]
    fn adam_start_and_end_transfers_stay_within_the_section_12_budget() {
        use crate::optim::resident_train_chain::{export_adam_state, import_adam_state};
        let one_layer = || vec![(0usize, None, Activation::None)];
        let mlp_params = vec![
            t(&[D_IN, D_HID]),
            t(&[D_HID]),
            t(&[D_HID, D_HID]),
            t(&[D_HID]),
            t(&[D_HID, D_OUT]),
            t(&[D_OUT]),
        ];
        let single = vec![t(&[D_IN, D_OUT])];
        type StepsFn = dyn Fn() -> Vec<(usize, Option<usize>, Activation)>;
        let cases: [(&[Tensor<f32>], &StepsFn); 2] =
            [(&mlp_params, &mlp_steps), (&single, &one_layer)];
        for (params, steps_of) in cases {
            for opt in [adam_cfg(1e-2, 0.0), adamw_cfg(1e-2, 1e-2)] {
                let p = params.len();
                let s = 2 * p;
                // 開始（新規）: store の構築は連結 1 回の upload だけで、D2H・待ちは 0。
                let (tape, mut store, c) = setup_params(params);
                let after_new = xfer(&c);
                assert_eq!(
                    after_new,
                    Xfer {
                        h2d: 1,
                        d2h: 0,
                        waits: 0
                    }
                );
                assert!(after_new.h2d <= p + s);
                // 初回 step のモーメント確保は `alloc_zeroed` で、H2D を増やさない。
                let d_out =
                    params.last().unwrap().shape()[params.last().unwrap().shape().len() - 1];
                let (first, _) = one_step_xfer(&tape, &mut store, &c, &opt, steps_of, d_out, false);
                assert_eq!(first.h2d, 2, "モーメントの確保で H2D は増えない");
                one_step_xfer(&tape, &mut store, &c, &opt, steps_of, d_out, false);
                // 終了時: 重みの同期 + 状態の書き出し。
                let before_end = xfer(&c);
                store.sync_to_host(&tape).unwrap();
                let state = export_adam_state(&store, &tape).unwrap().unwrap();
                let end = since(&c, before_end);
                assert_eq!(end.h2d, 0);
                assert!(end.d2h <= p + s, "{end:?} P {p} S {s}");
                // 現状の観測値は重み 1 + m 1 + v 1 の 3 回（待ちも 3 回）だが、これは観測値であって契約ではない。
                // 待ち 1 回への縮約（#4376）などで上限内へ減っても失敗させない。検査するのは §12 の上限と、
                // 禁止方向（終了時の H2D）が 0 であることだけ。待ち回数は観測値の出力にとどめる
                // （§12 の ≤ 1 は一括取得を実装する #4376 で検査する。§13 判断 7 の P + S への定め直しは宣言していない）。
                println!("end-of-fit transfers (observed, not asserted exactly): {end:?}");
                // 開始（持ち越し）: 新しい store の構築 + 状態の取り込み。
                let (tape2, mut store2, c2) = setup_params(params);
                let base = Xfer {
                    h2d: 0,
                    d2h: 0,
                    waits: 0,
                };
                import_adam_state(&mut store2, &tape2, &opt, &state).unwrap();
                let start = since(&c2, base);
                assert!(start.h2d <= p + s, "{start:?} P {p} S {s}");
                // 取り込みは D2H・待ちを起こさない（禁止方向）。H2D の回数は観測値で、上限内なら減ってよい。
                assert_eq!((start.d2h, start.waits), (0, 0), "{start:?}");
                println!("import transfers (observed, not asserted exactly): {start:?}");
            }
        }
    }

    /// `v` が負で `beta*_pow_t` も不整合な state では、`v` の符号エラー（全要素走査）が逐次再現より先に返る
    /// （#4369。両 beta の O(1) 拒否を通過する値の場合。処理量の高い逐次再現を最後に置く）。受理される state は従来どおり往復できる。
    #[test]
    fn import_reports_the_v_sign_before_replaying_the_beta_powers() {
        use crate::nn::optim::state_dict::{
            BETA1_POW_T_KEY, BETA2_POW_T_KEY, FORMAT_VERSION, NUM_SLOTS_KEY, STEP_COUNT_KEY,
            encode_f64_tensor, encode_u16x4_tensor, marker_key, slot_key,
        };
        use crate::optim::resident_train_chain::import_adam_state;
        let (tape, mut store, _c) = setup(Fault::None);
        let hp = AdamConfig::default();
        let layout = store.layout.clone();
        let build = |step: u64, pow1: f64, pow2: f64, v_val: f32| {
            let mut st = std::collections::HashMap::new();
            st.insert(
                marker_key("adam"),
                Tensor::new(vec![FORMAT_VERSION], &[1]).unwrap(),
            );
            st.insert(
                STEP_COUNT_KEY.to_string(),
                encode_u16x4_tensor(step).unwrap(),
            );
            st.insert(
                NUM_SLOTS_KEY.to_string(),
                encode_u16x4_tensor(layout.len() as u64).unwrap(),
            );
            st.insert(
                BETA1_POW_T_KEY.to_string(),
                encode_f64_tensor(pow1).unwrap(),
            );
            st.insert(
                BETA2_POW_T_KEY.to_string(),
                encode_f64_tensor(pow2).unwrap(),
            );
            for (i, l) in layout.iter().enumerate() {
                st.insert(
                    slot_key(i, "m"),
                    Tensor::new(vec![0.0f32; l.numel], &l.shape).unwrap(),
                );
                st.insert(
                    slot_key(i, "v"),
                    Tensor::new(vec![v_val; l.numel], &l.shape).unwrap(),
                );
            }
            st
        };
        let opt = ResidentChainOptimizer::Adam(hp);
        // pow が不整合（step 1 の真値は beta そのもの）かつ v が負。
        let st = build(1, 0.5, 0.5, -1.0);
        let err = import_adam_state(&mut store, &tape, &opt, &st).unwrap_err();
        assert!(format!("{err:?}").contains("negative element"), "{err:?}");
        // v が正なら pow の不整合で拒否される（順序の逆側。メッセージで区別できる）。
        let st = build(1, 0.5, 0.5, 1.0);
        let err = import_adam_state(&mut store, &tape, &opt, &st).unwrap_err();
        assert!(format!("{err:?}").contains("pow_t"), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert!(store.adam_state.is_none() && store.step_count == 0);
        // 真値の state は受理される。
        let st = build(1, f64::from(hp.beta1), f64::from(hp.beta2), 1.0);
        import_adam_state(&mut store, &tape, &opt, &st).unwrap();
        assert_eq!(store.step_count, 1);
    }
    /// 確保版 LayerNorm backward の記録 `(g のレイアウト, dγ の offset, dβ の offset)`。
    type LnBwdRecord = (DeviceMatrixLayout, Option<usize>, Option<usize>);

    /// LayerNorm 位置の期待値 `(構成, backward のレイアウト列, dW 回数, d_input 回数, マスク回数)`。
    type LnCase = (Vec<NodeSpec>, Vec<DeviceMatrixLayout>, usize, usize, usize);

    // ---- イシュー #4387: LayerNorm ノード（記録型モックによる構造・失敗境界・静的検査・再利用） ----

    /// ノード列の宣言（幅は直前の出力幅から導く）。
    #[derive(Clone, Copy, Debug)]
    enum NodeSpec {
        /// `Linear(out)` ＋ 活性化。
        L(usize, Activation),
        /// affine ありの LayerNorm（γ・β）。
        N,
        /// γ だけ・β だけ・affine なしの LayerNorm。
        Gamma,
        Beta,
        Bare,
        /// 残差（`start` は skip 元の入力を持つノードの位置。#4496）。
        R(usize),
    }
    use NodeSpec::{Bare, Beta, Gamma, L, N, R};

    fn eps_ok() -> f32 {
        1e-5
    }

    /// ノード列から param の shape 列（store の slot 順）を作る。
    fn ln_param_shapes(specs: &[NodeSpec]) -> Vec<Vec<usize>> {
        let mut cur = D_IN;
        let mut out = Vec::new();
        for s in specs {
            match *s {
                L(n, _) => {
                    out.push(vec![cur, n]);
                    out.push(vec![n]);
                    cur = n;
                }
                N => {
                    out.push(vec![cur]);
                    out.push(vec![cur]);
                }
                Gamma | Beta => out.push(vec![cur]),
                Bare | R(_) => {}
            }
        }
        out
    }

    fn ln_out_width(specs: &[NodeSpec]) -> usize {
        specs.iter().fold(D_IN, |cur, s| match s {
            L(n, _) => *n,
            _ => cur,
        })
    }

    fn setup_ln(
        fault: Fault,
        into_supported: bool,
        specs: &[NodeSpec],
    ) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault,
            into_supported,
            into_stale: false,
        }));
        let ps: Vec<Tensor<f32>> = ln_param_shapes(specs).iter().map(|s| t(s)).collect();
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    /// `specs` から `ResidentChainNode` 列を組んで 1 step（`_once`。待機なし）走らせる。
    fn run_nodes_eps(
        tape: &Tape,
        store: &mut DeviceParamStore,
        specs: &[NodeSpec],
        eps: f32,
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        let x = store.upload_resident_input(tape, &t(&[M, D_IN])).unwrap();
        let y = store
            .upload_resident_input(tape, &t(&[M, ln_out_width(specs)]))
            .unwrap();
        run_nodes_io(tape, store, &x, &y, specs, eps, config)
    }

    fn run_nodes_io(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        specs: &[NodeSpec],
        eps: f32,
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        run_nodes_io_opt(
            tape,
            store,
            (x, y),
            specs,
            eps,
            &ResidentChainOptimizer::Sgd(*config),
            false,
        )
    }

    /// optimizer と `optimizer_entry` を指定できる版（#4490。ノード版 optimizer 選択入口の相当）。
    fn run_nodes_io_opt(
        tape: &Tape,
        store: &mut DeviceParamStore,
        (x, y): (&ResidentInput, &ResidentInput),
        specs: &[NodeSpec],
        eps: f32,
        optimizer: &ResidentChainOptimizer,
        optimizer_entry: bool,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let mut nodes = Vec::new();
        let mut slot = 0;
        for s in specs {
            match *s {
                L(_, act) => {
                    nodes.push(ResidentChainNode::Linear {
                        weight: &leaves[slot],
                        bias: Some(&leaves[slot + 1]),
                        act,
                    });
                    slot += 2;
                }
                N => {
                    nodes.push(ResidentChainNode::LayerNorm {
                        weight: Some(&leaves[slot]),
                        bias: Some(&leaves[slot + 1]),
                        eps,
                    });
                    slot += 2;
                }
                Gamma => {
                    nodes.push(ResidentChainNode::LayerNorm {
                        weight: Some(&leaves[slot]),
                        bias: None,
                        eps,
                    });
                    slot += 1;
                }
                Beta => {
                    nodes.push(ResidentChainNode::LayerNorm {
                        weight: None,
                        bias: Some(&leaves[slot]),
                        eps,
                    });
                    slot += 1;
                }
                Bare => nodes.push(ResidentChainNode::LayerNorm {
                    weight: None,
                    bias: None,
                    eps,
                }),
                R(start) => nodes.push(ResidentChainNode::Residual { start }),
            }
        }
        let mode = ChainMode {
            optimizer,
            loss_kind: ChainLoss::Mse,
            optimizer_entry,
        };
        store.train_step_device_chain_nodes_once(tape, x, y, &nodes, mode, true)
    }

    fn run_nodes(
        tape: &Tape,
        store: &mut DeviceParamStore,
        specs: &[NodeSpec],
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        run_nodes_eps(tape, store, specs, eps_ok(), config)
    }

    fn ln_bwd_log(c: &Counters) -> Vec<LnBwdRecord> {
        c.ln_bwd_log.lock().unwrap().clone()
    }

    const RM: DeviceMatrixLayout = DeviceMatrixLayout::RowMajor;
    const TR: DeviceMatrixLayout = DeviceMatrixLayout::Transposed;

    /// 中間 LayerNorm: 部品の呼び出し回数・LayerNorm backward の勾配レイアウト（直後が Linear なら転置格納）と
    /// γ・β の offset（連結バッファ内の slot の offset）。
    #[test]
    fn ln_middle_node_encodes_parts_with_transposed_upstream_gradient() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let (tape, mut store, c) = setup_ln(Fault::None, false, &specs);
        run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.forward), 2);
        assert_eq!(count(&c.ln_fwd), 1);
        assert_eq!(count(&c.ln_bwd), 1);
        assert_eq!(count(&c.dw), 2);
        assert_eq!(count(&c.lhs), 1, "第 1 層の d_input は作らない");
        assert_eq!(
            count(&c.mask),
            1,
            "LayerNorm の dx に直前の ReLU マスクを掛ける"
        );
        assert_eq!(count(&c.sgd), 1);
        // slot: w1(0)・b1(1)・γ(2)・β(3)・w2(4)・b2(5)。連結バッファ内の offset は slot の配置と同じ。
        let g_off = store.layout[2].offset;
        let b_off = store.layout[3].offset;
        assert_eq!(ln_bwd_log(&c), vec![(TR, Some(g_off), Some(b_off))]);
        assert_eq!(store.step_count, 1);
    }

    /// 末尾 LayerNorm（dPred が行優先のまま LayerNorm backward へ入る）・単体・先頭・連続・活性化なし Linear。
    #[test]
    fn ln_position_variants_encode_expected_gradient_layouts() {
        // (構成, LayerNorm backward のレイアウト列〈生成順＝後ろから〉, dW 回数, d_input 回数, マスク回数)
        let cases: Vec<LnCase> = vec![
            (vec![L(5, Activation::Relu), N], vec![RM], 1, 0, 1),
            (vec![N], vec![RM], 0, 0, 0),
            (
                vec![N, L(5, Activation::Relu), L(2, Activation::None)],
                vec![TR],
                2,
                2,
                1,
            ),
            (vec![L(5, Activation::Relu), N, N], vec![RM, RM], 1, 0, 1),
            (
                vec![L(5, Activation::None), N, L(2, Activation::None)],
                vec![TR],
                2,
                1,
                0,
            ),
        ];
        for (specs, layouts, dw, lhs, mask) in cases {
            let (tape, mut store, c) = setup_ln(Fault::None, false, &specs);
            run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap();
            let got: Vec<_> = ln_bwd_log(&c).iter().map(|(l, _, _)| *l).collect();
            assert_eq!(got, layouts, "{specs:?}");
            assert_eq!(count(&c.dw), dw, "{specs:?} dW");
            assert_eq!(count(&c.lhs), lhs, "{specs:?} d_input");
            assert_eq!(count(&c.mask), mask, "{specs:?} mask");
            assert_eq!(count(&c.sgd), 1, "{specs:?}");
            assert_eq!(store.step_count, 1, "{specs:?}");
        }
    }

    /// affine なし・片側だけの LayerNorm もノード型の契約として通り、offset は存在する側だけ渡る。
    #[test]
    fn ln_without_affine_passes_only_the_present_offsets() {
        for (specs, expect) in [
            (vec![L(5, Activation::Relu), Bare], (false, false)),
            (vec![L(5, Activation::Relu), Gamma], (true, false)),
            (vec![L(5, Activation::Relu), Beta], (false, true)),
        ] {
            let (tape, mut store, c) = setup_ln(Fault::None, false, &specs);
            run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap();
            let log = ln_bwd_log(&c);
            assert_eq!(log.len(), 1, "{specs:?}");
            assert_eq!(
                (log[0].1.is_some(), log[0].2.is_some()),
                expect,
                "{specs:?}"
            );
        }
    }

    /// affine なしの LayerNorm は勾配バッファへ書かないため、その後の最初の dW の `Unsupported` や capture 衝突は
    /// 書き込み前の失敗のまま扱われ、poison せず再試行も省かれない（#4387 レビュー指摘）。
    #[test]
    fn bare_ln_does_not_mark_gradients_written() {
        let specs = [L(5, Activation::Relu), Bare];
        let (tape, mut store, _c) = setup_ln(Fault::FirstDwUnsupported, false, &specs);
        let err = run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
    }

    /// 末尾 LayerNorm の backward が `Unsupported`（最初の勾配書き込みより前）: そのまま返り、poison せず、
    /// params・velocity・`step_count`・`sgd_used` が不変。中間バッファは GPU 完了まで保持する。
    #[test]
    fn ln_trailing_backward_unsupported_is_a_pre_write_failure() {
        let specs = [L(5, Activation::Relu), N];
        let (tape, mut store, c) = setup_ln(Fault::LnBwdUnsupported, false, &specs);
        let err = run_nodes(&tape, &mut store, &specs, &cfg(0.9)).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        assert!(store.velocity.is_none());
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(count(&c.dw), 0, "勾配は書いていない");
        // forward 出力 2 + dPred + loss が退避される（encode 済みの GPU 作業が触れうる）。
        assert!(
            store.train_chain_hold.len() >= 4,
            "{}",
            store.train_chain_hold.len()
        );
    }

    /// 中間 LayerNorm の backward が `Unsupported`（最初の dW の後）: `KernelLaunchFailed` へ変換して区別し、
    /// store は poison される。SGD 段には到達しない。
    #[test]
    fn ln_middle_backward_unsupported_after_write_is_converted_and_poisons() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let (tape, mut store, c) = setup_ln(Fault::LnBwdUnsupported, false, &specs);
        let err = run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        // forward 出力 3・dPred・loss・d_input が退避される。
        assert!(
            store.train_chain_hold.len() >= 6,
            "{}",
            store.train_chain_hold.len()
        );
    }

    /// #4490: ノード列 × Adam／AdamW は Adam 部品を 1 step に 1 回だけ呼び、SGD 部品・capture を使わない。
    #[test]
    fn node_chain_adam_issues_one_adam_part_per_step() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        for opt in [adam_cfg(1e-2, 0.0), adamw_cfg(1e-2, 1e-2)] {
            let (tape, mut store, c) = setup_ln(Fault::None, true, &specs);
            let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
            let y = store
                .upload_resident_input(&tape, &t(&[M, ln_out_width(&specs)]))
                .unwrap();
            for step in 1..=2usize {
                run_nodes_io_opt(&tape, &mut store, (&x, &y), &specs, eps_ok(), &opt, true)
                    .unwrap();
                assert_eq!(count(&c.adam), step);
            }
            assert_eq!(count(&c.sgd), 0);
            assert_eq!(count(&c.cap_calls), 0, "Adam 系は capture を試さない");
            assert!(!store.sgd_used);
            assert!(store.adam_m.is_some() && store.adam_v.is_some());
            store.check_not_poisoned().unwrap();
        }
    }

    /// #4490: Adam 履歴つき store へのノード版 SGD は、部品を呼ぶ前に拒否され store は変わらない。
    #[test]
    fn node_chain_sgd_after_adam_is_rejected_before_any_part() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let (tape, mut store, c) = setup_ln(Fault::None, true, &specs);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store
            .upload_resident_input(&tape, &t(&[M, ln_out_width(&specs)]))
            .unwrap();
        let adam = adam_cfg(1e-2, 0.0);
        run_nodes_io_opt(&tape, &mut store, (&x, &y), &specs, eps_ok(), &adam, true).unwrap();
        let (steps, dw) = (store.step_count, count(&c.dw));
        let sgd = ResidentChainOptimizer::Sgd(cfg(0.0));
        let err = run_nodes_io_opt(&tape, &mut store, (&x, &y), &specs, eps_ok(), &sgd, true)
            .unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
        assert_eq!(store.step_count, steps);
        assert_eq!(count(&c.dw), dw, "部品は呼ばれない");
        assert_eq!(count(&c.sgd), 0);
        store.check_not_poisoned().unwrap();
    }

    /// #4490: 書き込み後の LayerNorm backward の `Unsupported` は Adam でも `KernelLaunchFailed` へ変換され、
    /// Adam 段には到達しない。
    #[test]
    fn node_chain_adam_converts_post_write_unsupported() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let (tape, mut store, c) = setup_ln(Fault::LnBwdUnsupported, false, &specs);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store
            .upload_resident_input(&tape, &t(&[M, ln_out_width(&specs)]))
            .unwrap();
        let err = run_nodes_io_opt(
            &tape,
            &mut store,
            (&x, &y),
            &specs,
            eps_ok(),
            &adam_cfg(1e-2, 0.0),
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert_eq!(count(&c.adam), 0);
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
    }

    /// LayerNorm forward の `Unsupported` は書き込み前の失敗（forward はどの勾配書き込みよりも前）。
    #[test]
    fn ln_forward_unsupported_is_a_pre_write_failure() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let (tape, mut store, c) = setup_ln(Fault::LnFwdUnsupported, false, &specs);
        let err = run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
        assert_eq!(count(&c.dw), 0);
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(
            store.train_chain_hold.len(),
            1,
            "encode 済みの Linear 出力を保持する"
        );
    }

    /// 静的検査: 位置規則・eps・形状・被覆・weight tying・hidden 不一致。
    #[test]
    fn ln_plan_rejects_invalid_node_lists_before_any_write() {
        // 活性化なしの Linear の直後が Linear: 従来どおり `Unsupported`。直後が LayerNorm なら通る。
        let (tape, mut store, c) = setup_ln(
            Fault::None,
            false,
            &[L(5, Activation::None), L(2, Activation::None)],
        );
        let r = run_nodes(
            &tape,
            &mut store,
            &[L(5, Activation::None), L(2, Activation::None)],
            &cfg(0.0),
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_eq!(count(&c.forward), 0);
        // eps は有限かつ 0 以上。
        let specs = [L(5, Activation::Relu), N];
        for eps in [f32::NAN, f32::INFINITY, -1.0] {
            let (tape, mut store, c) = setup_ln(Fault::None, false, &specs);
            let r = run_nodes_eps(&tape, &mut store, &specs, eps, &cfg(0.0));
            assert!(
                matches!(r, Err(BackendError::InvalidArgument(_))),
                "{eps}: {r:?}"
            );
            assert_eq!(count(&c.forward), 0);
        }
        // γ の shape が直前の出力幅と違う（hidden 不一致）: store を別構成で作って渡す。
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault: Fault::None,
            into_supported: false,
            into_stale: false,
        }));
        let ps = [t(&[D_IN, 5]), t(&[5]), t(&[4]), t(&[4])];
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let mut store = DeviceParamStore::new(&tape, &refs).unwrap();
        let r = run_nodes(&tape, &mut store, &[L(5, Activation::Relu), N], &cfg(0.0));
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        assert_eq!(count(&c.forward), 0);
        // LayerNorm の slot を覆わない（Bare の LayerNorm なのに store に γ・β がある）: `Unsupported`。
        let (tape, mut store, _c) = setup_ln(Fault::None, false, &[L(5, Activation::Relu), N]);
        let r = run_nodes_via_leaves(&tape, &mut store, |leaves| {
            vec![
                ResidentChainNode::Linear {
                    weight: &leaves[0],
                    bias: Some(&leaves[1]),
                    act: Activation::Relu,
                },
                ResidentChainNode::LayerNorm {
                    weight: None,
                    bias: None,
                    eps: eps_ok(),
                },
            ]
        });
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // weight tying（同じ γ を 2 つの LayerNorm で共有）。
        let (tape, mut store, _c) = setup_ln(Fault::None, false, &[L(5, Activation::Relu), N]);
        let r = run_nodes_via_leaves(&tape, &mut store, |leaves| {
            vec![
                ResidentChainNode::Linear {
                    weight: &leaves[0],
                    bias: Some(&leaves[1]),
                    act: Activation::Relu,
                },
                ResidentChainNode::LayerNorm {
                    weight: Some(&leaves[2]),
                    bias: Some(&leaves[3]),
                    eps: eps_ok(),
                },
                ResidentChainNode::LayerNorm {
                    weight: Some(&leaves[2]),
                    bias: None,
                    eps: eps_ok(),
                },
            ]
        });
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    }

    /// 任意のノード列（leaves から組む）を `_once` で走らせる。
    fn run_nodes_via_leaves<'t>(
        tape: &'t Tape,
        store: &mut DeviceParamStore,
        build: impl for<'a> Fn(&'a [ResidentLeaf<'t>]) -> Vec<ResidentChainNode<'a, 't>>,
    ) -> Result<TrainStepLoss, BackendError> {
        let x = store.upload_resident_input(tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(tape, &t(&[M, 5])).unwrap();
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let nodes = build(&leaves);
        let mode = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(cfg(0.0)),
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, &x, &y, &nodes, mode, true)
    }

    /// 新しい位置述語は、Linear だけの列（`next_is_layer_norm == false`）では従来の
    /// `check_chain_layer_activation` と判定（成否）が一致する。
    #[test]
    fn node_activation_predicate_matches_the_linear_only_predicate() {
        let acts = [
            Activation::None,
            Activation::Relu,
            Activation::Sigmoid,
            Activation::Tanh,
            Activation::Gelu,
        ];
        for act in acts {
            for is_last in [false, true] {
                for allow in [false, true] {
                    let old = check_chain_layer_activation(0, act, is_last, allow).is_ok();
                    let new = check_node_activation(0, act, is_last, false, allow).is_ok();
                    assert_eq!(old, new, "{act:?} last={is_last} allow={allow}");
                }
            }
        }
        // 直後が LayerNorm なら活性化なしを許す（それ以外の判定は従来どおり）。
        assert!(check_node_activation(0, Activation::None, false, true, true).is_ok());
        assert!(check_node_activation(0, Activation::None, false, false, true).is_err());
        assert!(check_node_activation(0, Activation::Relu, false, true, false).is_ok());
    }

    /// `ChainStep` 列の既存入口は、`steps_as_nodes` を経由しても従来と同じ計画（`Linear` だけ）になる。
    #[test]
    fn linear_only_node_kinds_are_all_zero() {
        let (tape, mut store, _c) = setup(Fault::None);
        run(&tape, &mut store, &ACTS, &cfg(0.0)).unwrap();
        let b = store.train_chain_bufs.as_ref().unwrap();
        assert_eq!(
            b.key.2,
            vec![0u8, 0, 0],
            "Linear だけの鍵は従来と同値（種別は全て 0）"
        );
        assert!(b.ln_dx.is_empty());
    }

    /// LayerNorm を含むチェーンは Graph capture を試さない（capture 本体は LayerNorm 部品を持たない）。
    #[test]
    fn ln_chain_never_tries_capture() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let (tape, mut store, c) = setup_ln(Fault::None, true, &specs);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, 2])).unwrap();
        run_nodes_io(&tape, &mut store, &x, &y, &specs, eps_ok(), &cfg(0.0)).unwrap();
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        for _ in 0..3 {
            run_nodes_io(&tape, &mut store, &x, &y, &specs, eps_ok(), &cfg(0.0)).unwrap();
        }
        assert_eq!(count(&c.cap_calls), 0);
        assert_eq!(count(&c.sgd), 4);
    }

    /// 再利用: 同じノード列の 2 step 目以降は LayerNorm の出力・dx を `_into` で再利用し（確保版の呼び出しは
    /// 増えない）、ノード種別の並びが変わると作り直す。
    #[test]
    fn ln_buffers_are_reused_in_steady_state_and_rebuilt_when_kinds_change() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let (tape, mut store, c) = setup_ln(Fault::None, true, &specs);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, 2])).unwrap();
        run_nodes_io(&tape, &mut store, &x, &y, &specs, eps_ok(), &cfg(0.0)).unwrap();
        let (fwd1, bwd1) = (count(&c.ln_fwd), count(&c.ln_bwd));
        assert_eq!((fwd1, bwd1), (1, 1), "初回は確保版で確保して能力を確定する");
        for _ in 0..2 {
            run_nodes_io(&tape, &mut store, &x, &y, &specs, eps_ok(), &cfg(0.0)).unwrap();
        }
        assert_eq!(
            (count(&c.ln_fwd), count(&c.ln_bwd)),
            (fwd1, bwd1),
            "定常は `_into` だけ（確保版を呼ばない）"
        );
        assert_eq!(
            count(&c.ln_into),
            2 + 2 * 2,
            "初回プローブ 2 回 + 2 step × 2 部品"
        );
        let b = store.train_chain_bufs.as_ref().unwrap();
        assert_eq!(b.key.2, vec![0u8, 2, 0]);
        assert_eq!((b.ln_dx.len(), b.outs.len()), (1, 3));
    }

    /// CU-5（LayerNorm backward の dγ・dβ は**上書き**）の契約が、step 間で再利用される勾配連結バッファの上で
    /// 成り立つこと（#4563）。連結バッファは 2 step 目以降ゼロ化されず再利用されるため、部品が `+=` だったり
    /// チェーンが前の step の値へ加算する前提を持つと、SGD が見る dγ・dβ が step ごとの書き込み値からずれる。
    /// モックは呼び出し回数 `k` に対し `k + 0.5` を上書きするので、各 step の SGD が見た範囲は `k + 0.5` と
    /// **等しく**（前の step の値との和にならない）、確保版・`_into` 版の両入口で成り立つ。
    /// 手元の変異確認: モックを `+=` に変えると 2 step 目以降の値が `k + 0.5 + 前回値` となりこのテストは失敗する。
    /// 数値面の裏づけは facade の `train_step_chain_layer_norm_tests_4387`（複数 step で Tape と bit 一致）と
    /// CUDA の `#[ignore]` 実機テスト（実機は #4509。本テストは契約の構造だけを見る）。
    #[test]
    fn ln_backward_overwrite_contract_holds_across_reused_grad_buffer() {
        for into_supported in [false, true] {
            let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
            let (tape, mut store, c) = setup_ln(Fault::None, into_supported, &specs);
            c.ln_overwrite.store(true, Ordering::SeqCst);
            let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
            let y = store.upload_resident_input(&tape, &t(&[M, 2])).unwrap();
            let g_off = store.layout[2].offset;
            let b_off = store.layout[3].offset;
            let hidden = 5;
            let mut allocs = Vec::new();
            let steps = 3;
            for _ in 0..steps {
                run_nodes_io(&tape, &mut store, &x, &y, &specs, eps_ok(), &cfg(0.0)).unwrap();
                allocs.push(count(&c.alloc));
            }
            let grads = c.sgd_grads.lock().unwrap().clone();
            assert_eq!(grads.len(), steps, "into_supported={into_supported}");
            // 初回 step は確保版の後に `_into` の能力プローブも書くため、SGD が見るべき値は「その時点までの
            // 最後の書き込み」= `(書き込み回数 - 1) + 0.5`。書き込み回数は step ごとに必ず増える。
            let mut prev_writes = 0;
            for (step, (writes, g)) in grads.iter().enumerate() {
                assert!(
                    *writes > prev_writes,
                    "step={step}: LayerNorm backward が書いていない"
                );
                prev_writes = *writes;
                let want = (*writes - 1) as f32 + 0.5;
                for off in [g_off, b_off] {
                    assert!(
                        g[off..off + hidden].iter().all(|&e| e == want),
                        "into_supported={into_supported} step={step}: 上書きされた値 {want} と一致しない（前の step の値が混ざっている）: {:?}",
                        &g[off..off + hidden]
                    );
                }
            }
            if into_supported {
                assert_eq!(
                    allocs[1], allocs[2],
                    "定常状態では勾配バッファを再利用し新規確保しない"
                );
            }
        }
    }

    /// 構成だけが変わる step（ノード種別の並びが変わる）でも古い形状のバッファを読まず、動く。
    #[test]
    fn ln_chain_with_changed_node_kinds_runs_with_fresh_buffers() {
        let a = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let b = [L(5, Activation::None), N, L(2, Activation::None)];
        // 同じ shape の param 構成（L(5)→N→L(2)）なので同じ store を使える。
        let (tape, mut store, _c) = setup_ln(Fault::None, true, &a);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, 2])).unwrap();
        for specs in [&a[..], &b[..], &a[..], &b[..]] {
            run_nodes_io(&tape, &mut store, &x, &y, specs, eps_ok(), &cfg(0.9)).unwrap();
        }
        assert_eq!(store.step_count, 4);
        store.check_not_poisoned().unwrap();
    }

    // ---- イシュー #4380: 常駐チェーンの Conv2d forward（検証入口）----------------------------------
    // Rec は Conv2d の部品を実装しない（既定の `Unsupported`）。数値の比較は facade の CPU テストが担い、
    // ここでは「拒否が演算の発行前に型付きエラーで起きる」「部品が `Unsupported` のときホストへ落とさず
    // poison もしない」「Linear だけの層列は既存入口と同じ結果」を固定する。

    use crate::optim::device_store::{
        ResidentChainLayer, ResidentEvalWant, evaluate_device_chain_layers,
        evaluate_device_chain_loss,
    };

    fn conv_params() -> fandhe_ai_tensor_core::Conv2dParams {
        fandhe_ai_tensor_core::Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap()
    }

    /// Conv2d(2→3) → Conv2d(3→2) の store（bias あり）と、入力 `[2, 2, 6, 6]`・目標 `[2, 2, 6, 6]`。
    fn conv_setup() -> (
        Tape,
        DeviceParamStore,
        Arc<Counters>,
        ResidentInput,
        ResidentInput,
    ) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault: Fault::None,
            into_supported: false,
            into_stale: false,
        }));
        let ps = [t(&[3, 2, 3, 3]), t(&[3]), t(&[2, 3, 3, 3]), t(&[2])];
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        let x = store
            .upload_resident_input(&tape, &t(&[2, 2, 6, 6]))
            .unwrap();
        let y = store
            .upload_resident_input(&tape, &t(&[2, 2, 6, 6]))
            .unwrap();
        (tape, store, c, x, y)
    }

    fn conv_layers<'a, 't>(
        leaves: &'a [crate::optim::device_store::ResidentLeaf<'t>],
        acts: [Activation; 2],
    ) -> Vec<ResidentChainLayer<'a, 't>> {
        (0..2)
            .map(|i| ResidentChainLayer::Conv2d {
                weight: &leaves[2 * i],
                bias: Some(&leaves[2 * i + 1]),
                params: conv_params(),
                act: acts[i],
            })
            .collect()
    }

    fn eval_layers(
        tape: &Tape,
        store: &DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        layers: &[ResidentChainLayer<'_, '_>],
        loss: ResidentChainLoss,
        want: ResidentEvalWant,
    ) -> Result<crate::optim::device_store::train_chain_optim::InnerEval, BackendError> {
        evaluate_device_chain_layers(store, tape, x, y, layers, loss, want)
    }

    fn assert_nothing_issued(c: &Counters, store: &DeviceParamStore) {
        assert_eq!(count(&c.forward), 0, "Linear の部品は呼ばない");
        assert_eq!(count(&c.mse), 0, "損失部品へ届かない");
        assert_eq!(count(&c.ce), 0);
        assert_eq!(count(&c.into_calls), 0, "scratch 再利用（_into）を試さない");
        assert_eq!(count(&c.cap_calls), 0, "Graph capture を試さない");
        assert!(!store.poisoned.load(Ordering::SeqCst));
        assert_eq!(store.step_count, 0);
    }

    /// 部品が `Unsupported`（Conv2d の既定）なら、そのまま返し、ホスト計算へ落とさず、store を汚さない。
    #[test]
    fn conv_chain_returns_unsupported_from_the_part_without_host_fallback() {
        let (tape, store, c, x, y) = conv_setup();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let layers = conv_layers(&leaves, [Activation::Relu, Activation::None]);
        let downloads = count(&c.download);
        let r = eval_layers(
            &tape,
            &store,
            &x,
            &y,
            &layers,
            ResidentChainLoss::Mse,
            ResidentEvalWant::default(),
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_nothing_issued(&c, &store);
        assert_eq!(count(&c.download), downloads, "読み戻しへ進まない");
    }

    /// イシュー #4493: Conv 系（MaxPool2d・Flatten）を含む列は Linear だけの列として素通りしない。
    /// Conv2d 始まりでない列・Flatten で終わる列は演算の発行前に `Unsupported`。Conv→Pool→Flatten→Linear は
    /// 計画段階（weight の形状検査）で型付きエラーになり、Linear・損失部品へ届かず、ホストへ落ちず、poison もしない。
    /// 部品の `Unsupported` の透過は CPU 実機の parity テスト側で担う。
    #[test]
    fn conv_family_chain_is_never_evaluated_as_linear_only() {
        let (tape, store, c, x, y) = conv_setup();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let pool = || ResidentChainLayer::MaxPool2d {
            params: fandhe_ai_tensor_core::Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap(),
        };
        let flat = || ResidentChainLayer::Flatten {
            start_dim: 1,
            end_dim: 3,
        };
        let lin = || ResidentChainLayer::Linear {
            weight: &leaves[2],
            bias: None,
            act: Activation::None,
        };
        let conv = || ResidentChainLayer::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: conv_params(),
            act: Activation::None,
        };
        let mse = ResidentChainLoss::Mse;
        let want = ResidentEvalWant::default();
        for (name, layers) in [
            ("flatten, linear", vec![flat(), lin()]),
            ("pool, linear", vec![pool(), lin()]),
            ("pool", vec![pool()]),
            ("conv, flatten", vec![conv(), flat()]),
        ] {
            let r = eval_layers(&tape, &store, &x, &y, &layers, mse, want);
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "{name}: {r:?}"
            );
            assert_nothing_issued(&c, &store);
        }
        // Conv → Pool → Flatten → Linear（store の Linear weight は rank 4 のため形状検査で止まる）。
        let layers = vec![conv(), pool(), flat(), lin()];
        let downloads = count(&c.download);
        let _ = eval_layers(&tape, &store, &x, &y, &layers, mse, want);
        assert_nothing_issued(&c, &store);
        assert_eq!(count(&c.download), downloads, "読み戻しへ進まない");
    }

    /// 静的検査で拒否するもの（演算の発行前・型付きエラー）。
    #[test]
    fn conv_chain_rejects_unsupported_shapes_before_any_device_op() {
        let (tape, store, c, x, y) = conv_setup();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let ok = [Activation::Relu, Activation::None];
        let mse = ResidentChainLoss::Mse;
        let want = ResidentEvalWant::default();
        let run = |layers: &[ResidentChainLayer<'_, '_>],
                   x: &ResidentInput,
                   y: &ResidentInput,
                   loss,
                   want| eval_layers(&tape, &store, x, y, layers, loss, want);

        // 未対応の活性化。
        let layers = conv_layers(&leaves, [Activation::Sigmoid, Activation::None]);
        let r = run(&layers, &x, &y, mse, want);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // Flatten を挟まない Conv2d → Linear は `Unsupported`（Flatten 経由は #4493 の別テスト）。
        let mixed = [
            ResidentChainLayer::Conv2d {
                weight: &leaves[0],
                bias: Some(&leaves[1]),
                params: conv_params(),
                act: Activation::None,
            },
            ResidentChainLayer::Linear {
                weight: &leaves[2],
                bias: None,
                act: Activation::None,
            },
        ];
        let r = run(&mixed, &x, &y, mse, want);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // Linear → Conv2d。
        let mixed = [
            ResidentChainLayer::Linear {
                weight: &leaves[2],
                bias: None,
                act: Activation::None,
            },
            ResidentChainLayer::Conv2d {
                weight: &leaves[0],
                bias: Some(&leaves[1]),
                params: conv_params(),
                act: Activation::None,
            },
        ];
        let r = run(&mixed, &x, &y, mse, want);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        let layers = conv_layers(&leaves, ok);
        // CrossEntropy・予測クラス（最終出力が rank 4）。
        let r = run(&layers, &x, &y, ResidentChainLoss::CrossEntropyMean, want);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        let r = run(
            &layers,
            &x,
            &y,
            mse,
            ResidentEvalWant {
                classes: true,
                logits: false,
            },
        );
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // x の rank・Cin の不一致。
        let x3 = store.upload_resident_input(&tape, &t(&[2, 6, 6])).unwrap();
        let r = run(&layers, &x3, &y, mse, want);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        let x_cin = store
            .upload_resident_input(&tape, &t(&[2, 3, 6, 6]))
            .unwrap();
        let r = run(&layers, &x_cin, &y, mse, want);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // 目標の形状が最終出力と違う。
        let y_bad = store
            .upload_resident_input(&tape, &t(&[2, 2, 6, 5]))
            .unwrap();
        let r = run(&layers, &x, &y_bad, mse, want);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // 空バッチ。
        let x0 = store
            .upload_resident_input(&tape, &t(&[0, 2, 6, 6]))
            .unwrap();
        let y0 = store
            .upload_resident_input(&tape, &t(&[0, 2, 6, 6]))
            .unwrap();
        let r = run(&layers, &x0, &y0, mse, want);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // params の kernel と weight が食い違う。
        let bad_params =
            fandhe_ai_tensor_core::Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let bad = [ResidentChainLayer::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: bad_params,
            act: Activation::None,
        }];
        let r = run(&bad, &x, &y, mse, want);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        assert_nothing_issued(&c, &store);
    }

    // ---- イシュー #4389: 常駐チェーンの MultiheadAttention forward（検証入口）-----------------------
    // Rec は MHA の部品を実装しない（既定の `Unsupported`）。数値の比較は backend-cpu の統合テスト
    // （`tests/mha_device_parity.rs`）が担い、ここでは拒否が演算の発行前に型付きエラーで起きること・
    // 部品が `Unsupported` のときホストへ落ちず poison もしないこと・Conv2d／Linear との混在拒否を固定する。

    /// MHA（E = 8・bias あり）1 層ぶんの store と、入力・目標 `[2, 3, 8]`。最後の 2 本は混在用の Conv2d
    /// weight `[3, 2, 3, 3]` と Linear weight `[8, 8]`。
    fn mha_setup() -> (
        Tape,
        DeviceParamStore,
        Arc<Counters>,
        ResidentInput,
        ResidentInput,
    ) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault: Fault::None,
            into_supported: false,
            into_stale: false,
        }));
        let ps = [
            t(&[8, 8]),
            t(&[8]),
            t(&[8, 8]),
            t(&[8]),
            t(&[8, 8]),
            t(&[8]),
            t(&[8, 8]),
            t(&[8]),
            t(&[3, 2, 3, 3]),
            t(&[8, 8]),
        ];
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        let x = store.upload_resident_input(&tape, &t(&[2, 3, 8])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[2, 3, 8])).unwrap();
        (tape, store, c, x, y)
    }

    fn mha_layer<'a, 't>(
        leaves: &'a [crate::optim::device_store::ResidentLeaf<'t>],
        heads: usize,
        bias: bool,
    ) -> ResidentChainLayer<'a, 't> {
        let b = |i: usize| bias.then(|| &leaves[i]);
        ResidentChainLayer::MultiheadAttention {
            q_weight: &leaves[0],
            q_bias: b(1),
            k_weight: &leaves[2],
            k_bias: b(3),
            v_weight: &leaves[4],
            v_bias: b(5),
            out_weight: &leaves[6],
            out_bias: b(7),
            num_heads: heads,
        }
    }

    /// 部品が `Unsupported`（MHA の既定）なら、そのまま返し、ホスト計算へ落とさず、store を汚さない。
    #[test]
    fn mha_chain_returns_unsupported_from_the_part_without_host_fallback() {
        let (tape, store, c, x, y) = mha_setup();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let layers = [mha_layer(&leaves, 2, true)];
        let downloads = count(&c.download);
        let r = eval_layers(
            &tape,
            &store,
            &x,
            &y,
            &layers,
            ResidentChainLoss::Mse,
            ResidentEvalWant::default(),
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_nothing_issued(&c, &store);
        assert_eq!(count(&c.download), downloads, "読み戻しへ進まない");
    }

    /// 静的検査で拒否するもの（演算の発行前・型付きエラー）。
    #[test]
    fn mha_chain_rejects_unsupported_before_any_device_op() {
        let (tape, store, c, x, y) = mha_setup();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let mse = ResidentChainLoss::Mse;
        let want = ResidentEvalWant::default();
        let run = |layers: &[ResidentChainLayer<'_, '_>],
                   x: &ResidentInput,
                   y: &ResidentInput,
                   loss,
                   want| eval_layers(&tape, &store, x, y, layers, loss, want);
        let lin = || ResidentChainLayer::Linear {
            weight: &leaves[9],
            bias: None,
            act: Activation::None,
        };
        let conv = || ResidentChainLayer::Conv2d {
            weight: &leaves[8],
            bias: None,
            params: conv_params(),
            act: Activation::None,
        };
        // Conv2d との混在（どちらの順でも）。Linear との混在は #4492 から `dense_seq_eval` が受理する。
        for layers in [
            vec![mha_layer(&leaves, 2, true), conv()],
            vec![conv(), mha_layer(&leaves, 2, true)],
        ] {
            let r = run(&layers, &x, &y, mse, want);
            assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        }
        let one = [mha_layer(&leaves, 2, true)];
        // CrossEntropy・予測クラス。
        let r = run(&one, &x, &y, ResidentChainLoss::CrossEntropyMean, want);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        let r = run(
            &one,
            &x,
            &y,
            mse,
            ResidentEvalWant {
                classes: true,
                logits: false,
            },
        );
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // E % H != 0・H == 0。
        for h in [3usize, 0] {
            let r = run(&[mha_layer(&leaves, h, true)], &x, &y, mse, want);
            assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        }
        // bias の混在（q だけ bias なし）。
        let mixed = [ResidentChainLayer::MultiheadAttention {
            q_weight: &leaves[0],
            q_bias: None,
            k_weight: &leaves[2],
            k_bias: Some(&leaves[3]),
            v_weight: &leaves[4],
            v_bias: Some(&leaves[5]),
            out_weight: &leaves[6],
            out_bias: Some(&leaves[7]),
            num_heads: 2,
        }];
        let r = run(&mixed, &x, &y, mse, want);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // x の rank・E の不一致・目標の形状違い・空バッチ。
        let x2 = store.upload_resident_input(&tape, &t(&[3, 8])).unwrap();
        let r = run(&one, &x2, &y, mse, want);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        let x6 = store.upload_resident_input(&tape, &t(&[2, 3, 6])).unwrap();
        let r = run(&one, &x6, &y, mse, want);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        let y_bad = store.upload_resident_input(&tape, &t(&[2, 4, 8])).unwrap();
        let r = run(&one, &x, &y_bad, mse, want);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        let x0 = store.upload_resident_input(&tape, &t(&[0, 3, 8])).unwrap();
        let y0 = store.upload_resident_input(&tape, &t(&[0, 3, 8])).unwrap();
        let r = run(&one, &x0, &y0, mse, want);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // `[lin, mha]`（#4492）: 先頭 Linear に rank 3 の x は演算の発行前に InvalidArgument。
        let r = run(&[lin(), mha_layer(&leaves, 2, true)], &x, &y, mse, want);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        assert_nothing_issued(&c, &store);
        // `[mha, lin]`（#4492）: 静的検査を通り、MHA 部品の `Unsupported`（Rec の既定）がそのまま返る。
        // ホストへ落とさず、Linear 部品・損失部品は呼ばれず、poison もしない。
        let r = run(&[mha_layer(&leaves, 2, true), lin()], &x, &y, mse, want);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_nothing_issued(&c, &store);
    }

    /// Linear だけの層列は既存の `evaluate_device_chain_loss` と同じ本体を通る（結果と呼び出し回数が同一）。
    #[test]
    fn linear_only_layers_match_the_existing_evaluate_entry() {
        let run = |new_entry: bool| {
            let (tape, store, c) = setup(Fault::None);
            let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
            let y = store.upload_resident_input(&tape, &t(&[M, D_OUT])).unwrap();
            let leaves = store.snapshot_resident_params(&tape).unwrap();
            let r = if new_entry {
                let layers: Vec<ResidentChainLayer<'_, '_>> = ACTS
                    .iter()
                    .enumerate()
                    .map(|(i, a)| ResidentChainLayer::Linear {
                        weight: &leaves[2 * i],
                        bias: Some(&leaves[2 * i + 1]),
                        act: *a,
                    })
                    .collect();
                eval_layers(
                    &tape,
                    &store,
                    &x,
                    &y,
                    &layers,
                    ResidentChainLoss::Mse,
                    ResidentEvalWant::default(),
                )
                .map(|(l, c, _)| (l, c))
            } else {
                let steps: Vec<ChainStep<'_, '_>> = ACTS
                    .iter()
                    .enumerate()
                    .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
                    .collect();
                evaluate_device_chain_loss(
                    &store,
                    &tape,
                    &x,
                    &y,
                    &steps,
                    ResidentChainLoss::Mse,
                    false,
                )
            };
            let counts = (
                count(&c.forward),
                count(&c.mse),
                count(&c.download),
                count(&c.into_calls),
            );
            (r.unwrap().0.to_bits(), counts)
        };
        assert_eq!(run(true), run(false));
    }

    // ---- イシュー #4388: Embedding ノード（記録型モックによる構造・失敗境界・静的検査・再利用） ----

    const VOCAB: usize = 6;

    /// 先頭 Embedding `[VOCAB, D_IN]` ＋ `lins`（出力幅・活性化）の Linear 列の param shape（slot 順）。
    fn emb_param_shapes(lins: &[(usize, Activation)]) -> Vec<Vec<usize>> {
        let mut out = vec![vec![VOCAB, D_IN]];
        let mut cur = D_IN;
        for (n, _) in lins {
            out.push(vec![cur, *n]);
            out.push(vec![*n]);
            cur = *n;
        }
        out
    }

    fn setup_emb(
        fault: Fault,
        into_supported: bool,
        lins: &[(usize, Activation)],
    ) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault,
            into_supported,
            into_stale: false,
        }));
        let ps: Vec<Tensor<f32>> = emb_param_shapes(lins).iter().map(|s| t(s)).collect();
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    fn emb_ids(
        tape: &Tape,
        store: &DeviceParamStore,
        v: &[i32],
        vocab: usize,
    ) -> Result<ResidentInput, crate::AutodiffError> {
        let ids = fandhe_ai_tensor_core::Tensor::new(v.to_vec(), &[v.len()]).unwrap();
        upload_embedding_ids(store, tape, &ids, vocab, v.len())
    }

    /// Embedding → `lins` の 1 step（`_once`。待機なし）。`x` を差し替えられる。
    fn run_emb_io(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        padding_idx: Option<usize>,
        lins: &[(usize, Activation)],
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        let n_last = lins.last().map_or(D_IN, |(n, _)| *n);
        let y = store.upload_resident_input(tape, &t(&[M, n_last])).unwrap();
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let mut nodes = vec![ResidentChainNode::Embedding {
            weight: &leaves[0],
            padding_idx,
        }];
        for (i, (_, act)) in lins.iter().enumerate() {
            nodes.push(ResidentChainNode::Linear {
                weight: &leaves[1 + 2 * i],
                bias: Some(&leaves[2 + 2 * i]),
                act: *act,
            });
        }
        let mode = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(*config),
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, x, &y, &nodes, mode, true)
    }

    fn run_emb(
        tape: &Tape,
        store: &mut DeviceParamStore,
        padding_idx: Option<usize>,
        lins: &[(usize, Activation)],
        config: &SgdConfig,
    ) -> Result<TrainStepLoss, BackendError> {
        let x = emb_ids(tape, store, &[0, 1, 1, 5], VOCAB).unwrap();
        run_emb_io(tape, store, &x, padding_idx, lins, config)
    }

    const EMB_LINS: [(usize, Activation); 2] =
        [(D_HID, Activation::Relu), (D_OUT, Activation::None)];

    /// 先頭 Embedding: forward・backward を 1 回ずつ呼び、backward の勾配は直後が Linear なら転置格納、
    /// 置き場は slot の offset・語彙数・`padding_idx`。Embedding の dx は作らない。
    #[test]
    fn emb_first_node_encodes_parts_with_transposed_upstream_gradient() {
        let (tape, mut store, c) = setup_emb(Fault::None, false, &EMB_LINS);
        run_emb(&tape, &mut store, Some(1), &EMB_LINS, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.emb_fwd), 1);
        assert_eq!(count(&c.emb_bwd), 1);
        assert_eq!(count(&c.forward), 2);
        assert_eq!(count(&c.dw), 2);
        assert_eq!(
            count(&c.lhs),
            2,
            "node 1 と node 2 の Linear が d_input を作る"
        );
        assert_eq!(
            count(&c.mask),
            1,
            "Embedding には活性化 backward を掛けない"
        );
        assert_eq!(count(&c.sgd), 1);
        let target = EmbeddingGradTarget {
            offset: store.layout[0].offset,
            num_embeddings: VOCAB,
            padding_idx: Some(1),
        };
        assert_eq!(
            *c.emb_bwd_log.lock().unwrap(),
            vec![(TR, target)],
            "直後が Linear の d_input は転置格納"
        );
        assert_eq!(store.step_count, 1);
    }

    /// Embedding だけの 1 ノード列: dPred が行優先のまま backward へ入る。dW・d_input は無い。
    #[test]
    fn emb_only_chain_uses_row_major_dpred() {
        let (tape, mut store, c) = setup_emb(Fault::None, false, &[]);
        let x = emb_ids(&tape, &store, &[0, 1, 1, 5], VOCAB).unwrap();
        run_emb_io(&tape, &mut store, &x, None, &[], &cfg(0.0)).unwrap();
        assert_eq!(count(&c.emb_fwd), 1);
        assert_eq!(count(&c.emb_bwd), 1);
        assert_eq!(count(&c.dw) + count(&c.lhs) + count(&c.mask), 0);
        assert_eq!(c.emb_bwd_log.lock().unwrap()[0].0, RM);
        assert_eq!(count(&c.sgd), 1);
    }

    /// 事前検査: 位置・入力ハンドル・語彙数・rank・`padding_idx` は encode 前に拒否（デバイス演算なし・poison なし）。
    #[test]
    fn emb_plan_rejects_invalid_inputs_before_any_encode() {
        let untouched = |c: &Counters, store: &DeviceParamStore| {
            assert_eq!(count(&c.emb_fwd) + count(&c.forward) + count(&c.emb_bwd), 0);
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
        };
        // 生の入力・CE 目標・rank 2 の x。
        let (tape, mut store, c) = setup_emb(Fault::None, false, &EMB_LINS);
        let raw = store.upload_resident_input(&tape, &t(&[M])).unwrap();
        let r = run_emb_io(&tape, &mut store, &raw, None, &EMB_LINS, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        let tg = fandhe_ai_tensor_core::Tensor::new(vec![0i32, 1, 1, 0], &[M]).unwrap();
        let ce = upload_class_targets(&store, &tape, &tg, VOCAB, M).unwrap();
        let r = run_emb_io(&tape, &mut store, &ce, None, &EMB_LINS, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        let rank2 = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let r = run_emb_io(&tape, &mut store, &rank2, None, &EMB_LINS, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        untouched(&c, &store);
        // 別の語彙数で検証した ids。
        let wrong = emb_ids(&tape, &store, &[0, 1, 1, 2], VOCAB + 1).unwrap();
        let r = run_emb_io(&tape, &mut store, &wrong, None, &EMB_LINS, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        untouched(&c, &store);
        // padding_idx が範囲外。
        let ok = emb_ids(&tape, &store, &[0, 1, 1, 2], VOCAB).unwrap();
        let r = run_emb_io(&tape, &mut store, &ok, Some(VOCAB), &EMB_LINS, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        untouched(&c, &store);
        // Embedding がノード 1 以降（構造上未対応）。
        let (tape, mut store, c) = setup_emb(Fault::None, false, &EMB_LINS);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, D_HID])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [
            ResidentChainNode::Linear {
                weight: &leaves[1],
                bias: Some(&leaves[2]),
                act: Activation::Relu,
            },
            ResidentChainNode::Embedding {
                weight: &leaves[0],
                padding_idx: None,
            },
        ];
        let mode = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(cfg(0.0)),
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        let r = store.train_step_device_chain_nodes_once(&tape, &x, &y, &nodes, mode, true);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        untouched(&c, &store);
    }

    /// `upload_embedding_ids`: 範囲外・形状違いは H2D の前に拒否し、2^24 超は `Unsupported`。
    #[test]
    fn upload_embedding_ids_validates_before_h2d() {
        use crate::AutodiffError;
        let (tape, store, c) = setup_emb(Fault::None, false, &[]);
        let base = count(&c.upload);
        for bad in [[0, -1, 1, 1], [0, VOCAB as i32, 1, 1]] {
            let r = emb_ids(&tape, &store, &bad, VOCAB);
            assert!(matches!(r, Err(AutodiffError::InvalidArgument(_))), "{r:?}");
        }
        let ids = fandhe_ai_tensor_core::Tensor::new(vec![0i32, 1, 2], &[3]).unwrap();
        let r = upload_embedding_ids(&store, &tape, &ids, VOCAB, 4);
        assert!(matches!(r, Err(AutodiffError::Shape(_))), "{r:?}");
        let ids2 = fandhe_ai_tensor_core::Tensor::new(vec![0i32, 1, 2, 3], &[2, 2]).unwrap();
        let r = upload_embedding_ids(&store, &tape, &ids2, VOCAB, 4);
        assert!(matches!(r, Err(AutodiffError::Shape(_))), "{r:?}");
        let big = (1usize << 24) + 2;
        let r = emb_ids(&tape, &store, &[(1 << 24) + 1], big);
        assert!(
            matches!(r, Err(AutodiffError::Backend(BackendError::Unsupported(_)))),
            "{r:?}"
        );
        assert_eq!(count(&c.upload), base, "拒否は H2D の前");
        let ok = emb_ids(&tape, &store, &[0, 1, 1, 5], VOCAB).unwrap();
        assert_eq!(ok.embedding_ids(), Some(VOCAB));
        assert_eq!(ok.class_targets(), None);
        assert_eq!(ok.shape(), [4]);
        assert_eq!(count(&c.upload), base + 1);
    }

    /// Embedding forward の `Unsupported` は書き込み前の失敗（poison しない・勾配は書かない）。
    #[test]
    fn emb_forward_unsupported_is_a_pre_write_failure() {
        let (tape, mut store, c) = setup_emb(Fault::EmbFwdUnsupported, false, &EMB_LINS);
        let r = run_emb(&tape, &mut store, None, &EMB_LINS, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
        assert_eq!(count(&c.dw) + count(&c.sgd), 0);
    }

    /// Embedding だけのチェーンの backward `Unsupported` は最初の書き込みより前: poison しない。
    /// 直後に Linear があれば最初の dW の後なので `KernelLaunchFailed` へ変換され poison する。
    #[test]
    fn emb_backward_unsupported_depends_on_whether_gradients_were_written() {
        let (tape, mut store, c) = setup_emb(Fault::EmbBwdUnsupported, false, &[]);
        let x = emb_ids(&tape, &store, &[0, 1, 1, 5], VOCAB).unwrap();
        let r = run_emb_io(&tape, &mut store, &x, None, &[], &cfg(0.9));
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used && store.velocity.is_none());
        assert_eq!(count(&c.sgd), 0);

        let (tape, mut store, c) = setup_emb(Fault::EmbBwdUnsupported, false, &EMB_LINS);
        let r = run_emb(&tape, &mut store, None, &EMB_LINS, &cfg(0.0));
        assert!(
            matches!(r, Err(BackendError::KernelLaunchFailed(_))),
            "{r:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
    }

    /// 再利用: 2 step 目以降は Embedding の出力を `_into` で再利用し、確保版は呼ばない。
    #[test]
    fn emb_chain_reuses_the_output_buffer_across_steps() {
        let (tape, mut store, c) = setup_emb(Fault::None, true, &EMB_LINS);
        for _ in 0..2 {
            run_emb(&tape, &mut store, Some(0), &EMB_LINS, &cfg(0.0)).unwrap();
        }
        assert_eq!(count(&c.emb_fwd), 1, "確保は初回だけ");
        assert_eq!(count(&c.emb_into), 2, "初回の能力確認 + 2 step 目の再利用");
        assert_eq!(store.step_count, 2);
    }
    // ---- イシュー #4491: 系列入力（ids `[B, L]`・先頭 LayerNorm の rank 3 入力）の行空間への平坦化 ----------

    fn seq_ids(
        tape: &Tape,
        store: &DeviceParamStore,
        b: usize,
        l: usize,
    ) -> Result<ResidentInput, crate::AutodiffError> {
        let v: Vec<i32> = (0..b * l).map(|i| (i % VOCAB) as i32).collect();
        let ids = fandhe_ai_tensor_core::Tensor::new(v, &[b, l]).unwrap();
        upload_embedding_ids_seq(store, tape, &ids, VOCAB, b, l)
    }

    /// Embedding → `lins`（y は `[B, L, n_last]`）の 1 step。
    fn run_emb_seq(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y_shape: &[usize],
        lins: &[(usize, Activation)],
    ) -> Result<TrainStepLoss, BackendError> {
        let y = store.upload_resident_input(tape, &t(y_shape)).unwrap();
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let mut nodes = vec![ResidentChainNode::Embedding {
            weight: &leaves[0],
            padding_idx: None,
        }];
        for (i, (_, act)) in lins.iter().enumerate() {
            nodes.push(ResidentChainNode::Linear {
                weight: &leaves[1 + 2 * i],
                bias: Some(&leaves[2 + 2 * i]),
                act: *act,
            });
        }
        let mode = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(cfg(0.0)),
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, x, &y, &nodes, mode, true)
    }

    fn log_of(c: &Counters, name: &str) -> Vec<Vec<Vec<usize>>> {
        c.shape_log
            .lock()
            .unwrap()
            .iter()
            .filter(|(n, _)| *n == name)
            .map(|(_, s)| s.clone())
            .collect()
    }

    /// ids `[B, L]` は `[B*L]` の view で Embedding へ渡り、MSE は `y` の shape の `pred`・`target` を受け、
    /// dPred 以降（dW）は行空間 `[B*L, n]` へ戻る。部品の呼び出し回数は rank 1 の ids と同じ。
    #[test]
    fn seq_ids_are_flattened_for_parts_and_mse_sees_the_y_shape() {
        let (b, l) = (2, 2);
        let (tape, mut store, c) = setup_emb(Fault::None, false, &EMB_LINS);
        let x = seq_ids(&tape, &store, b, l).unwrap();
        run_emb_seq(&tape, &mut store, &x, &[b, l, D_OUT], &EMB_LINS).unwrap();
        assert_eq!(log_of(&c, "emb_fwd"), vec![vec![vec![b * l]]]);
        for name in ["mse", "mse_bwd"] {
            assert_eq!(
                log_of(&c, name),
                vec![vec![vec![b, l, D_OUT], vec![b, l, D_OUT]]],
                "{name}: pred と target は y の shape"
            );
        }
        // 最後の dW（層 2）の g は行空間 `[B*L, n_last]` へ戻っている。
        let dw = log_of(&c, "dw");
        assert_eq!(dw[0][1], vec![b * l, D_OUT]);
        assert_eq!(dw[0][0], vec![b * l, D_HID]);
        // rank 1 の ids と同じ構成の呼び出し回数。
        assert_eq!(
            (
                count(&c.emb_fwd),
                count(&c.emb_bwd),
                count(&c.forward),
                count(&c.dw)
            ),
            (1, 1, 2, 2)
        );
        assert_eq!(count(&c.mse) + count(&c.mse_bwd), 2);
        assert_eq!(count(&c.sgd), 1);
    }

    /// 同じ rows の別の `[B, L]`（`[2, 2]` → `[1, 4]`）では再利用が成功し poison しない。rows が違う
    /// （`[2, 2]` → `[2, 3]`）ときは scratch を作り直す（確保版を再び呼ぶ）。
    #[test]
    fn seq_chain_reuses_buffers_when_rows_match_and_rebuilds_otherwise() {
        let (tape, mut store, c) = setup_emb(Fault::None, true, &EMB_LINS);
        let step = |store: &mut DeviceParamStore, b: usize, l: usize| {
            let x = seq_ids(&tape, store, b, l).unwrap();
            run_emb_seq(&tape, store, &x, &[b, l, D_OUT], &EMB_LINS).unwrap();
        };
        step(&mut store, 2, 2);
        step(&mut store, 1, 4);
        step(&mut store, 4, 1);
        assert_eq!(count(&c.emb_fwd), 1, "rows が同じなら確保は初回だけ");
        store.check_not_poisoned().unwrap();
        step(&mut store, 2, 3);
        assert_eq!(count(&c.emb_fwd), 2, "rows が変わると作り直す");
        assert_eq!(store.step_count, 4);
    }

    /// 先頭 LayerNorm の x `[B, L, D]` は `[B*L, D]` の view で渡る。
    #[test]
    fn seq_first_layer_norm_gets_a_flattened_src_view() {
        let (b, l) = (2, 3);
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault: Fault::None,
            into_supported: false,
            into_stale: false,
        }));
        let ps = [t(&[D_IN]), t(&[D_IN]), t(&[D_IN, D_OUT]), t(&[D_OUT])];
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let mut store = DeviceParamStore::new(&tape, &refs).unwrap();
        let x = store
            .upload_resident_input(&tape, &t(&[b, l, D_IN]))
            .unwrap();
        let y = store
            .upload_resident_input(&tape, &t(&[b, l, D_OUT]))
            .unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = vec![
            ResidentChainNode::LayerNorm {
                weight: Some(&leaves[0]),
                bias: Some(&leaves[1]),
                eps: 1e-5,
            },
            ResidentChainNode::Linear {
                weight: &leaves[2],
                bias: Some(&leaves[3]),
                act: Activation::None,
            },
        ];
        let mode = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(cfg(0.0)),
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        store
            .train_step_device_chain_nodes_once(&tape, &x, &y, &nodes, mode, true)
            .unwrap();
        assert_eq!(log_of(&c, "ln_fwd"), vec![vec![vec![b * l, D_IN]]]);
        assert_eq!(
            log_of(&c, "mse"),
            vec![vec![vec![b, l, D_OUT], vec![b, l, D_OUT]]]
        );
    }

    /// 拒否はどれも encode 前（部品の発行なし）で、poison せず `step_count` も進まない。
    #[test]
    fn seq_plan_rejects_invalid_inputs_before_any_encode() {
        let (tape, mut store, c) = setup_emb(Fault::None, false, &EMB_LINS);
        let ok = seq_ids(&tape, &store, 2, 2).unwrap();
        let untouched = |c: &Counters, store: &DeviceParamStore, what: &str| {
            assert_eq!(
                count(&c.emb_fwd) + count(&c.forward) + count(&c.mse),
                0,
                "{what}"
            );
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0, "{what}");
        };
        // y の shape が `[B, L, n]` でない。
        let r = run_emb_seq(&tape, &mut store, &ok, &[4, D_OUT], &EMB_LINS);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));
        untouched(&c, &store, "flat y");
        let r = run_emb_seq(&tape, &mut store, &ok, &[1, 4, D_OUT], &EMB_LINS);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));
        untouched(&c, &store, "wrong y");
        // 空の系列（B == 0）。
        let empty = seq_ids(&tape, &store, 0, 3).unwrap();
        let r = run_emb_seq(&tape, &mut store, &empty, &[0, 3, D_OUT], &EMB_LINS);
        assert!(matches!(r, Err(BackendError::Unsupported(_))));
        untouched(&c, &store, "B == 0");
        // 系列入力 × CE。
        let tg = {
            let host = fandhe_ai_tensor_core::Tensor::new(vec![0i32; 4], &[4]).unwrap();
            upload_class_targets(&store, &tape, &host, D_OUT, 4).unwrap()
        };
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = vec![
            ResidentChainNode::Embedding {
                weight: &leaves[0],
                padding_idx: None,
            },
            ResidentChainNode::Linear {
                weight: &leaves[1],
                bias: Some(&leaves[2]),
                act: Activation::Relu,
            },
            ResidentChainNode::Linear {
                weight: &leaves[3],
                bias: Some(&leaves[4]),
                act: Activation::None,
            },
        ];
        let ce = ChainMode {
            optimizer: &ResidentChainOptimizer::Sgd(cfg(0.0)),
            loss_kind: ChainLoss::CrossEntropy,
            optimizer_entry: false,
        };
        let r = store.train_step_device_chain_nodes_once(&tape, &ok, &tg, &nodes, ce, true);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))));
        drop(nodes);
        drop(leaves);
        untouched(&c, &store, "seq CE");
    }

    /// `upload_embedding_ids_seq` は形状・範囲を H2D より前に検査する。
    #[test]
    fn upload_embedding_ids_seq_validates_before_h2d() {
        let (tape, store, _c) = setup_emb(Fault::None, false, &EMB_LINS);
        let ids = fandhe_ai_tensor_core::Tensor::new(vec![0, 1, 2, 3], &[2, 2]).unwrap();
        assert!(upload_embedding_ids_seq(&store, &tape, &ids, VOCAB, 4, 1).is_err());
        assert!(upload_embedding_ids_seq(&store, &tape, &ids, VOCAB, 2, 2).is_ok());
        let bad = fandhe_ai_tensor_core::Tensor::new(vec![0, 1, 2, VOCAB as i32], &[2, 2]).unwrap();
        assert!(upload_embedding_ids_seq(&store, &tape, &bad, VOCAB, 2, 2).is_err());
        let x = upload_embedding_ids_seq(&store, &tape, &ids, VOCAB, 2, 2).unwrap();
        assert_eq!(x.shape(), &[2, 2]);
        assert_eq!(x.embedding_ids(), Some(VOCAB));
    }
    // ---- イシュー #4381: Conv2d の学習チェーン（記録型モックによる構造・失敗境界・静的検査）-----------------
    // 数値（dX・dW・db・更新後パラメータ）の bit 一致は backend-cpu の部品テストと facade の CPU テストが担う。
    // ここでは「部品の呼び出し回数と順序」「書き込み前後の失敗境界」「静的検査が部品の発行前に起きる」
    // 「Conv チェーンのバッファは次 step で再利用せず hold へ退避する」を固定する。

    use fandhe_ai_tensor_core::Conv2dParams;

    /// Conv2d の層構成（出力チャネル・kernel・bias・活性化）。stride 1・padding 1 で空間サイズを保つ。
    #[derive(Clone, Copy)]
    struct CSpec {
        cout: usize,
        bias: bool,
        act: Activation,
    }

    const CONV_N: usize = 2;
    const CONV_CIN: usize = 2;
    const CONV_HW: usize = 5;

    fn conv_param_shapes(specs: &[CSpec]) -> Vec<Vec<usize>> {
        let mut cin = CONV_CIN;
        let mut out = Vec::new();
        for s in specs {
            out.push(vec![s.cout, cin, 3, 3]);
            if s.bias {
                out.push(vec![s.cout]);
            }
            cin = s.cout;
        }
        out
    }

    fn setup_conv(fault: Fault, specs: &[CSpec]) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault,
            into_supported: false,
            into_stale: false,
        }));
        let ps: Vec<Tensor<f32>> = conv_param_shapes(specs).iter().map(|s| t(s)).collect();
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    fn conv_io(
        tape: &Tape,
        store: &DeviceParamStore,
        specs: &[CSpec],
    ) -> (ResidentInput, ResidentInput) {
        let c_out = specs.last().map_or(CONV_CIN, |s| s.cout);
        let x = store
            .upload_resident_input(tape, &t(&[CONV_N, CONV_CIN, CONV_HW, CONV_HW]))
            .unwrap();
        let y = store
            .upload_resident_input(tape, &t(&[CONV_N, c_out, CONV_HW, CONV_HW]))
            .unwrap();
        (x, y)
    }

    fn run_conv_io(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        specs: &[CSpec],
        loss: ChainLoss,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let cp = Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap();
        let mut nodes = Vec::new();
        let mut slot = 0;
        for s in specs {
            nodes.push(ResidentChainNode::Conv2d {
                weight: &leaves[slot],
                bias: s.bias.then(|| &leaves[slot + 1]),
                params: &cp,
                act: s.act,
            });
            slot += 1 + usize::from(s.bias);
        }
        let opt = ResidentChainOptimizer::Sgd(cfg(0.0));
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: loss,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, x, y, &nodes, mode, true)
    }

    fn run_conv(
        tape: &Tape,
        store: &mut DeviceParamStore,
        specs: &[CSpec],
    ) -> Result<TrainStepLoss, BackendError> {
        let (x, y) = conv_io(tape, store, specs);
        run_conv_io(tape, store, &x, &y, specs, ChainLoss::Mse)
    }

    const RELU: Activation = Activation::Relu;
    const NONE: Activation = Activation::None;

    fn two_convs() -> [CSpec; 2] {
        [
            CSpec {
                cout: 3,
                bias: true,
                act: RELU,
            },
            CSpec {
                cout: 2,
                bias: true,
                act: NONE,
            },
        ]
    }

    /// 部品の呼び出し回数: forward は層数・dW は層数・dX は層数 − 1・マスクは ReLU の層だけ。Conv 部品の
    /// `_into` と capture は試さず、Conv チェーンのバッファは次 step で再利用しない（hold へ退避）。
    #[test]
    fn conv_chain_issues_expected_parts_and_holds_every_buffer() {
        let specs = two_convs();
        let (tape, mut store, c) = setup_conv(Fault::ConvOk, &specs);
        run_conv(&tape, &mut store, &specs).unwrap();
        assert_eq!(count(&c.conv_fwd), 2);
        assert_eq!(count(&c.conv_dw), 2);
        assert_eq!(count(&c.conv_dx), 1, "第 1 層の dX は作らない");
        assert_eq!(count(&c.mask), 1, "ReLU の層だけマスクを掛ける");
        assert_eq!(count(&c.forward), 0, "Linear の部品は呼ばない");
        assert_eq!(count(&c.sgd), 1);
        assert_eq!(count(&c.mse), 1);
        assert_eq!(count(&c.mse_bwd), 1);
        assert_eq!(count(&c.cap_calls), 0, "Graph capture は試さない");
        assert_eq!(store.step_count, 1);
        assert!(store.train_chain_bufs.is_none());
        // forward 出力 2・dPred・マスク後勾配・dX が次の step の確定まで保持される。
        assert!(
            store.train_chain_hold.len() >= 5,
            "{}",
            store.train_chain_hold.len()
        );
        // 2 step 目も同じ回数で通り、1 step 目の保持分は置き換わる。
        run_conv(&tape, &mut store, &specs).unwrap();
        assert_eq!(count(&c.conv_fwd), 4);
        assert_eq!(store.step_count, 2);
        assert!(store.train_chain_bufs.is_none());
    }

    /// 末尾 ReLU（`allow_final_activation` が true の入口）: マスクを dPred に掛けてから dW へ渡す。
    #[test]
    fn conv_chain_with_final_relu_masks_dpred() {
        let specs = [
            CSpec {
                cout: 3,
                bias: false,
                act: NONE,
            },
            CSpec {
                cout: 2,
                bias: true,
                act: RELU,
            },
        ];
        let (tape, mut store, c) = setup_conv(Fault::ConvOk, &specs);
        run_conv(&tape, &mut store, &specs).unwrap();
        assert_eq!(count(&c.mask), 1);
        assert_eq!(count(&c.conv_dw), 2);
        assert_eq!(count(&c.conv_dx), 1);
    }

    /// forward・最終層の dW の `Unsupported` は書き込み前の失敗: そのまま返り、poison せず、状態が不変。
    #[test]
    fn conv_pre_write_unsupported_returns_as_is_without_poison() {
        for fault in [Fault::ConvFwdUnsupported, Fault::ConvFirstDwUnsupported] {
            let specs = two_convs();
            let (tape, mut store, c) = setup_conv(fault, &specs);
            let err = run_conv(&tape, &mut store, &specs).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
            assert!(!store.sgd_used);
            assert_eq!(count(&c.sgd), 0);
            // encode 済みのバッファは GPU 完了まで保持する。
            if fault == Fault::ConvFirstDwUnsupported {
                assert!(
                    store.train_chain_hold.len() >= 4,
                    "{}",
                    store.train_chain_hold.len()
                );
            }
        }
    }

    /// 書き込み後の Conv2d 部品（dX・前段の dW）の `Unsupported` は `KernelLaunchFailed` へ変換して区別し、
    /// store は poison される。SGD 段には到達しない。encode 済みのバッファは保持する。
    #[test]
    fn conv_post_write_unsupported_is_converted_and_poisons() {
        for fault in [Fault::ConvDxUnsupported, Fault::ConvLaterDwUnsupported] {
            let specs = two_convs();
            let (tape, mut store, c) = setup_conv(fault, &specs);
            let err = run_conv(&tape, &mut store, &specs).unwrap_err();
            assert!(
                matches!(err, BackendError::KernelLaunchFailed(_)),
                "{err:?}"
            );
            assert!(matches!(
                store.check_not_poisoned(),
                Err(BackendError::StorePoisoned)
            ));
            assert_eq!(count(&c.sgd), 0);
            assert_eq!(store.step_count, 0);
            assert!(
                store.train_chain_hold.len() >= 4,
                "{}",
                store.train_chain_hold.len()
            );
        }
    }

    /// 中間 ReLU のマスクの `Unsupported`（最初の dW の後）も `KernelLaunchFailed` で、store は poison される。
    #[test]
    fn conv_middle_relu_mask_unsupported_after_write_is_converted() {
        let specs = two_convs();
        let (tape, mut store, c) = setup_conv(Fault::MaskUnsupported, &specs);
        let err = run_conv(&tape, &mut store, &specs).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.conv_dw), 1, "最終層の dW だけが書かれた後");
        assert_eq!(count(&c.sgd), 0);
    }

    // ---- イシュー #4385: Conv2d → MaxPool2d → Flatten → Linear の混在列（記録型モック）-----------------------
    // 入力 `[2, 2, 5, 5]`・Conv(2→3, k3, pad1) → Pool(k2 s2) → `[2, 3, 2, 2]` → Flatten → F = 12。

    /// 検査したい列の形（`flat_nodes` が構築する）。
    #[derive(Clone, Copy, PartialEq)]
    enum FlatShape {
        /// Conv(ReLU) → Pool → Flatten → Linear(ReLU) → Linear(None)。
        Full,
        /// Conv(None) → Pool → Flatten → Linear(ReLU)（末尾 ReLU）。
        FinalRelu,
        /// Flatten の次元違い。
        Dims(usize, usize),
        /// Flatten なしの Conv → Linear。
        NoFlatten,
        /// 先頭が Flatten。
        FlattenFirst,
        /// Flatten で終わる。
        FlattenLast,
        /// Flatten が 2 回。
        DoubleFlatten,
        /// Flatten の後ろに Conv2d。
        ConvAfterFlatten,
        /// Flatten の後ろに MaxPool2d。
        PoolAfterFlatten,
        /// Flatten 後の Linear が Sigmoid。
        SigmoidLinear,
        /// 最終 Linear の weight の行数が F と合わない（`[4, 2]` を直後に置く）。
        WrongK,
    }

    fn flat_param_shapes() -> Vec<Vec<usize>> {
        vec![
            vec![3, 2, 3, 3],
            vec![3],
            vec![12, 4],
            vec![4],
            vec![4, 2],
            vec![2],
        ]
    }

    fn setup_flat(fault: Fault, n_params: usize) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault,
            into_supported: false,
            into_stale: false,
        }));
        let ps: Vec<Tensor<f32>> = flat_param_shapes()
            .iter()
            .take(n_params)
            .map(|s| t(s))
            .collect();
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    fn run_flat(
        tape: &Tape,
        store: &mut DeviceParamStore,
        shape: FlatShape,
        loss: ChainLoss,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let cp = Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap();
        let pp =
            fandhe_ai_tensor_core::Pool2dParams::new([2, 2], Some([2, 2]), [0, 0], [1, 1]).unwrap();
        let conv = |act| ResidentChainNode::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: &cp,
            act,
        };
        let pool = ResidentChainNode::MaxPool2d { params: &pp };
        let flat = |a, b| ResidentChainNode::Flatten {
            start_dim: a,
            end_dim: b,
        };
        let l1 = |act| ResidentChainNode::Linear {
            weight: &leaves[2],
            bias: Some(&leaves[3]),
            act,
        };
        let l2 = |act| ResidentChainNode::Linear {
            weight: &leaves[4],
            bias: Some(&leaves[5]),
            act,
        };
        let nodes = match shape {
            FlatShape::Full => vec![conv(RELU), pool, flat(1, 3), l1(RELU), l2(NONE)],
            FlatShape::FinalRelu => {
                // 末尾が ReLU の Linear（`l1` の出力幅 4 が y の幅になるため、y は別途 `[2, 4]`）。
                vec![conv(NONE), pool, flat(1, 3), l1(RELU)]
            }
            FlatShape::Dims(a, b) => vec![conv(RELU), pool, flat(a, b), l1(RELU), l2(NONE)],
            FlatShape::NoFlatten => vec![conv(RELU), pool, l1(RELU), l2(NONE)],
            FlatShape::FlattenFirst => vec![flat(1, 3), l1(RELU), l2(NONE)],
            FlatShape::FlattenLast => vec![conv(RELU), pool, flat(1, 3)],
            FlatShape::DoubleFlatten => {
                vec![conv(RELU), flat(1, 3), flat(1, 3), l1(RELU), l2(NONE)]
            }
            FlatShape::ConvAfterFlatten => {
                vec![conv(RELU), flat(1, 3), conv(RELU), l1(RELU), l2(NONE)]
            }
            FlatShape::PoolAfterFlatten => {
                vec![conv(RELU), flat(1, 3), pool, l1(RELU), l2(NONE)]
            }
            FlatShape::SigmoidLinear => {
                vec![
                    conv(RELU),
                    pool,
                    flat(1, 3),
                    l1(RELU),
                    l2(Activation::Sigmoid),
                ]
            }
            FlatShape::WrongK => vec![conv(RELU), pool, flat(1, 3), l2(NONE), l1(RELU)],
        };
        let n_last = if shape == FlatShape::FinalRelu { 4 } else { 2 };
        let x = store
            .upload_resident_input(tape, &t(&[CONV_N, CONV_CIN, CONV_HW, CONV_HW]))
            .unwrap();
        let y = store
            .upload_resident_input(tape, &t(&[CONV_N, n_last]))
            .unwrap();
        let opt = ResidentChainOptimizer::Sgd(cfg(0.0));
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: loss,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, &x, &y, &nodes, mode, true)
    }

    /// 部品の呼び出し回数: Linear forward 2・dW 2・d_input 2（Flatten 境界と中間）・マスクは ReLU の Conv と
    /// Linear の 2 つ・Pool forward／backward 各 1・Conv の dW 1（第 1 層の dX は作らない）。
    #[test]
    fn flatten_chain_issues_expected_parts() {
        let (tape, mut store, c) = setup_flat(Fault::ConvOk, 6);
        run_flat(&tape, &mut store, FlatShape::Full, ChainLoss::Mse).unwrap();
        assert_eq!(count(&c.conv_fwd), 1);
        assert_eq!(count(&c.pool_fwd), 1);
        assert_eq!(count(&c.forward), 2);
        assert_eq!(count(&c.dw), 2);
        assert_eq!(count(&c.lhs), 2);
        assert_eq!(count(&c.mask), 2);
        assert_eq!(count(&c.pool_bwd), 1);
        assert_eq!(count(&c.conv_dw), 1);
        assert_eq!(count(&c.conv_dx), 0, "第 1 層の dX は作らない");
        assert_eq!(count(&c.sgd), 1);
        assert_eq!(count(&c.cap_calls), 0, "Graph capture は試さない");
        assert_eq!(store.step_count, 1);
        // 末尾 ReLU の Linear は dPred へマスクを掛ける。
        let (tape, mut store, c) = setup_flat(Fault::ConvOk, 4);
        run_flat(&tape, &mut store, FlatShape::FinalRelu, ChainLoss::Mse).unwrap();
        assert_eq!(count(&c.mask), 1);
        assert_eq!(count(&c.lhs), 1);
        // 2 step 目も通る。
        run_flat(&tape, &mut store, FlatShape::FinalRelu, ChainLoss::Mse).unwrap();
        assert_eq!(store.step_count, 2);
    }

    /// 書き込み前の `Unsupported`（Linear forward・最終 Linear の dW・末尾 ReLU のマスク）はそのまま返り poison しない。
    #[test]
    fn flatten_pre_write_unsupported_returns_as_is_without_poison() {
        for (fault, shape) in [
            (Fault::FlatFwdUnsupported, FlatShape::Full),
            (Fault::FlatFirstDwUnsupported, FlatShape::Full),
            (Fault::MaskUnsupported, FlatShape::FinalRelu),
        ] {
            let n = if shape == FlatShape::FinalRelu { 4 } else { 6 };
            let (tape, mut store, c) = setup_flat(fault, n);
            let err = run_flat(&tape, &mut store, shape, ChainLoss::Mse).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
            assert!(!store.sgd_used);
            assert_eq!(count(&c.sgd), 0);
        }
    }

    /// 書き込み後の `Unsupported`（Linear の d_input・中間 Linear のマスク）は `KernelLaunchFailed` へ変換され、
    /// store は poison される。SGD 段には到達しない。
    #[test]
    fn flatten_post_write_unsupported_is_converted_and_poisons() {
        for fault in [Fault::FlatLhsUnsupported, Fault::MaskUnsupported] {
            let (tape, mut store, c) = setup_flat(fault, 6);
            let err = run_flat(&tape, &mut store, FlatShape::Full, ChainLoss::Mse).unwrap_err();
            assert!(
                matches!(err, BackendError::KernelLaunchFailed(_)),
                "{err:?}"
            );
            assert!(matches!(
                store.check_not_poisoned(),
                Err(BackendError::StorePoisoned)
            ));
            assert_eq!(count(&c.sgd), 0);
            assert_eq!(store.step_count, 0);
        }
    }

    /// 計画段階の拒否は部品を 1 つも発行する前に型付きエラーで返り、store は使える状態のまま。
    #[test]
    fn flatten_static_rejections_happen_before_any_part() {
        let (tape, mut store, c) = setup_flat(Fault::ConvOk, 6);
        for shape in [
            FlatShape::Dims(0, 3),
            FlatShape::Dims(2, 3),
            FlatShape::Dims(1, 2),
            FlatShape::NoFlatten,
            FlatShape::FlattenFirst,
            FlatShape::FlattenLast,
            FlatShape::DoubleFlatten,
            FlatShape::ConvAfterFlatten,
            FlatShape::PoolAfterFlatten,
            FlatShape::SigmoidLinear,
        ] {
            let err = run_flat(&tape, &mut store, shape, ChainLoss::Mse).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        }
        let err = run_flat(&tape, &mut store, FlatShape::WrongK, ChainLoss::Mse).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)), "{err:?}");
        let err =
            run_flat(&tape, &mut store, FlatShape::Full, ChainLoss::CrossEntropy).unwrap_err();
        // 生の f32 `y` `[m, n]` は CE の目標ハンドル検査（shape `[m]`）で止まる（#4489）。
        assert!(matches!(err, BackendError::ShapeMismatch(_)), "{err:?}");
        assert_eq!(count(&c.conv_fwd), 0);
        assert_eq!(count(&c.forward), 0);
        assert_eq!(count(&c.pool_fwd), 0);
        store.check_not_poisoned().unwrap();
        run_flat(&tape, &mut store, FlatShape::Full, ChainLoss::Mse).unwrap();
        assert_eq!(store.step_count, 1);
    }

    /// 計画段階の拒否はすべて部品の発行前に起き、型付きエラーで返る（store は使える状態のまま）。
    #[test]
    fn conv_static_rejections_happen_before_any_part() {
        let specs = two_convs();
        let (tape, mut store, c) = setup_conv(Fault::ConvOk, &specs);
        let (x, y) = conv_io(&tape, &store, &specs);
        let no_parts = |c: &Counters| {
            count(&c.conv_fwd) + count(&c.conv_dw) + count(&c.conv_dx) + count(&c.mse) == 0
        };

        // CrossEntropy。
        let err = run_conv_io(&tape, &mut store, &x, &y, &specs, ChainLoss::CrossEntropy);
        assert!(
            matches!(err, Err(BackendError::InvalidArgument(_))),
            "{err:?}"
        );
        assert!(no_parts(&c));

        // 未対応の活性化（Sigmoid）。
        let sig = [
            CSpec {
                act: Activation::Sigmoid,
                ..specs[0]
            },
            specs[1],
        ];
        let err = run_conv_io(&tape, &mut store, &x, &y, &sig, ChainLoss::Mse);
        assert!(matches!(err, Err(BackendError::Unsupported(_))), "{err:?}");
        assert!(no_parts(&c));

        // y の shape 不一致。
        let bad_y = store
            .upload_resident_input(&tape, &t(&[CONV_N, 2, CONV_HW, CONV_HW + 1]))
            .unwrap();
        let err = run_conv_io(&tape, &mut store, &x, &bad_y, &specs, ChainLoss::Mse);
        assert!(
            matches!(err, Err(BackendError::ShapeMismatch(_))),
            "{err:?}"
        );
        assert!(no_parts(&c));

        // x の rank 違い。
        let x2 = store
            .upload_resident_input(&tape, &t(&[CONV_N, 9]))
            .unwrap();
        let err = run_conv_io(&tape, &mut store, &x2, &y, &specs, ChainLoss::Mse);
        assert!(
            matches!(err, Err(BackendError::ShapeMismatch(_))),
            "{err:?}"
        );
        assert!(no_parts(&c));

        // 空バッチ。
        let x0 = store
            .upload_resident_input(&tape, &t(&[0, CONV_CIN, CONV_HW, CONV_HW]))
            .unwrap();
        let y0 = store
            .upload_resident_input(&tape, &t(&[0, 2, CONV_HW, CONV_HW]))
            .unwrap();
        let err = run_conv_io(&tape, &mut store, &x0, &y0, &specs, ChainLoss::Mse);
        assert!(matches!(err, Err(BackendError::Unsupported(_))), "{err:?}");
        assert!(no_parts(&c));

        // 被覆漏れ（2 層のうち 1 層だけ）。
        let err = run_conv_io(&tape, &mut store, &x, &y, &specs[..1], ChainLoss::Mse);
        assert!(matches!(err, Err(BackendError::Unsupported(_))), "{err:?}");
        assert!(no_parts(&c));

        // 拒否のあとも store は poison されず、正しい step が通る。
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
        run_conv_io(&tape, &mut store, &x, &y, &specs, ChainLoss::Mse).unwrap();
        assert_eq!(store.step_count, 1);
    }

    /// Linear との混在・kernel と `Conv2dParams` の不一致・bias の shape 違い・weight tying。
    #[test]
    fn conv_mixed_kernel_bias_and_tying_rejections_are_typed() {
        let specs = two_convs();
        let (tape, mut store, c) = setup_conv(Fault::ConvOk, &specs);
        let (x, y) = conv_io(&tape, &store, &specs);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let cp = Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap();
        let cp5 = Conv2dParams::new([5, 5], [1, 1], [2, 2], [1, 1], 1).unwrap();
        let opt = ResidentChainOptimizer::Sgd(cfg(0.0));
        let run = |store: &mut DeviceParamStore, nodes: &[ResidentChainNode<'_, '_>]| {
            let mode = ChainMode {
                optimizer: &opt,
                loss_kind: ChainLoss::Mse,
                optimizer_entry: false,
            };
            store.train_step_device_chain_nodes_once(&tape, &x, &y, nodes, mode, true)
        };
        let conv = |w: usize, b: Option<usize>, p| ResidentChainNode::Conv2d {
            weight: &leaves[w],
            bias: b.map(|i| &leaves[i]),
            params: p,
            act: NONE,
        };
        let no_parts = |c: &Counters| count(&c.conv_fwd) + count(&c.conv_dw) == 0;

        // Linear との混在。
        let mixed = [
            conv(0, Some(1), &cp),
            ResidentChainNode::Linear {
                weight: &leaves[2],
                bias: Some(&leaves[3]),
                act: NONE,
            },
        ];
        let err = run(&mut store, &mixed);
        assert!(matches!(err, Err(BackendError::Unsupported(_))), "{err:?}");
        // kernel 不一致（params は 5x5・weight は 3x3）。
        let err = run(&mut store, &[conv(0, Some(1), &cp5), conv(2, Some(3), &cp)]);
        assert!(
            matches!(err, Err(BackendError::InvalidArgument(_))),
            "{err:?}"
        );
        // bias の shape 違い（層 0 の bias に層 1 の bias〈[2]〉を渡す）。
        let err = run(&mut store, &[conv(0, Some(3), &cp), conv(2, Some(1), &cp)]);
        assert!(
            matches!(err, Err(BackendError::ShapeMismatch(_))),
            "{err:?}"
        );
        // weight tying（同じ slot を 2 回）。
        let err = run(&mut store, &[conv(0, Some(1), &cp), conv(0, Some(3), &cp)]);
        assert!(
            matches!(
                err,
                Err(BackendError::InvalidArgument(_)) | Err(BackendError::ShapeMismatch(_))
            ),
            "{err:?}"
        );
        assert!(no_parts(&c));
        store.check_not_poisoned().unwrap();
    }

    /// Linear・LayerNorm だけの列は従来どおり（Conv2d 用の分岐を通らない）。
    #[test]
    fn dense_chain_is_unchanged_by_the_conv_branch() {
        let specs = [L(5, Activation::Relu), N, L(2, Activation::None)];
        let (tape, mut store, c) = setup_ln(Fault::None, false, &specs);
        run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap();
        assert_eq!(
            count(&c.conv_fwd) + count(&c.conv_dw) + count(&c.conv_dx),
            0
        );
        assert!(
            store.train_chain_bufs.is_some(),
            "Dense は次 step へ再利用する"
        );
    }

    // ---- イシュー #4384: Conv2d→MaxPool2d の学習チェーン（記録型モック）-------------------------------
    // 数値（dX・更新後パラメータの bit 一致）は backend-cpu の部品テストと facade の CPU テストが担う。
    // ここでは部品の呼び出し回数・書き込み前後の失敗境界・静的拒否が部品の発行前に起きること・
    // Pool を含むチェーンのバッファが次 step で再利用されず hold へ退避されることを固定する。

    use fandhe_ai_tensor_core::Pool2dParams;

    const POOL_HW: usize = 8;

    /// 層の記述（Conv2d は [`CSpec`]、MaxPool2d は k2 s2）。
    #[derive(Clone, Copy)]
    enum PL {
        C(CSpec),
        P,
    }

    fn pcv(cout: usize, act: Activation) -> PL {
        PL::C(CSpec {
            cout,
            bias: true,
            act,
        })
    }

    /// store（Conv の weight・bias を順に並べる）。
    fn setup_pool(fault: Fault, layers: &[PL]) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let specs: Vec<CSpec> = layers
            .iter()
            .filter_map(|l| match l {
                PL::C(s) => Some(*s),
                PL::P => None,
            })
            .collect();
        setup_conv(fault, &specs)
    }

    /// 最終出力の shape（Conv は空間サイズを保ち、Pool は 1/2）。
    fn pool_out_shape(layers: &[PL]) -> Vec<usize> {
        let (mut c, mut hw) = (CONV_CIN, POOL_HW);
        for l in layers {
            match l {
                PL::C(s) => c = s.cout,
                PL::P => hw /= 2,
            }
        }
        vec![CONV_N, c, hw, hw]
    }

    fn run_pool_io(
        tape: &Tape,
        store: &mut DeviceParamStore,
        io: (&ResidentInput, &ResidentInput),
        layers: &[PL],
        loss: ChainLoss,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let cp = Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap();
        let pp = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let mut nodes = Vec::new();
        let mut slot = 0;
        for l in layers {
            match l {
                PL::C(s) => {
                    nodes.push(ResidentChainNode::Conv2d {
                        weight: &leaves[slot],
                        bias: s.bias.then(|| &leaves[slot + 1]),
                        params: &cp,
                        act: s.act,
                    });
                    slot += 1 + usize::from(s.bias);
                }
                PL::P => nodes.push(ResidentChainNode::MaxPool2d { params: &pp }),
            }
        }
        let opt = ResidentChainOptimizer::Sgd(cfg(0.0));
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: loss,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, io.0, io.1, &nodes, mode, true)
    }

    fn pool_io(
        tape: &Tape,
        store: &DeviceParamStore,
        layers: &[PL],
    ) -> (ResidentInput, ResidentInput) {
        let x = store
            .upload_resident_input(tape, &t(&[CONV_N, CONV_CIN, POOL_HW, POOL_HW]))
            .unwrap();
        let y = store
            .upload_resident_input(tape, &t(&pool_out_shape(layers)))
            .unwrap();
        (x, y)
    }

    fn run_pool(
        tape: &Tape,
        store: &mut DeviceParamStore,
        layers: &[PL],
    ) -> Result<TrainStepLoss, BackendError> {
        let (x, y) = pool_io(tape, store, layers);
        run_pool_io(tape, store, (&x, &y), layers, ChainLoss::Mse)
    }

    fn conv_pool_conv_pool() -> [PL; 4] {
        [pcv(3, RELU), PL::P, pcv(2, NONE), PL::P]
    }

    /// Conv(Relu)→Pool→Conv→Pool: Pool は forward・backward とも 2 回、Conv の dX は 1 回（第 1 層は作らない）。
    /// マスクは ReLU の Conv だけ。バッファは次 step で再利用せず hold へ退避する。
    #[test]
    fn pool_chain_issues_expected_parts_and_holds_every_buffer() {
        let layers = conv_pool_conv_pool();
        let (tape, mut store, c) = setup_pool(Fault::ConvOk, &layers);
        run_pool(&tape, &mut store, &layers).unwrap();
        assert_eq!(count(&c.pool_fwd), 2);
        assert_eq!(count(&c.pool_bwd), 2);
        assert_eq!(count(&c.conv_fwd), 2);
        assert_eq!(count(&c.conv_dw), 2);
        assert_eq!(count(&c.conv_dx), 1, "第 1 層の dX は作らない");
        assert_eq!(count(&c.mask), 1, "ReLU の Conv だけマスクを掛ける");
        assert_eq!(count(&c.forward), 0, "Linear の部品は呼ばない");
        assert_eq!(count(&c.sgd), 1);
        assert_eq!(count(&c.cap_calls), 0, "Graph capture は試さない");
        assert_eq!(store.step_count, 1);
        assert!(store.train_chain_bufs.is_none());
        assert!(
            store.train_chain_hold.len() >= 6,
            "{}",
            store.train_chain_hold.len()
        );
        run_pool(&tape, &mut store, &layers).unwrap();
        assert_eq!(count(&c.pool_fwd), 4);
        assert_eq!(store.step_count, 2);
        assert!(store.train_chain_bufs.is_none());
    }

    /// 連続する Pool（Conv→Pool→Pool）と末尾 Pool 単体（Conv→Pool）も通る。
    #[test]
    fn pool_chain_accepts_consecutive_and_trailing_pools() {
        for layers in [
            vec![pcv(3, NONE), PL::P],
            vec![pcv(3, RELU), PL::P, PL::P],
            vec![pcv(3, NONE), PL::P, PL::P, PL::P],
        ] {
            let (tape, mut store, c) = setup_pool(Fault::ConvOk, &layers);
            run_pool(&tape, &mut store, &layers).unwrap();
            let pools = layers.iter().filter(|l| matches!(l, PL::P)).count();
            assert_eq!(count(&c.pool_fwd), pools);
            assert_eq!(count(&c.pool_bwd), pools);
            assert_eq!(
                count(&c.conv_dx),
                0,
                "Conv は第 1 層だけなので dX を作らない"
            );
        }
    }

    /// Pool forward・末尾 Pool backward の `Unsupported` は最初の dW の前: そのまま返り poison しない。
    #[test]
    fn pool_pre_write_unsupported_returns_as_is_without_poison() {
        for fault in [Fault::PoolFwdUnsupported, Fault::PoolFirstBwdUnsupported] {
            let layers = [pcv(3, RELU), PL::P];
            let (tape, mut store, c) = setup_pool(fault, &layers);
            let err = run_pool(&tape, &mut store, &layers).unwrap_err();
            assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0);
            assert!(!store.sgd_used);
            assert_eq!(count(&c.sgd), 0);
            assert_eq!(count(&c.conv_dw), 0, "dW は書かれていない");
            assert!(
                !store.train_chain_hold.is_empty(),
                "encode 済みのバッファは保持する"
            );
        }
    }

    /// 最初の dW の後の Pool backward の `Unsupported` は `KernelLaunchFailed` へ変換され、store は poison される。
    #[test]
    fn pool_post_write_unsupported_is_converted_and_poisons() {
        let layers = conv_pool_conv_pool();
        let (tape, mut store, c) = setup_pool(Fault::PoolLaterBwdUnsupported, &layers);
        let err = run_pool(&tape, &mut store, &layers).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.conv_dw), 1, "最終 Conv の dW だけが書かれた後");
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        assert!(!store.train_chain_hold.is_empty());
    }

    /// 静的拒否はすべて部品の発行前に起き、型付きエラーで返る（store は使える状態のまま）。
    #[test]
    fn pool_static_rejections_happen_before_any_part() {
        let ok = [pcv(3, RELU), PL::P];
        let (tape, mut store, c) = setup_pool(Fault::ConvOk, &ok);
        let (x, y) = pool_io(&tape, &store, &ok);
        let no_parts = |c: &Counters| {
            count(&c.conv_fwd)
                + count(&c.conv_dw)
                + count(&c.conv_dx)
                + count(&c.pool_fwd)
                + count(&c.pool_bwd)
                + count(&c.mse)
                == 0
        };

        // 先頭の MaxPool2d・MaxPool2d だけの列（store は ok と同じ weight を持つので被覆検査より先に拒否される）。
        for layers in [vec![PL::P, pcv(3, RELU)], vec![PL::P], vec![PL::P, PL::P]] {
            let err = run_pool_io(&tape, &mut store, (&x, &y), &layers, ChainLoss::Mse);
            assert!(matches!(err, Err(BackendError::Unsupported(_))), "{err:?}");
            assert!(no_parts(&c));
        }
        // CrossEntropy。
        let err = run_pool_io(&tape, &mut store, (&x, &y), &ok, ChainLoss::CrossEntropy);
        assert!(
            matches!(err, Err(BackendError::InvalidArgument(_))),
            "{err:?}"
        );
        assert!(no_parts(&c));
        // y の shape 不一致。
        let bad_y = store
            .upload_resident_input(&tape, &t(&[CONV_N, 3, POOL_HW, POOL_HW]))
            .unwrap();
        let err = run_pool_io(&tape, &mut store, (&x, &bad_y), &ok, ChainLoss::Mse);
        assert!(
            matches!(err, Err(BackendError::ShapeMismatch(_))),
            "{err:?}"
        );
        assert!(no_parts(&c));
        // 窓が入力より大きい（空窓）: 8x8 に対する k9。
        {
            let leaves = store.snapshot_resident_params(&tape).unwrap();
            let cp = Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap();
            let big = Pool2dParams::new([9, 9], None, [0, 0], [1, 1]).unwrap();
            let nodes = [
                ResidentChainNode::Conv2d {
                    weight: &leaves[0],
                    bias: Some(&leaves[1]),
                    params: &cp,
                    act: RELU,
                },
                ResidentChainNode::MaxPool2d { params: &big },
            ];
            let opt = ResidentChainOptimizer::Sgd(cfg(0.0));
            let mode = ChainMode {
                optimizer: &opt,
                loss_kind: ChainLoss::Mse,
                optimizer_entry: false,
            };
            let err = store.train_step_device_chain_nodes_once(&tape, &x, &y, &nodes, mode, true);
            assert!(
                matches!(err, Err(BackendError::ShapeMismatch(_))),
                "{err:?}"
            );
            assert!(no_parts(&c));
        }
        // 拒否のあとも store は poison されず、正しい step が通る。
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
        run_pool_io(&tape, &mut store, (&x, &y), &ok, ChainLoss::Mse).unwrap();
        assert_eq!(store.step_count, 1);
    }

    /// Linear・LayerNorm との混在（どの位置でも）は `Unsupported`。部品は発行しない。
    #[test]
    fn pool_mixed_with_linear_or_layer_norm_is_rejected() {
        let layers = [pcv(3, RELU), PL::P];
        let (tape, mut store, c) = setup_conv(
            Fault::ConvOk,
            &[CSpec {
                cout: 3,
                bias: true,
                act: RELU,
            }],
        );
        let _ = &layers;
        let (x, y) = pool_io(&tape, &store, &layers);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let cp = Conv2dParams::new([3, 3], [1, 1], [1, 1], [1, 1], 1).unwrap();
        let pp = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let opt = ResidentChainOptimizer::Sgd(cfg(0.0));
        let lin = ResidentChainNode::Linear {
            weight: &leaves[0],
            bias: None,
            act: NONE,
        };
        let ln = ResidentChainNode::LayerNorm {
            weight: None,
            bias: None,
            eps: 1e-5,
        };
        let conv = ResidentChainNode::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: &cp,
            act: RELU,
        };
        let pool = ResidentChainNode::MaxPool2d { params: &pp };
        let res = ResidentChainNode::Residual { start: 0 };
        for nodes in [
            vec![conv, pool, lin],
            vec![lin, pool],
            vec![conv, pool, ln],
            vec![ln, conv, pool],
            // 残差との混在（#4496）。
            vec![conv, pool, res],
            vec![res, conv, pool],
        ] {
            let mode = ChainMode {
                optimizer: &opt,
                loss_kind: ChainLoss::Mse,
                optimizer_entry: false,
            };
            let err = store.train_step_device_chain_nodes_once(&tape, &x, &y, &nodes, mode, true);
            assert!(matches!(err, Err(BackendError::Unsupported(_))), "{err:?}");
            assert_eq!(
                count(&c.conv_fwd) + count(&c.pool_fwd) + count(&c.forward) + count(&c.mse),
                0
            );
        }
        store.check_not_poisoned().unwrap();
    }

    // ---- イシュー #4496: 残差（skip 接続）ノード（記録型モックによる構造・失敗境界・静的検査・再利用） ----

    fn res_log(c: &Counters) -> Vec<ResCall> {
        c.res_calls.lock().unwrap().clone()
    }

    /// 中間の skip 元（`start = 1`）: forward で加算 1 回、skip 元の反復でブロック先頭の d_input（転置格納）と
    /// 上流勾配 `g_R`（行優先）を合流し、合流結果が skip 元ノード（LayerNorm）の上流勾配になる。
    #[test]
    fn residual_middle_skip_encodes_forward_add_and_gradient_merge() {
        let specs = [
            N,
            L(D_HID, Activation::Relu),
            L(D_IN, Activation::None),
            R(1),
            N,
        ];
        let (tape, mut store, c) = setup_ln(Fault::None, false, &specs);
        run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap();
        assert_eq!(count(&c.ln_fwd), 2);
        assert_eq!(count(&c.forward), 2);
        assert_eq!(
            res_log(&c),
            vec![
                // forward: skip（out[0]）+ ブロック出力（out[2]）。
                (vec![M, D_IN], RM, vec![M, D_IN], RM),
                // 合流: g_R（LayerNorm の dx・行優先）+ ノード 1 の d_input（格納 `[D_IN, M]`・転置）。
                (vec![M, D_IN], RM, vec![D_IN, M], TR),
            ]
        );
        assert_eq!(count(&c.dw), 2);
        assert_eq!(count(&c.lhs), 2);
        assert_eq!(count(&c.mask), 1, "ブロック内の ReLU マスク 1 回");
        let got: Vec<_> = ln_bwd_log(&c).iter().map(|(l, _, _)| *l).collect();
        assert_eq!(
            got,
            vec![RM, RM],
            "末尾 LN は dPred 系の行優先、先頭 LN は合流結果（行優先）を受ける"
        );
        assert_eq!(count(&c.sgd), 1);
        assert_eq!(store.step_count, 1);
    }

    /// skip 元がチェーン入力 x（`start = 0`）: forward の加算だけで、x の勾配は作らないので合流しない。
    #[test]
    fn residual_from_chain_input_has_no_gradient_merge() {
        let specs = [
            L(D_IN, Activation::Relu),
            L(D_IN, Activation::None),
            R(0),
            N,
        ];
        let (tape, mut store, c) = setup_ln(Fault::None, false, &specs);
        run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap();
        assert_eq!(res_log(&c), vec![(vec![M, D_IN], RM, vec![M, D_IN], RM)]);
        assert_eq!(count(&c.dw), 2);
        assert_eq!(count(&c.lhs), 1);
        assert_eq!(count(&c.mask), 1);
        let got: Vec<_> = ln_bwd_log(&c).iter().map(|(l, _, _)| *l).collect();
        assert_eq!(got, vec![RM]);
    }

    /// 残差が列末尾: 上流勾配は dPred（行優先）で、合流の `a` はその dPred になる。
    #[test]
    fn residual_at_chain_end_uses_dpred_as_upstream_gradient() {
        let specs = [
            N,
            L(D_HID, Activation::Relu),
            L(D_IN, Activation::None),
            R(1),
        ];
        let (tape, mut store, c) = setup_ln(Fault::None, false, &specs);
        run_nodes(&tape, &mut store, &specs, &cfg(0.0)).unwrap();
        assert_eq!(
            res_log(&c),
            vec![
                (vec![M, D_IN], RM, vec![M, D_IN], RM),
                (vec![M, D_IN], RM, vec![D_IN, M], TR),
            ]
        );
        let got: Vec<_> = ln_bwd_log(&c).iter().map(|(l, _, _)| *l).collect();
        assert_eq!(got, vec![RM]);
        assert_eq!(count(&c.dw), 2);
    }

    /// 計画段階の拒否は部品の発行前（forward・dW・加算とも 0 回）で、store は使える状態のまま。
    #[test]
    fn residual_plan_rejects_invalid_node_lists_before_any_part() {
        let relu = Activation::Relu;
        let none = Activation::None;
        // (構成, 期待する型)。0 = InvalidArgument, 1 = Unsupported, 2 = ShapeMismatch。
        let cases: Vec<(Vec<NodeSpec>, u8)> = vec![
            // 先頭ノードが残差。
            (vec![R(0), L(D_IN, none)], 0),
            // 空ブロック（start == 自分の位置）。
            (vec![L(D_IN, relu), R(1), N], 0),
            // 同じ skip 元の共有・重なり（2 つ目の start が直前の残差の位置以下）。
            (
                vec![
                    L(D_IN, relu),
                    L(D_IN, none),
                    R(0),
                    N,
                    L(D_IN, relu),
                    L(D_IN, none),
                    R(0),
                    N,
                ],
                1,
            ),
            // 入れ子（2 つ目の start が直前の残差の位置と同じ）。
            (
                vec![
                    N,
                    L(D_IN, relu),
                    L(D_IN, none),
                    R(1),
                    N,
                    L(D_IN, relu),
                    L(D_IN, none),
                    R(3),
                ],
                1,
            ),
            // 2 経路の幅の不一致（skip は x の幅 D_IN・ブロック出力は D_HID）。
            (vec![L(D_HID, relu), R(0), N], 2),
            // 直後が Linear（残差出力の勾配が転置格納になる配置）。
            (vec![L(D_IN, relu), L(D_IN, none), R(0), L(D_IN, none)], 1),
            // 残差の連続。
            (vec![L(D_IN, relu), L(D_IN, none), R(0), R(0)], 1),
        ];
        for (specs, kind) in cases {
            let (tape, mut store, c) = setup_ln(Fault::None, true, &specs);
            let r = run_nodes(&tape, &mut store, &specs, &cfg(0.0));
            let ok = match kind {
                0 => matches!(r, Err(BackendError::InvalidArgument(_))),
                1 => matches!(r, Err(BackendError::Unsupported(_))),
                _ => matches!(r, Err(BackendError::ShapeMismatch(_))),
            };
            assert!(ok, "{specs:?}: {r:?}");
            assert_eq!(
                count(&c.forward) + count(&c.ln_fwd) + count(&c.dw) + count(&c.sgd),
                0,
                "{specs:?}"
            );
            assert!(res_log(&c).is_empty(), "{specs:?}");
            assert_eq!(count(&c.res_into), 0, "{specs:?}");
            store.check_not_poisoned().unwrap();
            assert_eq!(store.step_count, 0, "{specs:?}");
        }
    }

    /// 先頭 Embedding を skip 元（入力が ids）にする `start = 0` は部品の発行前に `Unsupported`。
    #[test]
    fn residual_from_embedding_input_is_rejected_before_any_part() {
        let (tape, mut store, c) = setup_emb(Fault::None, false, &[(D_IN, Activation::None)]);
        let x = emb_ids(&tape, &store, &[0, 1, 1, 5], VOCAB).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [
            ResidentChainNode::Embedding {
                weight: &leaves[0],
                padding_idx: None,
            },
            ResidentChainNode::Linear {
                weight: &leaves[1],
                bias: Some(&leaves[2]),
                act: Activation::None,
            },
            ResidentChainNode::Residual { start: 0 },
        ];
        let opt = ResidentChainOptimizer::Sgd(cfg(0.0));
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        let r = store.train_step_device_chain_nodes_once(&tape, &x, &y, &nodes, mode, true);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_eq!(count(&c.emb_fwd) + count(&c.forward) + count(&c.dw), 0);
        store.check_not_poisoned().unwrap();
    }

    /// forward の加算が `Unsupported`（どの勾配書き込みよりも前）なら store は変わらず poison もしない
    /// （facade の Tape 経路への全体フォールバック条件のまま）。
    #[test]
    fn residual_forward_unsupported_is_a_pre_write_failure() {
        let specs = [
            L(D_IN, Activation::Relu),
            L(D_IN, Activation::None),
            R(0),
            N,
        ];
        let (tape, mut store, c) = setup_ln(Fault::ResFwdUnsupported, false, &specs);
        let r = run_nodes(&tape, &mut store, &specs, &cfg(0.0));
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert_eq!(count(&c.dw) + count(&c.sgd), 0);
        store.check_not_poisoned().unwrap();
        assert_eq!(store.step_count, 0);
    }

    /// 書き込み後の合流の `Unsupported` は `KernelLaunchFailed` へ変換され、store は poison される。
    /// encode 済みのバッファは `train_chain_hold` へ退避される。
    #[test]
    fn residual_merge_unsupported_after_write_is_converted_and_poisons() {
        let specs = [
            N,
            L(D_HID, Activation::Relu),
            L(D_IN, Activation::None),
            R(1),
            N,
        ];
        let (tape, mut store, c) = setup_ln(Fault::ResMergeUnsupported, false, &specs);
        let r = run_nodes(&tape, &mut store, &specs, &cfg(0.0));
        assert!(
            matches!(r, Err(BackendError::KernelLaunchFailed(_))),
            "{r:?}"
        );
        assert!(store.check_not_poisoned().is_err());
        assert_eq!(count(&c.sgd), 0);
        assert!(!store.train_chain_hold.is_empty());
    }

    /// 残差を含む列は Graph capture を試さない。再利用は forward の加算出力だけで、合流バッファは
    /// step を跨いで再利用せず毎 step 確保する。鍵の種別は残差が 6・直後が残差の活性化なし Linear が 1。
    #[test]
    fn residual_chain_never_tries_capture_and_reuses_only_forward_outputs() {
        let specs = [
            N,
            L(D_HID, Activation::Relu),
            L(D_IN, Activation::None),
            R(1),
            N,
        ];
        let (tape, mut store, c) = setup_ln(Fault::None, true, &specs);
        let x = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[M, D_IN])).unwrap();
        for _ in 0..2 {
            run_nodes_io(&tape, &mut store, &x, &y, &specs, eps_ok(), &cfg(0.0)).unwrap();
        }
        // 1 step 目: forward 確保 1 + 合流確保 1。2 step 目: forward は再利用（`_into`）・合流は確保 1。
        assert_eq!(res_log(&c).len(), 3);
        // `_into`: 初回プローブ（forward・合流で 1 回ずつ）+ 2 step 目の forward 再利用 1 回。
        assert_eq!(count(&c.res_into), 3);
        assert_eq!(
            store.train_chain_bufs.as_ref().unwrap().key.2,
            vec![2u8, 0, 1, 6, 2]
        );
        c.cap_mode.store(CAP_REPLAY, Ordering::SeqCst);
        for _ in 0..2 {
            run_nodes_io(&tape, &mut store, &x, &y, &specs, eps_ok(), &cfg(0.0)).unwrap();
        }
        assert_eq!(count(&c.cap_calls), 0);
        assert_eq!(count(&c.sgd), 4);
        assert_eq!(store.step_count, 4);
    }
}
