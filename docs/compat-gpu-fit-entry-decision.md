# GPU 学習入口（Keras 風 `fit`）の公開形 決定記録

イシュー #4359（親 #4358「入口の設計記録」・ルート #4357「Sequential の GPU 学習」）。
`docs/compat-train-step-hook-decision.md` §0 が定める「公開面の追加は設計判断記録 →
実装の 2 段」の 1 段目にあたる。本記録は**入口の形の比較と推奨形の提示のみ**を扱い、
コード（`.rs`）・`Cargo.toml`・`docs/spec`・tolerance・baseline・`compat-api-scope.md` は変更しない。
推奨形は 2026-11-23 に所有者が承認した（§13。承認は #4361〈owner:human〉）。承認後も公開状態は未公開で、公開は実装 issue（#4374 配下）で行う。

## §0 結論

| 項目 | 内容 |
|---|---|
| 推奨形 | **案 B**（専用入口 `Sequential::fit_on`／`fit_on_with_callbacks` の追加。§4） |
| 変更の種類 | **追加のみ**。既存 `fit` 系 6 系統・`FitConfig`・`train_step_resident` のシグネチャと挙動は不変 |
| 公開状態 | **承認済み・入口を追加済み（#4375）・学習ループは #4376・callbacks／検証の評価経路は #4377・比較テストは #4378 で実装済み・未リリース**（2026-11-23 承認。§13・§17。実装は #4374 配下の #4375〜#4378） |
| 未対応構成 | **静的に判定できる未対応**（層・損失・optimizer・組合せ）は store を作る前に型付きエラー（`Unsupported`）で拒否し、CPU へ暗黙にフォールバックしない（§6）。データを見て初めて決まる未対応（E5。`CrossEntropy` の target 符号化案を採る場合のみ）は既存のクラス範囲検証の後の別段で返す。x・重みの H2D はそれより前に済んでいてよく、E5 が止めるのは判定対象バッチの y の H2D とそれ以降である（§4 E5） |
| `unsafe`・依存 | 追加なし |
| REQ-12 | 入口が受けるのは `Device` 識別子だけ（3 案とも同じ）。詳細は §11 |

## §1 位置づけ・出典

- 課題: `compat::Sequential` の `fit` 系は内部で `crate::tape()`（CPU 固定）を使い、デバイスを
  指定できない（`crates/facade/src/compat/training.rs`）。GPU 学習の既存入口は低レベルの
  `init_device_param_store` → 専用の学習ステップ `train_step_resident`（MSE mean・SGD 固定、
  Linear＋ReLU のみ。`crates/facade/src/compat/sequential.rs`）と、Tape の組み合わせ経路
  （`forward_resident` → 損失 → `Tape::backward_device_param_store` →
  `Tape::step_device_param_store_adam` 等）である。MSE mean・SGD・Linear＋ReLU の制限は
  専用の学習ステップ入口 `train_step_resident` に限る。どちらも Keras 風の書き方ではなく、
  `fit` 系からは GPU を使えない。
- ハンズオン（2026-11-21）で、低レベル経路なら CrossEntropy＋Adam が Metal 上で動いたと
  イシュー本文に記載されている。**これはイシュー本文の記述の引用であり、本記録では検証していない**。
- 関連 issue: 兄弟 #4360（対応範囲の段階分け・REQ-2・REQ-12・転送回数）、承認 #4361、
  実装 #4374（#4375〜#4378）、層拡張 #4379／#4383／#4386、parity #4392、site #4396、
  チェーン拡張 #4362（CrossEntropy）・#4367（Adam／AdamW）・#4370（活性化）。
- 関連 doc: `compat-resident-train-step-decision.md`（§3 案 A/B・§4 P1〜P7・§5 範囲外 2 段・
  §6 REQ-12・§7 不変条件）、`compat-fit-evaluate-design.md`、`compat-callbacks-design.md`
  （§4.2 callbacks は `FitConfig` に含めない・§4.5 LR 同期）、`compat-train-step-hook-decision.md`、
  `facade-device-handle-design.md`、`train-step-resident-parts-design.md`、`compat-api-scope.md` §0・§5。
- コードで確認した現状（シンボル名で示す。行番号は動くため書かない）:
  - `fandhe_ai::tape_for(Device)` は存在する（`crates/facade/src/lib.rs`）
  - 常駐入口の拒否は `Sequential::contains_resident_unsupported_layer`・
    `reject_untracked_parametric_layer_resident`
  - `FitConfig` は `Copy + Eq`（`api_surface.rs::fit_config_keeps_copy_eq_for_0_9_0_compat` が固定）
  - `Device` は `Copy + Eq + Hash`・`#[non_exhaustive]`

## §2 比較する候補

| 案 | 内容 |
|---|---|
| A | `FitConfig` にデバイスを持たせる（`FitConfig::new(..).device(Device::Metal)` を既存 `fit` 系へ渡す） |
| B | 専用入口を足す（`Sequential::fit_on(device, x, y, config)` と callbacks・validation・metrics 版） |
| C | `compile` 時に指定する（`compile_on(device, optimizer, loss)`。`Compiled` がデバイスと `DeviceParamStore` を持ち続ける） |
| D（参考） | 既存 `fit` を `tape_for(device)` の Tape 経路で回す（入口追加なし）。`TapeNode` の値はホスト専用で演算ごとに転送が起きる。`compat-resident-train-step-decision.md` §3 の案 B（Tape のデバイス値化）不採用と同じ理由で退ける |

## §3 比較表

| 軸 | A: FitConfig | B: 専用入口（推奨） | C: compile 時 |
|---|---|---|---|
| store・デバイス側 optimizer 状態の置き場と寿命 | fit ごとに作るか `Sequential` に持つか決める必要があり、`fit` を 2 回呼ぶ不変条件（`fit_twice_equals_fit_once_with_double_epochs`）に波及 | 呼び出しの中に閉じる。終了時にホストへ書き戻す。ホストが重みの正のまま | `Compiled` が store を持ち続ける。`save_model`／`state_dict`／`predict`／`evaluate` との間で重みの正が二重になる。CPU と GPU の fit を交互に呼ぶと不整合を管理する必要がある |
| `FitConfig: Copy + Eq` | `Device` は `Copy + Eq` なので型としては載るが、資源の指定を値の設定へ混ぜる。#4415 の `Default`・builder 提案とは両立するが `Default` は CPU になる | 不変 | 不変 |
| 入口の増え方 | `fit`・`fit_with_callbacks`・`fit_with_metrics`・`fit_with_prefetch`・`fit_with_train_step`・`fit_with_weights` の 6 系統すべてに未対応組合せの検査が要る | 新入口 2 本だけ。フック・prefetch・重み付けは引数がなく構造的に受けない | 既存 6 系統すべてに波及 |
| auto trait | 影響は設計次第 | 影響なし | `DeviceParamStore` は `!Send`。`Sequential` が持つと `Send` 性が変わりうる。現状の `Sequential` は `nn::Module` に `Send` 境界がなく `Vec<Box<dyn Module>>` を保持するため `!Send` と読めるが、コンパイルでの確認は**未確認**。もし `Send` なら案 C は追加のみにならない |
| 既存挙動の変化 | 設定値で既存シグネチャの挙動が分岐する | なし | `compile` 後の fit の挙動がデバイスで分岐する |
| 未対応構成の拒否 | 実行時検査のみ | シグネチャで受けない組合せを作れる。残りは実行時に拒否 | 実行時検査のみ |
| REQ-12 | `Device` 識別子だけ | 同左 | 同左 |

案 D は演算ごとのホスト転送が残るため、転送回数の面で GPU 学習の目的（#4357）を満たせず不採用。

## §4 推奨形（案 B）

本記録の規範（「〜とする」）は次の 2 つに限る。(A) 公開形（入口の名前・署名・エラー型の区分・推奨案と比較）、
(B) ユーザーから観測できる挙動の既存 CPU 入口との等価（本節の等価規定・(i)〜(iii)・例外 E1〜E5）。
内部実装の契約（経路の切替・store の扱い・転送・D2H の頻度等）は規範にせず §17 へ申し送る。

理由: 既存 `fit` 系 6 系統と `FitConfig` を変えない・未対応の組合せをシグネチャで受けない・
store を呼び出しの中へ閉じて重みの正を二重にしない・`compat-resident-train-step-decision.md`
P5 の「将来の損失・最適化は別入口の追加で扱う」と同じ方向、の 4 点。

下流 issue（#4375〜#4378）向けの公開形（2026-11-23 に承認済み。§13。変える場合は同じ PR で本記録を更新し、所有者の承認を得る）。

```rust
impl Sequential {
    pub fn fit_on<T: FitTarget>(
        &mut self, device: Device, x: &Tensor<f32>, y: &Tensor<T>, config: FitConfig,
    ) -> Result<History, AutodiffError>;

    pub fn fit_on_with_callbacks<T: FitTarget>(
        &mut self, device: Device, x: &Tensor<f32>, y: &Tensor<T>, config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback], metrics: &[Metrics],
    ) -> Result<History, AutodiffError>;
}
```

`compile` は既存のまま使い、optimizer・loss はデバイスに依らない設定として `Compiled` に残す。
`Device::Cpu` も受け付ける（CPU の `fit` へは委譲しない）。

### 既存 CPU 入口との等価（(B)。本記録の他の節はこの規定を参照し、独自の細部を書かない）

`fit_on`／`fit_on_with_callbacks` は、既存の `fit_with_callbacks_named` → `run_fit` →
`run_evaluate_with_metrics`（`crates/facade/src/compat/training.rs`）と、次を**同じにする**。
各項目は既存の同名関数の挙動を正とし、本記録では細部を言い換えない（細部が要るときは該当関数を読む）。

- 処理順と検査の位置: 引数・組合せの検証群 → `EarlyStopping` のリセット → ロガー・EMA・SWA の `begin_fit` →
  `run_fit`（データセット／ローダー構築 → epoch ループ）。検査をどの位置で行うかも既存と同じ（E1 を除く）。**#4375 の暫定実装の注記**: 学習ループ（#4376）が未実装の間は E1 通過後も確定的に `Unsupported` を返すため、`EarlyStopping` のリセット・ロガーの `begin_fit` より前に返す（既存ログ・EarlyStopping の状態を壊さない）。学習ループを実装する #4376 でこの位置を上記の処理順へ戻した（E1 → `EarlyStopping` のリセット → ロガーの `begin_fit` → `set_training(true)` → 本体 → `end_fit` → モード復元。Host と同じ処理順）
- バッチ分割と端数バッチ: 学習は `FitConfig`（`drop_last` を含む）の扱いを含めて `run_fit` と同じ、
  検証は `run_evaluate_with_metrics` と同じ。異なる分割・集計は許さない
  （`History.val_loss`・`EarlyStopping`・`ModelCheckpoint` の判断を変えるため）。
  分割はホスト側の既存ローダーが担うため、`drop_last` は初期段階の `Unsupported` にしない
- callback のリセット規則: 既存の `fit_with_callbacks` と同じ（`callbacks.rs` 冒頭「epoch 番号の数え方」）。
  エラー直後に観測できるのは失敗した呼び出しが残した状態のままで、再呼び出し後は既存の規則に従う
  （`EarlyStopping` は `reset_for_fit` 到達でリセット、`ModelCheckpoint`・`LrSchedule`・`Ema`・`Swa` は継続）。
  引き継がせたくない callback は呼び出し側が新しく用意する（`fit_on` は callback を受けない）
- 学習率: optimizer に残るのは各 epoch 開始時に反映した値（最終 epoch で実際に使った値）である。
  epoch 末に callback が更新した次回用の値は callback が保持し、optimizer へは反映しない（既存を正とする。
  `compat-callbacks-design.md` §4.5）。**epoch 開始時の学習率をその epoch の更新（`step_device_param_store*` を含む）へ渡すことは、常駐チェーン経路と、テストが比較先に組む Tape 参照経路（§10）の両方に適用する規範である**（承認済み・§13 P2-3。参照経路が別の学習率を使うと比較が成立しない）
- optimizer 状態: fit 呼び出しの間の持ち越しと終了時のホストへの保存（初回呼び出しで生成される状態を含む）は
  既存と同じ。ホストへ戻せない optimizer は初期段階で `Unsupported`（E3）
- 終了時の重み: 正常終了時は `restore_best_weights` を含め既存と同じ（ベスト重みを適用し、重みだけを戻す）。失敗時は E2
- エラー: 既存の処理が返すエラーは既存と同じ型・variant で返す（エラー表）
- **ユーザーから観測できる出力**（`History`、callback・`save_model` に渡す重み、終了後のホストモデル）は、
  次の 3 段で既存と等価にする:
  - (i) **形式と手順**: 出力の型・キー・形状、`History` の各列の集計手順（どのバッチをどう重み付けするか）、
    callback を呼ぶ順序と回数は、**各経路が実際に実行した epoch の中で**既存と同じ（停止 epoch・保存 epoch が CPU 版と一致するかは (iii) と §10 で扱い、ここでは保証しない。承認済み・§13 判断 5・P2-2）。重みは既存の `Sequential::state_dict()` と同じキー（`0.weight` 等）・
    形状とし、同じモデルの `load_state_dict` で復元できる形（メモリ内保存・ファイル保存の両方）にする。
    callback が保存する重みは学習中の現在の重みである（ホストモデルの学習前の重みではない）。デバイス上の
    中間表現（スロット順のテンソル列・世代つきの loss ハンドル等）は出力へそのまま出さない
  - (ii) **浮動小数点値の合否**: (a) 常駐チェーンと同一デバイスの Tape 経路が両方成立する構成の経路間比較は
    bit 一致（`Loss::CrossEntropy` を含む構成での成立条件は §10）。CPU 版との比較は REQ-2 統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）を適用する。
    **baseline 方式を使えるのは、`.claude/rules/coding-rust.md`／AGENTS.md の条件（単一の連続縮約ループとは
    異なる結合順序で部分和を求める構造を持つカーネル・実機実測値のみ・人間承認）を満たす場合に限り、
    それ以外は統一複合判定を適用する**。(b) Tape 経路だけが成立する構成の比較先と判定方式は §10 に定める（Phase 3 には該当しない。上記の条件を引く）。REQ-2 の判定式・tolerance は変えない
  - (iii) **離散的な結果**（`argmax` に基づく分類 metrics、監視値による `EarlyStopping`／`ModelCheckpoint`／
    `LrSchedule` の判断）: 浮動小数点値が (ii) で合格でも CPU 版と一致するとは限らない（許容誤差内の
    logits の差で `argmax` や監視値の大小が変わりうる）。CPU 版との一致を要求するか、受け入れ条件は §10 の (iii)
    （承認済み）に定める。**一致を要求するのは §10 の前提条件を assert した入力に限り**、それ以外では一致を保証しない（§13 P2-6）

これと違ってよいのは次の例外**だけ**である（例外以外の検証・位置・エラーは既存どおり。既存が転送後・実行時に
失敗しうる検査も、そのまま失敗しうる）:

- E1（GPU 固有の事前検査の位置）: デバイスの解決・対応可否、モデル・損失・optimizer の静的な未対応判定、
  検証指定時の eval 経路の可否は GPU 固有で既存に対応物がないため、引数・組合せの検証群の直後・
  `EarlyStopping` のリセットの前に置く。これだけが転送前の静的検査である。**既存と同じ検査（データセット／
  ローダーの検査・形状の適合検査・検証データの検査等）は前倒しせず、既存と同じ位置で同じエラーを返す**
- E2（失敗時の重み）: `Err` を返すときは、モデル重み・optimizer 状態とも呼び出し前の状態を残し、ベスト重みも
  適用しない（既存の `run_fit` は成功済みバッチの更新と取得済みのベスト重みを残す）。callback の副作用
  （チェックポイント・ログ・最良値・進捗）は巻き戻さない。残存したチェックポイントの扱いは呼び出し側が担い、
  `Err` 時にチェックポイントが書かれていた場合の通知方法は #4360 で定める（→ §9）
- E3（初期段階の `Unsupported`）: §6 の拒否一覧・`Ema`／`Swa`・`Lambda` の扱い（#4360。→ §9）。データ依存の拒否は E5
- E4（書き戻し時点）: ホストモデルへの書き戻しは終了時のみ
- E5（データ依存の `Unsupported`）: `Loss::CrossEntropy` の target を f32 へ符号化して H2D する案（§9）を採るときに限り、
  クラス添字が符号化の厳密範囲（2^24）を超える有効なデータで `AutodiffError::Backend(BackendError::Unsupported(String))`
  を返してよい。E1 と違い**データを見て初めて決まる**ため転送前の静的検査ではなく、既存のクラス範囲検証
  （形状・範囲外添字のエラー）を通過した**後**に判定する。優先順位は常に「既存のエラー（範囲外添字を含む）→ E5」で、
  範囲外の添字を E5 で置き換えない。**E5 が禁止する転送は、判定対象バッチの y（target）の H2D と、そのバッチ以降の更新だけ**である（x・重みの転送は E5 の対象外で、E5 の判定より前に済んでいてよい）。E5 は既存のクラス範囲検証と同じクラス数 C（logits の class 軸の長さ。既存の `Var::cross_entropy_loss` が `logits_shape[class_dim]` で取る値）を使い、y の値だけでは判定しない（例: 添字 2^24+1 は C = 2^24+1 なら既存の範囲外エラー、C = 2^24+2 なら E5 の対象）。C は logits の形状（ホスト側の形状メタデータ。値の D2H は要らない）から、その y の H2D の**前**に得る。具体的な取得手段は #4363／#4376 が決める。判定の順は「既存のクラス範囲検証 → E5 → y の H2D」で、先に通る既存検証が失敗すればそのエラーが勝つ。E5 が `Err` を返すときの重みは E2 に従う。E5 は上の例外一覧の他項目と同様、この符号化案を採った場合の例外であり、
  **#4363 で符号化案を採った（採用の確定。新しい承認ではなく、#4361 が #4363 に委ねた表現選択を行ったもの）**。判定順は
  「rank 1 の形状検査 → 既存のクラス範囲検証（`InvalidArgument`）→ E5（有効な添字が 2^24 超なら `Unsupported`）→ 符号化して H2D」で、
  E5 のとき y の H2D は起きない。テスト: `upload_class_targets_checks_range_before_e5_and_skips_h2d_on_error`（autodiff の mock）・
  `e5_returns_unsupported_and_keeps_store_usable`（facade の `train_step_chain_ce_tests_4363`）。

### エラー表（(A)。新しいエラー型・variant は足さない。3 区分で variant は完全名で書く）

| 区分 | 事象 | エラー |
|---|---|---|
| 既存の処理が返すもの | 入力検証・未 compile・容量確保の失敗など、既存の `fit`／`fit_with_callbacks` が返すもの | **既存と同じ型・variant**（`AutodiffError::InvalidArgument`、`AutodiffError::Shape(..)` 等。既存を正とし、本記録は列挙しない。`BackendError::InvalidArgument` ではない） |
| GPU 固有の未対応 | 未対応の層・損失・optimizer・組合せ（§6・E1・E3）。**既存の検査（引数・組合せの検証群。例: `batch_first=false` の `MultiheadAttention` に対する既存の `reject_seq_first_layer_for_fit` の `InvalidArgument`）を通った構成にだけ返し、既存の入力エラーが先にある構成では既存のエラーを優先する**（承認済み・§13 P2-1）。加えて、`Loss::CrossEntropy` の target を f32 へ符号化する案を採った場合に限り、クラス添字が 2^24 を超える有効なデータ（E5。発生条件と検証順序は §4 の E5 を参照。既存の形状・クラス範囲検証の後に判定する） | `AutodiffError::Backend(BackendError::Unsupported(String))`（`String` に理由を入れる） |
| デバイス・バックエンド由来 | デバイス不在・範囲外 ordinal | `tape_for` の戻り値は `Result<Tape, BackendError>`。`Err(e)` を `AutodiffError::Backend(e)`（既存の `From<BackendError> for AutodiffError`）で包んで返す。`e` の variant と内容は変えない |
| 〃 | 状態の poison 等 | `AutodiffError::Backend(BackendError::StorePoisoned)`（P6 と同じ） |

## §5 公開面と既存 `train_step_resident`（P5）との関係

- P5 のシグネチャ（SGD・MSE mean 固定）は変えない。`fit_on` は P5 より上の入口である
- CrossEntropy（#4362）・Adam／AdamW（#4367）・活性化（#4370）のチェーン拡張は内部として足し、
  **公開面は `fit_on` 系だけ**を推奨する。facade から再エクスポートしない（`DeviceParamStore` は型ごと
  再エクスポートされるため、その `pub fn` を足すと公開面が増える。呼び出し口の形は §17）。P5 の別損失版など
  低レベルの公開入口を足すかは本記録では推奨せず、必要になったら別の承認事項にする。
  #4361 の承認対象は「`fit_on` 系 2 本」に絞られ、承認済み（§13）

## §6 未対応の扱い

- 暗黙の CPU フォールバック（`tape_for(device)` の代わりに `crate::tape()` で回す）と、演算単位のホスト
  フォールバック（`BackendOps` 内でホストへ落とす。`train-step-resident-parts-design.md` と同じ方針）は**禁止**する
- 静的に判定できる未対応構成は store を作る前に `Unsupported`（エラー表）で拒否する（位置は E1）。データ依存の未対応（E5）はこの事前拒否の対象外で、既存の検証後に判定する。同一デバイス内で別の計算経路
  （Tape 経路）へ切り替えることは Phase 3 では許さない（§9）。**将来許すときも、実行時の Tape 経路への切替は、事前検証を通過し、チェーンが書き込み前に store を変えず副作用なしで `Unsupported` を返した場合に限る**（「store を変えず」は §9 の「store は不変」と同じ意味で、params・velocity・`step_count`・`sgd_used` を指し、直前の loss ハンドルの可読性は含まない）（入力エラー・実行時エラー・poison は store が未変更でもそのまま返す。承認済み・§13 P2-4。事実関係の詳細は §17 項目 2）
- **優先順位**: GPU 固有の `Unsupported`（E1・E3）を返してよいのは、既存の検査（引数・組合せの検証群、`reject_seq_first_layer_for_fit` 等）を通った構成だけである。既存の検査が失敗する構成（例: `batch_first=false` の `MultiheadAttention`）は、GPU 固有の判定より先に既存のエラー（`InvalidArgument` 等）を返す（承認済み・§13 P2-1）
- 初期段階で拒否する組合せ（E3）: 常駐非対応の層（#4379／#4383／#4386 で段階的に解除）・未対応の損失と
  optimizer（L-BFGS を含む）・AMP・param groups・`accumulate_steps > 1`・
  未対応の callback（§7）。チェーン非対応の構成（空モデル・未対応の活性化）の扱いも #4360 の段階分けに従う（→ §9）。`validation_split` は #4420 で拒否一覧から外した（分割はホスト側の処理で、§9。実装結果は §17）
- `FitWeights`・学習 step フック・prefetch は入口に引数がなく、構造的に受けない

## §7 callbacks・metrics・validation

- 初期段階の callback の対応（E3）: `LrSchedule`・`EarlyStopping`・`ModelCheckpoint`・`CsvLogger`／`JsonLogger`
  は対応する。`Ema`／`Swa` は `Unsupported`。`Lambda` は既存シグネチャでは重みを受けないため重み同期が
  不要で、対応する（§9。承認済み）
- validation・metrics の分割・集計・引数検証は §4 の等価規定に従う。CPU 版との比較の合否は §4 の (ii)(iii)
- `evaluate`・`predict` の GPU 版は #4377 の範囲（#4377 で `fit_on` 系の検証・metrics の内部経路として実装済み。新しい公開入口は足さない）

## §8 後続のための予約節

#4360 は本ファイルへ追記し、別ファイルを作らない。

## §9 対応範囲の段階分け（#4360 で記入）

**承認済み（2026-11-23。§13）**。以下は #4360 の推奨を所有者が承認したもので、規範である。

### 段階と担当 issue

| 段階 | 範囲 | 担当 issue |
|---|---|---|
| 段階 1（MLP） | 層: `Linear`（再パラメータ化なし）、活性化は `ReLU`・`Sigmoid`・`Tanh`・`GELU`（モデル末尾の活性化も許す。`gelu_tanh` を含めるかは #4372 が決め、含めないなら `Unsupported`）、Dropout 系は p = 0 のものに限り恒等写像として通す（下記「範囲外」の Dropout 系の項。#4375 の事前拒否判定は p = 0 を通し、p > 0 を拒否する）／損失: `Loss::Mse`・`Loss::CrossEntropy`（mean）／optimizer: `Optimizer::Sgd`（チェーンの `step()` 前提条件の範囲）・`Adam`・`AdamW`／callback: `LrSchedule`・`EarlyStopping`・`ModelCheckpoint`・`CsvLogger`・`JsonLogger`・`Lambda`／明示の validation・metrics、`validation_split` | #4362・#4367・#4370 → #4374（#4375〜#4378）→ #4420 |
| 段階 2（CNN） | `Conv2d`・`MaxPool2d`・`Flatten` | #4379・#4383 |
| 段階 3（Transformer） | `LayerNorm`・`Embedding`・`MultiheadAttention`（batch_first のみ。seq-first は既存の `reject_seq_first_layer_for_fit` が先に `InvalidArgument` を返す）。`add_transformer_encoder`（層型 `TransformerEncoderLayer`）は**内部合成**（MHA → 残差 → LayerNorm → FFN〈ReLU〉→ 残差 → LayerNorm、dropout = 0）で対応する範囲に加える（2026-11-28 所有者承認・<https://github.com/Fandhe-AI/fandhe-ai/issues/4497#issuecomment-7237564671>。下の判断表の行も参照）。常駐チェーンの対応は #4497、`fit_on` の E1 の解除は #4498（CPU。実装済み。Mean を含まない構成。§17 の #4498 の節）。CUDA・ROCm は専用フラグ `transformer_encoder` で拒否を続ける（CUDA は残差部品が無い）。**Metal は #5319 で受理に変えた**（2026-12-21 所有者決定。MSE・SGD〈momentum なし〉・検証データなしの範囲。Mean・CE・Adam 系・検証データ・Flatten→TEL は拒否のまま。§17 の #5319 の節）。**`Mean`（系列軸の平均）は `dim = 1`・`keepdim = false` を MHA・TransformerEncoder を含む列の中で 1 回だけ、`fit_on` の E1 と常駐チェーンで CPU に限り対応する**（2026-11-28 所有者承認・<https://github.com/Fandhe-AI/fandhe-ai/issues/4499#issuecomment-7237565131>。#4499。実装済み。専用フラグ `mean` は CPU だけ true。条件: bit 一致を既定にし成り立たない構成は実測してから REQ-2 に切り替える・P5 の公開入口は変えない・tolerance は変えない。§17 の #4499 の節）。MSE・SGD〈momentum なし〉・検証データなしの範囲は MHA 列の既存の制約と同じで、CrossEntropy（#4537）・Adam 系は拒否のまま | #4386（#4387〜#4391）・#4497・#4498・#4499 |
| 検証・文書 | 実機 parity（段階 1〜3）／site（段階 1 の完了後） | #4392（#4393〜#4395・#4523）／#4396 |

### Phase 3 の範囲外（`Unsupported` のまま）

- 上の表にない層すべて（`Sequential::add_*` の一覧から #4375 が列挙する）。例: Conv1d／3d・ConvTranspose 系、BatchNorm・GroupNorm・InstanceNorm・RmsNorm、`MaxPool2d` 以外のプーリング、PReLU、その他の活性化、EmbeddingBag、Fold／Unfold、Upsample 系、`add_transformer`・`add_transformer_decoder_layer`、`add_module`、parametrized Linear。p = 0 の Dropout 系と `add_transformer_encoder`（内部合成で対応する範囲。上の表）の扱いは上の表のとおり
- Dropout 系（`Dropout`・`Dropout2d`・`AlphaDropout`）で学習中に p > 0 のもの（理由: 乱数列がホストと一致しない）。**p = 0 は乱数を使わない恒等写像なので E1 で拒否せず、恒等写像として通す**（学習・評価とも入力をそのまま返す。ホストの既存挙動と一致することを段階 1 の parity で確認する）。p の値の判定は E1 の静的検査（層の構成時に決まる値）で行う
- 損失: `Mse`・`CrossEntropy` 以外（`L1`・`Bce`・`BceWithLogits`・`Nll`・`KlDiv`・`Huber`・`SmoothL1`）
- optimizer: `Sgd`・`Adam`・`AdamW` 以外（`RmsProp`・`Adagrad`・`Lamb`・`Lbfgs` ほか。`RmsProp`・`Adagrad`・`Lamb` には `step_device_param_store_*` があるが、チェーンには結線されていない）
- AMP・param groups・`Ema`／`Swa`
- `accumulate_steps > 1`（#4421。下表。承認により not planned で閉じた。§13 判断 10）
- Tape 経路（下表）
- loss の epoch 単位の読み出し（Phase 3 の範囲外。要否は後続 issue #4435 が #4394・#4395 の実測で判断する。§13 判断 8）、デバイス上の shuffle・データセットの常駐

### #4372 の決定: `gelu_tanh` は含めない（実装記録。上の表の規範文は変えていない）

- 上の表が #4372 に委ねた「`gelu_tanh` を含めるか」は、**含めない**と決めた。`Activation` に `GeluTanh` の variant を作らず、チェーンの種別選択子は誤差関数版の `Gelu` だけを持つ。このため `gelu_tanh` は構造上チェーンに渡せず、`Unsupported` になる。
- 理由: (1) PyTorch の既定は `approximate='none'`（誤差関数版）で、ONNX export も `GeluTanh` を GELU として出さない（`Module::as_gelu()` は `GeluTanh` で false）。(2) tanh 近似版は `tanhf` とホスト `tanh` の差で bit 不一致が見込まれ、検証が倍になる。
- #4375 への申し送り: E1 の層判別は `Module::as_gelu()` を使い、`GeluTanh` を GELU に写さない。E1 の拒否テストに `add_gelu_tanh` を含むモデルを入れる。現行の公開入口 `Sequential::train_step_resident` が `add_gelu_tanh`（と `add_gelu`）を含むモデルを `Unsupported` で拒否しパラメータが変わらないことは、`train_step_chain_gelu_tests_4372::public_entry_still_rejects_gelu_and_gelu_tanh` が固定している。
- 末尾の活性化は #4373、公開入口の結線は #4375・#4376 の担当（本 issue では扱わない）。表の「モデル末尾の活性化も許す」に従い、末尾の GELU は末尾 backward の `src` に最終層の前活性値 `pre[last]` を渡す（中間層の GELU と同じ規約。Sigmoid／Tanh／ReLU の末尾は従来どおり最終層の forward 出力）。

### #4360 に委ねられた個別判断

| 項目 | 推奨 | 根拠 | 影響 issue |
|---|---|---|---|
| Tape 経路を許すか | **Phase 3 の実行時の経路としては、学習・検証（`evaluate`・`predict`）のいずれでも許さない**。事前の経路選択も実行時の再試行もしない。§10 の同一デバイス参照経路（#4378 のテスト内で組むもの）と §17 項目 3 の検証用 Tape 経路は、テスト専用または内部の読み取り専用の参照であり、`fit_on` の実行時の経路ではない（区別: 禁止は「学習・検証の実行を Tape 経路へ落とすこと」で、テストが比較先として組む参照経路は禁止の対象外）。チェーンが書き込み前に `Unsupported` を返したときは、そのまま `Unsupported` を返す（store は不変。E2 で重みも戻る。ここでいう「store は不変」は、P5 記録 `compat-resident-train-step-decision.md`「失敗の境界」が列挙する params・velocity・`step_count`・`sgd_used` を指し、**直前の loss ハンドルの可読性は含まない**。事前検証を通った試行は、書き込み前の `Unsupported` でも loss バッファの再利用により直前の `TrainStepLoss` を失効させうる。MSE と同じ契約で、CE もこれに従う。2026-11-23 所有者承認・#4363/PR #4440）。**将来 Tape 経路を許すときの条件は §6 の項（副作用のない `Unsupported` に限る）に従う。検証用の Tape 経路（テスト・参照用）は学習ストアを読み取り専用で使い、pending forward の登録・世代の更新・optimizer 状態の更新をしない**（`snapshot_resident_params` 相当。承認済み・§13 P2-4・P2-5。詳細は §17 項目 3） | 演算ごとにホスト転送が入る（§2 の案 D と同じ理由）。(ii)(b) の比較先も未定義になる。P5 の `train_step_via_tape_path` は P5 の内部に閉じた仕組みで、`fit_on` は流用しない | #4375・#4376・#4377 |
| 空モデル・未対応の活性化 | E1 の位置で `Unsupported`。ただし既存の引数検証が先にエラーを返す場合は既存のエラーを優先する。空モデルを既存の `fit` に渡したときの挙動は本記録では未確認で、#4375 が `run_fit` を読んで確かめ、事実として書く | §4 E1 | #4375 |
| `Lambda` | **対応する** | `Callback::Lambda` は `invoke(epoch_local, &history)` だけを呼び重みを受け取らない（`training.rs`）ため、D2H が要らない | #4375・#4377 |
| `validation_split`（#4420） | **解除する（段階 1 の末尾、#4377 の後）** | 分割は `resolve_validation_split` によるホスト側の処理で、DataLoader の構築より前に行われる。明示の validation と同じ経路で回せ、新しいデバイス機構が要らない | #4420 |
| `accumulate_steps > 1`（#4421） | **Phase 3 では解除しない** | チェーンは backward と更新を 1 区間に融合している。蓄積には (1) step をまたいで勾配バッファを保持する部品、(2) 累積境界の非有限検査（既存は `InvalidArgument`）をデバイスで行う部品、またはそのための D2H が要り、§12 の上限も変わる。**承認により #4421 は not planned で閉じた**（理由は本行。必要になったら reopen する。§13 判断 10） | #4421 |
| チェックポイントの通知（E2） | 新しい API・variant は足さない。#4375・#4377 の rustdoc に「`Err` のとき、それまでに `ModelCheckpoint` が書いたファイルは残り、戻されたホストモデルより新しい重みを含みうる」と書く。確実に分けたい呼び出し側は、呼び出しごとに新しい `ModelCheckpoint`・保存先を用意する | §4 のエラー表（新しい variant を足さない） | #4375・#4377 |
| CrossEntropy の target | 既存の `Loss::CrossEntropy` の target は `Tensor<i32>`（クラス添字）だが、`upload_resident` は `Tensor<f32>` だけを受ける。推奨は、クラス添字を f32 に符号化して 1 回で H2D すること（2^24 以下で厳密）。既存の形状・クラス範囲の検証の順序とエラー（範囲外の添字は従来どおりそのエラー）は維持し、範囲外エラーを符号化制約より優先する。有効なクラス添字が符号化の対応範囲（2^24）を超える場合に限って `Unsupported` を返す（§4 の例外 E5。判定位置はクラス範囲検証の後）。**表現は #4363 で符号化案に確定した**。符号化した y のハンドル（`ResidentInput`）は検証済みのクラス数 C を持ち、チェーンの事前検証が C と最終層の幅の一致を要求する（生の f32 入力は CE チェーンに入れない）。C は呼び出し側が最終 Linear の出力幅（ホストの形状メタデータ）から渡す。入口は `optim::resident_train_chain::upload_class_targets`（内部。facade は再エクスポートしない）。§12 では表現によらず y を 1 回の H2D と数える | `crates/facade/src/lib.rs` の `upload_resident` | #4362・#4363 |
| `add_transformer_encoder` | 層型 `TransformerEncoderLayer`（`as_transformer_encoder_layer`）は `contains_resident_unsupported_layer` の対象で、#4387〜#4390 の範囲（LayerNorm・Embedding・MHA）とは別の層型。#4391 で結合テストを書く前に #4386 で (1) 内部の合成（FFN・残差・dropout = 0）で対応する、(2) 範囲外にする、のどちらかを決める。**決まらない場合は `Unsupported` のまま段階 3 を完了扱いにし、後続 issue に回す**（承認済み・§13 判断 9。#4386 では決まらず保留のまま完了扱いにした）。**その後の決定（2026-11-28 所有者承認・<https://github.com/Fandhe-AI/fandhe-ai/issues/4497#issuecomment-7237564671>）: (1) 内部の合成で対応する**（MHA → 残差 → LayerNorm → FFN〈ReLU〉→ 残差 → LayerNorm、dropout = 0。新しい unsafe・P5 の公開入口の変更・tolerance の変更なし。bit 一致が既定）。常駐チェーン側は #4497、E1 の解除は #4498（CPU・実装済み）、Mean を含む構成は #4499 で CPU に限り解除（実装済み。§17 の #4499 の節） | `sequential.rs` の `contains_resident_unsupported_layer` | #4386・#4391 |

## §10 数値一致の判定方式（REQ-2。#4360 で記入）

**承認済み（2026-11-23。§13）**。**tolerance・baseline の数値は書かない**。REQ-2 の判定式、`RELATIVE_TOLERANCE`／`ABSOLUTE_RESCUE_THRESHOLD` は変えない。

- **(ii)(a) 同一デバイスの基準**: 比較先は同じデバイス上の Tape 参照経路。#4378 が、公開済みの低レベル API（`forward_resident` → 損失 → `backward_device_param_store` → `step_device_param_store*`）で同じバッチ列に対しテスト内で組む。比較する値は `History.loss`・最終パラメータ・`predict`、および検証データを指定した構成では各 epoch の `History.val_loss`、callback が保存した重み（`ModelCheckpoint` の保存ファイルを読み戻した値と、`restore_best_weights` が適用するベスト重み。保存した epoch の参照側の重みと比べる。承認済み・§13 P2-8）。判定は **bit 一致**（NaN はクラス一致）。根拠は P5 の数値契約（`compat-resident-train-step-decision.md` §7。P5 は MSE mean・SGD 固定の入口）。この参照経路はテスト専用で、実行時の経路ではない
  - **`Loss::CrossEntropy` の bit 一致**: Tape 参照経路の損失 `Var::cross_entropy_loss` はホストで f32 の `exp`・`ln` と逐次加算を使う（`autodiff/src/eval.rs::cross_entropy_loss`）ため、チェーンの CrossEntropy がそれと bit 一致する根拠はまだない。bit 一致が成り立つかは #4362 の検証項目とする。**成り立たない場合は、同一デバイスの Tape 参照経路と REQ-2 統一複合判定で比べる。判定は緩めず、外れたら止めて所有者へ戻す。Adam／AdamW と活性化を含むチェーンが Tape 参照と bit 一致しない場合にも同じ扱いを適用する**（承認済み・§13 判断 2。#4362・#4367・#4370 の検証項目）。**例外（CE × Adam／AdamW だけ。所有者承認 2026-11-24・§13 追加の決定 11）**: 合否は loss と勾配の統一複合判定で決め、更新後のパラメータは合否に使わず観測として記録する
  - **#4363 の実測記録（CPU・CrossEntropy mean）**: チェーン（`resident_train_chain::train_step_device_chain_with_loss`）と同一デバイスの Tape 参照（`forward_resident` → `Var::cross_entropy_loss(.., 1, Mean)` → `backward_device_param_store` → `step_device_param_store`）は、step ごとの loss と全パラメータで **bit 一致した**（NaN はクラス一致で比較。構成は 2 層・3 層・batch 1・momentum 0／>0・nesterov、step 3〜4 で 2 step 目以降は `_into` の再利用経路）。テスト: `cpu_ce_chain_matches_tape_path_bit_exact_*`（`crates/facade/src/compat/sequential/train_step_chain_ce_tests_4363.rs`）。CPU の部品は Tape 参照と同じ f32 演算順（max シフト・f32 逐次加算）を写したため成立した。tolerance・baseline は変えていない。CUDA・Metal・ROCm は #4364〜#4366 で実測する。
  - **#4364 の実測記録（CUDA・CrossEntropy mean）**: 実装は `crates/backend-cuda/src/kernels_cross_entropy.rs`（演算順を CPU 参照へ逐語で揃えた forward 1 ブロック逐次加算・backward 1 スレッド 1 行）と `elementwise/cross_entropy.rs`、フックの override は `ops.rs`。実測機材は **RTX 3060（sm_86・driver 595.91.07・x86_64・NVRTC 13.0.88 を一時展開して使用）で、GB10 ではない。GB10 の結果は未実測**（本記録を GB10 の結果として読まない）。base は `2297dfc99` に本変更を載せた作業ツリー。
    - 対照: 既存の MSE チェーン `cuda_chain_matches_tape_path_bit_exact_two_layers` は同機材で通った（同一デバイス Tape との bit 一致が成り立つ機材であることの確認）。
    - 部品（`cargo test -p fandhe-ai-backend-cuda --release --test cross_entropy_device_parity -- --ignored --nocapture --test-threads=1`）: CPU 部品との REQ-2 統一複合判定は全 12 形状（m ∈ {1, 64, 255, 256, 257, 512, 1025}・C ∈ {1, 2, 10, 1000}）の forward・backward で **fail 0**。forward（スカラー loss）は全形状で **bit 一致**。backward は bit 不一致が出る（例: m=256・C=1000 で 111883/256000、最大絶対差 2.3e-10。全形状合計 258126/595602）。原因は CUDA の `expf` とホスト libm の最終桁の差と見られ、REQ-2 判定の範囲内。確保版と `_into` 版は bit 一致で、`_into` 先の既存値（NaN で埋めた）は結果に影響しない。不正 target（-1・C・0.5・NaN・inf・1e30）は forward が NaN、backward は該当行だけ全要素 NaN で他行は正常値。
    - チェーン（`cargo test -p fandhe-ai --release --lib train_step_chain_ce_tests_4363::cuda_ce -- --ignored --nocapture --test-threads=1`）: 同一デバイス（CUDA）の Tape 参照との **bit 一致は成立しなかった**（5 構成・各 4 step の loss と全パラメータで合計 60651/3694044 件が不一致。最大絶対差 2.4e-7・最大相対差 1.4e-2）。**REQ-2 統一複合判定（`parity::compare` の `fail_count == 0`、非有限は fail）は全構成・全 step で合格**。判定は実測前にテストコードで固定した。判定は緩めておらず、外れていないので所有者へ戻す対象はない。tolerance・baseline の数値は追加・変更していない。
    - 契約: CUDA は `DispatchFailureCell` を使わない（ストリーム順序契約。設計 `train-step-resident-parts-design.md` §5）。正規経路は `upload_class_targets` のホスト検証とチェーンの事前検証（C = 最終層の幅）が止め、カーネル内検査は多層防御で、違反時は範囲外アクセスをせず NaN を書き、有効値を装わない。起動エラーは次の同期点の poison／世代検査で観測される。Metal の失敗登録義務（#4365）は変えない。backward の非有限 `scale`（NaN・±inf）は、既存の検査（デバイス・形状・空形状・out 形状）のあと driver 接触・encode の前に `InvalidArgument` で拒否する（契約は `tensor-core::backend_ops`。確保版・`_into` 版。テスト: `cross_entropy_backward_rejects_non_finite_scale_without_touching_driver`）。レビュー対応でカーネルのソース（`kernels_cross_entropy.rs`）は変えていないため、上の実測（部品・チェーン）はそのまま有効である。
    - **#4362 の持ち越し P2（PR #4444 のスレッド。2026-11-24）**: 有限 `scale` の境界値（負値・±0・最小の非正規化数・`f32::MAX`・`-f32::MAX`）を、ゼロ logits（softmax は全要素 0.25 ちょうど・target 位置は -0.75）で期待 bit が決まる入力として、確保版・`_into` 版とも bit 比較する実機テスト `finite_extreme_scales_match_expected_bits`（`crates/backend-cuda/tests/cross_entropy_device_parity.rs`・`#[ignore]`）を足した。CPU の `non_finite_scale_is_rejected_and_finite_extremes_compute` と同じ表。**GPU での成立は未実測**（実機で実行していない）。成立の見込みはソース解析による: NVRTC は `--ftz` を明示せず既定の `ftz=false`（非正規化数を保つ）のため `0.25 * 最小の非正規化数` は最近接偶数丸めで +0、`-0.75 * 最小の非正規化数` は -最小の非正規化数になり CPU と同じ。`expf(0) = 1` は厳密、`/ sum` は IEEE 除算（`prec-div` 既定）、`-= 1.0f` と `*= scale` は別文で積和は現れない。外れた場合は期待値・入力を選び直さず所有者へ戻す。tolerance・baseline は変えていない。
    - 既知の制約: forward は 1 ブロック実行（行順の逐次加算を CPU と揃えるため）で、m×C が大きいと並列度が頭打ちになる。性能ゲートは本 issue にない（多ブロック化は別 issue）。
  - **#4365 の記録（Metal・CrossEntropy mean。実機は Mac mini〈Apple M4〉で実測済み）**: Metal に CE の forward／backward 部品を実装した（`crates/backend-metal/src/cross_entropy.rs`・`shaders/cross_entropy.metal`。`_into_tracked` は既定の `Unsupported` のまま〈契約どおり `scale` を見ずに `Unsupported`。呼び出し元は確保版へ移り、確保版で検証される〉。Metal は全部品で `_into` が未実装で、チェーンは部品単位で確保版へ落ちて成立する。`compat-resident-train-step-decision.md` §12）。カーネルは CPU 部品の演算順（NaN 伝播 max・f32 逐次和・行順の f32 加算・`/ m`）を 1 スレッド 1 行で写し、`simd_sum` 等の結合順が変わる縮約は使わない。ただし `exp`／`log` がホスト libm と bit 一致する保証はないため、**同一デバイス（Metal）の Tape 参照との bit 一致**は実機で確かめ、SGD の構成では**不成立**・REQ-2 は合格だった（下の記録欄。不成立なら本節の方式どおり REQ-2 統一複合判定で比べ、判定は緩めない。REQ-2 も外れたら止めて所有者へ戻す）。tolerance・baseline の数値は追加・変更していない。
    - **backward の `scale` の契約（所有者承認 2026-11-24。<https://github.com/Fandhe-AI/fandhe-ai/issues/4365#issuecomment-7125569393>）**: 非有限（NaN・±inf）の `scale` は、CPU・CUDA・Metal とも encode・書き込みの前に `InvalidArgument` で拒否する（契約は `tensor-core::backend_ops` が正）。Metal の検査順は「device → プラン〈rank・targets shape・空形状 `Unsupported`〉→ バッファ参照の取得 → `scale` の有限性（`cross_entropy_model::require_finite_scale`）→ context・確保 → encode」。target 値はカーネル内でしか検査できないため、**不正 target と非有限 `scale` が同居する呼び出しでは `scale` の拒否が同期的に先に返り、encode されず token も立たない**（CUDA と同じ順序で、契約 `tensor-core::backend_ops` に明記済み〈PR #4452〉。ホストで target を読む待ちは作らない）。チェーンが渡す `scale` は常に `1/m`（有限）で通常経路は不変。これに伴い、カーネルから非有限 `scale` 用の CPU 二段丸めの再現分岐（`isfinite`・`rint` による `n` の復元）を削った（旧 Codex スレッド 67C7W4・67DEf8・67DPEu の対象。非有限 `scale` を前提にした比較ケースは「拒否される」ケースへ置き換えた）。カーネルに非有限 `scale` が届いた場合の保証はメモリ安全のみ。
    - **有限 `scale` の非正規化数の退避経路（解析。tolerance 不変）**: Apple GPU は非正規化数を 0 へ潰す（#3218）ため、非目標要素の `e / sum` が f32 の非正規化域に入りうるとき（`x = v - mx < -80`、または `e < sum * 1e-30`）は `exp(x + 64 ln2)` を正規数域で計算し、`scale` を掛けてから 2^-64 を掛けて戻す。(1) シフトと戻しは同じ 2^64（`64 ln2` = `44.3614195558365`。f32 丸めの相対誤差 < 1e-6）。(2) 退避に入る要素は `x <= 0`・`sum >= 1`（最大要素が `exp(0) = 1`）から `q = exp(x + 64 ln2) / sum < 2^64 · 1e-30 ≈ 1.9e-11`、`|q · scale| < 6.3e27` で `f32::MAX` に届かない。`exp(x + 64 ln2) <= 2^64` で溢れない。(3) `exp(x + 64 ln2)` 自体が非正規化になるのは `x < -131.7` 付近で、CPU は `x < -104` 付近で `e = 0` になる。この間と CPU の二段丸め（`e` と `e / sum` の 2^-149 単位への丸め）の差は絶対値で `2 · 2^-150 · |scale| <= 4.8e-7` 以下で、REQ-2 の絶対誤差項（1e-5）の範囲に収まる。(4) 退避条件 `sum * 1e-30` は商が f32 最小正規数（約 1.18e-38）に入るずっと手前から退避する余裕を持つ。数式の固定: `crates/backend-metal/src/cross_entropy_model.rs` の `escape_*`・`without_escape_flush_breaks_req2`（Linux で動く。GPU の非正規化数 flush をモデル化し、退避あり→ REQ-2 に収まる、退避なし→ 外れる〈negative control〉を確認）。ホストの `exp` は Metal の `exp` ではないため、これは**アルゴリズムの固定であって実機 libm の保証ではない**（実機は下記の `#[ignore]` テストで記録する）。
    - テスト: `crates/backend-metal/tests/cross_entropy_device_parity.rs`（CPU 部品との REQ-2 判定・不正 target・分離・wait 0・**非有限 `scale` の拒否と検査順序**〈`non_finite_scale_is_rejected_before_encode`〉・大きな有限 `scale` の非正規化数保持）、`crates/facade/src/compat/sequential/train_step_chain_ce_metal_tests_4365.rs`（チェーン × Metal の Tape 参照。bit 不一致件数・最大絶対差・最大相対差を構成別と合計で出力）。
    - **実機未確認の制約（`ce_finalize_f32`）**: forward の総和段は 1 threadgroup・1 スレッドが `m` 行を行順に直列加算する（CPU 部品と同じ加算順を保つため）。巨大な `m` ではこの 1 スレッドのカーネルが長引き、Metal の watchdog〈コマンドバッファの実行時間制限〉に掛かりうるが、実機では未確認で、`m` の上限は新設していない（契約は変えない。実測で問題が出た場合は別 issue で扱う）。
    - **実機の実行コマンド（Mac mini。`cd` はリポジトリルート）**: ① `cargo test -p fandhe-ai-backend-metal --release --test cross_entropy_device_parity -- --ignored --nocapture --test-threads=1`（feature 不要）。② `cargo test -p fandhe-ai --release --lib train_step_chain_ce_metal_tests_4365 -- --ignored --nocapture --test-threads=1`（facade は `--lib` のモジュール内テスト。feature 不要）。③ 参考: `cargo test -p fandhe-ai --release --lib metal_adam_ce_chain_matches_tape_path -- --ignored --nocapture --test-threads=1`（Adam × CE。#4368 の記録欄用）。
    - **実機の記録欄（Mac mini。2026-11-24 実測。所有者承認の条件）**: 機材 = Mac mini（Apple M4・16 GiB）、OS = macOS 27.0.1（26A434）、`rustc 1.100.0`、commit = `9759eaa662d1efa24e1e2aec2a71ffb9a6899ede`（`--release --locked`）。前後の `ps` に他の GPU ジョブ・`caffeinate` は無かった（Spotlight の `mds_stores` だけが CPU を使っていた。数値の判定は時間に依存しない）。
      - ① CPU 部品との比較: **10 件すべて合格**（`non_finite_scale_is_rejected_before_encode`・`large_finite_scale_keeps_denormal_intermediates`・`large_finite_scale_keeps_denormal_quotient_with_large_sum`・不正 target・token の分離・wait 0 を含む）。REQ-2 の外れ 0。168 ケースの集計は forward の bit 不一致 0（最大絶対差 0）、backward の bit 不一致 2,835,424 要素（最大絶対差 5.96e-8）。
      - ② チェーン × 同一デバイス（Metal）の Tape 参照（SGD・momentum・Nesterov の 5 構成）: **bit 一致は不成立**（3,694,044 要素のうち 57,015 要素。最大絶対差 2.38e-7・最大相対差 1.39e-2）、**REQ-2 は合格**（外れ 0）。

        | 構成 | 要素数 | bit 不一致 | 最大絶対差 | 最大相対差 | REQ-2 外れ |
        |---|---|---|---|---|---|
        | 784-256-10・batch 64・SGD（momentum 0） | 814,124 | 9,843 | 2.38e-7 | 1.17e-4 | 0 |
        | 784-256-10・batch 64・momentum 0.9・dampening 0.1・wd 1e-3 | 814,124 | 12,847 | 2.38e-7 | 2.68e-4 | 0 |
        | 784-256-10・batch 64・Nesterov・wd 1e-3 | 814,124 | 19,461 | 2.38e-7 | 1.39e-2 | 0 |
        | 784-256-10・batch 1・SGD | 814,124 | 9,124 | 2.38e-7 | 1.86e-4 | 0 |
        | 784-128-64-10・batch 64・momentum 0.9・dampening 0.1・wd 1e-3 | 437,548 | 5,740 | 2.38e-7 | 4.00e-5 | 0 |
      - ③ Adam／AdamW × CE（参考）は REQ-2 の外れがある。#4369 の「実測の状況」に記録した。
  - **#4366 の記録（ROCm・CrossEntropy。実測はブロック中）**: 現時点では ROCm で CE を実測できない。`RocmBackendOps::memory_ops()` が `None` のため `DeviceParamStore::new` が `Unsupported`（`fit_on` では E1 の位置で判定する。担当 #4375）になり、常駐チェーンへ到達しない。チェーンの他の部品（MSE・ReLU マスク・dW・d_input・`synchronize_device`）も ROCm は既定継承である。この事実だけを記録する。上の「ROCm は #4366 で実測する」という承認済みの実測計画は変更しておらず、実測項目は #4366 にブロック中として残る（bit 一致・REQ-2 の結果は主張しない）。計画を変える場合（実測の取り下げ・後続への付け替え等）は所有者の承認と後続の担当 issue の記録が要り、本記録は承認を得ていない。本 PR では CE 4 フックを既定の `Unsupported` のままにし、その状態を固定するテストだけを置く: `crates/backend-rocm/src/ops.rs` の `cross_entropy_device_parts_inherit_unsupported`・`crates/backend-rocm/tests/cross_entropy_device_absent.rs`・`crates/facade/tests/rocm_resident_chain_unsupported.rs`。解除条件は、ROCm の `memory_ops()` を開く別承認・他のチェーン部品の移植・AMD 実機（#3159）。新規 `unsafe`・依存追加・tolerance／baseline の変更はない。
  - **#4371 の実測記録（中間層 Sigmoid・Tanh。CPU と CUDA〈RTX 3060〉を実測。Metal は未実装・未実測）**: チェーン（`resident_train_chain::train_step_device_chain_with_loss`。MSE mean・CrossEntropy mean の両方）と同一デバイス（CPU）の Tape 参照は、step ごとの loss と全パラメータで **bit 一致した**（NaN はクラス一致。構成は Sigmoid・Tanh・Relu／Sigmoid／Tanh 混在、2〜4 層、batch 1、端数形状、plain・momentum・nesterov、step 3〜4 で 2 step 目以降は再利用経路）。テスト: `cpu_*_chain_matches_tape_path_*`（`crates/facade/src/compat/sequential/train_step_chain_activation_tests_4371.rs`）・部品単体 `crates/backend-cpu/tests/activation_device_parity.rs`。CPU の部品は Tape 参照と同じ式を写した（Sigmoid は `eval::sigmoid_scalar` の符号分岐形、Tanh は `f32::tanh`、backward は `factor` を f32 で確定してから `g * factor`。`mul_add` なし）ため成立した。tolerance・baseline は変えていない。
    - **Tape 側の構造**: `Linear → Sigmoid/Tanh` は Tape 経路でも融合されず、`Linear(None)` の後に `Var::sigmoid`／`Var::tanh` が単独で走る。`Var::sigmoid` はどのデバイスでもホストの `eval::sigmoid`、`Var::tanh` は遅延演算（`Op::Tanh`）で、backward はホスト計算（`ELEMENTWISE_VJP_VIA_BACKEND_OPS == false`）。このため GPU の Sigmoid は Tape 参照と bit 一致しない見込み（同じ式の GPU 実装でも `exp` の実装差が出うる）で、その場合は同一デバイスの Tape 参照と REQ-2 統一複合判定で比べる（§13 判断 2。判定は緩めず、外れたら止めて所有者へ戻す）。Tanh は CUDA が `tanhf`、Metal が `precise::tanh` の既存カーネルを使えば forward は一致する見込みだが、Metal は期待にすぎず実測で確定する（CUDA の実測は下の「CUDA の実測記録」）。Tape 側の Tanh が `run_fused`（1 op プラン）と per-op のどちらを通るかは**未確認**（CUDA の MSE 構成で bit 一致が成立したことは、どちらの経路でも `tanhf` と同じ値になることを示すにとどまり、経路の確認ではない）。
    - **実装範囲（本記録時点）**: 共通部（`Activation::{Sigmoid, Tanh}`・`BackendOps` の活性化 4 部品〈既定 `Unsupported`〉・チェーンの forward／backward・前活性値の保持・活性化列を含む再利用鍵・capture 対象外）と、CPU・**CUDA** の実装まで。CUDA はカーネル `ew_activation_fwd_f32`・`ew_activation_bwd_f32`（`kernels_elementwise.rs`）を既存の二項 elementwise 起動経路（`launch_binary_resident_with`）へ載せた（新規の `unsafe` ブロックなし。手動境界検査〈`idx < numel`・`gi < numel`〉を維持。`factor` は `__fmul_rn`／`__fsub_rn` で f32 に確定してから 1 回だけ `g` を掛け、FMA 縮約しない）。`DispatchFailureCell` は使わない（ReLU マスクと同じく、CUDA の失敗は poison／世代検査で観測される）。**Metal の部品は未実装**（既定の `Unsupported` を継承するため、Metal のチェーンは Sigmoid／Tanh を含むと書き込み前に `Unsupported` で止まる。黙ってホストへ落とさない）。本記録の作業環境は Linux で、Metal のコードはビルドも実行もできないため、検証できないコードを書かずに見送った。Metal 実装と実機実測は未着手で、追跡先が必要（所有者判断。Metal の CE は #4365 が前提）。ROCm は `memory_ops` なしのためチェーン自体が従来から `Unsupported`。**GB10・Mac mini の実測は未実測**。
    - **CUDA の実測記録（RTX 3060・sm_86・x86_64・NVRTC 13.0.88 を NVIDIA 配布の wheel から一時展開して使用。GB10 ではない。GB10 の結果は未実測）**:
      - 部品（`cargo test -p fandhe-ai-backend-cuda --release --test activation_device_parity -- --ignored --nocapture --test-threads=1`）: CPU 部品との REQ-2 統一複合判定は forward・backward とも全 8 形状で **fail 0**。forward は bit 不一致が出る（Sigmoid 526/4125・最大絶対差 1.49e-8、Tanh 171/4125・最大絶対差 5.96e-8。CUDA の `expf`／`tanhf` とホスト libm の最終桁差と見られる）。backward は `g` の RowMajor・Transposed とも **bit 一致**（Sigmoid・Tanh とも 0/8250。これは計測時点の比較対象〈入力値列 1 種 × g の 2 レイアウト × 4125 要素〉の件数で、現行テストは入力値列を 2 種〈通常列・full_mantissa 列〉へ増やしており total は 16,500 要素になる。16,500 での再計測は GB10 実機待ち〈未実施〉）。確保版と `_into` 版は bit 一致で、`_into` 先の既存値（NaN）は結果に影響しない。非有限入力（NaN・±inf）は CPU 部品とクラス一致。`None`／`Relu` は書き込み前に `Unsupported`。
      - チェーン（`cargo test -p fandhe-ai --release --lib train_step_chain_activation_tests_4371::cuda -- --ignored --nocapture --test-threads=1`。CUDA の NVRTC は `cuda_fp16.h` が要るため `CUDA_INCLUDE_PATH` に同 wheel のヘッダを指定）: 同一デバイス（CUDA）の Tape 参照との比較。**Tanh・MSE は bit 一致**（0/4172・0/5452 件が不一致。`Cmp::BitExact` で固定）。**Tanh・CE は不一致が出た**（46/4172・134/5452。最大絶対差 2.4e-7。#4364 の CE 実測と同じ傾向）。**Sigmoid は不一致が出た**（MSE 43〜70/4172・CE 91〜125/4172。最大絶対差 1.49e-8。Tape 側がホストの `eval::sigmoid` のため見込みどおり）。Relu／Sigmoid／Tanh 混在も不一致（MSE 45/7196・CE 89/7196）。不一致の構成は REQ-2 統一複合判定（`composite_close_f32`）で**全構成・全 step で合格**した。判定式・tolerance は緩めておらず、判定を外れた構成はないため所有者へ戻す対象はない。baseline の追加・更新はしていない。
      - 判定方針: 未実測の構成は `Cmp::BitExact` を既定とし、実機で不一致を記録した構成だけ REQ-2 判定へ切り替えた（#4369 の方針）。facade の CUDA テストは `train_step_chain_tests_3251::cuda::lock()` を共有して直列化する。
    - **Adam 系入口（#4368）との合流**: 活性化 backward は最初の dW の後に走るため、その `Unsupported` は書き込み後の失敗である。変換は 2 箇所あり役割が違う。(1) 今回の活性化部品が追加した `encode_train_chain` の活性化 backward 分岐の `map_err` は、最初の勾配書き込み後（`written`）の `Unsupported` を**入口（SGD・CE・Adam 系）を問わず** `KernelLaunchFailed` へ変換する。(2) 既存の `optimizer_entry && written`（`train_chain.rs`。optimizer 選択入口だけ、あらゆる部品の書き込み後 `Unsupported` を対象）は共通の保険として残る。活性化 backward については (1) が先に変換するため、Tape 経路への全体フォールバックで二重更新しない。この組み合わせを CPU の mock テスト `adam_entry_with_activation_backward_unsupported_is_converted_to_a_launch_failure` で固定した。Adam 系では capture は元から試さない（#4368）。Adam 系入口と Sigmoid／Tanh の実デバイスでの bit 比較は本記録では**未実測**。
    - **PR #4454 の Codex P1 2 件への対応（実装記録。規範の節は変えていない）**: (1) CUDA の活性化 forward／backward は、出力 `out` のハンドル型を空形状の早期 return より前に検証する（別型ハンドルの空 `out` を `Unsupported` で隠さない。正規の空ハンドル `storage: None` は許容。CPU は元から `check_cpu_into_out` が先に検査する）。別型ハンドルの空 `out`・入力は、CUDA は driver 不要の単体テスト、CPU は `foreign_handle_buffers_are_rejected_even_for_empty_shapes` で固定した。(2) 永続バッファの再利用条件を鍵（バッチ・各層の幅）だけにした（上の「活性化列を含む再利用鍵」の記述は本項で置き換える）。活性化列だけが変わった step は、形状が合う共通バッファ（層出力・dPred・d_input・mask 後勾配）を引き継ぎ、前活性値は層ごとのスロットで再利用する。その step で Sigmoid／Tanh を使わない層のスロットは解放せず、`train_chain_hold` へも移さず再利用集合に残す（hold は次 step の確定で置き換わって drop されるため、移すと待機が 1 step ずれるだけになる。スロット数は層数で有界。鍵が同じ間は形状が変わらず、再び使う step は書き込み前に全要素を上書きするため古い値は読まれない）。**鍵（バッチ・幅）の変更による解放は従来どおりその場で行う**（別 issue の対象で本件では変えていない）。再利用バッファへの `_into` 成功でも部品の能力確定（`probed`）を立てるようにした（活性化列の変更後に初めて使う部品でも capture の条件を満たせるため。capture の適用条件〈前 step と同じ活性化列〉は不変）。測定: mock で ReLU→Sigmoid／Tanh 切替の間に永続バッファ・前活性値スロットが同一のまま、確保版の部品・`alloc_zeroed` が増えず `hold` が空であることを確認した。CPU で切替 step の loss・全パラメータが各 step で組み直した Tape 参照と bit 一致することを確認した。CUDA（RTX 3060・sm_86・既定の配置〈managed 配置は無効〉）の切替比較は `#[ignore]` の `cuda_switching_activation_sequence_matches_tape_path`（7 step の列・各 step の Tape 参照と REQ-2 統一複合判定）で、MSE は 10521 件中 bit 不一致 93・最大絶対差 1.49e-8、CE は 300・2.38e-7、いずれも判定内で合格した（判定は緩めていない）。**managed 配置を有効にした実測は未実施**。**切替 step の実機の同期回数（managed 配置の drop 待ちの有無）は未実測**（CUDA 側に drop 待ち・同期回数の観測手段がなく、GB10 も未実測）。
    - **公開入口の範囲は変えていない**: `Sequential::train_step_resident` は従来どおり Sigmoid／Tanh を `Unsupported`（P5 の bit 一致契約）。`build_device_chain_steps` も不変で、テストは leaves と明示した `Activation` 列から `ChainStep` を直接組む。`fit_on` の層判別・結線は #4375／#4376。

  - **#4372 の実測記録（中間層 GELU〈誤差関数版〉。CPU と CUDA〈RTX 3060〉を実測。Metal は未実装・未実測）**: commit = `181b2065a` に GELU 常駐部品の差分（未コミットの作業ツリー）を載せた状態（`--release`）。181b2065a 単体は GELU 追加前のベースで実測対象ではない。実測対象のソースは、同差分を収めた PR #4466 の先頭コミット `b0aa7b8e1`（親が `181b2065a`）で再現できる。判定の順は §10 のとおり（同一デバイスの Tape 参照との bit 一致 → 不一致なら REQ-2 統一複合判定。判定式・tolerance・baseline は変えていない。統一複合判定を外れた構成はなく、所有者へ戻す対象はない）。
    - **backward の入力が種別ごとに違う**: Sigmoid・Tanh の係数は forward の出力 `v` から作れるが、GELU の係数 `gelu_erf_grad(x)` は前活性値 `x` が要る。チェーンの backward は Gelu 層だけ `scratch.pre` の前活性値を `src` に渡す（`BackendOps::activation_backward_device_tracked` の doc に種別ごとの契約を記載）。mock テスト `gelu_backward_receives_pre_activation_while_sigmoid_tanh_receive_outputs` が `src` の取り違えを検出する。
    - **CPU（CI で実行）**: チェーン（MSE mean・CrossEntropy mean）と同一デバイスの Tape 参照は、step ごとの loss と全パラメータで **bit 一致した**（構成は Gelu、Gelu／Relu／Sigmoid 混在、2〜4 層、batch 1、端数形状、plain・momentum・nesterov、活性化列の切り替え、step 3〜4 で 2 step 目以降は再利用経路）。テスト: `cpu_*gelu*`（`crates/facade/src/compat/sequential/train_step_chain_gelu_tests_4372.rs`）・部品単体 `crates/backend-cpu/tests/activation_device_parity.rs`。CPU の部品は Tape 参照と同じ核（forward は `ScalarUnaryOp::Gelu.apply`、backward は `gelu_erf_grad` を f32 で確定してから `g * factor`。`mul_add` なし）を使ったため成立した。
    - **CUDA の実測記録（RTX 3060・sm_86・x86_64・NVRTC 13.0.88 を NVIDIA 配布の wheel から一時展開して使用〈`LD_LIBRARY_PATH` と `CUDA_INCLUDE_PATH` を指定〉。GB10 ではない。GB10 は未実測）**:
      - Tape 側の構造: `Var::gelu` は eager の `scalar_unary`（forward は CUDA の `scalar_unary` カーネル〈`0.5f * x * (1.0f + erff(x * 0.70710678118654752f))`〉）で、backward はホストの `unary_grad_factors`（`f64` の Abramowitz–Stegun 近似を 1 回だけ f32 へ丸める）。チェーンのカーネルの forward は、**計測時の実装**では同じ式・同じ評価順を `__fmul_rn`／`__fadd_rn` で丸め固定して書いていた。**現行実装**は `kernels_scalar_op.rs::gelu_erf_fwd_expr!`（`0.5f * x * (1.0f + erff(x * 0.70710678118654752f))`）を Tape 経路の `scalar_unary` と `concat!` で共有する単一定義とし、`EW_ACTIVATION_FWD_F32`（`kernels_elementwise.rs`）が通常の浮動小数点演算子の式として取り込む（評価順は `x * 0.7071…` → `erff` → `1.0f + ..` → `0.5f * x` → 積。乗算結果を直接加算へ渡さない形のため NVRTC の積和縮約は起きず、丸め固定の組込み関数は使わない）。同一式のため両経路の bit 一致の契約は変わらない。backward を `erf_f64`・`gelu_erf_grad` の逐語写し（`double`・`__d*_rn`・最後に 1 回だけ f32）にした（`erff` ベースの別式は書いていない）。
      - 部品（`cargo test -p fandhe-ai-backend-cuda --release --test activation_device_parity -- --ignored --nocapture --test-threads=1`）: CPU 部品との REQ-2 統一複合判定は forward・backward とも全 8 形状で **fail 0**。backward は **bit 一致**（0/33000 件が不一致。CUDA の倍精度 `exp` はこの入力でホスト libm と一致した）。forward の CPU 部品との差は bit 不一致が出る（1317/4125。CPU 部品がホストの `f64` 近似、CUDA が `erff` のため。想定どおりで REQ-2 は合格）。一方、CUDA の forward 部品は CUDA 上の Tape 経路（`scalar_unary` カーネル）と **bit 一致**した（`gelu_forward_matches_cuda_scalar_unary_kernel_bits`。8 形状・規則的な値と ±6 の広い範囲）。
      - チェーン（`cargo test -p fandhe-ai --release --lib train_step_chain_gelu_tests_4372::cuda -- --ignored --nocapture --test-threads=1`）: 同一デバイス（CUDA）の Tape 参照との比較。**Gelu・MSE は bit 一致**（0/4172・0/5452 件が不一致。`Cmp::BitExact` で固定）。**Gelu・CE は不一致が出た**（39〜47/4172・47/5452。最大絶対差 1.49e-8。#4364 の CE 実測と同じ傾向）。**Sigmoid を含む構成も不一致**（Gelu／Relu／Sigmoid 混在: MSE 22/7196・最大絶対差 1.49e-8、CE 51/7196・同 4.77e-7。Tape 側の Sigmoid がホストの `eval::sigmoid` のため見込みどおり）。活性化列の切り替え（Gelu／Sigmoid／Relu。MSE 29/9018・CE 111/9018）も同様。不一致の構成は REQ-2 統一複合判定（`composite_close_f32`）で**全構成・全 step で合格**した。不一致の構成だけ `Cmp::BitOrComposite` にしてある。
    - **GELU backward の合否の運用（所有者判断 2026-11-26）**: 判定の切り替えは**構成ごと**に行う。どれかの実機（RTX 3060）で bit 不一致を記録した構成は、機材を問わず REQ-2 統一複合判定で判定する。不一致を記録していない構成は bit 一致を既定にする（backend-cuda の GELU backward 部品テストは RTX 3060 で 0/33000 の bit 一致だったため bit 一致のまま。GB10 は未実測）。#4369・#4371 と同じ方針（未実測の構成は bit 一致を既定とし、実機で不一致を記録した構成だけ REQ-2 判定へ切り替える）。tolerance は変えない（「#4369 の結果」の「判定の切替」）。facade のチェーンテストは構成ごとに `Cmp` を切り替えており、CE・活性化の混在・切り替えの構成は機材を問わず `Cmp::BitOrComposite`。設計側の記述は `docs/train-step-resident-parts-design.md` §4。
    - **末尾 GELU の CUDA 実測（PR #4466 の Codex P1 への対応。所有者判断 2026-11-26「末尾 GELU の全構成で `Cmp::BitExact` を既定にし、不一致を実測した構成だけ統一複合判定へ切り替える」）**: 機材は RTX 3060（sm_86・driver 595.91.07・x86_64・NVRTC 13.0.88 を wheel から一時展開。debug ビルド）。GB10 は未実測（本記録を GB10 の結果として読まない）。対象 HEAD は `50acf11e8`。コマンドは `cargo test -p fandhe-ai --lib train_step_chain_final_activation_tests_4373::cuda::cuda_final_gelu -- --ignored --nocapture`（4 構成すべてを `Cmp::BitExact` にして実行し、CE の最初の構成で bit 不一致により停止したため、CE だけ `Cmp::BitOrComposite` に切り替えて 4 構成の統計を取った）。構成は `[32, 24, 10]`・batch 16・4 step・Tape 側は同一デバイスの Tape 参照。
      - `[Relu, Gelu]`・MSE・plain SGD: **bit 一致**（0/4172）。`Cmp::BitExact` のまま。
      - `[Gelu, Gelu]`・MSE・nesterov（momentum 0.9・weight_decay 0.001）: **bit 一致**（0/4172）。`Cmp::BitExact` のまま。
      - `[Relu, Gelu]`・CE・plain SGD: **bit 不一致**（29/4172・最大絶対差 1.49e-8。最初の不一致は step 0 の param 0 idx 3: `-0.0071917074` vs `-0.007191708`）。REQ-2 統一複合判定（`composite_close_f32`）は**全 step・全要素で合格**（外れ 0 件）。この構成だけ `Cmp::BitOrComposite`。
      - `[Gelu, Gelu]`・CE・nesterov: **bit 不一致**（42/4172・最大絶対差 2.38e-7）。統一複合判定は**全 step・全要素で合格**（外れ 0 件）。この構成だけ `Cmp::BitOrComposite`。
      - 判定式・tolerance・baseline は変えていない。統一複合判定を外れた構成はなく、所有者へ戻す対象はない。CE の不一致は中間層 GELU の CE（上記 39〜47/4172・最大 1.49e-8）および #4364 の CE 実測と同じ傾向。同じ実行で #4373 の末尾 ReLU／Sigmoid／Tanh・切り替えのテスト 5 件、#4372 の中間層 GELU のテスト 3 件も合格し、回帰はない。実測ログは `_/handoff/measure4372-final-gelu-cuda-rtx3060-50acf11e8.log`（未コミット）。
    - **Metal・GB10・ROCm は未実測**: Metal の活性化部品は既定の `Unsupported` を継承しており、チェーンは書き込み前に `Unsupported` で止まる（`metal_gelu_chain_rejects_before_writing`。`#[ignore]`・macOS 実機）。MSL に `double` が無いため、backward の bit 一致には soft-f64 が要る見込みで、Metal の GELU 部品の実装と Mac mini での実測は別の作業（本 issue の範囲外）。ROCm は `memory_ops` が無くチェーン自体が `Unsupported`。
  - **段階ごとの参照経路と担当**: 現行の `forward_resident` は `contains_resident_unsupported_layer` により `Conv2d`・`MaxPool2d`・Norm・`Embedding`・Attention・プーリングを含むモデルを `Unsupported` で拒否するため、上の手順で組めるのは段階 1（MLP）だけである（担当 #4378）。段階 2（CNN。担当 #4383）・段階 3（Transformer。担当 #4386 配下の #4387〜#4391）は `forward_resident` を参照経路に使えない。各担当 issue が、同一デバイス上で実行可能な独立の参照経路（その層の順伝播・逆伝播を Tape 側の演算で層ごとに組むテスト内の経路）を確認して用意する。用意できない層が残る場合は、その段階の同一デバイス比較は成立しないものとして本項を満たしたことにしない。**CPU 版の `fit` との比較（次項）と実機 parity（#4392）だけを合否にすることは原則認めない。担当 issue が用意できない理由を示した場合に限り、その都度所有者が判断する**（承認済み・§13 判断 3。参照経路が無いことを黙って省略しない）。**参照経路（Tape 参照経路）は、常駐チェーンと同じ epoch 開始時の学習率を更新に渡す**（§4 学習率）。**検証用の参照経路は学習ストアを読み取り専用で使う**（§9）
- **CPU 版（既存の `fit`）との比較**: 判定は REQ-2 の統一複合判定。対象は `History.loss`・`val_loss`・最終パラメータ・`predict`、`Monitor::ValMetric` の監視値（承認済み・§13 P2-7）、callback が保存した重み（保存した epoch の CPU 側の重みと、チェックポイントを読み戻した値。承認済み・§13 P2-8）。比較範囲は誤差が蓄積しにくい短い学習（少ない epoch・step。具体値は #4378 のテスト設計）に限る。**それより長い学習が統一複合判定を外れた場合は、判定を緩めず、合否に使わず観測として記録する（テストのコメントに明記）。合否は短い学習の判定で決める**（承認済み・§13 判断 4）。`fit_on(Device::Cpu)` と `fit` が bit 一致するかは本記録では**未確認**で、#4378 が既存テスト（`device_store.rs` の store 上の SGD とホスト optimizer の比較の有無）を確かめる。確かめられなければ統一複合判定にする
- **baseline 方式**: 使えるのは、使うカーネルが `.claude/rules/coding-rust.md` の条件（単一の連続縮約ループと結合順序が異なるもの。CUDA Tensor Core、Metal split-K）に当たる場合に限る。その場合は各カーネルの既存の決定記録の方式に従う（CUDA は形状二分方式、Metal split-K は全形状一律）。baseline の値は #4394・#4395 の実機実測値だけを使い、人間の承認を経て登録する。テストは既定の設定で回し、`set_cuda_gemm_precision` の opt-in と `FANDHE_AI_CUDA_GRAPH_TRAIN` は使わない
- **(ii)(b) Tape 経路だけが成立する構成**: Phase 3 では Tape 経路を許さない（§9）ので該当しない。将来許すときの条件として記録する: 比較先は CPU の `fit`、判定は統一複合判定
- **(iii) 離散的な結果**:
  - 同一デバイスの Tape 参照との比較では、(ii)(a) の bit 一致が成り立つ構成で完全一致を要求する（CrossEntropy・Adam／AdamW・活性化で成り立たない場合は上記のとおり、同一デバイスの Tape 参照と統一複合判定で比べる。§13 判断 2）。**予測クラスと callback の判断（監視値の大小・停止 epoch・保存 epoch・学習率の列）は、`val_loss` や `predict` の合格から導かず、直接比較して一致を確認する**（`History` の列と metrics の値も同様）
  - CPU 版との比較では、一般には一致を要求しない。要求するのは、テストが前提条件を assert した入力に限る。前提条件は REQ-2 の判定式から導く「反転しない」条件である
    - argmax 系の metrics: **各 epoch の実際の検証バッチの logits**（`val_loss` や最終 `predict` の合格では代用しない。epoch ごとに重みが違うため、各 epoch の検証バッチ分を比較対象に含める）について、(1) 両経路の logits が統一複合判定に合格すること、(2) CPU 側 logits の各行で、首位の許容区間の下端が他のすべての候補の許容区間の上端を厳密に上回ること（首位の値 v₁・他の候補の値 v_j について v₁ − w(v₁) > v_j + w(v_j)。w は下記「許容幅の定義」の値ごとの半幅）を、テストが assert する
    - **角点評価の前提（実測の監視値の比較。承認済み・§13 P2-7）**: 角点評価を使う前に、**各 epoch の両経路の実測の監視値**（`val_loss`・`Monitor::ValMetric` の監視値を含む）に `composite_close_f32` を適用して合格することと、各 epoch の最良値の候補が、CPU 側の実値を中心にした許容区間の内側にあることを assert する。これを満たさない入力では一致を要求せず記録だけにする
    - `EarlyStopping`・`ModelCheckpoint`・`LrSchedule` の判断: **必須条件は、各 callback が使う比較式の f32 角点評価（下の「反転防止条件の正」）が全角点で CPU 側と同じ結果になること**である。監視値同士の差が下記の w(a) + w(b) を超えることは、入力を選ぶ際の参考条件にとどめる（例: Min + Rel で best = 1000・threshold = 0.1・監視値 1000 は差がゼロでも比較境界が約 900 にあり、全角点で非改善となるので角点評価は合格する。逆に差が w(a) + w(b) を超えていても境界が動く式では角点評価で落ちうる。合否は角点評価だけで決める）。比較は直前の最良値だけでなく、順位に関わる全候補（epoch ごとの監視値）との間で行い、いずれの組でも反転しないこと
    - 許容幅の定義: 実際の判定式（`tensor-core::tolerance::composite_close_f32`）は `diff < 1e-5` または `diff / max(|actual|, |reference|, 1e-12) < 1e-3` で、相対誤差の分母に実測値側の絶対値も入る。このため CPU 参照値 v に対して合格する実測値 x の集合は v を中心とした対称な区間ではなく、|x − v| < max(1e-5, 1e-3·max(|x|, |v|)) を満たす区間になる。x が v より大きい側では x < v/(1 − 1e-3) まで合格しうる（相対幅が 1e-3/(1 − 1e-3) ≈ 1.001e-3 に広がる）。なお上端 v/(1 − 1e-3) は v > 0 の相対誤差側の端点にすぎず、v < 0 では向きが逆になり（例: v = −1 では x = −0.9995 が合格）、v = 0 や |v| が小さいときは絶対誤差条件（diff < 1e-5）で符号の逆な x も合格する。許容区間は符号と絶対誤差の両方を考慮した和集合なので、端点を相対側の式だけで求めない。そこで変動範囲は**保守的な半幅** w(v) = max(1e-5, 1.002e-3·|v|)（片側の最大幅 max(1e-5, 1e-3/(1 − 1e-3)·|v|) 以上であり、両側を覆う）と定め、区間は [v − w(v), v + w(v)] を外側から覆うものとして使う（符号・絶対誤差項を個別に場合分けせず、この対称な半幅で和集合を外側から覆う）。この w は判定の緩和ではなく、「反転しない」ことを確実にするためにテスト入力を選ぶ幅を過小に見積もらないための上限である。比較する 2 値 a・b について、|a − b| > w(a) + w(b)（`min_delta` を含む比較では、|a − b| と `min_delta` の差が同じ w(a) + w(b) を超える）ことを入力選びの目安とする（合否の根拠ではなく、満たさない場合でも角点評価が合格すれば有効）。全候補との順位が、各値が w の範囲内で動いても反転しないことは、角点評価で確認する
    - **反転防止条件の正は f32 角点評価**（上の w による余裕は入力を選ぶ目安で、合否の根拠は次の評価である）: 実装の比較は f32 で丸めて行う（`EarlyStopping` は `callbacks.rs::is_improvement` の `value < best - min_delta`／`value > best + min_delta`、`ReduceLrOnPlateau` は `reduce_lr_on_plateau.rs::is_better` の 4 式。いずれも `best - threshold`・`best * (1.0 ∓ threshold)` を f32 で計算してから比較する）。テストは、比較に入る値ごとに `composite_close_f32` を満たす許容区間 [lo, hi]（f64 で端点を求め f32 へ外向きに丸める）を作り、**実装と同じ f32 の式**を各値の区間の端点の全組合せ（`value` と `best` の下端・上端の 2×2 = 4 点）に適用して、4 点すべてで比較結果が CPU 側の実値の結果と同じになることを assert する。最良値の初期値（`ReduceLrOnPlateau` の ±∞、`EarlyStopping`・`ModelCheckpoint` の未設定〈`None`。比較では `MonitorMode::initial_best` の ±∞〉）は両経路で共通の固定値なので区間を作らず、その値をそのまま使う（`composite_close_f32` は同じ無限大同士も不合格にするため、初期値には適用しない）。許容区間を作るのは比較に入る有限の観測値だけである。f32 の丸め・加減算・定数倍は単調なので、端点で結果が揃えば区間全体で揃う（`best` が負で Rel 式の係数が働く場合も単調性は保たれ、この 4 点評価でそのまま足りる）。丸め誤差（約 2^-24 の相対幅）は式の評価に含まれ、別途の加算項は要らない。これは新しい許容誤差ではなく入力の選び方の条件である
    - `LrSchedule::plateau` の判定境界（上の角点評価が正で、以下は目安の幅）: `ReduceLrOnPlateau` の改善判定は `a < best*(1 − threshold)`（Min + Rel。既定の `ThresholdMode::Rel`）、`a < best − threshold`（Min + Abs）、`a > best*(1 + threshold)`（Max + Rel）、`a > best + threshold`（Max + Abs）で、監視値 a と判定境界の双方が動く。境界の変動幅は境界式ごとに定める。**Abs では threshold は定数なので境界の変動幅は w(best)**（境界 = best ∓ threshold の平行移動）。**Rel では境界の変動幅は abs(1 ± threshold)·w(best)**（best の変動が係数 (1 ± threshold) 倍されて境界に伝わる）。さらに境界値自体を f32 で計算する丸め（境界の絶対値の 2^-24 倍程度）も境界の変動幅に加える。使う比較式ごとの |a − boundary| > w(a) + (上記の境界の変動幅) は入力候補の選定に使う目安で、テストに必須の assert は上の角点評価だけである（目安を使うときは w(boundary) で代用しない。例: Min + Abs で best=1000・threshold=999・a=0.99 では boundary=1 で w(boundary) は w(best) より桁違いに小さく、w(boundary) を使うと判定が反転しうる）
    - 持ち越した状態: callback の種類で扱いを分ける。`EarlyStopping` は `run_fit` が `EarlyStopping::reset_for_fit` で最良値と待機カウントをリセットするため、前提条件の比較対象は設定済みの閾値（`min_delta` 等）とリセット後の状態（最良値は未設定）とする。`ModelCheckpoint`・`LrSchedule` は過去の呼び出しの最良値・待機カウント・閾値を持ち越しうるため、前提条件の比較対象には開始時点の最良値と閾値も含める。一致を要求するテストの初期状態は、未使用の `ModelCheckpoint`・`LrSchedule`（最良値が未設定）に限るのを既定とする（`EarlyStopping` はリセットされるため再利用でもよい）
    - この前提は新しい許容誤差ではなく、テスト入力の選び方の条件である。前提を満たさない入力では一致を要求せず記録だけにする
- **callback の呼び出し回数の解釈**: §4 (i) の「呼び出し回数は既存と同じ」は、「各経路が実際に実行した epoch の中での順序と回数」と解釈する。停止 epoch が一致するかは (iii) で扱う。**承認済み**（§13 判断 5・P2-2）で、§4 (i) の本文にも反映した

## §11 REQ-12 との整合の詳細（#4360 で記入）

**承認済み（2026-11-23。§13）**。先例（`compat-resident-train-step-decision.md` §6）と同じ形で確認箇所を示す。

- 確認した箇所: `docs/spec/archive/04-requirements.pre-behavior.md` の REQ-12（`grep -n "利用者が明示的に融合" docs/spec/archive/04-requirements.pre-behavior.md`）、REQ-9 の 2026-08-29 追記（#984）、REQ-9 の対象外（`docs/graph-compile-scope-spec-proposal.md` §4）
- 結論: **整合する**。根拠:
  1. `fit_on` 系の引数は `Device`・ホストの `Tensor`・`FitConfig`・callbacks・metrics だけ。`BackendOps`・`MemoryOps`・`DeviceBuffer`・`DeviceParamStore`・`ResidentTensor` はシグネチャに出ない
  2. チェーン化・カーネル選択・融合・同期点はすべて内部で自動に決まる。経路を選ぶ引数はない（Tape 経路は不許可）
  3. 内部の呼び出し口は facade から再エクスポートしない（§17 項目 1）。`api_surface.rs` の `facade_does_not_reexport_tape_or_backend_ops` は維持し、正のガードは #4375 が足す
  4. 既存のグローバルな opt-in（`set_cuda_gemm_precision`・`FANDHE_AI_CUDA_GRAPH_TRAIN`）は前からあるもので、`fit_on` が新しい操作点を足すわけではない
  5. `fit_on` は汎用グラフ JIT でも `compile` 入口でもない。既存の `compile` は optimizer と loss の設定のまま

## §12 ホスト⇔デバイス転送回数の上限（#4360 で記入）

**承認済み（2026-11-23。§13）**。

記号: E=実行した epoch 数、B_t=学習バッチ数／epoch（`drop_last` 適用後）、B_v=検証バッチ数／epoch、P=store のパラメータテンソル数、S=optimizer 状態のテンソル数（momentum なしの SGD は 0、momentum ありは P、Adam／AdamW は 2P）、c_e=epoch e に重みのスナップショットを**取得しようとした** callback の回数（読み出しの途中で失敗した epoch も合計に含める。c は c_e の略記として使う。承認済み・§13 P2-9）。数える単位は mock の診断カウンタ（`upload`・`download`・`sync`）の呼び出し回数。連結バッファの実装なら P は下がりうる（P は上限）。

| 区間 | H2D | D2H | ホスト待ち |
|---|---|---|---|
| 開始時（1 回） | ≤ P + S | 0 | 0 |
| 学習 1 step | ≤ 2（x・y） | ≤ 1（loss スカラー） | ≤ 1（loss の読み出し。チェーン区間の中は 0） |
| 検証 1 バッチ | ≤ 2 | ≤ 1（loss）。分類 metrics（`ConfusionAccumulator` 用の予測クラス）がある構成は ≤ 2（loss と予測クラス）。ただし loss と予測クラスを同一の D2H にまとめるなら ≤ 1 | ≤ 1（予測クラスと loss は同じ待ちにまとめる。別々に待つなら ≤ 2） |
| epoch 末の混同行列の取得（方式 (b) のときだけ） | 0 | ≤ 1（epoch ごと。検証が 1 バッチでも検証バッチごとの loss の D2H に加えて発生するので epoch の D2H は計 2 回以上） | ≤ 1 |
| epoch 末の callback | 0 | ≤ c_e·P（epoch e の値。一括取得ができない場合に限る上限で、適用したときは理由を実測で残す。一括取得できるなら ≤ P。`EarlyStopping` の `restore_best_weights` で改善したとき、`ModelCheckpoint` が保存するとき。同じ epoch で 1 回のスナップショットを共有してもよい） | ≤ c |
| 正常終了時 | 0 | ≤ P + S | ≤ 1（重みと optimizer 状態を 1 回の待ちにまとめて取得する前提。下記） |
| `Err` の終了（終了時の読み出し開始前の失敗） | 0（E2 は呼び出し前にホスト側で保持した重みで戻す） | 0 | 0 |
| `Err` の終了（終了時の読み出し中・後の失敗） | 0（同上） | 正常終了時と同じ（≤ P + S） | 正常終了時と同じ |

- 合計の上限: H2D ≤ (P+S) + E·2·(B_t+B_v)、D2H ≤ E·(B_t + B_v·m + k) + P·Σ_e c_e + P + S（m は検証 1 バッチあたりの D2H 数で、分類 metrics なしは 1、方式 (a2) で loss と予測クラスを別々に取得するなら 2、方式 (a1) で同一 D2H にまとめるなら 1、方式 (b) は 1（loss のみ）。k は epoch 末の混同行列の取得回数で、方式 (b) のとき 1（B_v ≥ 1 の epoch のみ）、それ以外は 0。ホスト待ちの合計にも同じ k を加える。c_e は epoch e の c。全 epoch 共通の上限 c_max で置くなら P·E·c_max）。終了時の読み出し中・後の `Err` も末尾の P + S に含まれるので式は変わらない
- **分類 metrics の予測クラス**: **採用条件（承認済み・§13 P2-10）**: 各方式は、クラス添字（`i32`）と混同行列のカウント（`u64`）を損失なく転送できることを採用条件とする。`MemoryOps::download` は `Tensor<f32>` を返し 2^24+1 以上の整数は丸められるため、選んだ表現（別表現・分割転送等）で転送上限を検証し、損失なく転送できない方式は採らない。`ConfusionAccumulator` が使う予測クラスは検証バッチごとにホストへ必要になる。(a1) loss と予測クラスを同一の D2H（1 回の同期）にまとめる（m=1）、(a2) loss と予測クラスを別々に取得する（m=2。ホスト待ちも別々で最大 2）、または (b) 分類集計（混同行列）をデバイス上に置き、取得時点を epoch 末の 1 回に定める、のいずれかを #4376 が選び、上の m と合計式に反映する。計数テスト（#4376）は分類 metrics ありの構成も含め、選んだ方式の上限以下であることを**方式ごとの期待値**で検証する: 方式 (a1)（同一 D2H）は m=1・k=0、方式 (a2)（別々）は m=2・k=0、方式 (b) は m=1・k=1。例: E=2・B_t=3・B_v=1 の方式 (b) の検証側 D2H は 2·(1+1)=4 回以下
- `LrSchedule`・ロガー・`Lambda` は転送 0
- **H2D に伴う暗黙のホスト待ち（CUDA）**: 表の「ホスト待ち」は明示の同期（`sync`・`download` の待ち）の回数である。CUDA の `MemoryOps::upload` は既定で pageable ホストメモリからの転送で、ドライバが一時 pinned バッファへ同期的にステージングするため（`crates/backend-cuda/src/host_staging.rs` の「現行の CUDA H2D」節）、**H2D 1 回ごとにホストが待ちうる**。`sync` を数える mock・CPU デバイスではこの待ちを検出できない。そこで本記録は、pinned 転送への切替（`set_pinned_h2d_enabled` のグローバルな opt-in）を前提にせず、**暗黙の待ちの上限を H2D 回数そのもの**（上の合計式の H2D）として予算に含める。「待ちを増やさない」ことの確認は計数テストの対象外とし、#4394 が実機で H2D の所要時間・回数を記録する（新しい baseline にはしない。pinned 経路を使う最適化は別 issue の候補で、本記録の範囲外）
- **epoch 末 callback のスナップショットの同期回数**: P ≥ 2 では `MemoryOps::download` ごとに同期点があるため、テンソルごとに待つと上の「≤ c」を満たさない。成立条件は、正常終了時と同じ一括取得（全テンソルの読み出しを発行してから 1 回だけ待つ仕組み）を callback のスナップショットにも適用することとする。その仕組みを適用できない場合（選択ではなく、実装上一括取得ができない場合）に限り、上限は、スナップショット 1 回あたり P 回の待ち（epoch e では ≤ c_e·P。c_e を満たすのではなく c_e·P に定め直す）とする（承認済み・§13 判断 6。適用したときは一括取得ができなかった理由を実測で残し、理由がなければ引き上げない）
- **正常終了時のホスト待ちの前提**: 既存の `sync_device_param_store_to_host` は重みだけを取得し、CUDA の `MemoryOps::download` は呼び出しごとに同期点を持つ。したがって、重みと optimizer 状態を別々に `download` すると待ちは 1 回に収まらない。上限「≤ 1」は、重みと状態の D2H を 1 回の同期へまとめる仕組み（#4376 が実装する。例: 全テンソルの読み出しを発行してから 1 回だけ待つ）を前提とする。その仕組みが作れない場合（選択ではなく、実装上 1 回の同期にまとめられない場合）に限り、上限は、取得するテンソル数分の待ち（≤ P + S）に定め直す（承認済み・§13 判断 7。判断 6 と同じ条件で、適用したときは理由を実測で残し、理由がなければ引き上げない）。計測（#4376・#4394・#4395）は、実際の回数がどちらの上限に当たるかを記録する
- **loss の読み出し方式**（§17 項目 9）: 段階 1 は step ごとに読む（P5 の `ResidentLoss::read` 相当）。既存の集計（`weighted_sum += loss as f64 * n_batch as f64`）をホストでそのまま再現でき、#4362・#4367 に loss スロットの仕組みを足す必要がない。epoch 単位の読み出しは Phase 3 の範囲外（後続 issue #4435〈owner:human・ツリー外〉が #4394・#4395 の実測で要否を判断する。承認済み・§13 判断 8）
- **計測（A09）**:
  - #4376: CPU デバイスと mock の計数 ops で、小さい構成（例: E=2・B_t=3・B_v=2）が上の式以下になる CI テスト。注入点は facade の内部（`cfg(test)`）に置き公開しない（前例は `train_step_resident_with` の差し替え引数）
  - #4377: スナップショット分の回数
  - #4369: Adam の S
  - #4394・#4395: 実機の回数（Metal の wait 回数。CUDA は `compat-resident-train-step-decision.md` §16 と同じく backend-cuda 内で再現して数える）。記録だけで、新しい baseline にはしない

## §13 承認結果（#4361）

- **承認日**: 2026-11-23
- **承認者**: 所有者（チャットでの明示指示。原文「承認します」。main セッションが提示した推奨への回答）
- **根拠**: `https://github.com/Fandhe-AI/fandhe-ai/issues/4361#issuecomment-7088709078`
- **対象**: 本記録（#4358。PR #4416・#4423）。判断事項 1〜10 は #4360 の決定の要約（`https://github.com/Fandhe-AI/fandhe-ai/issues/4361`）
- 本節は転記であり、規範の本文は §4・§6・§9〜§12・§16 に反映した（下表の反映先）。tolerance・baseline の数値、REQ-2 の判定式・定数、`docs/spec`、依存は変えていない

### 判断事項 1〜10 の決定

| # | 決定 | 反映先 |
|---|---|---|
| 1 | 推奨形（案 B。`fit_on` 系の 2 本。§4・§5）と、段階分け・範囲外の全体（§9）を承認する | §0・§4・§9 |
| 2 | `CrossEntropy` が Tape 参照と bit 一致しない場合は、同一デバイスの Tape 参照と REQ-2 統一複合判定で比べる。判定は緩めず、外れたら止めて所有者へ戻す。Adam／AdamW と活性化を含むチェーンにも同じ扱いを適用する（#4423 の修正担当の気づき） | §10 |
| 3 | 参照経路を用意できない層の段階で、CPU 版との比較と実機 parity だけを合否にすることは原則認めない。担当 issue が用意できない理由を示した場合に限り、その都度所有者が判断する | §10 |
| 4 | CPU 版との比較で長い学習が統一複合判定を外れた場合は、合否に使わず観測として記録する。合否は短い学習の判定で決める | §10 |
| 5 | §4 (i) の「callback の呼び出し回数」を「各経路が実際に実行した epoch の中での順序と回数」と解釈する | §4 (i)・§10 |
| 6 | callback のスナップショットを一括で取れない場合に限り上限を c_e·P に定め直すことを承認する。適用したときは理由を実測で残す | §12 |
| 7 | 重みと状態を 1 回の同期にまとめられない場合にホスト待ちの上限を ≤ P+S に定め直すことを、6 と同じ条件で承認する | §12 |
| 8 | loss の epoch 単位の読み出しは Phase 3 では扱わない。`owner:human` の後続 issue #4435 をツリー外に起票し、#4394・#4395 の実測で要否を判断する | §9・§12 |
| 9 | `add_transformer_encoder` が #4386 で決まらない場合は `Unsupported` のまま段階 3 を完了扱いにし、後続 issue に回す | §9 |
| 10 | #4421（`accumulate_steps > 1`）は not planned で閉じた（閉じ済み）。理由は §9。必要になったら reopen する | §9 |

### 追加の決定 11（CE × Adam／AdamW の判定。2026-11-24）

- **承認日**: 2026-11-24
- **承認者**: 所有者（チャットでの明示指示。原文「全て推奨で」。main セッションが提示した推奨への回答）
- **根拠**: <https://github.com/Fandhe-AI/fandhe-ai/issues/4367#issuecomment-7147167122>
- **経緯**: 判断 2 に従い、Metal の CE × Adam／AdamW が REQ-2 統一複合判定を外れた実測（§17 の #4369 の節）を止めて所有者へ戻した。その回答である
- **決定**: CE × Adam／AdamW の常駐チェーンは、**loss と勾配**の REQ-2 統一複合判定（同一デバイスの Tape 参照との比較）で合否を決める。**更新後のパラメータは合否に使わず、観測として記録する**。判断 2 に対するこの構成だけの例外であり、**この構成に限り更新後のパラメータの検査が緩む**
- **変えないもの**: 許容誤差の値（相対 1e-3・絶対 1e-5）と判定式、MSE × Adam／AdamW・SGD × CE などほかの構成の判定、入力・構成の選び方、`docs/spec`
- **CUDA**: 同じ判定方法を使う（CUDA の CE × Adam／AdamW の実測は #4367 の「CUDA の実測」に記録済み。RTX 3060 のみで、GB10 は未実測）
- **条件**: loss と勾配が REQ-2 に収まることは、最初の step の 3 か所でしか確かめていない。テストの判定を変える PR（#4445 とは別）で Mac mini の全構成を測り、loss・勾配のどちらかが外れたら止めて所有者へ戻す。それまでテストは `Judge::Bits` のまま不合格で残す
- **Metal での利用**: 上の決定により、Metal の CE × Adam／AdamW を事前検証で拒否しない（常駐チェーンは内部の経路で、GPU の `fit` の公開入口〈#4375〉はまだ無い）

### 持ち越した P2 11 件（すべて規範として採用）

PR #4416 の 6 件（P2-1〜P2-6。`https://github.com/Fandhe-AI/fandhe-ai/issues/4361#issuecomment-7069043928`）と PR #4423 の 5 件（P2-7〜P2-11。`https://github.com/Fandhe-AI/fandhe-ai/issues/4361#issuecomment-7075078759`）。

| 記号 | 指摘 | 反映先 |
|---|---|---|
| P2-1 | 既存の入力エラーと GPU の `Unsupported` の優先順位（既存の検査を通った構成にだけ `Unsupported`） | §6・§4 エラー表 |
| P2-2 | 早期終了の判断が分かれた場合の callback の呼び出し回数（各経路が実行した epoch の中の順序と回数に限定） | §4 (i)・§10 |
| P2-3 | Tape 経路でも epoch 開始時の学習率を更新に渡す | §4 学習率・§10 |
| P2-4 | 実行時の Tape 経路への切替は副作用のない `Unsupported` に限る | §6・§9 |
| P2-5 | 検証用 Tape 経路は学習ストアを読み取り専用で使う | §9・§10 |
| P2-6 | 離散結果の一致条件（§10 (iii) の前提条件を assert した入力に限って一致を要求する） | §4 (iii)・§10 |
| P2-7 | callback の角点評価の前に実測の監視値を比較する。`Monitor::ValMetric` の監視値も CPU 比較対象 | §10 |
| P2-8 | callback が保存した重み（保存 epoch の参照側の重みと、読み戻したチェックポイント）を数値比較に含める | §10 |
| P2-9 | 失敗までに発行したスナップショット転送も計上する（c_e は取得しようとした回数） | §12 |
| P2-10 | 分類結果を転送するときの整数精度（添字・カウントを損失なく転送できることを採用条件にする） | §12 |
| P2-11 | A01／A04 は静的に判定できる構成に限定し、データ依存の拒否は E5 を参照 | §16 |

## §14 不変条件

- 既存の公開シグネチャ・挙動は不変（追加のみ）。`pub use` は 1 文 1 行
- tolerance・baseline・FMA 契約・f64 アキュムレータ契約・REQ-8（カーネル境界検査）は不変
- 新規 `unsafe`・依存追加なし。必要になったら停止して security-auditor の監査と所有者確認へ戻す

## §15 後続への引き継ぎ

| issue | 内容 |
|---|---|
| #4362／#4367／#4370 | 内部チェーン拡張（公開しない） |
| #4375 | 入口と型付きエラー |
| #4376 | epoch ループ・shuffle・バッチ転送・History・状態の書き戻し |
| #4377 | callbacks・evaluate・predict |
| #4378 | CPU の fit との比較テスト |
| #4420 | `validation_split` の初期拒否の解除（実装済み。§17） |
| #4392 | 実機 parity |
| #4396 | site |

公開時は `api_surface.rs` の正ガード（名前・inherent `pub fn` 集合・関数ポインタ型の署名プローブ・
利用例 doctest）と `compat-api-scope.md` §5 の適用記録を実装 issue で書く。

## §16 OWASP Top 10 観点

- A01／A04: **静的に判定できる**未対応構成は store を作る前に型付きエラーで止め、黙って CPU や別の計算へ切り替えない。データ依存の拒否（E5）は転送前の静的検査ではなく、既存の検証の後に判定する（§4 E5。承認済み・§13 P2-11）。
  別デバイス・別ストア・古い世代のハンドルの拒否は P1〜P6 の検査（`store_id`・`device`・`generation`）を流用する
- A03: 転送前に行う検査は GPU 固有の静的な事前検査（§4 の E1）だけである。E5（符号化案を採る場合）は
  x・重みの H2D の後でもよく、止めるのは判定対象バッチの y の H2D とそれ以降である（§4 E5）。それ以外の検査
  （`checked_*` による算術オーバーフロー防止を含む）は既存の `fit` と同じ位置で行い、既存と同じく
  転送後・実行時に失敗しうる（前倒しはしない）。カーネル側の手動境界チェックは省略しない（REQ-8）
- A05／A06: 依存追加なし・新規 `unsafe` なし
- A08: 学習結果の合否は §4 の (ii)(iii) に従い、tolerance・baseline は変えない
- A09: 同期・転送回数は診断カウンタで実機確認する受け入れ条件を #4360・#4392 に残す

## §17 実装 issue への申し送り（規範ではない）

内部実装の契約。各項目は「事実（既存の関数と契約）＋ 実装で守る条件 ＋ 担当」。本記録の規範（§4 の (A)(B)）と
食い違う場合は §4 を正とする。

1. **公開面を増やさない呼び出し口**: 事実: `DeviceParamStore::train_step_device_chain` は `autodiff` の `pub`
   メソッドで、別クレートの `facade` から呼ぶには `pub(crate)` では足りない。条件: 既存シグネチャを維持して
   既存口から拡張へ委譲できるか、内部口が要るかを確かめる。口は `DeviceParamStore` の `pub fn`
   （`#[doc(hidden)]` を含む）にせず、`optim::resident_param_groups` と同様に facade が再エクスポートしない
   モジュールの自由関数にする。担当: #4362（#4363 で損失種別つきの入口を `optim::resident_train_chain`〈`train_step_device_chain_with_loss`・`validate_..._with_loss`・`upload_class_targets`〉として実装した）
2. **事前の経路選択と実行時の再試行（Tape 経路）**: 事実: P5 の契約（`compat-resident-train-step-decision.md`
   §5 第 2 段・「失敗の境界」）は、store に何も書いていない段階で部品が `Unsupported` を返したときに限り
   同じ step を Tape 経路へ落とせる。それ以外の `Err` は poison もありうる。条件: 事前の静的な経路選択と、
   実行時の再試行を区別する。再試行は事前検証を通過し、チェーンが書き込み前に store を変えず `Unsupported` を
   返した場合に限る。入力エラー・実行時エラーは store が未変更でもそのまま返す。Tape 経路の許可と範囲は §9、切替条件の規範は §6（承認済み）。担当: #4376
3. **検証用 Tape 経路は読み取り専用（テスト・参照用）**: 位置づけ: §9・§11 の「Tape 経路を許さない」は `fit_on` の実行時の経路（学習・検証とも）についての禁止である。本項は #4377 のテスト専用の参照経路（§10 と同じ区別）または内部の読み取り専用の比較先に限り、実行時に `evaluate`・`predict` を Tape 経路へ落とす許可ではない。事実: `forward_resident` は `register_resident_params` で pending
   forward を登録する（学習用）。`predict_resident` は `snapshot_resident_params`（`pending` を変えない読み取り専用）を使う。
   条件: 検証用の Tape 経路は後者相当で現在のパラメータを読み、pending や世代を進めない。読み取り専用であることは §9・§10 の規範でもある（承認済み）。担当: #4377
4. **eval 経路の事前判定**: 事実: `predict_resident_input` は `build_device_chain_steps` でチェーンを構築できないと
   `Unsupported` を返す。条件: E1 の位置で、デバイス能力（`MemoryOps` 等）・モデル構成（空モデル・Sigmoid 等。
   `contains_resident_unsupported_layer` だけでは不足）を静的に判定する。E1 の実装は `FitOnLayerPlan::eval_chain_is_buildable`
   （p = 0 の Dropout 系を恒等写像として外した結線計画の列で、空でなく各段が Linear と直後の ReLU〈または活性化なし〉だけ）で判定し、
   `build_device_chain_steps` と完全には同じ条件ではない。差: `Linear → Dropout(0)` は E1 を通るが、元の層列を見る
   `build_device_chain_steps` は `None` を返す。そのため E1 通過後も `predict_resident_input` が `Unsupported` を返しうる。
   #4377 の評価経路は、恒等層を外した列で eval チェーンを組む（または同等に扱う）ことで E1 の通過条件を満たさなければならない。
   単体テスト `eval_layout_static_check_matches_production_plan_and_builder` の比較範囲: 恒等層を含まない構成では本番判定
   （`eval_chain_is_buildable`）を `predict_chain_layout_is_buildable`（`#[cfg(test)]`・元の層列を見る）と
   `build_device_chain_steps(..).is_some()` の両方と突き合わせる。恒等層を含む構成では、ビルダーが元の層列を見て拒否するため
   本番判定を段階 1 の期待値（固定値）とだけ比較する。担当: #4375
   **#4377 による追記（eval の許可集合の拡張）**: 上の「ReLU と活性化なし」だけという E1 の eval 判定は、#4377 で `Sigmoid`・`Tanh`・`Gelu` を加えた（デバイスごとの可否は層検査が先に判定。Metal・ROCm は従来どおり拒否）。`fit_on` 系の検証・metrics の内部経路だけが受け付ける追加分で、公開の `predict_device_chain*`（Logits 末尾）は従来どおり ReLU・活性化なしだけを受け付ける。したがって fit の eval は既存の `predict` ビルダーとの比較から外れる構成を持つ: (i) Sigmoid・Tanh・GELU を含むモデルの検証（`predict_device_chain*` は `Unsupported`）、(ii) `eval_layout_static_check_matches_production_plan_and_builder` が突き合わせる範囲の外（同テストは ReLU・活性化なしの構成まで）。これらの構成の正しさは CPU の `fit` との比較（`fit_on_callbacks_tests_4377.rs` の T7）で担保する。
5. **store の生成と書き戻し**: 事実: `tape_for(device)` → `init_device_param_store`、終了時は
   `Tape::sync_device_param_store_to_host`（`Vec<Tensor<f32>>`）。条件: 取得後に `apply_parameters` 相当で層へ
   反映する。スロット列から `state_dict()` のキー（`0.weight` 等）への対応付けは実装側の責務。担当: #4376
6. **失敗時の巻き戻し（E2）**: 条件: 呼び出し前の重みと optimizer 状態を保持し、`Err` 時に戻す。ベスト重みは
   正常終了時のみ、最終書き戻しの後に適用する（逆順にしない）。担当: #4376・#4377
7. **optimizer 状態の持ち越し**: 事実: `fit_twice_equals_fit_once_with_double_epochs` は `shuffle=false`・
   callback なしの条件で成立する。条件: 同値性の主張はその範囲に限る。Adam 系の初回生成分も書き戻せることを
   確かめ、戻せなければ `Unsupported`。担当: #4367・#4376
8. **callback の D2H**: 事実（`training.rs` の呼び出し位置）: `ema_update_after_step` は step 後、
   `swa_update_after_epoch` は epoch 末、`ModelCheckpoint::observe`・`EarlyStopping::observe` は epoch 末の
   callback ループ。条件: `EarlyStopping`（`restore_best_weights` 時は改善時）・`ModelCheckpoint`（保存の直前）の
   スナップショットは現在の store から取得した重みを使い、ホストモデルの `state_dict()` を使わない。
   取得（`sync_device_param_store_to_host`）は失敗しうるため、既存の取得条件（`save_best_only` を含め既存を正とする）の判定 →
   取得 → 取得とファイル保存（ある場合）の成功後に最良値とスナップショットを確定の順にし、失敗は `Err` として
   伝播する（既存 `observe` のクロージャは失敗を返せない。拡張か薄い写しかは実装で確かめる）。担当: #4377
9. **loss の読み出し**: 事実: `read_train_step_loss` は古い世代のハンドルを `InvalidArgument` で拒否する
   （`train_chain.rs` の世代検査）。条件: `History.loss` は既存の集計手順（各バッチの損失をサンプル数で重み付け）と
   同じ（§4 の (i)）。epoch 単位で転送するなら、各 step の損失を上書き前に保持する等の仕組みが要る
   （`ResidentLoss::read` を遅らせるだけでは成立しない）。方式は §12（段階 1 は step ごと。epoch 単位は後続 #4435）。担当: #4376
10. **Tape 経路だけが成立する構成の比較先**: 条件: §4 の (ii)(b)。Phase 3 には該当せず、当該構成は `Unsupported`（§10）。担当: なし（将来許すときに別承認）
11. **学習率の反映**: 条件: 常駐チェーン・Tape 経路のどちらでも、epoch 開始時の学習率をその epoch の更新
    （`step_device_param_store*` を含む）へ渡し、終了時に optimizer へ残るのは §4 の規定どおり。この条件は §4 学習率の規範でもある（承認済み）。担当: #4367・#4376

### #4368 の実装結果（常駐チェーンの Adam／AdamW。規範ではない）

内部入口だけを足した（facade の公開面は不変）。`optim::resident_train_chain` に `ResidentChainOptimizer`（`Sgd`／`Adam`／`AdamW`）、
`train_step_device_chain_with_optimizer`・`validate_train_step_device_chain_with_optimizer`、`export_adam_state`・`import_adam_state` を置く
（実体は `autodiff/src/optim/device_store/train_chain_optim.rs`。フリー関数で、`tests/api_surface.rs` の
`workspace_keeps_resident_train_chain_optimizer_entry_internal` が宣言位置と facade 非再エクスポートを検査する）。既存の SGD 入口は
`Sgd` を渡す薄い委譲で、挙動・期待値は変えていない。

- **§17 項目 1**: 口は `DeviceParamStore` の inherent `pub fn` にせず、上記のフリー関数にした（`train_step_device_chain` はシグネチャ不変で委譲）。
- **§17 項目 7**: Adam 系の状態（`m`・`v`・`step_count`・`beta*_pow_t`）はホスト `Adam`／`AdamW` の `state_dict()` と同じキー・符号化で
  `export_adam_state` が書き出し、`import_adam_state` が新しい store へ取り込む（`load_state_dict` がそのまま読める）。groups つき・`MemoryOps` なしは
  `Unsupported`、SGD を使った store は `InvalidArgument`。**ホストへの持ち越しの呼び出し（#4376）は未実装**。
  取り込み時の外部入力の検証は、キー集合の件数〈期待数と等しい〉と期待キーの存在を借用参照で確認〈`decode_state_dict` がキー名を複製する前。拒否メッセージに外部のキー文字列を並べない〉 → `num_slots` と形状の `layout` 突合 → `decode_state_dict`〈ホスト側の稠密化は `layout` で有界〉 → 両 beta の O(1) 拒否 → 二次モーメント `v` の符号（負と `-inf` は `InvalidArgument`、`-0.0` は受理）→ 逐次再現（`beta*_pow_t` と `step_count` の整合。`step_count` 回の逐次積〈`pow_t *= beta as f64`〉を
  再現して検査〈再現の前に O(1) で、NaN・符号ビットが負・`beta` 超・終着点 `from_bits(K)`〈非正規数域で `fl(k·b) == k` となる最大の `k`〉未満を拒否する。再現は、`step_count` に達する・固定点〈アンダーフロー等〉に達する・「2^26 回以上 かつ `pow < 2^-54`」になる、のいずれかで止め、前 2 つで止まったら bit 単位の厳密一致を要求する。`pow < 2^-54` では `1.0 - pow == 1.0` が厳密に成り立ち〈以後の全 step でも〉更新に影響しない。再現回数の最悪値は beta の設定が決め〈入力の `step_count` と `pow` の値が、その範囲内の実際の回数を決める。#4369 で訂正〉、f32 の beta < 1 で最大約 6.3e8 回〈beta1・beta2 合計で約 1.26e9 回。release 実測は 1 未満で最大の f32 で約 1 秒、通常の beta では数ミリ秒以下〉〉。`beta == ±0.0` は閉形式。3 つ目で止まった〈更新に影響しない領域〉場合は、`pow` が固定区間 `[from_bits(K), p_cut]`〈`p_cut` は打ち切り時点の厳密値。`step_count` によらず beta だけで決まる〉に入れば受理して値をそのまま保持する〈所有者が 2026-11-23 に承認した簡素化。真値を拒否せず、1 step 進めても区間に閉じ、更新は不変。区間内なら到達不能な値も受理し、取り込んだ `pow` と再 export したビット列は連続実行と一致するとは限らない〉。取り込みは 2 回の upload の後、確定の直前に `check_not_poisoned()` を再確認する。状態種別ガードは Tape 入口もチェーンも main と同じ `!=` の共有ガードだけで、beta・weight_decay の `±0.0` 切り替えを受理する〈eps は `> 0` が要求されるため対象外〉。`beta == ±0.0` の累乗のゼロの符号は更新値に影響しない〈`1 - (±0.0) == 1.0`〉ため `import_adam_state` は照合せず、復元先の beta と `step_count` から求めた符号に正規化して取り込む〈非ゼロ・NaN は拒否〉）の順で、デバイスの確保・転送の前に済ませる〈#4369 で、バッファ長・`v` の符号の検査を逐次再現より前へ移した。下の「#4369 の結果」〉。
  NaN・`+inf` はホスト `load_state_dict` がバッファ値を検証せず bit 単位で復元する契約に合わせて受理する。
- **損失の選択と CE の実測（CPU）**: 新入口 `train_step_device_chain_with_optimizer`／`validate_…` は損失 `ResidentChainLoss`（MSE／CrossEntropy mean）を引数に取る（既存の SGD 入口・CE 入口のシグネチャ・挙動は不変）。CE × Adam／AdamW／SGD を新入口経由で同一デバイス（CPU）の Tape 参照（`cross_entropy_loss` → `step_device_param_store_adam`／`_adamw`／SGD）と比べ、**bit 一致が成立した**（外れなし。`cpu_ce_chain_via_optimizer_entry_matches_tape_path_bit_exact`。CUDA・Metal・ROCm は未実測。#4369 で実機テストを追加した。結果は「#4369 の結果」）。
- **失敗の境界（内部入口だけ）**: 新入口（`train_step_device_chain_with_optimizer`）は、勾配の書き込み後に部品（dW 以降・SGD 段・Adam 段）が
  返した `Unsupported` を、書き込み前の `Unsupported`（§6・§17 項目 2 の切替条件）と区別できる `KernelLaunchFailed` へ変換する。
  既存の SGD 入口・CE 入口（#4363）は変換せず従来どおり返す。**loss ハンドルの寿命は #4363 の契約（§9）のまま**で、本入口も事前検証を通った
  試行は書き込み前の `Unsupported` でも直前の `TrainStepLoss` を失効させうる（loss 保全の仕組みは持たない）。
- **§17 項目 11**: チェーンは学習率を保持せず、呼び出しごとの `lr` をそのまま更新へ渡す（epoch 開始時の値を渡すのは呼び出し側の責務）。
  モックテストで epoch ごとの `lr` から独立に計算した `step_size`・`decay_factor` と bit 一致することを確認した。
- **§10 の実測（CPU）**: 同一デバイス（CPU）の Tape 参照（`step_device_param_store_adam`／`_adamw`）とは **bit 一致が成立した**（外れなし。
  統一複合判定への切替も不要）。構成: Adam／AdamW × weight_decay 0／1e-2 × 2 層（96-64-10・batch 64・4 step）・3 層（96-64-32-10・batch 64・3 step）・
  端数形状（7-13-5 batch 1、7-13-3-5 batch 9。3 step）・epoch ごとに lr を変える列（32-16-4・2 epoch × 2 step）。
  テストは `train_step_chain_adam_tests_4368.rs` の `cpu_adam_chain_matches_tape_path_*`。ホスト `Adam`／`AdamW` による短い学習（4 step）とは
  REQ-2 統一複合判定で一致した（`cpu_adam_chain_matches_host_optimizer_and_exports_host_state`。書き出した状態の m・v は統一複合判定、
  `step_count`・`beta*_pow_t` は bit 一致）。持ち越し（N step → 書き出し → 新しい store へ取り込み → M step）は連続 N+M step と bit 一致
  （shuffle・callback なしの範囲）。**ROCm は未実測、Metal は実測済み、CUDA は RTX 3060 で実測済み（2026-11-25。GB10 は未実測。「判定の切替」の「CUDA の実測」）**（#4369 で実機テストを追加。結果は「#4369 の結果」の「実測の状況」。ROCm は #4366・#3159 でブロック中）。tolerance・baseline は変えていない。
- 範囲外: Adam の Graph capture（Tape 経路の Adam も capture しない）。他 optimizer（RmsProp・Adagrad・Lamb・Lbfgs）は §9 で範囲外。

### #4369 の結果（Adam／AdamW の転送・待ち回数と実機テスト。規範ではない）

§12 の上限のうち、S = 2P（Adam 系の状態配列数）を使うものを mock の計数 ops で確かめ、CUDA・Metal の `#[ignore]` 実機テストを追加した。
**上限の定め直しは宣言しない**（下の「終了時」）。tolerance・baseline・公開面・依存は変えていない。

- **ホスト待ちの数え方**: mock の `download` は `sync` を加算しないが、`MemoryOps::download` は契約上 1 回ごとに同期点である。
  そのため「ホスト待ち = `sync` + `download` の増分」と数える（`sync == 0` だけの検査は空振りになる）。
- **計数（`train_chain.rs` の `adam_training_steps_stay_within_the_section_12_transfer_budget`・`adam_start_and_end_transfers_stay_within_the_section_12_budget`。Adam／AdamW 両方）**:

  | 区間 | H2D | D2H | ホスト待ち | §12 の上限 |
  |---|---|---|---|---|
  | 開始（新規 store） | 1 | 0 | 0 | H2D <= P + S |
  | 開始（状態の持ち越し。構築 + `import_adam_state`） | 3 | 0 | 0 | H2D <= P + S（bias なし 1 層〈P = 1・S = 2〉で 3 = 上限ちょうど） |
  | 学習 1 step（x・y の upload → チェーン → loss 読み出し。MSE・CE とも） | 2 | 1 | 1 | H2D <= 2・D2H <= 1・待ち <= 1 |
  | 学習 1 step のチェーン区間だけ | 0 | 0 | 0 | 0 |
  | 終了時（`sync_to_host` + `export_adam_state`） | 0 | 3 | 3 | D2H <= P + S（P = 1 で 3 = 上限ちょうど）。待ちは観測値の出力のみで検査しない（≤ 1 の検査は #4376） |

  E = 2・B_t = 3 の合計は H2D 12・D2H 6・待ち 6。モーメントの確保は `alloc_zeroed` で H2D を増やさない。
- **終了時のホスト待ちは現状 3（重み 1 + `m` 1 + `v` 1）**。§12 の「≤ 1」は重みと状態を 1 回の同期へまとめる仕組み（#4376 の担当）を前提とし、
  §13 判断 7 が ≤ P + S へ定め直せるのは「実装上まとめられない」と示せた場合だけである。本 issue ではまとめられないとは示せないため、
  **定め直しを宣言しない**。現状値 3 は観測値として記録する（テストは転送回数（D2H）の上限 `<= P + S` と終了時 H2D 0 だけを検査し、待ち回数は観測値の出力にとどめるため、#4376 で待ちが減ってもテストの更新は要らない）、「≤ 1 の達成と、その検査の追加は #4376」と申し送る。
  正常終了時のホスト待ち（≤ 1）の検査を #4376 へ移すことは所有者が承認した（<https://github.com/Fandhe-AI/fandhe-ai/issues/4369#issuecomment-7125569746>）。上限の定め直しではない。
- **実機テスト**: `train_step_chain_adam_tests_4368.rs` に `cuda`／`metal` の子モジュール（`#[ignore]`。#3251 のテストと同じ lock を共有）を追加した。
  MSE・CE × Adam／AdamW × weight_decay 0／> 0（784-256-10 batch 64・784-128-64-10・batch 1 の端数形状・epoch ごとの lr 変更）は、
  **MSE の判定は同一デバイスの Tape 参照との bit 一致（`Judge::Bits`）とする**（§10・§13 判断 2。CE × Adam／AdamW だけは下の「判定の切替」で `Judge::LossGrad`）。
  状態の書き出し → 取り込みの持ち越しも bit 一致（損失と全パラメータを最初の不一致で止めず `Req2Tally` へ全件集計し、出力してから判定する）。bit 一致と REQ-2 統一複合判定の両方の結果（bit 不一致件数・最大誤差・REQ-2 外れ件数。
  ラベルに optimizer・weight_decay・lr を含む）を**判定より先に出力**する。CE は Tape 側の計算経路が異なりうるが、`Judge::Req2` を
  合否に使うのは実機で bit 不一致が確認された構成に限り、その実測を本節へ記録したうえで切り替える（CUDA の CE の実測は「判定の切替」の「CUDA の実測」に記録した。Metal の CE は更新後のパラメータが REQ-2 も外れた。CE × Adam／AdamW は §13 追加の決定 11 により loss と勾配の REQ-2 へ切り替えた〈下の「判定の切替」〉。MSE × Adam／AdamW は `Bits`、SGD × CE は従来の判定のまま）。
  外れた場合は入力・構成・許容誤差を選び直さず、実測を所有者へ戻す。CE の実機テストは常駐チェーンの CE 部品（#4364・#4365）が要るため、その `#[ignore]` 理由に明記した（`Unsupported` を握りつぶす skip は入れていない）。
  Metal には定常状態の 1 step で「チェーン区間の wait 0・loss 読み出しまでで 1」の検査と、終了時の wait 数の出力を追加した。
  backend-cuda には `train_step_chain_diag_tests_3252.rs` に Adam／AdamW の診断テストを追加した（窓の同期・D2H・H2D・確保が 0、loss 読み出しで同期 1・D2H 1。
  終了時の回数は記録出力だけで合否にしない）。CPU の CI では `Req2` 判定器の自己テストと CPU 上の `Req2` 経路を通し、判定器が外れ値・NaN を落とすことを確認している。
- **実測の状況**: #4369 の実装時のホスト（RTX 3060）は NVRTC（CUDA toolkit）が無く CUDA テストが起動できなかった。**ROCm は未実測、Metal は Mac mini で実測した**（2026-11-24。機材・OS・commit は #4365 の記録欄と同じ）。CUDA は後日 RTX 3060 で実測した（2026-11-25。「判定の切替」の「CUDA の実測」。GB10 は未実測）。CE の判定を変えた後の Mac mini の全構成の実測も済んだ（下の「判定の切替」）。親 #4367 の受け入れ条件「実機での一致の成否の記録」のうち、CUDA（RTX 3060）と Metal の記録は済んだ。GB10 と ROCm の記録は残る。ROCm は #4366・#3159 でブロック中。
  - **MSE × Adam／AdamW（Metal）: 12 構成すべて同一デバイスの Tape 参照と bit 一致**（bit 不一致 0・REQ-2 外れ 0）。状態の書き出し → 取り込みの持ち越し 2 構成も bit 一致。定常状態の 1 step は「チェーン区間の wait 0・loss 読み出しで 1」の検査に合格した。
  - **CE × Adam／AdamW（Metal）: 12 構成すべて bit 不一致で、うち 5 構成が REQ-2 も外れた**（4,576,160 要素のうち 25 要素。非有限の不一致 0）。この実測は `Judge::Bits`（決定前の判定）の試験で、判定・入力・構成・許容誤差は変えていない（試験は決定後の判定へ切り替えた。下の「判定の切替」）。**「REQ-2 も外れたら止めて所有者へ戻す」に従って所有者へ戻し、所有者が判定方法を決めた**（2026-11-24。§13 追加の決定 11。<https://github.com/Fandhe-AI/fandhe-ai/issues/4367#issuecomment-7147167122>）。下の表は決定前の判定（loss と更新後のパラメータ）の実測である。loss・勾配の全構成の実測は「判定の切替」に記録した。

    | 構成 | 要素数 | bit 不一致 | 最大絶対差 | 最大相対差 | REQ-2 外れ |
    |---|---|---|---|---|---|
    | Adam wd 0・784-256-10 | 814,124 | 406,508 | 6.05e-5 | 7.02e-2 | 6 |
    | Adam wd 0・784-128-64-10 | 328,161 | 111,720 | 9.16e-6 | 5.10e-3 | 0 |
    | Adam wd 0.01・784-256-10 | 814,124 | 435,133 | 7.25e-5 | 5.64e-2 | 4 |
    | Adam wd 0.01・784-128-64-10 | 328,161 | 120,651 | 2.12e-5 | 1.78e-2 | 3 |
    | Adam wd 0.01・7-13-5（batch 1） | 525 | 5 | 1.19e-7 | 1.18e-7 | 0 |
    | Adam wd 0.01・32-16-4（lr 変更） | 2,985 | 319 | 1.19e-7 | 3.72e-6 | 0 |
    | AdamW wd 0・784-256-10 | 814,124 | 406,508 | 6.05e-5 | 7.02e-2 | 6 |
    | AdamW wd 0・784-128-64-10 | 328,161 | 111,720 | 9.16e-6 | 5.10e-3 | 0 |
    | AdamW wd 0.01・784-256-10 | 814,124 | 404,018 | 6.05e-5 | 8.83e-2 | 6 |
    | AdamW wd 0.01・784-128-64-10 | 328,161 | 111,996 | 9.16e-6 | 2.78e-3 | 0 |
    | AdamW wd 0.01・7-13-5（batch 1） | 525 | 13 | 1.19e-7 | 4.58e-7 | 0 |
    | AdamW wd 0.01・32-16-4（lr 変更） | 2,985 | 464 | 3.08e-6 | 6.38e-5 | 0 |

    切り分け（使い捨ての診断出力。リポジトリには入れていない）: 外れた 25 要素は同じ位置が step をまたいで残ったもので、構成ごとの位置は 1〜2 個（param 0 の idx 101530・55260・21210・71546）。step 0 で外れた 3 位置（101530・21210・71546）の step 0 の勾配（書き出した `m / (1 - beta1)`。weight_decay 込み）は 2.8e-11〜5.6e-9 で Adam の `eps`（1e-8）より小さく、チェーンと Tape の勾配の差は 1.5e-10 以下（REQ-2 の絶対誤差項の範囲内）だった。更新量 `lr · g / (|g| + eps)` はこの領域で勾配の差を最大で約 `lr / eps`（lr = 0.01 で 1e6）倍まで拡大する。勾配からの計算値は 6.05e-5・7.25e-5・2.12e-5（lr = 0.005）で、実測の最大絶対差と一致した。つまり CE の `exp`／`log`・縮約の丸め差を Adam の正規化が拡大したもので、CE 部品（①）・Adam 更新（MSE で bit 一致）それぞれの不一致は観測していない。idx 55260 は step 1 で初めて外れ、step 0 の勾配は直接確認していない。
- **持ち越し P2 の処理（#4368 から）**:
  - `import_adam_state` の処理量: 検査順を「キー集合 → `num_slots`／shape → `decode_state_dict` → バッファ長 → 両 beta の O(1) 拒否 → `v` の符号 → 逐次再現 → upload」に
    入れ替えた。再現中は単調非増加性に基づく早期拒否（逐次積が復元値を下回った時点）を入れ、beta1 と beta2 の bit が同じなら再現を 1 回に共有する。
    受理集合は変えない（誤差上界による範囲検査は再導入しない。素朴な参照実装との差分テストで受理／拒否と返す値の全一致を確認）。
    残る最悪値: もっともらしい値（区間内、または真値より小さい値）は早期拒否に当たらず beta ごとに最大約 6.3e8 回が残る。下側の O(1) 拒否は誤差解析が要るため採らない。
  - 再現回数の説明: 「beta の設定が最悪値を決め、入力の `step_count` と `pow` の値が、その範囲内の実際の回数を決める」に直した（rustdoc 2 か所と §17 の #4368 節）。
  - 公開境界検査: `reexports_autodiff_optim_parent` は `use` ツリーの葉の `optim`（`{optim}`・`{Tape, optim}`・`{optim as o}`）を既に検出する。
    プローブを自己テストへ足して確認した（関数本体は編集していない。PR #4444 が書き換え中のため）。`pub use fandhe_ai_autodiff::nn::{optim as nn_optim}` のように
    `nn::` の直後がグループの場合は `nn::optim` と区別できず検出側（安全側の偽陽性）になる。検出機構は広げていない。
- **判定の切替（#4367。実装記録。規範ではない。§13 追加の決定 11 の実装）**: 対象は `train_step_chain_adam_tests_4368.rs` の CE × Adam／AdamW の実機テスト（`device_adam_ce_suite`。Metal・CUDA 共通）だけで、
  判定定数 `CE_ADAM_DEVICE_JUDGE = Judge::LossGrad`（MSE は `MSE_ADAM_DEVICE_JUDGE = Judge::Bits`）で選ぶ。
  - **合否**: 全 step の loss と勾配の REQ-2 統一複合判定（`composite_close_f32`。非有限・NaN 同士も fail。式・定数・tolerance は不変）。
    **更新後のパラメータは合否に使わず**、観測として全件を集計して出力する（bit 不一致件数・最大の絶対誤差・相対誤差・REQ-2 外れ件数）。loss・勾配・パラメータの 3 本を構成ごとに出力し終えてから判定し、全構成を `run_cases` が最後にまとめて失敗させる。
  - **比べる勾配**: 各 step で、チェーン側は optimizer 段が読んだ勾配ワークスペースそのもの（内部入口 `optim::resident_train_chain::read_train_chain_grads`。`#[doc(hidden)]` のフリー関数で facade は再エクスポートせず、宣言位置は `tests/api_surface.rs` の検査対象に加えた）、
    Tape 側は `step_device_param_store_adam`／`_adamw` へ渡す `Gradients` を更新の直前に `param_grads_to_host` で読んだもの。**どちらも「その step で各経路が実際に更新に使った勾配」**である。
    2 step 目以降は両経路のパラメータが既に少し違うため、勾配の差には前 step までのパラメータ差が含まれる（step ごとのパラメータ同期はしない。step 数・構成・入力・lr は選び直していない）。
    Adam の `m` から勾配を復元する案は、丸めが入り、coupled Adam の weight_decay の項が混ざるため採らなかった。
  - **緩和の範囲**: `Judge::LossGrad` は SGD を含む `opts` と MSE の比較関数（`compare_chain_with_tape_adam`）を受け付けず（panic）、`Req2Tally::finish` にも渡せない。CPU の CI の自己テストで、loss・勾配の外れや NaN は落とし、パラメータだけの外れは落とさないこと、
    `Bits`／`Req2` はパラメータの差で従来どおり落ちることを固定した。
  - **実測（Metal。2026-11-24 23:47 UTC）**: 機材 = Mac mini（Apple M4・16 GiB）、OS = macOS 27.0.1（26A434）、`rustc 1.100.0`、commit = `8ecadca98`（`--release --locked`）。main（#4454）の取り込みと `read_train_chain_grads` の条件の変更後の `6976b3f1b`・`a43000e34` でも同じ 3 コマンドを測り直し、Adam 系の出力（件数・最大差・REQ-2 外れ）は全行が一致、SGD × CE の合計と待機回数も同じだった。前後の `ps` に他の GPU ジョブ・`caffeinate` は無かった（Spotlight の `mdworker_shared`・`mds` が CPU を使っていた。数値の判定は時間に依存しない）。コマンドは `cargo test -p fandhe-ai --release --locked --lib metal_adam_ce_chain_matches_tape_path -- --ignored --nocapture --test-threads=1`。
    - **12 構成すべてで loss・勾配とも REQ-2 の外れ 0（合格）**。非有限の不一致 0。loss は 44 件中 bit 不一致 15（最大絶対差 4.77e-7）、勾配は 4,576,116 要素中 bit 不一致 3,764,984（最大絶対差 5.16e-7・最大相対差 5.16e-1）。相対差が 1e-3 を超える勾配要素は、絶対誤差の項（1e-5 未満）で合格している。
    - 更新後のパラメータ（**観測。合否に使わない**）: 4,576,116 要素中 bit 不一致 2,109,040、最大絶対差 7.25e-5、REQ-2 外れ 25（下の表の外れの構成と件数は、決定前の実測と同じ 5 構成・25 要素）。
    - MSE × Adam／AdamW 12 構成と持ち越し 2 構成は `Judge::Bits` のまま bit 不一致 0。SGD × CE（5 構成）は bit 不一致 57,015／3,694,044・REQ-2 外れ 0 で、#4365 の記録欄と同じ。定常状態の CE チェーンは「チェーン区間の wait 0・loss 読み出しで 1」（`metal_ce_chain_step_issues_exactly_one_wait`）。

    以下の表は Metal（Mac mini）の実測で、各欄は「bit 不一致/要素数・最大絶対差（・最大相対差）・REQ-2 外れ」。CUDA（RTX 3060）の実測は表の下に別項目で記録した。

    | 構成 | loss（合否） | 勾配（合否） | 更新後のパラメータ（観測） |
    |---|---|---|---|
    | Adam wd 0・784-256-10 | 0/4・0・**0** | 680,522/814,120・4.17e-7・5.16e-1・**0** | 406,508/814,120・6.05e-5・7.02e-2・6 |
    | Adam wd 0・784-128-64-10 | 0/3・0・**0** | 260,925/328,158・3.61e-8・9.04e-3・**0** | 111,720/328,158・9.16e-6・5.10e-3・0 |
    | Adam wd 0.01・784-256-10 | 3/4・4.77e-7・**0** | 672,620/814,120・5.16e-7・9.90e-2・**0** | 435,130/814,120・7.25e-5・5.64e-2・4 |
    | Adam wd 0.01・784-128-64-10 | 2/3・4.77e-7・**0** | 265,851/328,158・6.42e-8・3.87e-2・**0** | 120,649/328,158・2.12e-5・1.78e-2・3 |
    | Adam wd 0.01・7-13-5（batch 1） | 1/3・1.19e-7・**0** | 30/522・1.49e-8・9.32e-7・**0** | 4/522・7.45e-9・1.18e-7・0 |
    | Adam wd 0.01・32-16-4（lr 変更） | 2/5・1.19e-7・**0** | 1,204/2,980・1.49e-8・4.11e-3・**0** | 317/2,980・6.71e-8・3.72e-6・0 |
    | AdamW wd 0・784-256-10 | 0/4・0・**0** | 680,522/814,120・4.17e-7・5.16e-1・**0** | 406,508/814,120・6.05e-5・7.02e-2・6 |
    | AdamW wd 0・784-128-64-10 | 0/3・0・**0** | 260,925/328,158・3.61e-8・9.04e-3・**0** | 111,720/328,158・9.16e-6・5.10e-3・0 |
    | AdamW wd 0.01・784-256-10 | 2/4・1.19e-7・**0** | 679,631/814,120・4.16e-7・4.88e-1・**0** | 404,016/814,120・6.05e-5・8.83e-2・6 |
    | AdamW wd 0.01・784-128-64-10 | 0/3・0・**0** | 261,073/328,158・3.67e-8・4.52e-2・**0** | 111,996/328,158・9.16e-6・2.78e-3・0 |
    | AdamW wd 0.01・7-13-5（batch 1） | 2/3・1.19e-7・**0** | 50/522・1.49e-8・4.63e-7・**0** | 11/522・1.49e-8・4.58e-7・0 |
    | AdamW wd 0.01・32-16-4（lr 変更） | 3/5・1.19e-7・**0** | 1,631/2,980・1.04e-7・4.11e-3・**0** | 461/2,980・3.08e-6・6.38e-5・0 |
  - **CUDA の実測（RTX 3060。2026-11-25）**: 機材 = RTX 3060（sm_86・x86_64・driver 595.91.07）、commit = `39d0a026e`（`--release --locked`）。NVRTC 13.0.88 は NVIDIA 配布の wheel から一時展開して使った（`LD_LIBRARY_PATH` と `CUDA_INCLUDE_PATH` を指定。#4371 の記録と同じ方法）。**GB10 ではなく、GB10 と ROCm は未実測**。コマンドは `cargo test -p fandhe-ai --release --locked --lib cuda_adam_chain_matches_tape_path -- --ignored --nocapture --test-threads=1` と `cuda_adam_ce_chain_matches_tape_path`（フィルターを変えて同じ引数）。2 本とも pass。
    - MSE × Adam／AdamW 12 構成と持ち越し 2 構成は `Judge::Bits` で **bit 不一致 0**（最大絶対差 0）。
    - CE × Adam／AdamW 12 構成は loss・勾配とも **REQ-2 の外れ 0（合格）**。非有限の不一致 0。loss は 44 件中 bit 不一致 15（最大絶対差 4.77e-7・最大相対差 3.92e-7）、勾配は 4,576,116 要素中 bit 不一致 3,839,605（最大絶対差 1.33e-6・最大相対差 2.78e-1）。相対差が 1e-3 を超える勾配要素は、絶対誤差の項（1e-5 未満）で合格している。
    - 更新後のパラメータ（**観測。合否に使わない**）: 4,576,116 要素中 bit 不一致 2,231,765、最大絶対差 1.87e-4（最大相対差 1.52e-1）、REQ-2 外れ 27（Adam 15・AdamW 12。外れは [784, 256, 10] と [784, 128, 64, 10] の構成だけで、小さい 2 形状は 0）。Metal は外れ 25 件・最大絶対差 7.25e-5 で、CUDA の方が外れ件数・最大差ともやや大きかった。
- **#4373 の実測記録（常駐チェーンの末尾活性化。ReLU・Sigmoid・Tanh）**: 内部チェーンが最終層の活性化を許す（中間層と同じ述語 `chain_act_supported` を 1 か所で共有。中間層の `None`・未対応の活性化は従来どおり encode 前に `Unsupported`。空の steps は `plan_train_chain` が `InvalidArgument` で拒否し `Unsupported` ではない。呼び出し側は `Unsupported` をフォールバック条件に使うため区別する）。forward は層の位置に依存しない。backward は dPred（`[m, n_last]` 行優先）へ同じ部品（Sigmoid／Tanh は `activation_backward_device_*`、ReLU はマスク部品）を `g_layout = RowMajor`・`src` = 最終層の forward 出力で 1 回掛け、結果を専用スロット `dact` に置いて最終層の dW・d_input の入力にする。この段は最初の dW 書き込みより前に走るため、部品の `Unsupported` は書き込み前の `Unsupported` のまま返り poison しない（optimizer 選択入口でも変換しない）。末尾が活性化のチェーンは Graph capture の対象外（capture 本体は dPred にマスクを掛けない）。`dact` は `pre` と同じく、使わない step でも解放せず次の step の再利用元に残す。
  - **公開入口は不変**: `Sequential::train_step_resident` は末尾活性化を従来どおり `Unsupported`（store 不変・Tape 経路へ落とさない）で拒否する（§5・§14）。拒否位置は末尾の活性化の種類で異なる。(1) 末尾 Sigmoid／Tanh は、facade の `build_device_chain_steps`（Linear〈＋ReLU 融合〉以外の層を拒否する）が `None` を返すため、チェーンの事前検証より前に `train_step_resident_with` が `Unsupported` で拒否する。(2) 末尾 ReLU は `build_device_chain_steps` を通り、公開の事前検証 `validate_train_step_device_chain` の層ループ内（`precheck_train_chain` の活性化述語。`allow_final_activation = false`）で `Unsupported` になる。後者の層ループの検査は後続の y の形状検証より先なので、末尾 ReLU かつ y の形状不一致の入力では `Unsupported` が優先する（回帰テスト `final_activation_rejection_precedes_y_shape_mismatch`）。実行入口 `train_step_device_chain` も同じ `allow_final_activation = false` で事前検証するため、autodiff から直接呼んでも事前検証と実行の許容範囲は食い違わない（#4464 レビュー）。内部入口の事前検証（`validate_train_step_device_chain_with_optimizer`・`validate_train_step_device_chain_with_loss`）は対応する実行入口と同じ範囲（末尾活性化を許す）で、公開の SGD／MSE 検証だけが拒否する。対応する実行入口（`train_step_device_chain_with_loss`・`train_step_device_chain_with_optimizer`）は許可範囲（`allow_final_activation`）を共通実行部へ引数で渡し、事前検証と実行を一致させる（SGD／MSE の公開ペアは両方 false、損失・optimizer 指定のペアは両方 true）。エラーメッセージの末尾層の許容も、この許可範囲に合わせて「None のみ」と「None・Relu・Sigmoid・Tanh」を出し分ける。predict 系と共用の `build_device_chain_steps` は変えていない。
  - **CPU（CI で実行）**: 同一デバイスの Tape 参照と **bit 一致が成立**（末尾 ReLU／Sigmoid／Tanh × 中間 ReLU／Sigmoid／Tanh × MSE／CE × SGD〈plain・momentum・nesterov〉、1 層のみ・batch 1・端数形状・末尾活性化の有無と種別の切替列）。
  - **CUDA（RTX 3060・sm_86・x86_64・NVRTC 13.0.88 を wheel から一時展開。GB10 は未実測。`cargo test -p fandhe-ai --release --locked --lib train_step_chain_final_activation_tests_4373::cuda -- --ignored --nocapture --test-threads=1`）**: MSE × 末尾 ReLU・Tanh（SGD）と末尾切替列は **bit 不一致 0**（`Cmp::BitExact` で固定）。**Sigmoid（MSE 8〜25／4172・CE 8〜40／4172。最大絶対差 5.96e-8）・CE（末尾 ReLU 10／4172・末尾 Tanh 45〜125／4172・切替列 103／6258。最大絶対差 2.38e-7）・中間 Sigmoid を含む構成は bit 不一致が出た**（#4371 と同じ傾向。Sigmoid は Tape 側がホストの `eval::sigmoid`、CE は #4364 の実測と同じ）。bit 不一致の構成は REQ-2 統一複合判定（`composite_close_f32`）で**全構成・全 step で合格**した。判定式・tolerance・baseline は変えておらず、判定を外れた構成はないため所有者へ戻す対象はない。
  - **Adam・AdamW**: facade の数値比較は、`train_step_chain_final_activation_tests_4373` が SGD、`train_step_chain_adam_tests_4368` の `cpu_adam_chain_with_final_activation_matches_tape_path_bit_exact` が CPU・MSE の末尾 ReLU／Sigmoid／Tanh × Adam／AdamW（同一デバイスの Tape 参照と loss・全パラメータが bit 一致。内部入口 `train_step_device_chain_with_optimizer` を参照してよい facade ファイルは `api_surface` の承認形で #4368 の数値テストに固定されているため、Adam 系の比較はこのファイルに置く）。末尾活性化 × optimizer 選択入口（SGD・Adam）の経路は autodiff の mock テストでも検査し、末尾の段の `Unsupported` が変換されず poison もしないことと Adam 状態が進まないことを確認した。CE × 末尾活性化 × Adam 系は CPU で `cpu_ce_adam_chain_with_final_activation_matches_tape_path`（末尾 ReLU・Sigmoid・Tanh × Adam・AdamW。24-16-5・batch 8・3 step）が同一デバイスの Tape 参照と比べる。判定は `Judge::LossGrad`（全 step の loss と勾配が REQ-2 統一複合判定に収まること。§13 追加の決定 11）で、bit 一致は合否に使わない。**未確認**: Adam 系 × 末尾活性化の GPU（CUDA・Metal・ROCm）実機比較。
  - **Metal**: 末尾 ReLU は Metal に ReLU 部品があるため Tape 参照との比較テスト（`#[ignore]`）を置いたが**未実測**。末尾 Sigmoid／Tanh は活性化部品が未実装のため、書き込み前の `Unsupported` とパラメータ不変だけを検査する `#[ignore]` テストで、これも**未実測**（Mac mini への申し送り）。GB10・ROCm も未実測。
- **PR #4445 の持ち越し P2 6 件（#4367 の判定変更と同じ変更で処理）**: Metal SGD × CE テスト（`train_step_chain_ce_metal_tests_4365.rs`）は、集計を全構成ぶん出力してから失敗させ、非有限の集計規則を `Req2Tally` と共有し、
  モデル・クラス index の生成を CPU／CUDA の CE テストと共有し、定常状態の「チェーン区間 wait 0・loss 読み出しまでで 1」を検査し（`metal_ce_chain_step_issues_exactly_one_wait`。Metal 実機で合格）、実行コマンドのフィルターを `train_step_chain_ce_metal_tests_4365` に絞った。
  `cross_entropy_source_evidence.rs` は `//` 行コメントだけを除いた対象カーネル本体で縮約文・NaN 書き込み（復号失敗時の `return` より前）・status 書き込みを検査する。
  このテストは字句レベルの証跡で、検出しない形（ブロックコメント内の文・波括弧なしの条件文で包んだ書き込み・`*= scale` の `if (j == t)` 内への移動など）は同ファイル冒頭の doc に列挙した。数値と失敗通知の正は実機の `#[ignore]` テストだが、実機テストが確かめる入力は限られる（不正 target の行別の NaN 検査は `t[2]` だけで、先頭行の書き込みを条件文で囲んで落とした形などは実機テストでも検出しない）。
- **範囲外・申し送り**: 終了時の待ち ≤ 1（#4376）、fit 全体の実機回数の記録（#4394・#4395）、`fit_on` の結線（#4375〜#4377）、ROCm（#3159）、
  CPU／CUDA の CE テスト（`train_step_chain_ce_tests_4363.rs`）の集計型の `Req2Tally` への共通化は別件。

### #4375 の実装結果（公開入口と静的事前検査。規範ではない）

公開形（§4）・既存入口との等価規定・エラー表は変えていない。`fit_on`／`fit_on_with_callbacks` を `compat/training.rs` に追加した。
**学習ループ本体は未実装**で、E1 を通る構成も暫定の `Unsupported`（理由に「#4376」を含む）を返す。CPU の `fit` へは委譲しない。

- **構造**: 既存 6 入口は `fit_with_callbacks_named_to`（`FitPath::Host`）経由のまま、共有本体 `fit_with_callbacks_named_path_to` に経路引数を足した。
  `FitPath::Device` のときだけ、(2.3) の metrics 前提検査の直後・`EarlyStopping` のリセットの前に E1 を差し込む。
  検証群を 1 つの関数で共有するため、既存の検査が E1 より先に同じ型・同じ本文を返す順序が構造で保たれる。
  E1 の層・eval 経路・`MemoryOps` の判定は `compat/sequential/fit_on_precheck.rs`、損失・optimizer・組合せの判定は `training.rs` の `fit_on_precheck`。
- **E1 の順序**: デバイス → 能力（`MemoryOps`）→ モデル → 損失 → optimizer → 組合せ → eval 経路。デバイスは `resolve_ops` の `Err(e)` を `AutodiffError::Backend(e)` に包む（`tape_for` と同じ値）。
- **拒否一覧**（すべて `AutodiffError::Backend(BackendError::Unsupported(_))`。新しい型・variant なし）:
  - 層: 段階 1 の表（`Linear` と ReLU・Sigmoid・Tanh・GELU）以外すべて。`LayerSpec` を網羅 match で分類する許可リスト方式で、`as_gelu()` と照合するため `gelu_tanh` は GELU に写らない。
    p = 0 の Dropout・Dropout2d・AlphaDropout は恒等写像として列から外して通し、p > 0 は拒否。先頭の活性化・連続する活性化・空モデル（Dropout p = 0 だけを含む）も拒否。活性化のない中間 Linear と最終出力幅 0 は下の「常駐チェーンの静的検証」で拒否する。再パラメータ化した Linear・パラメータなしの `add_module` も拒否。
  - 常駐チェーンの静的検証（PR #4469 の Codex P1 で追加）: チェーンの `plan_train_chain` がデータを見ずにモデル構造だけで `Unsupported` にする条件を、同じ関数
    （`autodiff` の `check_chain_layer_activation`〈活性化の位置規則。末尾以外は活性化必須で Relu・Sigmoid・Tanh・Gelu のみ、末尾は `None` または同じ 4 種〉・`check_chain_output_width`〈最終出力幅 0〉。
    E1 は両者をまとめた `check_chain_static_layout` を `FitOnLayerPlan::check_chain_static` から呼ぶ）で判定する。`Linear → Linear`（末尾以外に活性化がない）と最終出力幅 0 の `add_linear(n, 0, seed)` が該当する。
    述語を 1 か所に保ち、E1 とチェーンが食い違わないことを `chain_static_check_agrees_with_resident_chain_validation` が実物で突き合わせる。
    チェーンのその他の拒否は E1 の対象外: 隣接層の幅の不一致・入力列数・y の形状は `Unsupported` ではなく既存と同種の形状エラー（ホストの学習も同じ種類のエラーを返す）で、§4 が E1 での前倒しを禁じている。
    `m == 0` はデータ依存、store の履歴（optimizer の途中切替・poison）は実行時の状態、重み共有・スロットの網羅は `Sequential` から作れない構成（凍結は `Sequential` の公開 API に無い）である。
  - 損失: `Mse`・`CrossEntropy` 以外 7 種。optimizer: `Sgd`・`Adam`・`AdamW` 以外 8 種（L-BFGS を含む）。加えて **`momentum != 0` の SGD**（nesterov を含む）は、更新のたびに速度バッファが変わるが常駐 store にはそれをホストの SGD へ書き戻す経路がない（`export_adam_state` は Adam 系だけ。§4）ため、書き戻しが入るまで拒否する。述語はチェーンの更新段と共有（`chain_sgd_uses_velocity`）。
  - 組合せ: AMP・param groups・`accumulate_steps > 1`・`Callback::Ema`／`Callback::Swa`・実効的な `validation_split`（`±0.0` は通す。#4420 で解除）。`Lambda` callback と `drop_last` は拒否しない。
  - eval 経路: 検証データを渡したとき、`FitOnLayerPlan::eval_chain_is_buildable`（p = 0 の Dropout 系を除いた列が空でなく、Linear と直後の ReLU だけ）を満たさなければ拒否する。`build_device_chain_steps` とは恒等層の扱いが異なる（§17 項目 4）。
    単体テスト `eval_layout_static_check_matches_production_plan_and_builder` の比較範囲: 恒等層（p = 0 の Dropout 系）を含まない構成では、本番判定（`eval_chain_is_buildable`）を `#[cfg(test)]` の `predict_chain_layout_is_buildable` および CPU store の leaves による `build_device_chain_steps(..).is_some()` と突き合わせる。恒等層を含む構成では、ビルダーが元の層列を見て拒否するため本番判定を段階 1 の期待値（固定値）とだけ比較する。
  - デバイス能力: 静的な対応可否（`device_fit_caps`。ROCm は `MemoryOps` 未実装、Metal・ROCm は常駐チェーンの Sigmoid・Tanh・Gelu フック未実装）を store 生成前に判定し `Unsupported`（層と活性化を示す）で拒否する。対応デバイスで `memory_ops()` が `None`（初期化失敗）の場合は `DeviceUnavailable` を返し、未実装と区別する。#4377 が eval チェーンを広げるときは `eval_chain_is_buildable` も一緒に広げる。
- **エラーの優先順位の解釈**: 「既存の検査が先」は、E1 より前にある引数・組合せの検証群（未 compile・`epochs == 0`・`add_module`・`batch_first=false` の MHA・`accumulate_steps == 0`・Ema の重複・validation と split の併用・metrics の前提・RmsProp 等と LrSchedule）に適用した。
  `batch_size == 0`・x と y の行数不一致・検証データの形状は既存では `run_fit` の中（E1 より後）にあり、§4 E1 は前倒しを禁じている。
  そのため **未対応モデルかつ `batch_size == 0` は E1 の `Unsupported` が返る**（テストで固定）。E1 を通る構成では既存と同じ `InvalidArgument` になる。
- **空モデルの事実（実測）**: 空の `Sequential` は `compile` も既存 `fit` の検証群も拒否しない。x と y が同形状なら重みのない MSE として既存 `fit` は `Ok`（`History::loss` が epoch 数ぶん）で完了する。
  `fit_on` は E1 で `Unsupported`（「空モデル」）。
- **#4376 への申し送り**: 暫定本体（`run_fit_on`）を学習ループへ置き換え、`FitOnLayerPlan`（Linear ごとの層添字・bias の有無・出力幅・活性化）から `ChainStep` を組む。
  非テストコードから #4368 の `api_surface` ガードが名前で固定する内部入口（`train_step_device_chain_with_optimizer` など）を参照するときは、そのガードの許可ファイルを更新する。E1 が参照する `check_chain_static_layout`・`chain_sgd_uses_velocity`（`resident_train_chain` の読み取り専用の述語）はガードの対象名に含まれず、`fit_on_precheck.rs`・`training.rs` から参照している。
  E1 より後の既存エラーの再現（検証データの形状・CE のクラス範囲・損失と `T` の不整合）は #4376・#4377 が既存と同じ位置で返す。
  **Dropout2d は p = 0 でも rank 4 でない入力を拒否する**。ホストの `dropout2d_forward`（`crates/autodiff/src/nn/dropout.rs`）は rank 検査を `!training || p == 0.0` の恒等写像の分岐より前に置き、
  `AutodiffError::Shape(ShapeError::RankMismatch { .. })` を返す（`InvalidArgument` ではない。既存の `fit` はこのエラーをそのまま伝播する）。
  E1 は p = 0 を恒等写像として通すため、#4376 は §4 のエラー等価契約に従い、恒等写像として扱う前に同じ rank 検査を再現して同じ variant を返すか、拒否に戻すかを決める。
  SGD の momentum 状態をホストへ書き戻す口は現状ない（`export_adam_state` だけ）ため、E1 は `momentum != 0` の SGD を拒否している。書き戻す口を #4376 以降が足すときに、この拒否を外すかを決める（§17 項目 7）。
- **テスト**: 層判定・eval 判定・能力判定の単体テスト（`sequential/fit_on_precheck_tests_4375.rs`）、公開入口の拒否・位置の証明・既存エラー優先（`training/fit_on_tests_4375.rs`）、
  `tests/api_surface.rs` の正ガード（`facade_fit_on_*`）。実機テストは追加していない（GPU との比較は #4378）。tolerance・baseline・依存・`unsafe` は変えていない。

### #4376 の実装結果（GPU の fit の epoch ループ。規範ではない）

実装は `crates/facade/src/compat/training/fit_on_loop.rs`（本体）・`fit_on_loop_tests_4376.rs`（テスト）。内部入口は `optim::resident_train_chain` の `sync_params_and_optimizer_state_to_host`（新設・非公開面）と既存の `train_step_device_chain_with_optimizer` 等。

- **処理順**: #4375 の暫定位置を撤去し、Host と同じ順へ戻した。E1 の拒否は `begin_fit`・`EarlyStopping` のリセットより前（副作用なし）。
- **epoch ループ**: `DataLoader`（2 成分）を `run_fit` と同じ `FitConfig`（`shuffle`・`drop_last`・`batch_size`）で使い、`manual_seed` のグローバル RNG の消費順は同じ。学習 1 step は「ホスト forward と同じ形状検査（`gemm_out_shape`・Dropout2d の rank 4 要求。Dropout2d〈p = 0〉はホストと同じ `Shape(RankMismatch)` を最初のバッチで返す）→ 損失と `T` の整合 → y の upload（CE は範囲検証 → E5 → H2D）→ x の upload → 事前検証 → チェーン → loss の読み出し」。書き込み前の `Unsupported` はそのまま返し、Tape 経路・CPU へ落とさない。
- **学習率**: epoch 開始時の値をその epoch のすべての更新へ渡す（`History.lr` と同じ値）。終了時に optimizer に残るのは最終 epoch の値。`Err` の全経路で呼び出し前の値へ戻す。
- **E2**: ホストのモデル・optimizer は終了時の書き戻しまで変更しない。書き戻しが部分的に失敗したときは控えた重み・optimizer 状態へ戻して `Err` にする。callback の副作用（ログ・Lambda）は巻き戻さない。
- **E4・待ち ≤ 1**: `MemoryOps::download_many`（新設。契約は「全バッファの読み出しを発行して 1 回だけ待つ」。既定実装は `download` の逐次呼び出しで後方互換。`PoolingMemory` は委譲）で、パラメータと Adam 系の `m`・`v` を 1 回の同期で取り出す（`sync_params_and_optimizer_state_to_host`。`export_adam_state` と同じキー・値、poison と失敗トークンの再検査つき）。字義上の §17 項目 5 の `Tape::sync_device_param_store_to_host` ではなくこの関数を使うのは §12 の待ち ≤ 1 のため（上限の定め直しはしていない）。**CPU は既定実装のまま**（同期点は `download` の個数分）。**CUDA・Metal は「全バッファの読み出しを発行して 1 回だけ待つ」実装を持つ**（CUDA は読み出し発行後の失敗でも完了同期を通すまで宛先を解放せず、同期自体が失敗したときは宛先をリークして生存を保証する。空入力はドライバ境界へ入らず空で返す。Metal は同期を 1 回にまとめ、各読み出しは同期なしの内部関数で行う）。実機の回数の計測は #4394・#4395 で行い、**本 issue では未実測**（CUDA の待ち 1 は `download_many_sync_diag_tests_4376` の実機テストで検証する）。計数テスト（CPU）は `download_many` を「D2H = バッファ数・待ち 1」と数える。
- **検証（val_loss・metrics）**: 実行時の検証に Tape を使わない（§9）。**metrics と検証データがあり最終 Linear の幅が `ARGMAX_ROWS_MAX_CLASSES` を超えるときは、E1（`fit_on_precheck` の 8 番目の検査）がログ初期化・store 作成の前に `Unsupported` で拒否する**（PR #4470 レビュー指摘）。読み戻しは取得個数・loss の形状 `[]`・クラスの形状 `[m]` を検査する。forward と損失（mean）はデバイス上で行い（内部入口 `evaluate_device_chain_loss`。`predict_device_chain_resident` と同じチェーン本体の末尾に、学習 step と同じ `mse_loss_device_tracked`／`cross_entropy_loss_device_tracked` を足す。y は学習と同じ `fit_on_prepare_targets`〈MSE は shape 一致 → upload、CE は範囲検証 → E5 → H2D〉）、loss スカラーを `download_many` で読む。metrics がないときの検証 1 バッチは **H2D 2（x・y）・D2H 1（loss スカラーのみ）・待ち 1**。metrics があるときは、予測クラスを**デバイス上の行 argmax**（`BackendOps::argmax_rows_device_tracked`〈新設。既定は `Unsupported`。CPU・CUDA・Metal が実装〉。`[N, C]` の logits から `[N]` を求め、タイは最初の添字・NaN は無視・全 NaN の行は 0 で、`BackendOps::argmax(dim = Some(1))` と同じ契約）で求め、loss スカラー（`[]`）と予測クラス（`[N]`）を同じ `download_many`（待ち 1）で取る。logits `[N, C]` 全体はホストへ転送せず、ホストの Tape も使わないので、転送量は C に比例しない（PR #4470 レビュー指摘。旧記述の「logits を取りホストの `Var::argmax`」は撤回）。出力の予測クラスは `f32` で表すため、`C <= 2^24`（`ARGMAX_ROWS_MAX_CLASSES`）でなければ書き込み前に型付きエラーで拒否し、ホストへ戻すときも有限・整数・範囲内を検査して `i32` にする（丸めた値を黙って受け入れない）。§12 の分類方式は **(a2)（loss と予測クラスの別取得。m = 2。D2H 2・待ち 1）**。混同行列のカウントは `u64` のままホストが持つため f32 の `download` にクラス添字・カウントを載せず、2^24+1 以上でも丸めは起きない（クラス添字は検証バッチごとの `[N]` だけを転送する）。CrossEntropy の目標ハンドルは forward の発行前に学習側の事前検証と同じ検査（検証済みハンドルか・クラス数が最終層の幅に一致するか・形状 `[N]`）に通す。Metal の `argmax_rows_device_tracked`（`shaders/argmax_rows.metal`）は Linux では `cargo check --target aarch64-apple-darwin` までで、MSL のコンパイルと実行は **Mac 実機で未検証**（Mac mini で測る）。検証のエラー順・損失由来のエラー本文は `run_evaluate_with_metrics` と同じ（学習 step と同じ事前検査を通す）。常駐パラメータの葉は全 epoch・学習と検証で共用する。
- **終了時の `download_many` の実装（PR #4470 レビュー反映）**: CUDA は全バッファ（`Device`・`Managed` 配置とも）を pinned staging（`readback_staging_pool`）へ `memcpy_dtoh` で発行し、`stream.synchronize()` を 1 回だけ待ってから copy-out する。copy-out は `stream.synchronize()` の成功後に `HostStaging::as_slice`（`PinnedHostSlice::as_slice`。`Result` を返し panic しない）で複製する。この時点で staging の event（直前の `memcpy_dtoh` の記録）は完了済みなので `event.synchronize()` は待ちを生まず、ホストが実際に待つのは `stream.synchronize()` の 1 回だけである。**ストリームへの `wait`・event の再記録はしない**（初版は cudarc の `HostSlice::stream_synced_slice` で読んでいたが、(1) 0.19.8 では `stream.wait`・`event.record` の失敗を `record_err` で握りつぶして `CudaError` にならず、(2) 返却時に event が未完了のまま残るため、`ReadbackStagingPool` が同サイズ（パラメータ・Adam の `m`・`v`）の別 staging を置換して `PinnedHostSlice::drop` の `event.synchronize()` が走ると待ち上限を超えうる、ためレビュー指摘で撤回した）。**`unsafe` は新規に追加していない**（pinned 確保の既存 1 箇所のみ。copy-out の `unsafe` は削除）。したがって copy-out 経路に security-auditor の監査対象となる新規 `unsafe` はない。DMA 完了とステージング再利用の不変条件は次のとおり: (i) staging の宛先へ発行した `memcpy_dtoh` はすべて `stream.synchronize()` の成功より前に発行済みで、同期が失敗したときは宛先を解放せずリークする、(ii) 複製は同期成功後にだけ行い、複製後に pool へ返却する（次回の再利用は `as_mut_slice` の event 待ちか D2H 上書きで直列化される）、(iii) 返却が同サイズの既存 staging を置換・破棄しても、その event は完了済みで drop の同期は待たない。診断テスト `download_many_sync_diag_tests_4376`（`#[ignore]`・実機）は `stream_syncs == 1`、`event_syncs` は完了済み event の照会でバッファ数以下、同サイズ 3 バッファの繰り返しでも各回 `stream_syncs == 1` を検査する。ストリーム同期の回数で上限を検査する（pageable な宛先への D2H がドライバ内でホスト待ちを起こすことと、managed の `UnifiedSlice::as_slice` がバッファごとに `event.synchronize()` を呼ぶことを避けるため）。Metal は `MetalContext::synchronize_coalesced`（待ちを最後のコマンドバッファ 1 個へ集約。先行分は `status()` が完了系のときだけ待たず、未完了なら従来どおり待つ。完了とエラー伝播は `synchronize` と同じ）を使い、256 ディスパッチの自動 flush で複数のコマンドバッファに分かれても `waitUntilCompleted` の呼び出しを 1 回にする。既存の `synchronize` の挙動・待ち回数は不変。Metal の変更は Linux では検証できず、実機〈Mac mini〉での `diag_wait_until_completed` による確認が **未検証**（#4394・#4395 で測る）。
- **callbacks**: `LrSchedule`・`CsvLogger`・`JsonLogger`・`Lambda`・`restore_best_weights = false` の `EarlyStopping`（停止と `stopped_epoch`）を `run_fit` と同じ順・同じ回数で処理する。`ModelCheckpoint` と `restore_best_weights = true` の `EarlyStopping` は、常駐 store からのスナップショット（#4377）が入るまで E1 で `Unsupported` にする（ホストの `state_dict()` から取ると学習前の古い重みを保存するため。副作用なし・新しい variant なし）。#4377 が解除するときは、ベスト重みの適用を正常終了時の書き戻しの後に行うこと。
- **SGD**: `momentum = 0` はホストの `Sgd` に持ち越す状態がなく、書き戻すのは重みと学習率だけ。`momentum != 0` は E1 の拒否を維持（速度バッファを書き戻す口がない）。
- **テスト**: (a) CPU の `fit` との REQ-2 統一複合判定（MSE × SGD／Adam、CE × AdamW・shuffle・drop_last・検証・metrics。両経路が実際に処理した学習バッチ列〈x の bit 列〉の一致を確かめてから比較し、分類 metrics は各 epoch の実際の検証 logits〈device は覗き穴つき計数バックエンド、host は同シードで k epoch 学習し直した `predict`〉が統一複合判定に合格し参照側（CPU 側）の首位の許容区間が分離している前提を assert したうえで離散結果の一致を要求）、(b) 計数つき CPU（E = 2・B_t = 3・B_v = 2・P = 4）で H2D = 1 + 2·B_t·E + 2·B_v·E、D2H = B_t·E + m·B_v·E + 終了時（SGD 1・Adam 系 3。m は metrics なし 1・あり 2。検証の取得は loss スカラー `[]` と予測クラス `[N]` だけで、クラス数 C を変えても取得テンソルの形状が変わらないことを形状で検査）、待ち = (B_t + B_v)·E + 1 が §12 の上限式以下（学習 1 step は H2D 2・D2H 1・待ち 1。同一 epoch 内の全区間で 3 つを一緒に検査）、(b2) 検証 3 バッチを集計した metrics の値〈accuracy・混同行列〉を、首位と次点の差を確かめたデータで検査、(c) `Err`〈Lambda・範囲外クラス添字・終了時の `download_many` 失敗〉で重み・Adam 状態・学習率が残る、(d) 学習率が epoch 開始時の値で渡る、(e) `EarlyStopping` は正の `min_delta` と f32 比較式の角点評価〈許容区間の端点 2×2 = 4 点〉が CPU 側の実値の結果と全点で揃うことを assert したうえで停止 epoch の一致を要求。計数用の注入点は `cfg(test)` のスレッドローカル（公開面なし）。tolerance・baseline・依存・公開面は変えていない（`tests/api_surface.rs` の #4368 ガードは本番参照ファイルとテストを承認済みの 3 件に更新し、新しい内部入口名を追加した）。

### #4377 の実装結果（callbacks・スナップショット・検証の評価経路。規範ではない）

実装は `fit_on_loop.rs`（`snapshot_state_dict`・callback の腕・終了時の復元）・`callbacks.rs`（`try_observe`）・`fit_on_callbacks_tests_4377.rs`（テスト）。新しい公開 API・variant・依存・`unsafe` は足していない（`evaluate`・`predict` の GPU 版は `fit_on` 系の検証・metrics の内部経路で、`evaluate_on`・`predict_on` 等は作らない）。

- **スナップショット方式**: 内部入口 `optim::resident_train_chain::snapshot_params_to_host`（新設・非公開面。facade は再エクスポートしない）が、常駐 store の**連結 params バッファ 1 本**の `download_many` で取り出す（D2H 1・待ち 1。P ≥ 1 なので §12 の ≤ c_e·P・≤ c_e を満たす）。取得後に poison と失敗トークンを再検査する（A08）。`sync_params_and_optimizer_state_to_host` は Adam 系で 3 本取得するため流用しない。`DeviceParamStore::sync_to_host` は失敗トークンを再検査しないため使わない。キーはホストの `named_parameters()` と zip し、件数・形状の不一致は内部契約違反として `InvalidArgument`。同じ epoch で重みを要する callback が複数あっても、最初に要した callback が 1 回だけ取得して後続と共有する（ホスト側の複製のみで D2H は増えない。取得の失敗は `Err` で即伝播し、失敗結果は共有しない。epoch ごとの取得は高々 1 回で、取得が起きる epoch の数が c_e になる。失敗した試行も数える）。
- **確定の順序**: `EarlyStopping::try_observe`・`ModelCheckpoint::try_observe`（`pub(super)`。既存の `observe` はこれへ委譲し、ホストの挙動は不変）は「取得条件の判定（`save_best_only` を含む）→ 取得 → 保存 → 確定」の順で、取得・保存の失敗では最良値・スナップショットを確定しない。`ModelCheckpoint` の `epoch_count` は失敗でも進める（既存の保存失敗と同じ）。保存失敗の本文はホストと同じ。
- **restore の位置**: `restore_best_weights = true` の復元は、正常終了時の書き戻しの後に `load_state_dict` で行う（ホストと同じくスライス順・後勝ち）。`Err` で終わる経路では適用しない（E2）。復元の失敗は控えた重み・optimizer 状態へ戻して `Err`。optimizer の状態と学習率は最終 epoch のまま。
- **E1**: ModelCheckpoint と restore 付き EarlyStopping の拒否を外した。`Ema`・`Swa`・AMP・param groups・`accumulate_steps > 1`・`validation_split` の拒否は維持。eval の許可集合を `None`・`Relu`・`Sigmoid`・`Tanh`・`Gelu` へ広げた（デバイスごとの可否は 3) の層検査が先に判定。Metal・ROCm は従来どおり Sigmoid・Tanh・GELU を拒否するため、広げた eval は CPU・CUDA だけで有効。
- **eval チェーンの活性化**: `predict_device_chain_core` の `Loss` 末尾（`evaluate_device_chain_loss` 専用）に限り、Sigmoid・Tanh・GELU の層を学習チェーンと同じ 2 段（`linear_forward_device_tracked(.., None)` → `activation_forward_device_tracked`）にした。公開の `predict_device_chain*`（Logits 末尾）は従来どおり `Unsupported` で挙動不変。該当層があるときは scratch 再利用・消費済み出力の早期解放を使わず、前活性値と中間出力を最終の download と失敗トークンの再検査まで保持する。
- **未検証**: CUDA 実機での eval 2 段経路（`activation_forward_device_tracked`）は未検証（CI は CPU で代替。実機 parity は #4378・#4392）。Metal は E1 で拒否するため対象外。
- **テスト**: (T1) 保存重み（メモリ内・ファイル）が学習後の重みと bit 一致し `load_state_dict` で復元できる（`predict` も一致）、(T2) restore 後の重みが最良 epoch と一致し optimizer 状態・学習率は最終 epoch のまま、(T3) CPU の `fit` と best_epoch・stopped_epoch・保存重み・学習率列が一致（改善判定が閾値近傍にない前提を assert。ModelCheckpoint の 2 回続けた呼び出しを含む）、(T4) 取得・保存の失敗で `Err`・最良値の非確定・E2・失敗した試行の計数、(T5) D2H・待ちの等式と §12 の上限（1 回の取得は `[total_numel]` 1 本・待ち 1。重みを要さない callback は転送 0）、(T7) Sigmoid・Tanh・GELU を含む検証が CPU の `fit` と REQ-2 判定で一致。tolerance・baseline は変えていない。

### #4420 の実装結果（`validation_split` の解除。規範ではない）

実装は `training.rs`（`fit_on_precheck` の `has_split` 引数と 6) の拒否分岐を削除）・`fit_on_validation_split_tests_4420.rs`・`tests/compat_sequential_fit_on_validation_split.rs`。新しい公開 API・variant・依存・`unsafe` は足していない。tolerance・判定式・baseline は不変。

- **仕組み**: 分割はホスト側の (1.9)（`resolve_validation_split` → `split_for_validation`。`narrow` の zero-copy view）が DataLoader 構築より前に済ませる。E1 へ渡る `has_validation` は分割後の検証データの有無なので、7)（eval 経路の構築可否）・8)（分類 metrics のクラス幅）は分割による検証データにも明示の validation と同じく適用される。不正な split（非有限・負・1 以上・片側 0 件・明示 validation との併用・x と y の行数不一致）は E1 より前に既存の `InvalidArgument`（§6 の優先順位）。
- **テスト**: (T1) 手で切った明示 validation と `loss`・`val_loss`・`lr`・最終パラメータが bit 一致（MSE × SGD、CE × Adam。offset のある view を固定）、(T2) CPU の `fit` と REQ-2 統一複合判定で一致（shuffle・drop_last の組合せ）、(T3) `EarlyStopping(ValLoss)` を `validation: None` ＋ split で受理し stopped_epoch が CPU と一致、(T4) 不正な split で `InvalidArgument`・重み不変（未対応モデルとの併用でも既存エラーが先）、(T5) 転送・待ちの回数が明示 validation と等しく #4376 の H2D 等式を満たす。公開 API の CPU 正のテストは CI、CUDA・Metal 実機の CPU `fit` 比較は `#[ignore]`。
- **未検証**: CUDA・Metal 実機の parity は未実測（#4392 へ申し送り）。

### #4378 の実装結果（規範ではない）

- **場所**: `crates/facade/src/compat/training/fit_on_parity_tests_4378.rs`。同一デバイスの Tape 参照（§10 (ii)(a)）と CPU の `fit`（REQ-2）の 2 通りで比べる。量ごとに `FIT_ON_PARITY case=.. device=.. quantity=.. judge=.. verdict=..` の 1 行を出力する（実機実測 #4392・#4394・#4395 の集計用。`undetermined` は pass として扱わない）。
- **Tape 参照**: 公開の Tape API（`init_device_param_store`・`forward_resident`・損失・`backward_device_param_store`・`step_device_param_store*`）だけで組み、テスト内に閉じる（実行時の経路にはしない）。各 epoch 開始時の学習率をその epoch の全 step へ渡す。バッチ列は両経路で bit 列を突き合わせ、ずれたら最大 16 回撮り直す（CPU の `fit` との比較も同じ）。
- **検証の参照**: 学習 store は読み取り専用のまま、epoch 末に D2H で重みを取り、評価用モデル・別 store で `forward_resident` → 損失を求める（`forward_from_flat_leaves` は private、`predict_resident` はデバイスチェーンを優先して独立した参照にならないため）。
- **構成**: MSE×SGD／Adam、CE×SGD／AdamW／Adam、ReLU・Tanh・Sigmoid・GELU、端数バッチ・shuffle・`drop_last`・`val_loss`・Accuracy・`StepLr`・`ModelCheckpoint`（メモリ内とファイル）。形状は小さくし（入力 4・隠れ 6・学習 11 行・バッチ 4）、Tensor Core・split-K の対象外に置く。baseline 方式は使わない。
- **判定**: CPU は全量 bit 一致（実測で全構成 `bit_mismatch=0`）。GPU は `Judge::Bits`（bit 一致）を既定にする。テスト内の `REQ2_MEASURED` は（機材キー, 構成名）の組で、この `fit_on` の構成で bit 不一致が実測で記録された組だけを載せ、載せた組だけ同一デバイスの Tape 参照と REQ-2 で全量を比べる（同じ NaN・無限大は合格にしない。別デバイスの実測を流用しない）。機材キーは CUDA では GPU のモデル名と compute capability の両方を含む（`"cuda:NVIDIA GeForce RTX 3060:sm_86"`。`CudaDevice::name`・`compute_capability`。同じ sm_86 の別 GPU〈RTX 3070 等〉へ流用しない。PR #4473 レビュー）。現在の登録は下の「RTX 3060 の実測」と「GB10・Mac mini の実測（2026-11-28）」に記録した実測済みの組だけ（RTX 3060 の d・h・e2、GB10 の d・h・e2、Apple M4 の d・h）で、CE × Adam／AdamW（c・e3）は機材によらず `Judge::LossGrad`（登録なし。下の「決定 11 の適用」）、未実測の機材や名前を取れない機材は `Bits` のままである。Metal の機材キーも `"metal:<MTLDevice.name>"`（`"metal:Apple M4"`）の機材単位で、M4 Max 等の未実測機には効かない（#4364・#4365・#4371・#4372 の実測は別形状のもので、§10 に従い今回の構成で bit 不一致を記録してから載せた）。CE × Adam／AdamW（c・e3）は `REQ2_MEASURED` へ登録しない（下の「決定 11 の適用」）。同一デバイス比較は epoch 加重平均に加え step ごとの loss も比べる。離散結果は §10 (iii) の前提つき: 保存 epoch（`ModelCheckpoint`）・停止 epoch は監視値の許容区間の全角点で判断が変わらない入力でだけ完全一致を要求し、予測クラスは logits が REQ-2 合格かつ参照側（CPU の `fit` との比較では CPU 側、Tape 参照との比較では Tape 側）の首位クラスの許容区間が他候補と分離した入力、`stopped_epoch` は `EarlyStopping` の判断が f32 の全角点（各監視値を許容区間の両端へ動かした全組合せ）で変わらない入力でだけ完全一致を要求し、成り立たない入力は記録に留める。保存物は参照側の最良 epoch と保存 epoch が分かれても、実際に保存した epoch の参照重みと比べ、キー集合・形状を先に確かめる。実際の `ModelCheckpoint` が各 epoch に保存したかの列（`ModelCheckpoint` の直後の Lambda callback が各 epoch 末にチェックポイントファイルの有無を確かめて退避先へ rename し、epoch ごとの保存を直接記録する。同じバイト列の再保存も検出し、NotFound 以外の読み取りエラーは失敗。退避先は fit 後の読み戻し検証に使う）も、判断が安定した入力（同一デバイスの bit 一致構成・角点評価で安定と確かめた入力）では参照の列と完全一致させる。比較できなかった入力（バッチ列の不一致・保存物の欠落）は失敗で、判定不能は機材（CUDA ドライバ・デバイス）の不在を事前検出で確かめたときだけ（`CudaDevice::device_count` が `DriverUnavailable`〈libcuda を読み込めない〉または `CUDA_ERROR_NO_DEVICE` の `Driver` エラーを返した場合、デバイス 0 件、範囲外 ordinal。それ以外の初期化・列挙の障害は失敗〈panic〉で、型で判別できないものも失敗側に倒す。存在を確かめた後の `tape_for` の初期化失敗は、`CudaDeviceProvider::select` が `CudaUnavailable` へ畳む型でも失敗）。長い学習（観測）は離散結果も合否に使わない。tolerance・判定式・baseline は変えていない。
- **`fit_on(Device::Cpu)` と `fit` の bit 一致**: 保証しない（デバイス常駐 SGD は `f32::mul_add`、bias 勾配の縮約は f64 と f32 で異なる）。CPU 比較は REQ-2 で行う（CPU では実測すべて bit 一致だったが契約にはしない）。
- **持ち越し**: 判定は §10 に統一。停止・保存 epoch が CPU と分かれた入力は保存重みの一致を要求せず記録だけ。短い学習の `val_loss` が REQ-2 不合格なら失敗にする。長い学習（30 epoch）は観測だけ。
- **RTX 3060（sm_86）の実測（#4473 修正時・CUDA 13 の NVRTC）**: 同一デバイスの Tape 参照との比較（3 回続けて同じ不一致数）。bit 一致は a・b・f・g・e1。bit 不一致があったのは次の 5 構成で、**いずれも REQ-2 統一複合判定は全量合格**（このうち `REQ2_MEASURED` へ登録したのは d・h・e2 の 3 構成。c・e3 は決定 11 の `Judge::LossGrad`。下の「決定 11 の適用」）（`req2_fail=0`）。(構成: bit 不一致数 / 比較要素数・最大絶対差) c_ce_adamw_relu_metrics: 5 / 243・1.19e-7、d_ce_sgd_relu_droplast_steplr: 9 / 240・1.19e-7、h_ce_sgd_relu_restore_best: 13 / 243・1.19e-7、e2_mse_sgd_sigmoid: 18 / 195・2.98e-8、e3_ce_adam_gelu: 12 / 240・1.19e-7（量ごとの合計。最大絶対差は loss・step_loss が最大）。d・h・e2 の 3 構成を（`cuda:NVIDIA GeForce RTX 3060:sm_86`, 構成名）で `REQ2_MEASURED` に登録した（機材キーは GPU のモデル名と compute capability の両方を含む。同じ sm_86 の別モデルや別名の RTX 3060 派生には適用しない）。CPU の `fit` との短い学習・長い学習も実行し、短い学習は全構成合格・長い学習は観測のみ。保存 epoch の列は CPU の `fit` と一致。GB10・Metal はこの時点で未実測だった（2026-11-28 に実測・登録。下の項目）。機材のないホストでは `verdict=undetermined reason=device-unavailable` を出して戻る。`Device::Metal` は macOS 限定の variant のため Metal のテストは `cfg(target_os = "macos")`。

- **GB10・Mac mini の実測と登録（2026-11-28・#4394・#4395。main `489ee911a`）**: 判定式・tolerance・baseline・`composite_close_f32` は変えていない。`--ignored --test-threads=1` で実行した（コード・判定は変えずに実測）。
  - **RTX 3060**（sm_86・driver 595.91.07・CUDA 13.0.88）: `fit_on_parity_tests_4378::cuda` の 4 件が全 pass。
  - **GB10**（DGX Spark・sm_121・driver 580.173.02・CUDA 13.0.88）: 4 件中 3 pass・1 fail（`fit_on_matches_same_device_tape_reference`。GB10 が未登録で `Bits` 判定だったため）。bit 不一致があったのは d・h・e2 の 3 構成で、いずれも `req2_fail=0`・最大差 1.19e-7（e2 の val_logits は 2.98e-8）。d: step_loss 2/6・loss 1/3・final_params 2/51。h: val_loss 1/3・step_loss 3/9・val_logits 3/54・final_params 2/51。e2: val_logits 7/36・final_params 3/44・predict 2/12。
  - **Mac mini**（Apple M4・macOS 27.0.1）: `fit_on_parity_tests_4378::metal` の 5 件中 4 pass・1 fail（同上の理由）。bit 不一致があったのは d・h の 2 構成で、いずれも `req2_fail=0`。d: loss 1/3（1.19e-7・相対 1.06e-7）・step_loss 3/6・val_logits 4/54・final_params 3/51（2.98e-8）・predict 2/18。h: step_loss 4/9・val_logits 26/54（最大 4.5e-8・相対 7.3e-7）・final_params 3/51・predict 11/18。a・b・e1〜e3・g は pass（c は `LossGrad` で合格）。
  - **所有者決定（2026-11-28・チャットでの回答「実測した機材の構成を登録」）**: 実測した機材の構成だけを `REQ2_MEASURED` へ登録する。**未実測の機材は `Bits` のまま**。
  - **登録したキー**（実機の `device_key` が返した文字列。`FIT_ON_PARITY` ログの device 欄と同じ）: `cuda:NVIDIA GB10:sm_121`（d・h・e2）・`metal:Apple M4`（d・h）。これに合わせ Metal のキーを `"metal"` から機材単位の `"metal:<name>"` へ変えた（名前は `MetalDeviceProvider::select` の `DeviceInfo::name`〈既存の公開 API・`unsafe` 追加なし〉。取れなければ `"metal:unknown"` でどの登録にも一致しない）。
- **決定 11 の適用（PR #4473 の修正。規範ではない）**: 決定 11 の条件（Mac mini の全構成の実測）は、上の #4367 の節で満たし済み（2026-11-24。12 構成すべて loss・勾配の REQ-2 外れ 0）。「条件が未達なので `Bits` のまま不合格で残す」とした前の記述は誤りで、取り下げた。c_ce_adamw_relu_metrics・e3_ce_adam_gelu の同一デバイス Tape 比較は、機材によらず `Judge::LossGrad`（`REQ2_MEASURED` への登録は不要。CPU は従来どおり全量 `Bits`）で判定する。
  - **合否（全 step の loss と更新に使った勾配。REQ-2 統一複合判定。`composite_close_f32`。非有限・NaN 同士も fail）**: `step_loss`・`loss`・`es_fed_loss`・`step_grad`。**観測（bit 不一致件数・最大の絶対誤差・相対誤差・REQ-2 外れ件数を出力し合否に使わない）**: 更新後のパラメータとそこから導かれる量（`final_params`・`ckpt_state`・`ckpt_file`・`vm_state`・`val_logits`・`val_loss`・`ckpt_fed_val_loss`・`predict`）。離散結果（停止 epoch・保存 epoch・予測クラス・Accuracy・`val_metrics`）は §10 (iii) の前提つき判定のまま（前提が成り立たない入力は記録）。
  - **勾配の取得**: `fit_on` 側は各 step でチェーンの optimizer 段が読んだ勾配ワークスペース（`resident_train_chain::read_train_chain_grads`。`fit_on_loop.rs` の `cfg(test)` スレッドローカル `TRAIN_STEP_GRAD_LOG`。api_surface の承認済みファイル `fit_on_loop.rs` の範囲内）、Tape 参照側は `step_device_param_store_adam`／`_adamw` へ渡す `Gradients` を更新の直前に `param_grads_to_host` で読んだもの（#4368 の `device_adam_ce_suite` と同じ）。Adam の m からの復元はしない。比べる勾配は 2 step 目以降、前 step までのパラメータ差（観測）を含む。step 数の一致・非空・非ゼロを必須にする。
  - **自己テスト（CPU）**: loss・勾配の外れ・NaN・inf で落ち、パラメータだけの外れでは落ちないこと、`LossGrad` が SGD・MSE の構成で panic すること、判定の割り当て（c・e3 のみ `LossGrad`）、CPU で `LossGrad` の経路（勾配の読み出しを含む）が通ることを固定した。
  - **CUDA の範囲**: CUDA の CE × Adam／AdamW の実測は RTX 3060（sm_86）だけで、GB10 は未実測（決定 11 本文の「CUDA」の項と同じ）。
  - **RTX 3060 の c・e3 の実測（#4473 修正時。`LossGrad`。各欄は「bit 不一致/要素数・最大絶対差・最大相対差・REQ-2 外れ」。3 回続けて同じ件数）**:
    - c_ce_adamw_relu_metrics（合否）: step_loss 1/9・1.19e-7・1.07e-7・0、loss 1/3・1.19e-7・1.08e-7・0、step_grad 146/459・2.98e-8・5.69e-5・0。e3_ce_adam_gelu（合否）: step_loss 1/9・1.19e-7・1.02e-7・0、loss 1/3・1.19e-7・1.07e-7・0、step_grad 161/459・2.98e-8・4.24e-6・0。
    - 観測（c）: final_params 1/51・4.66e-10・1.78e-7・0、ckpt_state・ckpt_file 1/51・8.73e-11・4.03e-7・0、val_logits 0/54、val_loss 0/3、predict 0/18。観測（e3）: final_params 3/51・1.49e-8・2.24e-7・0、ckpt_state・ckpt_file 2/51・9.31e-10・1.95e-7・0、val_logits 2/54・2.98e-8・1.13e-7・0、val_loss 0/3、predict 1/18・2.98e-8・2.23e-7・0。
    - 結果: loss・勾配の REQ-2 外れは 0。4 テストすべて合格（d・h・e2 は `Req2`、c・e3 は `LossGrad`、ほかは `Bits`）。
- **実際の検証 logits の比較（PR #4473 レビュー）**: 各 epoch の検証バッチの logits・予測クラスを両経路から取る。CPU の `fit` はテスト専用の `VAL_BATCH_LOG`（`cfg(test)`）、`fit_on` は autodiff の `#[doc(hidden)]` 観測入口 `evaluate_device_chain_loss_observed`（同じ forward の出力を loss・クラスと同じ `download_many` で読む。実行時の fit は呼ばない）で記録する。Sigmoid・Tanh・GELU の検証は `Logits` 末尾の公開 predict では実行できないため、この入口が必要だった。予測クラスは §10 (iii) の前提（logits の REQ-2 合格・参照側の首位クラスの分離）が成り立つバッチでだけ完全一致を要求する。Accuracy は有限値と件数を全 epoch で必須にし、一致はその epoch の全検証バッチで前提が成り立つ epoch だけ要求する（成り立たない epoch は記録のみ。正当な argmax の反転で Accuracy が 1/サンプル数以上変わりうるため）。分類構成は `Monitor::ValMetric(Accuracy)`（Max）を監視する `ModelCheckpoint`（メモリ内）を持ち、その `try_observe` が判定に実際に受け取った値を `cfg(test)` のスレッドローカル記録（`callbacks.rs` の `CALLBACK_OBSERVED`。下の「callback の判断の検証（PR #4473 レビュー第 6 回）」）で取り、CPU の `fit`・Tape 参照と比べる（有限値は全 epoch で必須、一致は Accuracy と同じく前提が成り立つ epoch だけ）。記録した列が各経路の `History.val_metrics` の Accuracy と bit 一致することも確かめ、渡る値の取り違えを検出する（PR #4473 レビュー。History を読み直す Lambda では判定に渡る値を観測できなかったため置き換えた）。全 epoch で前提が成り立ち監視値が一致する入力では callback の結果（最良 epoch）も完全一致させる。角点評価は許容区間の端点を f32 へ外向きに丸め、epoch ごとの改善判定の列と最終結果の完全一致を要求する。判定不能は学習前の事前検出でデバイスを解決できない場合だけで、検出後のエラーは失敗。保存が必須の構成は保存 epoch・保存物の存在を比較の前に必須にする。
- **callback の判断の検証（PR #4473 レビュー第 6 回。規範ではない）**:
  - **観測フックの一般化**: `callbacks.rs` の `cfg(test)` の `CALLBACK_OBSERVED` は、`EarlyStopping::try_observe`・`ModelCheckpoint::try_observe` の入口で、**すべての `Monitor`** について受け取った値を（種別・`Monitor`・インスタンスのアドレス・値）で記録する（旧 `VAL_METRIC_OBSERVED` は `ValMetric` の `ModelCheckpoint` だけだった）。CPU の `fit` と `fit_on` は同じ `try_observe` を通るため 1 か所で両方を観測でき、同じ種別の複数インスタンス（`ValLoss` と `ValMetric` の `ModelCheckpoint`）はアドレスで区別する。
  - **渡った値の照合と角点評価**: 各 callback（`EarlyStopping(Loss)`・`ModelCheckpoint(ValLoss)`・`ModelCheckpoint(ValMetric)`）が実際に受け取った値の件数（実行した epoch 数）と bit 値を、同じ経路の `History` の列と照合する（`es_fed_*`・`ckpt_fed_*`・`val_metric_monitor_is_history`）。角点評価（`corners_decidable`＝両側の観測値が REQ-2 合格かつ全角点で判断が変わらない）には、`History` ではなくこの観測値を使う。Tape 参照には callback が無いため、その側は参照自身の列（受け取るはずの値）で、観測値と比べる（`es_fed_loss`・`ckpt_fed_val_loss`）。`EarlyStopping` の最良 epoch・`ModelCheckpoint(ValMetric)` が保持した重みも比べる。`restore_best_weights` の期待重みは固定の epoch 0 ではなく参照の判定列から導く。
  - **ゲートの一本化**: 離散判断の比較は `Rec::judged(量, bits, 前提, a, b)` だけを通す。完全一致を要求するのは `bits`（Tape 参照との比較で `Judge::Bits` の構成。bit 一致なら判断も必ず一致する。CPU の全構成を含む）か、§10 (iii) の前提が成り立つときだけで、他は記録に留める。`val_metric_best_epoch`（Accuracy に同値の epoch があるときの厳密 `>` の判断を含む）・`stopped_epoch`・`es_best_epoch`・`ckpt_best_epoch`・`ckpt_save_trace`・`predict_classes` が同じ書き方になった。CPU の `fit` との比較に bit 一致の契約は無いため `bits = false`。
  - **本番と同じ読み戻し構成（P2）**: `VAL_BATCH_LOG` を無効にした実行は logits を足さない `[loss]`・`[loss, classes]` だけを読み戻す分岐を通る。`run_readback_parity` が、同じデバイスの観測あり実行と bit 一致（検証の戻り値・callback の判断・学習結果）、CPU の `fit` と REQ-2（`val_loss`・Accuracy。一致は観測あり実行の logits で前提が成り立つ epoch だけ）で比べる。CPU（CI）と CUDA 実機（`#[ignore]`）に分類構成（c・d・h）と非分類構成を含む。
  - **長い学習の観測**: 構成 a に加え、分類・`ValMetric` の callback を持つ構成 d も観測する（合否には使わない）。
  - **この試験に無い組合せ**: `EarlyStopping` を `ValLoss`・`ValMetric`・Max で使う構成、`ModelCheckpoint` を `Loss` で使う構成、`LrSchedule::plateau` の判断は本テストに無い（#4376・#4377 の CPU 比較が担う）。
- **対象外**: EarlyStopping・`LrSchedule::plateau` の参照側での独立な判断（#4376・#4377 の CPU 比較が担う）。実機での argmax 系の観測は #4392。

### #4387 の実装結果（常駐チェーンの LayerNorm。規範ではない）

- **範囲**: 内部チェーンが LayerNorm ノードを積めるようにした（CPU だけ）。facade の `fit_on` の E1（`fit_on_layer_plan`・`contains_resident_unsupported_layer`）と eval チェーン（`evaluate_device_chain_loss`・`predict_device_chain`）は**変えていない**ため、`fit_on` は LayerNorm を含むモデルを引き続き `Unsupported` で拒否する（`fit_on_precheck_tests_4375` が通る）。E1 の解除は eval チェーンの LayerNorm 対応と一緒に行う別の作業で、担当の issue はまだない（所有者の判断待ち。#4391 の結合テストの前提になる）。
- **ノード抽象**: `ChainStep`（`DeviceParamStore` の公開メソッドの引数型）は変えず、内部入口専用の `ResidentChainNode`（`Linear { weight, bias, act }`・`LayerNorm { weight, bias, eps }`。`#[non_exhaustive]`）を `optim::resident_train_chain` から出した。新しい入口は `train_step_device_chain_nodes_with_loss`（SGD 固定。`DeviceParamStore` の inherent `pub fn` にはしない）。既存入口は `ChainStep` 列を Linear だけのノード列へ写して同じ本体を通る。`api_surface` の `workspace_keeps_resident_train_chain_entry_internal` に新しい名前（宣言は `train_chain.rs` に 1 件・facade は再公開しない）を足した（検査を強める変更だけで、optimizer 側の許可リストは変えていない）。
- **位置規則**: LayerNorm は先頭・中間・末尾に置け、連続してもよい。直後が LayerNorm の Linear は活性化なし（`None`）を許す（LayerNorm の backward は行優先の dx を返すため、Linear の dW が転置格納の勾配を受けない）。それ以外は #4371〜#4373 の規則のまま（中間は活性化必須・末尾は `None` か同じ述語）。述語は純粋関数 `check_node_activation` で、Linear だけの列では `check_chain_layer_activation` と判定が一致する（テストで固定）。LayerNorm の直後の活性化・rank 3 入力は対象外。
- **部品**: `BackendOps` に `layer_norm_forward_device_tracked`・`_into_tracked`・`layer_norm_backward_device_tracked`・`_into_tracked` を足した（既定は `Unsupported`。ホストや恒等写像へ落とさない）。backward は dγ・dβ を勾配連結バッファの offset へ**上書き**し、行優先の dx を返す。`g` は `RowMajor`・`Transposed` の両方を受ける。CPU の実装は safe Rust だけで、**新しい `unsafe` はない**。
- **数値の核の共有**: CPU の bit 一致は、Tape と同じ核を呼ぶことで構造的に保った。forward は `CpuBackendOps::layer_norm` と同じ `run_layer_norm_f32`、backward は Tape が使う `layer_norm_vjp_rows`（`CpuBackendOps` は `layer_norm_backward` を上書きしない）。そのため `layer_norm_vjp_rows` とその依存（`row_ln_stats`・`warp_reduce_f64`）を、本体を逐語のまま `tensor-core::row_norm_ref` へ純移設した（autodiff 側は `pub(crate) use` で名前を残し、呼び出し元・既存テストは不変）。f64 アキュムレータ契約（`.claude/rules/coding-rust.md`）はその核が満たす。tolerance・baseline・REQ-2 の定数は変えていない。
- **失敗の境界**: forward・末尾 LayerNorm の backward（どちらも最初の勾配書き込みより前）の `Unsupported` はそのまま返り、poison しない（params・velocity・`step_count`・`sgd_used` 不変）。書き込み後の LayerNorm backward の `Unsupported` は入口を問わず `KernelLaunchFailed` へ変換し、store は poison される。LayerNorm を含むチェーンは Graph capture を試さない。バッファの再利用鍵は `(m, 各ノードの出力幅, 各ノードの種別)` で、Linear だけのチェーンでは種別が全て 0（従来の鍵と同値）。
- **実測（CPU。Linux x86_64。`cargo test`）**: 参照経路は、同一デバイス（CPU）上で非推奨の `register_resident_leaves` → Tape の演算（Linear は `matmul` → `add` → 活性化、LayerNorm は `Var::layer_norm`）→ 損失 → `backward_device_param_store` → `step_device_param_store` を組んだ独立経路で、チェーンの部品を一切共有しない（store は `DeviceParamStore::new` を直接呼び、2 つの store に同じ初期パラメータを入れた）。
  - **対照**（LayerNorm なしの MLP。MSE・CE、SGD・momentum）: チェーンの Linear と参照の Linear が **bit 一致**した。
  - **LayerNorm 単体**（MSE。SGD・momentum・nesterov）・**中間**（MSE・CE）・**先頭**・**末尾**・**活性化なし Linear → LayerNorm**・**LayerNorm の連続**・batch 1・hidden が 32 を超える構成（レーンストライドの端数を含む）: step ごとの loss と全パラメータが**すべて bit 一致**した。複合判定（`Cmp::BitOrComposite`）へ切り替えた構成はなく、所有者へ戻す対象はない。判定式・tolerance は変えていない。
  - **感度確認**: チェーン側の `eps` だけを 1e-2 に変えると、同じテストが bit 不一致で落ちる（テストが数値を実際に比べていることの確認。確認後に元へ戻した）。
  - **部品単体**（`crates/backend-cpu/tests/layer_norm_device_parity.rs`）: forward は `CpuBackendOps::layer_norm` と、backward は Tape の LayerNorm 逆伝播（dx・dγ・dβ）と bit 一致（相殺する行・NaN・inf を含む。`RowMajor`・`Transposed`・affine の有無）。`grad` の offset 範囲の外は変わらず、dγ・dβ は加算でなく上書き。検査エラー（rank・eps・長さ・offset の不一致／範囲外／overflow／重なり）では `out`・`grad` が不変。
- **未実装・未実測**: CUDA・Metal・ROCm の LayerNorm 部品は**実装していない**（既定の `Unsupported`。実機 parity は未実測）。既存の LayerNorm カーネルがホストスライス専用の起動経路（`unsafe` の `launch`）しか持たず、デバイス入出力で起動するには新しい `unsafe` の起動ブロックか既存の前提の変更が要るため、§14（新規 `unsafe` は security-auditor の監査と所有者確認へ戻す）に従い本 issue では実装しなかった。着手には監査と所有者の確認が要る。Adam／AdamW × LayerNorm の実デバイス比較は、optimizer 入口を参照してよい facade ファイルの許可リスト（`api_surface`・承認済みの 3 件）の変更が要るため行っていない（ノード版の optimizer 入口もまだない）。

### #4505 の実装結果（常駐チェーンの LayerNorm の CUDA 部品。規範ではない）

- **範囲**: `CudaBackendOps` に `layer_norm_forward_device_tracked`・`_into_tracked`・`layer_norm_backward_device_tracked`・`_into_tracked` を実装した（#4387 の「CUDA は未実装」を解消）。起動は承認済み移設 CU-3・CU-4・CU-5（`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §18）で、新しい `unsafe` はない（crate 全体の前後が同数）。`fit_on` の E1 は変えていない（CUDA の解放は #4510）。
- **検査・順序**: CPU 部品と同じ検査・同じエラー型・同じ順序。最初の勾配書き込み・起動より前にすべて検査し、転置の可否など `Unsupported` になりうる判定も起動前に置く（チェーン側が書き込み後の `Unsupported` を poison へ変換するため）。
- **参考実行（RTX 3060・sm_86・x86_64。NVRTC 13 は wheel から一時展開。GB10・ROCm・Metal は未実測。「実機検証済み」ではない）**:
  - 部品単体（`crates/backend-cuda/tests/layer_norm_device_real_device.rs`。同一デバイスの Tape と `to_bits()` 完全一致）: 全ケースで一致（hidden 1〜257、affine の有無、RowMajor・Transposed、dγ／dβ の逆順配置、NaN・inf・-0.0・巨大値）。
  - チェーン（`cargo test -p fandhe-ai --release --lib train_step_chain_layer_norm_tests_4387::cuda -- --ignored --nocapture --test-threads=1`）: 対照 MLP（LayerNorm なし）は **MSE で bit 不一致 0**、**CE で 4/408（最大絶対差 1.49e-8）**。LayerNorm を含む構成は **MSE で全構成 bit 不一致 0**（単体・中間・先頭・末尾・連続・batch 1・hidden 70 の端数。`Cmp::BitExact` で固定）、**CE の中間 LayerNorm で 16〜48/472（最大絶対差 1.19e-7）**。CE の不一致は LayerNorm を含まない対照でも出るため LayerNorm 起因ではない（#4364 の CE 実測と同じ傾向）。判定の切替は構成ごと（CE の構成だけ `Cmp::BitOrComposite`。REQ-2 統一複合判定で全 step 合格。定数・tolerance・baseline は変えていない）。所有者へ戻す対象はない。

### #4507 の実装結果（常駐チェーンの MultiheadAttention forward の CUDA 部品。規範ではない）

- **範囲**: `CudaBackendOps` に `multihead_attention_forward_device_tracked` と、スケール定数を step の外で用意する `prepare_multihead_attention_device`（`BackendOps` の内部拡張。既定は何もしない）を実装した。起動は承認済み移設 CU-8（softmax。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §20）と既存の起動ヘルパーの合成で、新しい `unsafe` はない（crate 全体の前後が同数）。backward は #4508、`fit_on` の CUDA 解放は #4510 で、E1（`DeviceFitCaps.multihead_attention = false`）・`layer_is_resident_unsupported`・P5 の公開入口は変えていない。公開経路から CUDA の MHA 学習チェーンには到達しない。
- **autodiff**: eval の 2 入口（`mha_eval.rs`・`dense_seq_eval.rs`）と学習チェーン（`mha_train.rs`）が、最初の起動・確保より前に層ごとに `prepare_multihead_attention_device` を呼ぶ（冪等。CPU は何もしない）。CUDA は未準備のまま forward が呼ばれたとき、step 中に転送せず `InvalidArgument` で拒否する。
- **検査・順序**: CPU 部品と同じ検査・同じエラー型・同じ順序。出力の確保・最初の起動より前にすべて検査し、TF32 系精度モード・Graph capture・転置の可否・スケール定数の準備も起動前に拒否する（チェーン側が書き込み後の `Unsupported` を poison へ変換するため）。
- **参考実行（RTX 3060・sm_86・x86_64。NVRTC 13 は wheel から一時展開。GB10・ROCm・Metal は未実測。「実機検証済み」ではない）**: `crates/backend-cuda/tests/mha_forward_device_real_device.rs`（同一デバイスの Tape〈`MultiheadAttentionVars::forward`〉と `to_bits()` 完全一致）が、(B,L,E,H) の 8 形状・bias の有無・連結バッファ内の非整列 offset・NaN／±inf／-0.0／非正規化数／大きな値・形状を変えた繰り返しの全ケースで一致した。重みを 1 要素変えると不一致になることも確認した（感度確認）。複合判定へ切り替えた構成はなく、所有者へ戻す対象はない。判定式・tolerance は変えていない。
- **未実装・未実測**: CUDA の MHA backward（#4508）、Metal・ROCm の部品、GB10 の実測（#4509）。準備段の H2D が §12 の転送予算に入るかは所有者の確認待ち（監査記録 §20.4）。

### #4388 の実装結果（常駐チェーンの Embedding。規範ではない）

- **範囲**: 内部チェーンが先頭の Embedding ノードを積めるようにした（CPU だけ）。#4387 と同じく facade の `fit_on` の E1（`fit_on_layer_plan`・`contains_resident_unsupported_layer`）と eval チェーン（`evaluate_device_chain_loss`・`predict_device_chain`）は**変えていない**ため、`fit_on` は Embedding を含むモデルを引き続き `Unsupported` で拒否する（`fit_on_precheck_tests_4375` と #4388 のテストが通る）。E1 の解除は eval チェーンの対応と一緒に行う別の作業で、担当の issue はまだない（所有者の判断待ち。#4391 の結合テストの前提になる）。
- **ノード**: `ResidentChainNode::Embedding { weight, padding_idx }`（`weight` は `[V, D]`）を追加した。**ノード 0 にだけ置ける**（入力が ids のため。ノード 1 以降は `Unsupported`）。直後は Linear・LayerNorm で、Embedding だけの 1 ノード列も許す。Embedding は活性化を持たず dx を作らない。`padding_idx >= V` は `InvalidArgument`、`V == 0` または `D == 0` は `Unsupported`。ノード列版の更新は SGD 固定のまま。
- **ids の入力（REQ-8・A03）**: 内部入口 `upload_embedding_ids(store, tape, ids, num_embeddings, batch)` が `Tensor<i32>`（`[batch]`）を検証し、f32 に符号化して 1 回だけ H2D する（`upload_class_targets` と同じ形）。判定順は、形状（`ShapeMismatch`）→ 範囲 `0 <= id < V`（`Var::embedding` と同じ `InvalidArgument`）→ 2^24 超（`Unsupported`。H2D しない）。戻りのハンドルは別フィールド `embedding_ids: Some(V)` で印を付け、CE 目標ハンドル・生の f32 入力・別の語彙数で検証したハンドルは先頭 Embedding の x として `InvalidArgument` で拒否する（デバイス演算の発行前）。部品側も forward・backward の両方で書き込み前に ids を再検査する（有限・整数・範囲）。ids の rank 2（`[batch, seq]`）は対象外。
- **部品**: `BackendOps` に `embedding_forward_device_tracked`・`_into_tracked`・`embedding_backward_device_tracked` を足した（既定は `Unsupported`）。backward は重み勾配を勾配連結バッファの範囲へ**上書き**する（`EmbeddingGradTarget { offset, num_embeddings, padding_idx }`）。`g` は `RowMajor`（末尾・直後が LayerNorm）・`Transposed`（直後が Linear の d_input）の両方を受ける。CPU の実装は safe Rust だけで、**新しい `unsafe` はない**。
- **数値の一致**: forward は gather が行コピー（演算なし）なので行コピーで bit 一致する。backward は Tape の VJP（ゼロの `[V, D]` へ `gather_scatter::scatter` の `Add`、続けて `padding_idx` 行を 0）と同じ算術を直接書いた: `f64` アキュムレータ（初期値 0.0）へ ids の行優先順に `g` の要素を加え、最後に 1 回 `f32` へ丸める（scatter の `Add` と加算順・精度が同一。`.claude/rules/coding-rust.md` の長軸縮約契約にも沿う）。`Transposed` の `g` は添字の読み替えだけで丸めはない。tolerance・baseline・REQ-2 の定数は変えていない。
- **失敗の境界**: forward の `Unsupported` と、Embedding だけのチェーンの backward の `Unsupported` は最初の勾配書き込みより前なのでそのまま返り、poison しない。直後にノードがあるチェーンの backward（最初の dW の後）の `Unsupported` は `KernelLaunchFailed` へ変換し、store は poison される。Embedding を含むチェーンは Graph capture を試さない（`capturable` が Linear 以外を含む列を除く）。バッファの再利用鍵の種別コードは Embedding が 3。
- **実測（CPU。Linux x86_64。`cargo test`）**: 参照経路は #4387 と同じ構成（非推奨の `register_resident_leaves` → Tape の演算〈Embedding は `Var::embedding`〉→ 損失 → `backward_device_param_store` → `step_device_param_store`）で、チェーンの部品を一切共有しない。
  - **チェーン**（`train_step_chain_embedding_tests_4388`）: Embedding のみ・Embedding → Linear・Embedding → Linear（ReLU／Tanh）→ Linear（MSE・CE）・Embedding → LayerNorm → Linear と末尾 LayerNorm、`padding_idx` つき（batch 内にその id が出る）、batch 1・全 id が同じ・語彙数 1・埋め込み幅 1・語彙 300／幅 37 の端数形状、SGD・momentum・nesterov（weight decay つきを含む）で、step ごとの loss と全パラメータが**すべて bit 一致**した。複合判定（`Cmp::BitOrComposite`）へ切り替えた構成はなく、所有者へ戻す対象はない。`padding_idx` 行と未使用行は weight decay なしでは更新されない。
  - **感度確認**: チェーン側の ids を 1 つだけ変えると、同じ比較が bit 不一致で落ちる（`sensitivity_changed_ids_or_padding_idx_are_detected` が恒常的に確かめる）。
  - **部品単体**（`crates/backend-cpu/tests/embedding_device_parity.rs`）: forward は Tape の gather と、backward は Tape の Embedding VJP と bit 一致（重複 id・padding 行・未使用行・相殺する巨大値・NaN・`RowMajor`／`Transposed`）。`grad` の範囲は上書きされ（事前のゴミ値が残らない）、範囲の外は変わらない。検査エラー（負・範囲外・NaN・非整数・inf・rank・形状・offset の範囲外と overflow・`padding_idx >= V`）では `out`・`grad` が不変。
  - **モック単体**（`train_chain.rs`）: 部品の呼び出し回数と backward のレイアウト（直後が Linear なら転置格納・単体なら行優先）、事前検査（位置・x のハンドル・語彙数・rank・`padding_idx`）が encode 前に拒否すること、`upload_embedding_ids` の検証順と H2D しないこと、失敗の境界、`_into` による再利用。
- **未実装・未実測**: CUDA・Metal・ROCm の Embedding 部品は**実装していない**（既定の `Unsupported`。実機 parity は未実測で、`#[ignore]` の実機テストも置いていない）。既存の `gather`／`scatter` はホストの `Tensor` を受ける起動経路だけで、デバイス入出力で起動するには新しい `unsafe` の起動ブロックが要り、§14（新規 `unsafe` は security-auditor の監査と所有者確認へ戻す）に従い本 issue では実装しなかった。ids の rank 2・weight tying・Adam／AdamW のノード版入口も対象外（#4387 から持ち越し）。
- **CUDA の実装（#4506。追記）**: 所有者の承認（2026-11-28。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §19.5）に従い、CUDA の Embedding 部品（forward・`_into`・backward）を専用の NVRTC カーネル 2 本で実装した（新しい `unsafe` は 0。起動は `elementwise` の子モジュールから `launch_three_buffer_resident`）。不正な ids は書き込み前の `InvalidArgument` ではなく NaN で表す（forward は該当行、backward は範囲全体。CPU 契約との承認済みの差）。実装記録・空形状の表・`unsafe` の数は同監査記録 §19.6。RTX 3060 の参考実行（`#[ignore]`）では、同一デバイスの Tape と部品単体が bit 一致し、facade のチェーンは MSE が全構成 bit 一致（不一致 0）、CE は Embedding を含まない対照 MLP と同じく最終桁の不一致が出たため `BitOrComposite`（最大差 3.6e-7）で通った。**GB10 の実機検証は未実施（#4509）。`fit_on` の E1（`contains_resident_unsupported_layer`・`fit_on_layer_plan`）は閉じたまま**で、解除は #4510 の範囲。Metal・ROCm は未実装のまま。
- **Metal の実装（#4517。追記）**: 所有者の承認（2026-11-28。`docs/backend-metal-resident-stage23-unsafe-audit.md` §20.6）に従い、Metal の Embedding 部品（forward・backward。`_into` は実装せず確保版へ落とす）を新設の MSL 2 本（`shaders/embedding_resident.metal`）で実装した（新しい `unsafe` は 0）。不正な ids は書き込み前の `InvalidArgument` ではなく NaN で表し、同期完了時に `token` へ登録される（CE の Metal と同じ。CPU 契約との承認済みの差）。実装記録・確認事項 2 件・`unsafe` 数（184 → 184）は同監査記録 §20.7。**Metal 実機は未検証**（MSL のコンパイル・Tape との bit 一致の実測は #4520。未実測の構成は全構成 bit 一致を要求し、`METAL_REQ2_MEASURED` には何も登録していない）。`fit_on` の E1 は閉じたまま（解除は #4521）。ROCm は未実装のまま。

### #4380 の実装結果（規範ではない）

- **場所**: 部品フック `BackendOps::conv2d_forward_device_tracked`（`_into` 版は backward を足す #4381 が必要なら足す。`tensor-core/src/backend_ops.rs`。既定は `Unsupported`）、CPU 実装 `backend-cpu/src/ops_train_chain_parts.rs::conv2d_forward_device_core`、層記述 `ResidentChainLayer`・検証入口 `evaluate_device_chain_layers`（`autodiff/src/optim/device_store/conv_eval.rs`。`optim::resident_train_chain` にだけ出し、facade は再エクスポートしない。`tests/api_surface.rs` が機械検査）。
- **範囲**: forward と損失（MSE・mean）だけ。Conv2d を含まない層列は既存の `evaluate_device_chain_loss` と同じ本体へ委譲する（結果・呼び出し回数が同一であることを autodiff のテストで固定）。既存の `ChainStep` タプルと公開入口のシグネチャは変えない。学習の入口（`train_step_device_chain*`）と `fit_on` の E1 は Conv2d を含むモデルを引き続き拒否する（学習チェーンは Linear のタプルしか受け取らないため、Conv2d は構造上届かない）。
- **拒否（演算の発行前・型付きエラー）**: Conv2d と Linear の混在（Flatten は #4385。`Unsupported`）、Conv2d の `None`・`Relu` 以外の活性化（`Unsupported`）、空バッチ（`Unsupported`）、CrossEntropy・予測クラス（最終出力が rank 4。`InvalidArgument`）、x の rank・Cin・kernel・bias・目標 y の形状の不一致（`ShapeMismatch`／`InvalidArgument`）。Conv2d を含むチェーンは scratch 再利用と Graph capture を使わない。
- **bit 一致（CPU・実測）**: 部品は Tape 経路 `conv2d_with_fallback` と同じ関数を同じ順で呼ぶ（式を写さない）。部品単体は `backend-cpu/tests/conv2d_device_parity.rs`（stride・padding・dilation・groups・bias の有無・Relu・NaN・inf・±0・非正規化数・`_into` が前の値に依らないこと）、チェーンは facade の `resident_conv_forward_tests_4380`（Conv2d→ReLU→Conv2d・groups 2 の bias なし・N=1）で loss・logits が同一 CPU の Tape（`Var::conv2d`→`relu`→`mse_loss`）と `to_bits()` で全量一致した。tolerance・baseline・判定式は変えていない。
- **CUDA・Metal・ROCm は未実装（所有者判断が要る事項）**: 3 つとも新しいフックは既定の `Unsupported` のままで、Conv2d を含むチェーンは書き込み前に止まる。CUDA は、デバイス入力から起動する常駐 im2col の起動ブロックが要り（既存の im2col 起動はホスト入力専用）、新しい `unsafe` の追加は停止条件に当たる。3 本のバッファで書ける直接畳み込みカーネルは、承認済み設計 `docs/conv-ops-design.md` §5.1（直接畳み込みはテストオラクル限定）と衝突する。Metal は macOS 実機が要り Linux で検証できない。ROCm は `memory_ops()` が `None`。進め方（常駐 im2col の起動経路を新設して security-auditor が監査するか、別方式か）は所有者判断。
- **#4381 への申し送り**: (1) 部品は col を返さない。dW 用の col は backward 側で im2col を計算し直す（Tape の `Var::conv2d` の VJP と同じ。純粋なコピーなので bit は変わらない）。(2) 学習チェーン（`encode_train_chain`）へ Conv2d の分岐を入れる際は `ResidentChainLayer` を学習側の層記述へ広げる。(3) reparam（weight_norm・spectral_norm）つきの Conv2d は facade の層列への写像で拒否する必要がある。(4) Conv2d の直後の Sigmoid・Tanh・Gelu（2 段の活性化）は本 issue では未対応。E1 の解除は backward が通ってから。
- **#4385 への申し送り**: Conv2d → Flatten → Linear の接続（現在は混在を `Unsupported` で拒否）。
- **未検証**: GPU（CUDA・Metal）での Conv2d forward は未実装のため未実測。

### #4381 の実装結果（常駐チェーンの Conv2d backward。規範ではない）

- **範囲**: 内部チェーンの学習入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_loss` が Conv2d の列を学習できるようにした（CPU だけ）。層記述は #4380 の `ResidentChainLayer`（検証専用）を広げず、#4387 で入口に選んだ `ResidentChainNode` へ `Conv2d { weight, bias, params, act }` を足した（`params` は `&Conv2dParams`。`Clone` のみの型を参照で持ち、ノード型の `Copy` を保つ）。facade の `fit_on` の E1（`fit_on_layer_plan`・`contains_resident_unsupported_layer`）と Sequential の写像は**変えていない**ため、`fit_on` は Conv2d を含むモデルを引き続き `Unsupported` で拒否する（`fit_on_still_rejects_conv2d`・`fit_on_precheck_tests_4375` が通る）。
- **拒否（書き込み・デバイス演算の前。型付きエラー）**: Conv2d と Linear・LayerNorm の混在（`Unsupported`。Flatten 経由は #4385）、CrossEntropy（`InvalidArgument`。出力が rank 4）、`None`・`Relu` 以外の活性化と、`allow_final_activation` が偽の入口での末尾 `Relu`（`Unsupported`）、空バッチ・出力 numel 0（`Unsupported`）、x の rank・y の shape・kernel と `Conv2dParams` の不一致・bias の shape（`ShapeMismatch`／`InvalidArgument`）、weight tying（`InvalidArgument`）、パラメータの被覆漏れ（`Unsupported`）。更新は SGD 固定（Adam 系のノード版入口は作っていない）。
- **部品**: `BackendOps` に `conv2d_backward_weight_device_tracked(input, g, params, grad, (dw_offset, db_offset), token)`（dW と db を勾配連結バッファの offset へ**上書き**。weight の shape は `g`・`input`・`params` から導く）と `conv2d_backward_input_device_tracked(weight, g, input_shape, params, token)`（dX を確保して返す。第 1 層では呼ばない）を足した（既定は `Unsupported`。ホストへ黙って落とさない）。`_into` 版は作っていない。CPU の実装は safe Rust だけで、**新しい `unsafe` はない**。検査（rank・shape・groups の割り切れ・offset の範囲と重なり・device とハンドル型）はすべて計算より前、計算はすべて書き込みより前で、`Err` のとき `grad` は変わらない。
- **数値の核の共有（f64 契約）**: CPU の bit 一致は、Tape の `Op::Conv2d` VJP と同じ関数を同じ順で呼ぶことで構造的に保った（`CpuBackendOps::im2col`／`col2im`／`gemm_batched_fp32_strict`）。N 軸の縮約と bias の行縮約は、Tape が使っていた `reduce_batch_axes_f64`・`reduce_bias_grad_rows` の数値本体を、逐語のまま `tensor-core::grad_reduce_ref`（`reduce_axes_to_target_f64`・`bias_grad_rows_f64`）へ純移設して共有した（autodiff 側は `dense_vec` による連続化とエラー処理だけを残して委譲する。呼び出し元・既存テストは不変）。要素を直接 `f64` へ上げて index 順に加算し、最後に 1 回だけ `f32` へ丸める（`.claude/rules/coding-rust.md` の長軸縮約契約）。`m == 1`（`N·P == 1`）の直接コピーと、N == 1 で縮約しない経路の符号付きゼロの扱いも核に含まれる。tolerance・baseline・REQ-2 の定数は変えていない。
- **チェーンの構造**: 事前検証は `ChainPlan`（`Dense`＝Linear・LayerNorm の従来の計画、`Conv`＝Conv2d の計画）を返し、Conv2d を含む列は `train_chain/conv_train.rs` が検証と encode を持つ。尾部（SGD 更新・`step_count`・世代・勾配の鮮度・poison の判定）は従来と共有する。MSE の分母は y の全要素数に変えた（rank 2 では従来の `m * n_last` と同値。rank 4 でも同じ式）。encode は forward（`conv2d_forward_device_tracked`）→ MSE・dPred → 後ろの層から ReLU マスク（`[N, C·H·W]` の行優先ビューで既存部品を流用）→ dW（＋db）→ dX。Conv2d を含むチェーンはバッファ再利用（`_into`）と Graph capture を使わず、生成したバッファはすべて次の step の確定まで `train_chain_hold` で保持する。再利用鍵は `(m, 各層の出力 numel, 種別コード 3)`。
- **失敗の境界**: forward・損失・末尾 ReLU のマスク・最終層の dW（いずれも最初の勾配書き込みより前）の `Unsupported` はそのまま返り、poison しない（params・velocity・`step_count`・`sgd_used` 不変）。書き込み後の dX・中間の ReLU マスク・前段の dW の `Unsupported` は入口を問わず `KernelLaunchFailed` へ変換し、store は poison される。どの失敗経路でも encode 済みのバッファは `train_chain_hold` へ退避する。
- **実測（CPU。Linux x86_64。`cargo test`）**: 参照経路は、同一デバイス（CPU）上で非推奨の `register_resident_leaves` → Tape の演算（`Var::conv2d`・`Var::relu`・`Var::mse_loss`）→ `backward_device_param_store` → `step_device_param_store` を組んだ独立経路で、チェーンの部品を一切共有しない（store は `DeviceParamStore::new` を直接呼び、2 つの store に同じ初期パラメータを入れた。本 issue の最初の確認で、resident 葉の Conv2d VJP が CPU で通ることを実測した）。
  - step ごとの loss・更新に使われた勾配（`read_train_chain_grads`）・全パラメータが、SGD・momentum・nesterov のすべてで **bit 一致**した: `Conv2d→ReLU→Conv2d`（bias あり）、groups 2・bias なし・末尾 ReLU、stride・padding・dilation を含む 1 層と 2 層、N = 1、出力が 1×1（db の `N·P == 1` 直接コピー分岐）、3 層。複合判定（`Cmp::BitOrComposite`）へ切り替えた構成はなく、所有者へ戻す対象はない。判定式・tolerance は変えていない。学習が進む（有限な loss が 10 step で下がる）ことも確認した。
  - **感度確認**: チェーン側の入力を 1 要素だけ変えると、loss の比較が bit 不一致で落ちる（`cpu_comparison_is_sensitive_to_a_single_element_change`。比較が空振りしていないことの確認）。
  - **部品単体**（`crates/backend-cpu/tests/conv2d_backward_device_parity.rs`）: dX・dW・db が Tape の Conv2d VJP と bit 一致（stride・padding・dilation・groups・bias の有無・N = 1・`N·P == 1`・f64 縮約が効く相殺列・NaN・inf・±0・−0.0 のみの勾配）。dW・db は上書き（前の `grad` の値に依らない）で、offset 範囲の外は変わらない。検査エラー（offset の範囲外・overflow・重なり、shape・rank の不一致、Cout が groups で割り切れない）では `grad`・出力が不変。
  - **モック（autodiff の `train_chain` のテスト）**: 部品の呼び出し回数（forward・dW は層数、dX は層数 − 1、マスクは ReLU の層だけ）、書き込み前後の失敗境界、静的拒否が部品の発行前に起きること、Conv チェーンのバッファが次の step で再利用されず hold へ退避されること、Linear・LayerNorm だけの列が従来どおりであることを固定した。
- **未実装・未実測**: CUDA・Metal・ROCm の Conv2d backward 部品は**実装していない**（既定の `Unsupported`。実機 parity は未実測）。forward（#4380）と同じく、デバイス入力から起動する常駐 im2col／col2im の起動ブロックが新しい `unsafe` を要し、§14 に従い security-auditor の監査と所有者の確認へ戻す対象で、担当の issue はまだない。
- **#4382 への申し送り**: 網羅的な同一デバイス比較（形状の全変種・特殊値の全量・GPU の `#[ignore]` テスト）。本 issue の比較は結線が正しいことを示す代表構成に絞った。
- **#4385 への申し送り**: Conv2d → Flatten → Linear の接続（現在は混在を `Unsupported` で拒否）。
- **範囲外（記録のみ）**: Adam／AdamW のノード版入口、Conv チェーンの CrossEntropy、Conv 直後の Sigmoid・Tanh・Gelu、Conv チェーンの `_into` 版・バッファ再利用・Graph capture、reparam（weight_norm・spectral_norm）つき Conv2d の facade での拒否。

### #4382 の実装結果（常駐チェーンの Conv2d の網羅比較。規範ではない）

- **場所**: `crates/facade/src/compat/sequential/train_step_chain_conv_parity_tests_4382.rs`（新規。`cfg(test)`）。#4381 のヘルパー（`Spec`・`spec`・`tensor`・`init_params`）を `pub(super)` にし、`compare` の本体を `compare_on(device, &ConvCase, opt, steps, cmp)` へ切り出して共有した（既存 `compare` は薄いラッパーで、#4381 の入力・判定は不変）。forward の入口呼び出し（`chain_forward`）は #4380 のファイルへ置いた。内部入口を参照できる facade ファイルは `api_surface` の許可リストで固定されているため、新規ファイルからは名前を参照せず、**許可リストは変えていない**。`Stats` に有限要素の件数 `finite` を足した（`check` の判定は不変）。本番コード・依存・tolerance・判定式・baseline は変えていない。
- **ケース（CPU。forward と、SGD・momentum・nesterov × 3 step の学習）**: depthwise（先頭以外）、中間 groups（Cout_g = 2）、1×1 単独・1×1 + 3×3、非対称 kernel [1,3]・[3,1]、stride > kernel（dX に 0 の領域）、padding ≥ kernel − 1、非対称 padding、先頭以外の groups + stride + dilation、bias 混在の 3 層、ReLU 全遮断（中間層・最終層）、N = 7、相殺列（2^24・1・−2^24。dW の N 軸縮約と db の行縮約）、非正方・奇数サイズ・N = 1、出力 1×1。
- **特殊値**: ±0・非正規化数（forward・学習とも全量有限）、NaN（x の 1 画素は forward、y の 1 要素は単層の学習）、±inf（x は forward、y は単層の学習）。x の NaN・inf を学習に入れないのは、1 画素で全チャンネルの dW・db・更新後の全 weight が NaN になり比較が空振りするため。
- **実測（CPU。Linux x86_64。`cargo test`）**: すべてのケースで loss・勾配・全パラメータ（学習）と loss・logits（forward）が **bit 一致**した（`Cmp::BitExact` のまま。`BitOrComposite` へ切り替えた構成はなく、所有者へ戻す対象はない）。チェーンと Tape で `Ok`／`Err` が食い違う入力もなかった。新規モジュールの合計時間は 0.4 秒前後（debug）。
- **空振り防止**: 特殊値のケースは `Stats::finite`（両側とも有限だった要素数）の下限を assert する（±0・非正規化数は全量が有限、NaN・inf のケースは logits・学習の要素の半数以上、など）。感度確認として、forward の入力を 1 要素だけ変えると bit 不一致で落ちること、`check` が +0 と −0 を区別し NaN 同士は一致とみなすことを固定した（符号付きゼロの取り違えをチェーンまで通して検出することはできない: 出力の加算が +0 から始まり符号が消えるため。判定の根拠は `check` の bit 比較）。
- **受け入れ判定（必読）**: **同一デバイスの bit 一致は CPU でだけ成立した**。CUDA・Metal・ROCm では Conv2d の常駐部品（forward の `conv2d_forward_device_tracked`、backward の dX・dW・db）が未実装（既定の `Unsupported`）のため、**同一デバイスの Tape 参照との比較は GPU では成立していない**。GPU の `#[ignore]` テスト（`cuda_conv_chain_rejects_before_writing`・`metal_conv_chain_rejects_before_writing`）は、書き込み前に学習・forward が `Unsupported` で止まることと、params が bit 単位で不変であることだけを検証する（`Unsupported` 以外は失敗。GPU の部品を実装したら Tape 参照との比較へ置き換える）。ROCm は `memory_ops()` が `None` で `DeviceParamStore` を作れないため対象外。GPU 部品の実装は新しい `unsafe`（デバイス入力から起動する常駐 im2col／col2im）を要し、security-auditor の監査と所有者の判断が前提で、担当の issue は未起票。CPU 版との比較と実機 parity だけで合否を決めることはしない。
- **実機**: CUDA は RTX 3060（compute capability 8.6）で `cuda_conv_chain_rejects_before_writing` が通った（`Unsupported` と params 不変を確認）。Metal は Linux で実行できず**未検証**（macOS の cfg は `cargo check -p fandhe-ai --tests --target aarch64-apple-darwin` で型検査のみ通過）。
- **範囲外（記録のみ）**: Conv2d → Flatten → Linear（#4385）、MaxPool2d（#4384）、Conv チェーンの CrossEntropy・Adam 系・`_into`・Graph capture。

### #4384 の実装結果（常駐チェーンの MaxPool2d。規範ではない）

- **範囲（2026-11-27 の所有者決定で縮小済み）**: MaxPool2d の forward・backward の **CPU 部品**と、`Conv2d → MaxPool2d` の列を CPU の常駐学習チェーン（内部入口 `train_step_device_chain_nodes_with_loss`）で学習できるところまで。`fit_on` の事前拒否〈E1〉の解除（#4494・#4510・#4521）、eval チェーン（#4493）、Flatten・Linear との混在（#4385）、GPU の MaxPool2d 部品（U3・M3）は範囲外。
- **場所**: 部品フック `BackendOps::max_pool2d_forward_device_tracked`・`max_pool2d_backward_device_tracked`（`tensor-core/src/backend_ops.rs`。既定は `Unsupported`）、CPU 実装 `backend-cpu/src/ops_train_chain_parts.rs`（`max_pool2d_{forward,backward}_device_core`。**safe Rust だけで新しい `unsafe` はない**）、ノード型 `ResidentChainNode::MaxPool2d { params }`（`autodiff/src/optim/device_store/train_chain.rs`）、計画・encode は `train_chain/conv_train.rs`（`ConvTrainLayer` を `ConvTrainOp::{Conv, MaxPool}` の種別つきへ広げた）。公開 API（facade の再エクスポート）・`contains_resident_unsupported_layer`・`api_surface` の許可リストは変えていない。依存の追加・tolerance・判定式・baseline の変更もない。
- **部品の形（U3・M3 を拘束する）**: forward は値 `[N, C, Hout, Wout]` だけを返し、勝者の索引は返さない。backward は層の入力 `input` と出力についての勾配 `g` から dX `[N, C, H, W]` を確保して返し、**索引は入力から再計算する**（Conv2d の col を持たず backward が作り直すのと同じ扱い）。理由は、(1) CPU のデバイスバッファが `Vec<f32>` だけで、索引を持つには f32 への符号化が要り上限が `2^24` になる（Tape の上限は `H·W <= i32::MAX` で、`Ok`／`Err` が食い違う）、(2) 外から信頼できない索引を受ける境界が生じない、(3) max pooling は丸めのない選択演算で再計算しても同じ索引になる、の 3 点。GPU 側が索引を保存したい場合は別の部品として後から足す。
- **数値の核の共有**: forward は Tape が CPU で呼ぶ `CpuBackendOps::max_pool2d`（`pool2d_out_shape`・`H·W <= i32::MAX` の再検査込み）をそのまま呼ぶ。backward は `grad.rs` の `Op::MaxPool2d` VJP を逐語で写す（索引の再計算 → `[N·C, H·W]`／`[N·C, Hout·Wout]` へ reshape → 索引範囲の検査 → ゼロへ `CpuBackendOps::scatter(.., Add)` → `[N, C, H, W]` へ戻す）。直接代入や別アキュムレータは書かない（窓が重なる構成の加算順・符号付きゼロの扱いを Tape と一致させるため。`scatter` の Add は要素を f64 へ上げて index 順に加算し最後に 1 回だけ f32 へ丸める）。
- **チェーンの範囲（これ以外は部品の発行前に型付きエラー）**: 先頭ノードは Conv2d でなければならない（先頭の MaxPool2d は `Unsupported`）。MaxPool2d は Conv2d または MaxPool2d の直後に置け、末尾にも置ける。MaxPool2d だけの列・Linear・LayerNorm との混在・MHA との混在（`mha_train` が非 MHA ノードとして拒否）は `Unsupported`。損失は MSE だけ（CE は `InvalidArgument`）・更新は SGD 固定。`pool2d_out_shape`（空窓・padding の上限）と `H·W <= i32::MAX`（`ShapeMismatch(IndexRangeOverflow)`）は計画段階で Tape と同じ条件で検査する。再利用鍵の種別コードは MaxPool2d に 4 を与える（Conv は従来どおり 3。Conv チェーンは `_into`・バッファ再利用・Graph capture を使わず、生成バッファは hold へ退避）。
- **失敗の境界**: forward の `Unsupported`・末尾の MaxPool2d の backward の `Unsupported`（最初の dW より前）はそのまま返り poison しない。dW を書いた後の MaxPool2d backward の `Unsupported` は `KernelLaunchFailed` へ変換し poison する（既存の `after_write`）。
- **実測（CPU。Linux x86_64。`cargo test`）**: 部品単体（`backend-cpu/tests/max_pool2d_device_parity.rs`。非重なり・重なり k3 s1・k3 s2 pad1・dilation 2・非対称・stride 省略・出力 1×1・N = 1 と C > 1、タイ・NaN・±inf・−0.0 を含む入力と勾配）と、チェーン（facade の `train_step_chain_maxpool_tests_4384`。Conv→Pool、Conv(ReLU)→Pool、Conv→Pool→Conv→Pool、重なり、k3 s2 pad1、dilation 2、非対称、連続 Pool、groups あり、N = 1、出力 1×1、y に NaN。SGD・momentum・nesterov × 3 step）の loss・勾配・全パラメータが同一デバイス（CPU）の Tape 参照（`register_resident_leaves` → `Var::conv2d`・`relu`・`max_pool2d`・`mse_loss` → `backward_device_param_store` → `step_device_param_store`）と **bit 一致**した（`Cmp::BitExact` のまま。`BitOrComposite` へ切り替えた構成はなく、所有者へ戻す対象はない）。参照経路は成立した（`forward_resident` は MaxPool2d を持たないため使っていない）。
- **空振り防止**: `Stats::finite` の下限（要素の半数超が有限）を assert し、A 側の入力を変えると loss が不一致で落ちること、有限の loss が 10 step で下がることを確かめた。
- **受け入れ判定（必読）**: **同一デバイスの bit 一致は CPU でだけ成立した**。CUDA・Metal・ROCm では Conv2d・MaxPool2d の常駐部品が未実装（既定の `Unsupported`）で、**同一デバイスの Tape 参照との比較は GPU では成立していない**。GPU の `#[ignore]` テスト（`cuda_conv_pool_chain_rejects_before_writing`・`metal_conv_pool_chain_rejects_before_writing`）は、書き込み前に `Unsupported` で止まることと params の bit 不変だけを確かめる。このチェーンは Conv2d の forward で先に止まり MaxPool2d の部品まで届かないため、同じテスト内で MaxPool2d の 2 部品をバックエンドへ直接呼んで `Unsupported` を固定し、`tensor-core` の既定実装テスト（`max_pool2d_device_defaults_are_unsupported`）も足した。GPU 部品を実装したら Tape 参照との比較へ置き換える。GPU 部品の実装は新しい `unsafe` を要する見込みで、security-auditor の監査と所有者の判断が前提（U3・M3）。CPU 版との比較と実機 parity だけで合否を決めることはしない。ROCm は `memory_ops()` が `None` で store を作れないため対象外。
- **実機**: CUDA は `cuda_conv_pool_chain_rejects_before_writing` が通った（チェーンの `Unsupported`・params 不変・MaxPool2d 2 部品の `Unsupported` を確認。parity の実測ではない）。Metal は実行しておらず**未検証**（Linux では実行できない。macOS の cfg は `cargo check -p fandhe-ai --tests --target aarch64-apple-darwin` での型検査対象）。
- **範囲外（記録のみ）**: E1 の解除と `Sequential` からノード列への写像（#4494・#4510・#4521）、eval チェーンの MaxPool2d（#4493）、Flatten・Linear との混在（#4385）、GPU の MaxPool2d 部品（U3・M3）、MaxPool2d 以外のプーリング、Conv・Pool チェーンの CE・Adam 系・`_into`・Graph capture。観察（本 PR では直さない）: 既存の再利用鍵で Embedding と Conv がともに種別コード 3 を使っている（別 issue にするかは所有者が判断する）。

### #4385 の実装結果（常駐チェーンの Flatten と Conv→Linear の混在列。規範ではない）

- **範囲（2026-11-27 の所有者決定で縮小済み。issue タイトルの「GPU で fit する結合テスト」は古い）**: `Conv2d → MaxPool2d → Flatten → Linear` の混在列を CPU の常駐学習チェーン（内部入口 `train_step_device_chain_nodes_with_loss`）で学習できるところまで。`fit_on` の E1 解除と `Sequential` からノード列への写像（#4494・#4510・#4521）、eval チェーン（#4493）、GPU の Conv・Pool 部品（U3・M3 など）は範囲外。
- **場所**: ノード型 `ResidentChainNode::Flatten { start_dim, end_dim }`（`autodiff/src/optim/device_store/train_chain.rs`）、計画・encode は `train_chain/conv_train.rs`（`ConvTrainOp::Linear`・位置の状態機械 `ChainPos`）。shape の付け替えは既存の `DeviceBuffer::reshape_in_place`（#4491 で導入。数値・ハンドルに触れない）を使い、tensor-core への追加はない。新しい `BackendOps` フックも作っていない（shape の差し替えだけのためにバックエンドを跨ぐ必要がないため）。**safe Rust だけで新しい `unsafe` はない**。
- **部品の形（GPU 実装を拘束する）**: (1) Flatten は metadata-only の reshape で部品を持たない。forward は Flatten 直後の Linear の直前に、直前層の出力バッファの shape を `[N, F]` へ付け替える（以後その出力を読む ReLU マスク・Pool backward・Conv の dW は明示 shape の view で読むので影響しない）。(2) Flatten 境界の Linear の d_input は `gemm_resident_lhs_device_tracked(g [m, n], W [k, n], Transposed)` が返す**行優先 `[m, k]`** を使う。dense チェーンの Linear は転置格納 `[k, m]` を作るが、Conv の dW・dX と MaxPool の backward は行優先 4 次元の view しか読めず、Conv(None)・MaxPool の直後では ReLU マスクの `g_layout` で吸収できないため。この混在列の Linear の ReLU マスクは行優先の `g` に掛ける。
- **チェーンの範囲（これ以外は部品の発行前に型付きエラー）**: Conv・Pool 領域の直後に Flatten を 1 回だけ置け（`start_dim == 1`・`end_dim == 3` のみ。結果は `flatten_out_shape` で求める）、直後に Linear を 1 つ以上置く。Linear の活性化は `None`・`Relu` だけ（末尾 `Relu` は `allow_final_activation` に従う）。拒否（`Unsupported`）: Flatten なしの Conv→Linear、先頭の Flatten、Flatten で終わる列、Flatten の 2 回目、Flatten の後ろの Conv2d・MaxPool2d、Linear の前の Flatten、Flatten 後の Sigmoid・Tanh・GELU、LayerNorm・Embedding・MHA との混在。weight の行数と F の不一致は `ShapeMismatch`、weight tying・別 store・別 tape は従来どおり。CrossEntropy は本 issue の対象外で `InvalidArgument` のまま（末尾が Linear なら出力は rank 2 なので構造上は可能だが、受け入れ条件にないため足していない。#4494 が CE を要するなら別 issue にする）。更新は SGD 固定、再利用鍵の種別コードは Linear が 5（dense の 0〜3・Conv の 3・MaxPool の 4 と衝突しない）。
- **失敗の境界**: 最初の勾配書き込みは最終 Linear の dW。それより前の `Unsupported`（全 forward・損失・末尾 ReLU のマスク・最終 Linear の dW）はそのまま返り poison しない。それより後の `Unsupported`（Linear の d_input・中間 Linear のマスクと dW・Pool backward・Conv の dW と dX）は `after_write` で `KernelLaunchFailed` へ変換し poison する（`after_write` のメッセージは層種を受け取る形へ一般化した）。mock テストで固定。
- **実測（CPU。Linux x86_64。`cargo test`）**: facade の `train_step_chain_flatten_tests_4385`。Conv(None)→Flatten→Linear、Conv→Pool→Flatten→Linear、Conv(ReLU)→Pool→Conv(ReLU)→Pool→Flatten→Linear(ReLU)→Linear、bias なし・出力幅 1・N = 1・Pool 出力 1×1、groups あり、y に NaN。SGD・momentum・nesterov × 3 step で、step ごとの loss・全勾配・全パラメータが**すべて bit 一致**した。複合判定へ切り替えた構成はなく、所有者へ戻す対象はない。tolerance・定数・判定式・baseline は変えていない。
- **空振り防止**: `Stats::finite` の下限（要素の半数超が有限）を assert し、A 側の入力を 1 要素変えると loss が不一致で落ちること、有限の loss が 10 step で下がることを確かめた。
- **受け入れ判定（必読）**: **同一デバイスの bit 一致は CPU でだけ成立した**。CUDA・Metal・ROCm では Conv2d の常駐部品が未実装（既定の `Unsupported`）で、同一デバイスの Tape 参照との比較は GPU では成立していない。GPU の `#[ignore]` テスト（`cuda_conv_flatten_linear_chain_rejects_before_writing`・`metal_conv_flatten_linear_chain_rejects_before_writing`）は、書き込み前に `Unsupported` で止まることと params の bit 不変だけを確かめる。CUDA・Metal の実機は実行しておらず**未検証**（macOS の cfg は `cargo check -p fandhe-ai --tests --target aarch64-apple-darwin` での型検査対象）。
- **範囲外（記録のみ）**: Conv・Pool・Flatten 列の CE・Adam 系・`_into`・Graph capture、Flatten の他の次元・位置、eval チェーン（#4493）、`fit_on` の解除（#4494・#4510・#4521）。`conv_eval.rs` の「#4385」への参照は eval の担当 #4493 へ向け直した。

### #4389 の実装結果（常駐チェーンの MultiheadAttention forward。規範ではない）

- **場所**: 部品フック `BackendOps::multihead_attention_forward_device_tracked` と引数の束 `MhaForwardDeviceParams`（`tensor-core/src/backend_ops.rs`。既定は `Unsupported`）、CPU 実装 `backend-cpu/src/ops_train_chain_mha.rs`、層記述の新しい variant `ResidentChainLayer::MultiheadAttention`（`conv_eval.rs`）と検査・実行 `autodiff/src/optim/device_store/mha_eval.rs`。入口は既存の `evaluate_device_chain_layers` のままで、新しい公開名はない。
- **範囲**: forward と損失（MSE・mean）だけ。self-attention（q = k = v = 入力）・`batch_first = true`・マスクなし・非 causal・kdim = vdim = E・入出力 `[B, L, E]`。MHA だけの層列（連続可）を受理する。学習の入口（`train_step_device_chain*`）と `fit_on` の E1 は MHA を含むモデルを引き続き拒否する（facade は変えていない）。seq-first は `reject_seq_first_layer_for_fit` が先に拒否するため本 issue では扱わない（§9）。
- **拒否（演算の発行前・型付きエラー）**: Linear・Conv2d との混在（`Unsupported`）、空の B・L・E（`Unsupported`）、CrossEntropy・予測クラス（出力が rank 3。`InvalidArgument`）、`E % H != 0`・`H == 0`・bias の混在（`InvalidArgument`）、x の rank・E・weight `[E, E]`・bias `[E]`・目標 y の形状の不一致（`ShapeMismatch`）。部品側（CPU）も形状・head 数・bias の all-or-none・`B*H*L*L` などの積の overflow（`checked_mul`）を検査し直す。MHA を含むチェーンは scratch 再利用と Graph capture を使わない。
- **bit 一致（CPU・実測）**: 部品は Tape 経路（`MultiheadAttentionVars::forward` の `project`・`split_heads`・`sdpa_compose`）が CPU で呼ぶ関数（`gemm`・`add`・`mul`・`gemm_batched`・`softmax`）を同じ順で呼ぶ。遅延ノードの bias の `add`・スケールの `mul` は `ops.add`・`ops.mul` に置き換えても bit が変わらなかった（単一の IEEE 演算で積和の形でないため）。比較は `backend-cpu/tests/mha_device_parity.rs`。参照経路はテスト内で組んだ `MultiheadAttentionVars::forward`（Sequential の Tape 経路と同じ関数）で、チェーンの部品を共有しない。
  - 部品単体: (B, L, E, H) = (2,5,8,2)・(1,1,4,1)・(3,7,12,3)・(2,4,6,6)（Dh = 1）・(2,9,16,1)・(4,16,32,4)、bias の有無、NaN・±inf・±0・非正規化数・大きな値（softmax の max シフト）を含む入力で、すべて `to_bits()` 一致（NaN はクラス一致）。
  - チェーン単位（`evaluate_device_chain_layers` の loss と logits）: MHA 1 層（bias 有り・無し）・MHA → MHA・batch 1 で bit 一致。複合判定へ切り替えた構成はなく、所有者へ戻す対象はない。tolerance・定数・判定式は変えていない。
  - **感度確認**: チェーン側のスケールを `1/sqrt(Dh)` から `1/Dh` に一時的に変えると、部品単体・チェーンの比較が bit 不一致で落ちる（テストが数値を実際に比べていることの確認。確認後に元へ戻した）。
- **置き場の判断**: 同一デバイスの比較は facade の `src/` ではなく `backend-cpu/tests/` に置いた。`api_surface` の許可リスト（承認済みの facade ファイル）を変えずに済むため。facade の `src/` へ置く場合は許可リストの拡張が要り、所有者の承認事項（#4391 で扱う）。
- **CUDA・Metal・ROCm は未実装（所有者判断が要る事項）**: 3 つとも新しいフックは既定の `Unsupported` のままで、MHA を含むチェーンは書き込み前に止まる。デバイス入出力から起動する経路に新しい `unsafe` が要るため、§14 に従い security-auditor の監査と所有者の確認へ戻す。実機 parity は未実測。
- **#4390 への申し送り**: 部品は出力だけを返し、中間値（射影後の q・k・v の head・softmax の重み・結合後の値）は返さない。backward では同じ核の再計算（決定的なので bit は変わらない）か、中間値を返す `_with_saved` 版を足す。学習チェーン（`encode_train_chain`）へ分岐を入れる際は `ResidentChainLayer` を学習側の層記述へ広げる。
- **#4391 以降への申し送り**: MHA と Linear・Embedding・LayerNorm の接続（rank 3 と rank 2 の橋渡し）、facade の `Sequential` から層列への写像と E1・eval チェーンの解除、マスク・causal・`key_padding_mask`・kdim／vdim・低精度は対象外のまま。
- **未検証**: GPU（CUDA・Metal・ROCm）での MHA forward は未実装のため未実測。

### #4390 の実装結果（常駐チェーンの MultiheadAttention backward。規範ではない）

- **場所**: 部品フック `BackendOps::multihead_attention_backward_device_tracked` と offset の束 `MhaBackwardGradOffsets`（`tensor-core/src/backend_ops.rs`。既定は `Unsupported`）、CPU 実装 `backend-cpu/src/ops_train_chain_mha.rs`（forward と前処理・中間値の再計算を共有）、ノード `ResidentChainNode::MultiheadAttention` と専用の学習経路 `autodiff/src/optim/device_store/train_chain/mha_train.rs`（入口は既存の `train_step_device_chain_nodes_with_loss` のまま。新しい公開名はない。facade は変えていない）。
- **範囲**: MHA だけのノード列（連続可）・MSE（mean）・SGD（momentum・nesterov は `step()` と同じ前提条件）。入力・目標は rank 3 `[B, L, E]`。Linear・LayerNorm・Conv2d との混在は `Unsupported`、CrossEntropy・Adam 系は `InvalidArgument`。中間バッファの step 間再利用・`_into`・Graph capture は使わない（毎 step 確保。最適化は後続）。新しい `PART_*`（能力ラッチ）は足していない。MSE の scale は y の全要素数（`B*L*E`）で計算する。`fit_on` の E1 と eval チェーンの MHA の扱いは変えていない。
- **中間値の扱い**: 部品は forward と同じ関数・同じ順で中間値を再計算する（`_with_saved` 版は足していない）。再計算は決定的なので bit は変わらない。保存方式は性能最適化として後続に回す。
- **拒否（演算の発行前・型付きエラー）**: テープ不一致・bias の不揃い・`E % H != 0`・重複スロット（`InvalidArgument`/`TapeMismatch`）、被覆漏れ・混在・空のバッチ（`Unsupported`）、x の rank・weight `[E, E]`・bias `[E]`・y の形状の不一致（`ShapeMismatch`）。部品側（CPU）も形状・head 数・bias の all-or-none・勾配バッファ内の offset の範囲と重なり・要素数の積を、最初の書き込みより前に検査し直し、8 本の勾配を全部計算し終えてからまとめて書く（all-or-nothing）。
- **失敗の境界**: forward・損失・最終層の backward（最初の勾配書き込みより前）の `Unsupported` はそのまま返り poison しない。2 層目以降の backward・SGD 段の `Unsupported` は書き込み後なので `KernelLaunchFailed` に変換して poison する（LayerNorm・Conv2d と同じ）。中間バッファは `train_chain_hold` へ退避する（mock テストで固定）。
- **bit 一致（CPU・実測）**: 部品は Tape（`grad::vjp`）が各ノードで呼ぶ関数を同じ順で呼ぶ。2 次元 matmul は `gemm_fp32_strict`、rank 4 は `gemm_batched_fp32_strict`（末尾 2 軸の転置 view）、softmax と bias 勾配の数値核は `autodiff` から `tensor-core::attention_grad_ref`（`softmax_vjp_rows`・`bias_grad_rows_f64`）へ逐語で移し、Tape と部品が同じ核を呼ぶ。`dx` は Tape が x の 3 本の reshape ノードを生成の逆順に累積する `((dv + dk) + dq)` の順で加える。比較は `backend-cpu/tests/mha_backward_device_parity.rs`。参照経路はテスト内で組んだ Tape 側の演算（`MultiheadAttentionVars::forward` → `mse_loss` → `DeviceParamStore::backward` → `step`）で、チェーンの部品を一切共有しない。
  - 部品単体: (B, L, E, H) = (2,5,8,2)・(1,1,4,1)・(3,7,12,3)・(2,4,6,6)（Dh = 1）・(2,9,16,1)・(4,16,32,4)、bias の有無、NaN・±inf・±0・非正規化数・大きな値を含む入力で、`dx` と 8 本の勾配が `to_bits()` 一致（NaN はクラス一致）。
  - チェーン単位（step ごとの loss・最後の step の全パラメータ勾配・更新後パラメータ）: 1 層・MHA → MHA・3 層・batch 1・SGD の momentum 0／> 0／nesterov で bit 一致。複合判定へ切り替えた構成はなく、所有者へ戻す対象はない。tolerance・定数・判定式は変えていない。学習が発散して NaN 同士の比較（クラス一致）に潜らないよう、weight を `1/sqrt(E)` に縮め、参照の loss と勾配が有限で loss が減ることを各比較で確かめる。
  - **感度確認**: `dx` の累積順を `((dq + dk) + dv)` に変える・scale の乗数を `1.0000001` 倍にする・`dk` を落とすと、部品単体とチェーンの比較が bit 不一致で落ちる（確認後に元へ戻した）。初版のテストは重みが大きく学習が NaN に発散して、`dx` を壊しても落ちなかった（NaN 同士がクラス一致になるため）。上の有限性の検査はこの反省による。
- **置き場の判断**: 同一デバイスの比較は facade の `src/` ではなく `backend-cpu/tests/` に置いた（#4389 と同じ。`api_surface` の許可リストを変えないため）。
- **CUDA・Metal・ROCm は未実装（所有者判断が要る事項）**: 3 つとも新しいフックは既定の `Unsupported` のままで、MHA を含むチェーンは書き込み前に止まる。デバイス入出力から起動する経路に新しい `unsafe` が要るため、§14 に従い security-auditor の監査と所有者の確認へ戻す。実機テスト（`#[ignore]`）は追加していない。実機 parity は未実測。
- **#4391 以降への申し送り**: facade の `Sequential` から層列への写像と E1 の解除、eval チェーンとの統合、MHA と Linear・Embedding・LayerNorm の接続（rank 3 と rank 2 の橋渡し）、`add_transformer_encoder` の扱い、マスク・causal・`key_padding_mask`・kdim／vdim・seq-first・低精度、Adam 系のノード版入口、中間値の保存（`_with_saved`）・`_into`・バッファ再利用・Graph capture による最適化は対象外のまま。
- **#4478（Conv2d backward）との統合**: 共有の数値核を別名のモジュール `tensor-core/src/attention_grad_ref.rs` に置いた（#4478 が追加する `grad_reduce_ref.rs` との衝突を避けるため）。#4478 のマージ後に `grad_reduce_ref` へ統合できる（本 PR では行わない）。
- **未検証**: GPU（CUDA・Metal・ROCm）での MHA backward は未実装のため未実測。

### #4391 の実装結果（transformer_encoder を含むモデルの GPU fit。規範ではない）

- **適用した分岐**: 2026-11-27 時点で #4386 に `add_transformer_encoder` の扱いの決定は記録されておらず、§9 の表も保留のまま、E1（`fit_on_precheck.rs`）も `Embedding`・`LayerNorm`・`MultiheadAttention`・`TransformerEncoder` を拒否している。§13 判断 9 に従い「`Unsupported` のまま段階 3 を完了扱い」とし、GPU `fit` の結合テストは書かず、拒否の確認にとどめた。
- **追加したテスト**: `crates/facade/tests/compat_sequential_fit_on_transformer_encoder.rs`。M1（embedding → transformer_encoder → mean → linear）と M2（transformer_encoder 単独先頭）を、`Loss::Mse`+SGD・`CrossEntropy`+Adam・`CrossEntropy`+SGD と `fit_on_with_callbacks`（検証データ・EarlyStopping 付き）で `AutodiffError::Backend(BackendError::Unsupported)` になること、拒否の前後でパラメータが bit 一致すること、同じモデルにホストの `fit` が通ること（CPU へ黙ってフォールバックしていない対照）を確かめる。CI で走るのは `Device::Cpu` の 2 件。CUDA・Metal 実機の 2 件は `#[ignore]` で、理由文が層の語を含み `MemoryOps` を含まないこと（モデル判定まで進むこと）も確かめる。ROCm は `memory_ops()` が `None` で能力判定の段で止まり本件の証明にならないため置かない。
- **未検証**: 実機テストは実行していない（未実測）。tolerance・判定式・許可リスト・CI は変えていない。
- **後続への申し送り（起票は所有者の確認事項）**: `add_transformer_encoder` の扱いの決定（#4386）、Embedding・LayerNorm・MHA の E1 と eval チェーンの解除、rank 3 と rank 2 の橋渡し。対応が決まった後に、同一デバイスの独立参照との bit 一致・CPU の `fit` との REQ-2 統一複合判定（短い学習のみ）・離散結果の直接比較の結合テストを追加する。

### #4393 の実装結果（MLP の GPU fit parity の事前登録。規範ではない）

- **範囲**: 所有者決定（2026-11-27）で MLP 分に縮小済み。CNN・Transformer は #4523。新しいスイートは作らず、#4378 の `fit_on_parity_tests_4378.rs` を MLP の試験として流用した。
- **合否基準の事前登録**: `docs/perf/logs/gpu-fit-parity-4392/RULE-mlp-4393.txt`（実機値を含まない）。(ii) 浮動小数点値・(iii) 離散結果・前提を分け、実行コマンド・無効 run の扱い・外れたときの扱いを書いた。
- **`FIT_ON_PARITY` 行の `class=` 欄**: `ii`／`iii`／`pre`。出力と文書のための欄で、合否のゲート（`Mode`・`Judge`）は変えていない。分類は比較の入口で決まり、前提に当たる名前（形状・配置・長さ・履歴との同一性）だけ `pre` へ振る。
- **既定設定の前提検査**: GPU の実機テストの冒頭で `FANDHE_AI_CUDA_GRAPH_TRAIN` 未設定・`CudaGemmPrecision::Fp32Strict` を fail-closed で確かめる。
- **転送・待ち回数の記録**: Metal は `fit_on_with_callbacks` 1 回だけを窓にした記録専用テスト、CUDA は `fit_on_loop.rs` の呼び出し列を backend-cuda 内で再現して数える診断テスト（`fit_on_transfer_diag_tests_4393`。facade から直接数えた値ではない）。`FIT_ON_TRANSFER` 行に §12 の合計上限を並べるが、合否には使わず新しい baseline にもしない。
- **未実測**: 実機テストは実行していない（GB10・Metal とも）。実測は #4394・#4395。

### #4491 の実装結果（常駐チェーンの系列入力。規範ではない）

- **範囲**: 内部チェーン（ノード列の内部入口 `train_step_device_chain_nodes_with_loss`）が、先頭 Embedding の ids `[batch, seq]` と、先頭 LayerNorm の rank 3 の x `[batch, seq, d]` を学習できるようにした（CPU だけ）。facade の `fit_on` の E1（`contains_resident_unsupported_layer`）・eval チェーン・公開 API は**変えていない**ため、`fit_on` は Embedding を含むモデルを引き続き `Unsupported` で拒否する（#4375・#4388 のテストが通る）。E1 の解除と eval チェーンの系列対応は #4492・#4495 の担当。
- **方式（行空間への平坦化）**: 行優先の `[B, L, d]` と `[B*L, d]` は同じメモリ配置なので、内部バッファ・backend の部品は変えず `rows = B*L` の行空間 `[rows, d]` で通す。view を取る部品（Embedding の ids、LayerNorm の src・x）には先頭ノードだけ平坦化した shape（Embedding は `[rows]`、LayerNorm は `[rows, hidden]`）を渡す。shape 完全一致を要求する MSE の `pred`／`target` へは、所有している `pred`（と再利用する dPred）を `DeviceBuffer::reshape_in_place`（tensor-core。要素数を `checked_mul` で検査し、データ・handle・device・generation は不変。失敗時は self を変えない）で `y` の shape へ付け替えて渡し、dPred は作った直後に `[rows, n_last]` へ戻す。この位置は末尾活性化の backward と最初の dW より前。
- **入力・検査**: ids は `upload_embedding_ids_seq(store, tape, ids, num_embeddings, batch, seq)`（shape `[batch, seq]` と完全一致。判定順・符号化・H2D 1 回は `upload_embedding_ids` と本体を共有）。MSE の `y` は `[B, L, n_last]` を要求し、不一致は `ShapeMismatch`。`B == 0` または `L == 0` は書き込み前の `Unsupported`（poison しない）。**拒否（`InvalidArgument`。encode 前）**: 先頭 Linear の rank 3 の x（従来と同じ文言 `x must be rank 2`）、rank 3 以上の ids・rank 4 以上の x、系列入力 × CrossEntropy（トークン単位の CE は対象外）。系列入力は Graph capture を試さない。
- **P5 の公開入口への影響なし**: 系列入力が受理されるのは先頭が Embedding または LayerNorm のときだけで、どちらもノード列の内部入口からしか作れない。公開入口（`init_device_param_store` ほか）は Linear だけの列で、rank 2 の既存列では部品の呼び出し順・確保・再利用・capture の可否は従来と同じ（付け替えは `y` の shape が `[rows, n_last]` と異なるときだけ）。
- **実測（CPU。Linux x86_64。`cargo test`）**: 参照経路は #4388 と同じ構成で、Linear は `reshape([B*L, d])` → `matmul` → `add(bias)`（`nn::attention::project` と同じ規約）、LayerNorm は rank のまま `Var::layer_norm`、最後に `[B, L, n]` へ戻して `mse_loss`。
  - **チェーン**（`train_step_chain_seq_tests_4491`）: Embedding のみ・Embedding → Linear（None／ReLU／Tanh）→ Linear・Embedding → LayerNorm → Linear・Linear → LayerNorm・末尾 LayerNorm、`padding_idx` つき、先頭 LayerNorm（x `[B, L, D]`）→ Linear → Linear・LayerNorm 単独・Linear → LayerNorm、端の形状（B=1・L=1・語彙 1・幅 1・語彙 300／幅 37 の端数形状）、step ごとに `[B, L]` を替える（rows が同じ `[2, 3] → [3, 2]`・違う `[2, 3] → [2, 4]`）、SGD・momentum・nesterov（weight decay つきを含む）で、step ごとの loss と全パラメータが**すべて bit 一致**した。複合判定（`Cmp::BitOrComposite`）へ切り替えた構成はなく、所有者へ戻す対象はない。有限な loss が 10 step で下がる。
  - **感度確認**: チェーン側の ids を 1 つだけ替える・`[B, L]` の格子を転置した並びで渡すと、同じ比較が bit 不一致で落ちる。
  - **モック単体**（`train_chain.rs`）: 部品が受ける shape（Embedding の ids `[rows]`、LayerNorm の src `[rows, D]`、MSE の `pred`・`target` が `y` の shape、dW 以降は `[rows, n]`）、部品の呼び出し回数が rank 1 の ids と同じこと、rows が同じなら再利用・違えば作り直し、各拒否が encode 前で poison しないこと、`upload_embedding_ids_seq` の検証順。`reshape_in_place` は tensor-core の単体テスト。
- **新規 `unsafe`・依存**: なし。tolerance・baseline・判定式・許可リスト（`api_surface` は `upload_embedding_ids_seq` を内部入口として登録しただけで、再公開の検出を強化した）・CI は変えていない。
- **対象外・申し送り（起票していない）**: MHA と dense ノード（Embedding・Linear・LayerNorm）の混在は学習側で未対応（#4495 の embedding → MHA → linear の結合テストの前提になるが担当の open issue が見当たらない。MHA backward の upstream が行優先だけで直後の Linear の d_input は転置格納のため、部品へ layout 引数を足す変更が要り 2 時間を超える見込み。所有者の割り当てが要る）。先頭 Linear に rank 3 の float 入力を渡す構成は従来どおり `InvalidArgument`（#4495 の E1 は store の生成前にこれを静的に拒否する必要がある）。系列入力での CE（トークン単位）・CUDA／Metal／ROCm の Embedding・LayerNorm 部品と実機 parity（未実装・未実測。§14）・Adam／AdamW のノード版入口（#4490）も対象外。

### #4496 の実装結果（常駐チェーンの残差〈skip 接続〉ノード。規範ではない）

- **範囲**: 内部チェーン（ノード列の内部入口 `train_step_device_chain_nodes_with_loss`）に `ResidentChainNode::Residual { start }` を足した（CPU だけ・MSE・SGD 系）。ノード位置を `r` として `out[r] = in(start) + out[r-1]`（`in(start)` は `start == 0` ならチェーン入力 x、それ以外は `out[start-1]`。加算の左辺は skip で、Tape の `input.add(&attn_out)` と同じ順）。親 #4486 の `add_transformer_encoder`（post-norm）が使う部品のうち、残差だけを担当する。facade の `fit_on` の E1（`contains_resident_unsupported_layer`）・`Sequential` の公開入口（`init_device_param_store` ほか）・eval チェーン・公開 API は**変えていない**（`api_surface` は無変更で green）。
- **backward**: 同形状の加算の VJP として上流勾配 `g_R` を 2 経路へそのまま流す。ブロック出力側は直前ノードが `g_R` を自分の出力勾配として使い、skip 側は skip 元の反復（`start`。`start >= 1`）でブロック先頭ノードの d_input（Linear なら転置格納 `t`・LayerNorm なら行優先 dx）と `g_R + g_prev` に合流する（オペランドの順は Tape の `accumulate(existing = g_R, contribution = g_prev)` と同じ）。合流結果は行優先の新しいバッファで、skip 元ノードの上流勾配になる（skip 元が活性化つき Linear なら合流後に活性化 backward を行優先で掛ける）。`start == 0` は x の勾配を作らないので合流しない。`Op::Add` の bias パターン縮約（`reduce_bias_grad`）とは別物で、縮約はしない。
- **上流勾配の位置規則**: 従来は直後ノードの種別で `t`・`ln_dx`・`gm` の `.last()` を選んでいたが、残差の `g_R` は skip 元の反復まで別バッファが積まれても参照できる必要がある。位置規則を `out_grad_loc`（最終ノード→dPred〈末尾活性化があれば dact〉、skip 元→合流バッファ、直後が Linear→`t`、LayerNorm→dx、残差→その残差の出力勾配）に 1 か所へまとめ、バッファは添字（`GradLoc`）で持つ。Linear・LayerNorm・Embedding だけの列では選ぶバッファ・部品の呼び出し順・引数は従来と同じ（既存のモックテスト全件で確認）。
- **計画段階の拒否**（すべて encode 前・`self` 不変・poison なし）: 先頭ノードの残差・`start >= 自分の位置`（空ブロック）は `InvalidArgument`。先頭が Embedding のときの `start == 0`（skip 元が ids）・直前の残差の位置以下の `start`（入れ子・重なり・同じ skip 元の共有。これを満たせば各 skip 元への合流がちょうど 1 回）・直後が LayerNorm でも列末尾でもない配置・MHA／Conv2d との混在は `Unsupported`。2 経路の幅の不一致は `ShapeMismatch`。**直後を LayerNorm か列末尾に限る理由**: 直後が Linear だと残差出力の勾配が転置格納になり、直前の `Linear(None)` の dW が (Transposed, Transposed) を CPU の GEMM 部品に拒否される。post-norm の encoder（`MHA → 残差 → LayerNorm → FFN → 残差 → LayerNorm`）はこの規則で表せる。`check_node_activation` は「直後が LayerNorm」を「LayerNorm または残差」へ一般化した（Linear だけの列では従来の述語と判定が一致することを固定する既存テストを維持。`check_chain_static_layout`〈facade の E1〉は変えていない）。
- **部品**: tensor-core の `BackendOps::residual_add_device_tracked`・`residual_add_device_into_tracked`（論理形 `[m, n]` の rank 2・Transposed の operand を許す・要素ごとに `a + b` を 1 回だけ・形状は書き込み前に検査・`Err` のとき `out` 不変）。既定は `Unsupported` で CPU だけが実装する。CPU は `CpuBackendOps::add` を呼ぶので（Transposed は演算なしの転置コピーで行優先へ揃える）Tape の `Var::add`・勾配合流と bit 一致する。**forward を実装するバックエンドは合流にも同じ部品が要る**（呼び出し側は forward 用 `PART_RES` と合流用 `PART_RES_MERGE` で能力のラッチを分けるため、片方だけ実装すると書き込み後に `Unsupported` が出うる）。
- **失敗の境界**: forward の加算の `Unsupported` は書き込み前で poison しない（facade の Tape 経路への全体フォールバック条件のまま）。合流の `Unsupported` は書き込み後なので `KernelLaunchFailed` へ変換し poison する（LayerNorm・Embedding backward と同じ扱い）。encode 済みのバッファは失敗経路でも `train_chain_hold` へ退避する。Graph capture は試さない（`capturable` が Linear だけを要求する）。
- **再利用**: forward の加算出力は `outs` の位置スロットを再利用する（再利用鍵の種別コードは 6。dense の 0〜3・conv の 3・4・Flatten 後の Linear の 5 と衝突させない。直後が残差の活性化なし Linear は LayerNorm の直前と同じ種別 1）。**合流バッファは step を跨いで再利用しない**（`ChainKey` は `start` を含まず、幅と種別が同じでも skip 元の位置が違う列で合流の個数・形状を取り違えうるため。`conv_dx` と同じく成否に依らず `hold` へ退避する）。
- **実測（CPU。Linux x86_64。`cargo test`）**: 参照経路は #4491 と同じ構成（Linear は `reshape([rows, d])` → `matmul` → `add(bias)`、LayerNorm は `Var::layer_norm`、残差は `skip.add(&block)`、続けて `mse_loss` → `backward_device_param_store` → `step_device_param_store`）。
  - **部品**（`backend-cpu/tests/residual_add_device_parity.rs`）: RowMajor／Transposed の全 4 組合せ・形状 `1x1`〜`16x33` で `CpuBackendOps::add` と bit 一致、`_into` と確保版の bit 一致、`-0.0`・inf・NaN の IEEE 加算、rank・論理形・`out` の shape の不一致が書き込み前に拒否され `out` が不変。
  - **チェーン**（`train_step_chain_residual_tests_4496`）: (i) `LN → Linear(ReLU) → Linear(None) → Residual{1} → LN`（rank 3 の x）、(ii) skip 元が活性化つき Linear、(iii) `start = 0`（rank 2・rank 3）、(iv) Embedding 始まりの 2 段の残差（1 段目の skip 元は Embedding の出力・2 段目は LayerNorm の出力）、(v) 残差が列末尾、(vi) skip 元が活性化なしの Linear、step ごとに `[B, L]` を替える構成、を SGD・momentum・nesterov（weight decay つき）で、step ごとの loss と全パラメータが**すべて bit 一致**した。複合判定（`Cmp::BitOrComposite`）へ切り替えた構成はなく、所有者へ戻す対象はない。有限な loss が 12 step で下がる。
  - **感度確認**: 参照側だけ残差を落とすと、同じ比較が bit 不一致で落ちる（合流の取りこぼしを検出できる。skip 元の手前にパラメータを持つノードを置いた構成）。
  - **モック単体**（`train_chain.rs`）: 部品の呼び出し順・回数と引数のレイアウト（forward は両方行優先・合流は `g_R` が行優先で `b` がブロック先頭ノードの d_input の格納どおり）、`start == 0` で合流 0 回、残差が列末尾のとき上流勾配が dPred、各拒否が部品の発行前で store が使える状態のまま、forward の `Unsupported` が poison しない・書き込み後の合流の `Unsupported` が `KernelLaunchFailed` で poison される・`train_chain_hold` へ退避、capture を試さない、2 step 目は forward 出力だけ再利用し合流は毎 step 確保、鍵の種別コード、MHA・Conv2d との混在が `Unsupported`。
- **新規 `unsafe`・依存**: なし（safe Rust だけ）。tolerance・baseline・判定式・許可リスト・CI は変えていない。
- **対象外・申し送り（起票していない）**: MHA を挟む残差（`MHA → 残差 → LayerNorm`）は未対応（MHA は `mha_train` の MHA だけの列に限られ、dense ノードとの混在は未担当。#4497 の内部合成の前提になるので所有者の割り当てが要る）。eval チェーン（`evaluate_device_chain_loss`・`predict_device_chain`）の残差対応（#4497・#4498 の validation 付き構成の前提）。残差の直後が LayerNorm 以外の配置（pre-norm など）・入れ子・重なり・同じ skip 元の共有。CUDA・Metal・ROCm の残差加算部品と実機 parity（新しい `unsafe` には §14 の監査と所有者の確認が要る）。合流バッファの step 間再利用と Graph capture。Adam 系のノード版入口（#4490）・`fit_on` の E1 解除（#4498 以降）。

### #4492 の実装結果（eval チェーンの混在列。規範ではない）

- **範囲**: 検証（eval）の内部入口 `evaluate_device_chain_layers` が、LayerNorm・Embedding・MHA と Linear の混在列を forward し、損失（MSE。系列でない列は CrossEntropy も）と予測クラスを返せるようにした（CPU だけ）。層記述 `ResidentChainLayer`（facade が再エクスポートしない内部入口の `#[non_exhaustive]` enum）の末尾へ `LayerNorm`・`Embedding` を足しただけで、公開 API・P5 の公開入口・`contains_resident_unsupported_layer` は変えていない。facade の `fit_on` の判定（`eval_chain_is_buildable`・E1）の拡張は #4495 の担当で、本 issue では触れていない。
- **構造**: 新しい子モジュール `crates/autodiff/src/optim/device_store/dense_seq_eval.rs`。`conv_eval.rs` の変更は variant の追加と先頭の振り分け 1 つだけ。振り分けは「LayerNorm か Embedding を含む」または「MHA と Linear の両方を含む」列を新経路へ回し、Linear だけの列（従来の `evaluate_device_chain_loss_inner`）・Conv2d だけの列（`conv_eval`）・MHA だけの列（`mha_eval`）は従来どおり。新経路は Conv2d との混在を `Unsupported` で拒否する。
- **方式**: #4491 の行空間方式の流用。借用している入力 `x` は `DeviceBufferView` で平坦化した shape（Embedding は `[rows]`・LayerNorm は `[rows, hidden]`）を渡し、所有している中間出力は `reshape_in_place` で付け替える（MHA の直前は `[B, L, E]`、MHA の後の Linear・LayerNorm の直前は `[rows, E]`、損失の直前は系列なら `[B, L, n_last]`）。Linear の `Sigmoid`・`Tanh`・`Gelu` は `Linear(None)` → 活性化部品の 2 段（#4377 と同じ）。
- **CrossEntropy の線引き**: CrossEntropy と予測クラスは**最終出力が rank 2（系列でない列）の列に限る**。ホストの `fit` は class 軸 1 の CE で、デバイスの CE 部品も `[m, C]` と `[m]` しか受けず、学習チェーン（#4491）も系列入力 × CE を拒否しているため、系列列のトークン単位 CE は意味論が未定義（MHA 列の CE は #4489 の結果節のとおり所有者判断待ち）。系列列（ids `[B, L]`・rank 3 の x・MHA を含む列）での CE・予測クラスはデバイス演算の発行前に `InvalidArgument`。
- **拒否（すべて演算の発行前・型付き・poison しない）**: index 1 以降の Embedding・Conv2d との混在・空バッチ（B／L／m が 0）・最終幅 0 は `Unsupported`。生の f32 や CE 目標や別の語彙数の ids ハンドルを Embedding へ渡す・ids／クラス目標ハンドルを Embedding 以外の先頭へ渡す・先頭 Linear に rank 3 の x（学習側と同じ文言 `x must be rank 2`）・LayerNorm の eps が負か NaN・head 数の不正・bias の all-or-none 違反・MSE に ids／クラス目標の y・CE／予測クラスと系列の組合せは `InvalidArgument`。y・weight・bias の形状違いと、系列でない列の後の MHA は `ShapeMismatch`。
- **既存テストの意図した変更**: 旧仕様で `Unsupported` を固定していた「MHA と Linear の混在」を、`mha_device_parity.rs`・`train_chain.rs` のモックで新仕様に直した（`[mha, lin]` は静的検査を通り、モックでは MHA 部品の `Unsupported` がそのまま返る。`[lin, mha]` は先頭 Linear の rank 3 の x で `InvalidArgument`）。Conv2d との混在は従来どおり `Unsupported`。
- **実測（CPU。Linux x86_64。`cargo test`。`crates/backend-cpu/tests/dense_seq_eval_device_parity.rs`）**: 参照経路は同じ CPU の Tape で、Embedding は `Var::embedding`、Linear は `[rows, k]` へ `reshape` → `matmul` → `add` → 活性化、LayerNorm は rank のまま `Var::layer_norm`、MHA は `MultiheadAttentionVars::forward`、損失は `mse_loss`／`cross_entropy_loss(class_dim = 1, Mean)`。16 構成（系列でない列の CE と予測クラス〈予測クラスはホストの argmax と直接比較〉・系列列の MSE・Linear → MHA・MHA の連続・Embedding 単独と `padding_idx`・B=1／L=1／H=1／E=H／語彙 1／幅 37・γ／β／bias の省略）で、loss と logits が**すべて bit 一致**した。複合判定へ切り替えた構成はなく、所有者へ戻す対象はない。感度確認（チェーン側の ids を 1 つ替えると bit 不一致になる）と、成功後・拒否後の params 不変・store の非 poison も固定した。
- **新規 `unsafe`・依存**: なし。tolerance・baseline・判定式・許可リスト（`api_surface`）・CI は変えていない。
- **対象外・申し送り（起票していない）**: facade の `fit_on` の E1（`DeviceFitCaps` の層フラグ・`eval_chain_is_buildable`・`Sequential` から層記述への写像）は #4495。学習チェーンの MHA と dense ノードの混在は未対応のまま（#4491 の申し送りと同じ。所有者の割り当てが要る）。系列列での CE は意味論の決定が要る（MHA 列の CE は #4489 の結果節のとおり所有者判断待ち）。CUDA・Metal・ROCm の LayerNorm・Embedding・MHA forward 部品は未実装で実機 parity も未実測。#4493（同じファイルの Conv 系の拡張）とは並行で、後にマージする側が `conv_eval.rs` の enum・振り分け・モジュール doc の衝突を解決する。

### #4489 の実装結果（Conv2d 列の CrossEntropy。規範ではない）

- **範囲**: 学習チェーンのノード列入口で、`Conv2d`・`MaxPool2d` → `Flatten` → `Linear` で終わる列（最終出力が rank 2）に CrossEntropy（mean）を通した（CPU だけ）。目標は `upload_class_targets` のハンドルで、検査は dense と共有する `check_class_target_handle`（shape `[N]`・検証済みハンドル・C が最終 Linear の幅）。部品は dense と同じ `PART_CE`・`PART_CE_BWD`（`cross_entropy_loss_device_*`・`cross_entropy_loss_backward_device_*`）。Flatten なしで終わる列（最終出力が rank 4）の CE は演算発行前に `InvalidArgument`。Graph capture・Adam 系は対象外のまま。
- **実測（CPU。Linux x86_64。`cargo test`。facade の `train_step_chain_conv_ce_tests_4489`）**: 参照経路は同じ CPU の Tape（`conv2d`・`max_pool2d`・`flatten`・`matmul`・`add`・`relu`・`cross_entropy_loss(.., 1, Mean)`）。Conv→Flatten→Linear・Conv→Pool→Flatten→Linear・Conv→Pool→Conv→Pool→Flatten→Linear→Linear・N=1／C=2・bias なし・groups あり、SGD・momentum・nesterov、各 3 step で、loss・勾配・更新後パラメータがすべて bit 一致（`Cmp::BitExact`）。複合判定へ切り替えた構成はない。tolerance・baseline・判定式は変えていない。感度テスト（目標を 1 つ変えると不一致で落ちる）と、10 step で loss が下がることも確認した。
- **MHA 列の CE は未達**: MHA の学習経路は MHA だけの列で出力は常に rank 3 `[B, L, E]`。rank 2 の logits に届く構成がなく、トークン単位 CE の意味論（class 軸・目標 `[B, L]` の扱い・ホスト `fit` との等価性）は未定義で、MHA→Linear の混在は部品への layout 引数の追加が要る。所有者の決定は得ていないため、既存の発行前拒否（`InvalidArgument`）を維持した。所有者判断の 2 択: (a) トークン単位 CE の意味論を決める、(b) 学習チェーンの MHA→Flatten／pool→Linear の混在を担当する sub-issue を割り当てる。#4495 の `fit_on` 結合テストはこれに依存する。
- **未検証**: CUDA・Metal・ROCm（Conv 部品が未実装で、同一デバイス比較は成立しない）。
- **新規 `unsafe`・依存**: なし。公開 API・`api_surface` の許可リスト・CI は変えていない。

### #4493 の実装結果（eval チェーンの MaxPool2d・Flatten・Conv2d→Linear 混在列。規範ではない）

- **範囲**: 検証（eval）の内部入口 `evaluate_device_chain_layers` が、Conv2d・MaxPool2d の並びと、Flatten（`(1, 3)`）1 回＋Linear の並びを forward し、損失と予測クラスを返せるようにした（CPU だけ）。層記述 `ResidentChainLayer`（内部入口の `#[non_exhaustive]` enum）の末尾へ `MaxPool2d { params }`・`Flatten { start_dim, end_dim }` を足しただけで、公開 API・P5 の公開入口・`contains_resident_unsupported_layer` は変えていない。facade の `fit_on` の E1・`eval_chain_is_buildable`・`Sequential` から層記述への写像は A6 #4494 の担当で触れていない。
- **場所**: `crates/autodiff/src/optim/device_store/conv_eval.rs`。`plan_conv_chain`・`run_conv_chain` を一般化し、位置の状態機械は学習側 `plan_conv_train_chain` の `ChainPos` と同じ規則にした（eval と学習の受理範囲を揃える）。
- **素通りの防止**: 振り分けは `has_conv`（Conv2d の有無）から `has_conv_family`（Conv2d・MaxPool2d・Flatten のいずれか）へ変えた。Conv2d の有無のままだと `[Flatten, Linear]` や `[MaxPool2d, Linear]` が Linear だけの列として黙って評価される。Linear だけの列の `filter_map` も、Linear 以外を `None` で落とさず内部エラーにした。`dense_seq_eval`・`mha_eval` の振り分け順は不変で、LN・Emb・MHA と Conv 系の混在は従来どおり `Unsupported`。
- **受理集合**: 先頭は Conv2d。MaxPool2d は Conv 領域（Conv2d・MaxPool2d の直後）にだけ置ける。Flatten は Conv 領域の直後に 1 回だけで、直後に Linear が要る。Flatten なしの Conv2d→Linear・先頭の MaxPool2d／Flatten／Linear・Flatten で終わる列・2 回目の Flatten・Flatten の後の Conv2d／MaxPool2d・`(1, 3)` 以外の Flatten・`None`／`Relu` 以外の活性化は `Unsupported`。末尾の `Relu` は、従来の eval の Conv 列が許していたため許す。
- **CE・予測クラスの線引き**: 最終出力が rank 2（Linear 終わり）の列は MSE・CrossEntropy（`upload_class_targets` のハンドル）・予測クラスを受ける。rank 4（Conv・Pool 終わり）の列の CE・予測クラスは `InvalidArgument`（MSE のみ）。MSE に ids・クラス目標ハンドルを渡す誤用も `InvalidArgument`。`download_many` は 1 回で、順序は loss → classes → logits。
- **実測（CPU。Linux x86_64。`crates/backend-cpu/tests/conv_eval_mixed_device_parity.rs`）**: 参照経路は同じ CPU の Tape で、`Var::conv2d`・`max_pool2d`・`flatten(1, 3)`・`matmul`・`add`・活性化・`mse_loss`／`cross_entropy_loss`。11 構成（rank 4 終わりの MSE・Pool の連続・Conv→Flatten→Linear・Conv→Pool→Flatten→Linear→Linear・Conv→Pool→Conv→Pool→Flatten→Linear の CE・bias なし・出力幅 1・N=1・Pool 出力 1×1・groups=2・stride≠kernel と padding の Pool・y に NaN）で、loss と logits が**すべて bit 一致**し、予測クラスはホストの argmax と一致した。複合判定へ切り替えた構成はなく、所有者へ戻す対象はない。別の x で loss が変わること（比較が空振りでない）、成功後・拒否後の params 不変・拒否後の再評価が成功すること（非 poison）も固定した。モック（`train_chain.rs`）では、Conv 系を含む列が Linear だけの列として素通りしないことを固定した。
- **新規 `unsafe`・依存**: なし。tolerance・baseline・判定式・許可リスト（`api_surface`）・CI は変えていない。
- **未検証・対象外（起票していない）**: CUDA・Metal・ROCm の Conv・Pool forward 部品は未実装（既定の `Unsupported`）で、GPU の同一デバイス比較は未検証。facade の `fit_on` への結線は #4494。Flatten の他の次元・位置、Flatten 後の Sigmoid・Tanh・GELU、LN・Emb・MHA と Conv 系の混在は対象外。

### #4494 の実装結果（fit_on の E1 を CNN 層について CPU で解除。規範ではない）

- **範囲**: `fit_on` 系の E1（静的事前検査）が、`Conv2d`・`MaxPool2d`・`Flatten` を含むモデルを **CPU デバイスだけ**通すようにした（親 #4485 の A6。承認記録 #4361 コメント 7088709078）。更新は **SGD〈momentum = 0〉だけ**で、Adam・AdamW の CNN は #4490（所有者承認待ち）まで E1 で `Unsupported` に固定した。CUDA・Metal・ROCm は、デバイス能力の層フラグで store 生成前に拒否する（解除は #4510・#4521）。公開 API・`api_surface` の許可リスト・P5 の公開入口（`init_device_param_store` ほか）と `contains_resident_unsupported_layer` の挙動は変えていない。
- **場所**: 計画型と静的検査は `crates/facade/src/compat/sequential/fit_on_precheck.rs`（`FitOnRoute`・`FitOnConvNode`・`DeviceFitCaps.cnn_layers`・`check_device_layers`・`init_fit_on_param_store`）。学習 step と検証の結線は `crates/facade/src/compat/training/fit_on_loop.rs`（ノード列は `train_step_device_chain_nodes_with_loss`、検証は `evaluate_device_chain_layers`。内部名の参照はこのファイルに閉じ、`api_surface` は変えない）。`contains_resident_unsupported_layer` は 1 層の述語 `layer_is_resident_unsupported(layer, allow_cnn)` へ括り出した（`allow_cnn = false` が従来と同じ挙動）。fit_on の CNN 経路だけが `true` を使う。
- **経路**: Conv2d・MaxPool2d・Flatten のいずれかを含む計画は CNN 経路（`FitOnRoute::Conv`）になり、含まない計画は従来の dense 経路のまま（`steps`・`check_chain_static`・`init_device_param_store` を使う。bit 同一）。
- **静的規則（store・データなし）**: 先頭は Conv2d。Conv2d・Linear の直後の活性化は ReLU だけ。MaxPool2d は Conv 領域にだけ置ける。Flatten は `(1, 3)` を 1 回だけ、Conv 領域の直後に置き、直後に Linear が 1 つ以上要る。Flatten 後の Conv2d・MaxPool2d、Flatten なしの Conv→Linear、最終 Linear の幅 0 は拒否する。dense の `check_chain_static_layout` は使わない（CNN の Linear 領域では活性化のない中間 Linear が合法なため）。理由文は層種名と位置を含む。
- **CE と rank 4 終わりの扱い**: E1 では拒否しない（§6: 静的に判定できるのは未対応の構成で、ホストにも出る形状エラーは既存のエラーを優先する）。rank 4 終わりのモデルに CE を使うと、`fit` は `Shape` エラー、`fit_on` は `fit_on_prepare_targets` の `InvalidArgument`（出力が rank 2 でない）になり、**variant は異なる**（どちらも書き込み前に失敗し重みは変わらない）。metrics は CE の `Tensor<i32>` が前提で、既存の検査が先に拒否する。
- **MaxPool2d の padding・dilation**: `padding = [1, 1]`・`stride = [2, 2]`・`kernel = [3, 3]` の MaxPool2d を含む構成が CPU のチェーンで 1 epoch 学習できることを確かめた（`accepted_structures_actually_train_on_the_chain`）。E1 で静的に拒否する必要はなく、拒否していない。
- **実測（CPU。Linux x86_64。`crates/facade/src/compat/training/fit_on_cnn_tests_4494.rs`）**: モデルは `conv2d(1→2, 3×3)+ReLU → conv2d(2→3, 3×3, padding 1)+ReLU → max_pool2d(2) → flatten(1, 3) → linear(12→out)`、学習 10 行・batch 4（端数バッチあり）・3 epoch。参照は同じ CPU の独立した Tape 経路（`register_resident_leaves` → `Var::conv2d`・`relu`・`max_pool2d`・`flatten`・`matmul`・`add` → `mse_loss`／`cross_entropy_loss` → `backward_device_param_store` → `step_device_param_store`）。MSE（shuffle の有無）・CE（StepLr・shuffle の有無）・検証データ付き（CE＋Accuracy・MSE）の全構成で、step ごとの loss・勾配、`History.loss`・`val_loss`、最終パラメータ、`predict`、検証 logits が**すべて bit 一致**した。検証の予測クラスは参照の argmax と直接一致した（§10 (iii)）。REQ-2 判定へ切り替えた構成はなく、所有者へ戻す対象はない。`EarlyStopping`（`restore_best_weights`）の停止 epoch と復元重み、`ModelCheckpoint` の保存重みも参照の epoch と一致した。CPU 版 `fit` との比較は短い学習（2 epoch）の `History` が REQ-2 統一複合判定を満たし、長い学習（15 epoch）は合否に使わず `FIT_ON_PARITY_CNN` の 1 行で観測した（決定 4。この環境では両方 REQ-2 内）。
- **新規 `unsafe`・依存**: なし。tolerance・baseline・判定式・許可リスト・CI は変えていない。
- **未検証・対象外（起票していない）**: CUDA・Metal・ROCm の Conv・Pool 常駐部品は未実装で、GPU の `fit_on` は E1 で `Unsupported` のまま（#4510・#4521）。Adam・AdamW の CNN は #4490。LayerNorm・Embedding・MultiheadAttention と Conv 系の混在は #4495。Flatten の他の次元・位置、Flatten 後の Sigmoid・Tanh・GELU、MaxPool2d 以外のプーリング、`_into`・Graph capture は対象外。

### #4495 の実装結果（fit_on の E1 を LayerNorm・Embedding・MHA について CPU で解除。規範ではない）

- **範囲**: `fit_on` 系の E1 が、LayerNorm・Embedding・MultiheadAttention（`batch_first = true`）を含むモデルを `Device::Cpu` に限って受理する。CUDA・Metal・ROCm は `DeviceFitCaps` の層フラグ（`layer_norm`・`embedding`・`multihead_attention`）が false のまま E1 で拒否する（CUDA は #4510、Metal は #4521 で true にする。実機は未実測）。所有者決定（2026-11-27）の CPU → CUDA → Metal の順の段階解除に沿う。
- **受理する構成（ノード経路）**: (1) Embedding（先頭だけ。x は ids の f32 整数値で rank 1 か 2）／先頭 LayerNorm（x は rank 2 か 3）／先頭 Linear に続く Linear（直後の活性化 1 つ。直後が LayerNorm なら活性化なしも可）と LayerNorm の列。(2) MHA だけの列（x・y は rank 3）。損失は MSE。CrossEntropy は最終出力が rank 2 の構成だけ。optimizer は SGD（`momentum = 0`）だけ。
- **拒否する構成（store を作る前に `Unsupported`）**: MHA と Linear・LayerNorm・Embedding の混在、先頭以外の Embedding、LayerNorm・Embedding・MHA の直後の活性化、系列出力（rank 3）や MHA 列と CrossEntropy の組合せ、ids が rank 3 以上の Embedding、rank 2・3 以外の x の先頭 LayerNorm、語彙数が 2^24 を超える Embedding、Adam・AdamW。ホストの forward が拒否する shape は E1 で先取りせず、バッチごとの `host_forward_shape_check`（Embedding・LayerNorm・MHA の検査を追加）が `fit` と同じバッチ位置で返す。ids の不正値（非有限・非整数・負・`i32::MAX` 超）は autodiff の `ids_from_f32`（`pub(crate)`）と同じ判定順・文言を facade に写して返す。範囲外は `upload_embedding_ids*` が `Var::embedding` と同じ文言で返す。
- **構造**: 新設 `crates/facade/src/compat/sequential/fit_on_nodes.rs`（計画型 `FitOnNode`・チェーンの静的規則の写しの `validate_nodes`・ids 変換）。葉からノード・層記述への写像 `chain_nodes`・`chain_layers` は、内部入口の型を参照してよい facade ファイルを `api_surface` が固定しているため `training/fit_on_loop.rs` に置いた（許可リストは変えていない）。`FitOnLayerPlan` に `nodes: Option<Vec<FitOnNode>>` を足し、Linear だけのモデルは従来どおり `nodes = None` で挙動を変えない。`fit_on_loop.rs` は学習 step・検証をノード経路で分岐し、本番入口 `train_step_device_chain_nodes_with_loss`・`evaluate_device_chain_layers` を直接呼ぶ（`FitOnHooks`・`FitOnChainRunner` の型は変えない）。常駐 store は fit_on 専用の `init_fit_on_param_store`（ノード経路は fit_on 専用の拒否判定 `contains_fit_on_unsupported_layer` を通す）で作り、**P5 の公開入口 `init_device_param_store`・`contains_resident_unsupported_layer` の拒否は変えない**。autodiff への変更・新規 `pub`・`unsafe`・依存は無い。
- **実測（CPU。Linux x86_64。`cargo test -p fandhe-ai --lib fit_on_seq_layers_tests_4495`）**: 参照はホストの CPU `fit`（同じシード・同じ初期重み）。A（Embedding→Linear(ReLU)→LayerNorm→Linear の CE・検証・metrics）・B（Embedding〈padding_idx〉→LayerNorm→LayerNorm の系列 MSE）・C（先頭 LayerNorm→Linear(Tanh)→Linear、先頭 LayerNorm の rank 3）・D（MHA→MHA）を、shuffle なし・あり、端数バッチ、drop_last で比べ、History・実バッチ列・最終パラメータ・検証バッチごとの logits が REQ-2 統一複合判定を満たし、実バッチ列は一致した。**最終パラメータはすべての構成で bit 一致**（A 7/7・B 5/5・C 6/6・D 16/16 件。合否には使わず `FIT_ON_SEQ_4495` 行へ出力）。予測クラスは首位の許容区間が分離する検証バッチだけ完全一致を要求し、EarlyStopping の停止 epoch は改善判定の列が一致するときだけ比べた。tolerance・判定式・baseline は変えていない。
- **満たせていない受け入れ条件（所有者の対応が要る。起票していない）**: 「embedding→MHA→linear 系の `fit_on` 結合テスト」は **未達**。学習チェーンが MHA だけの列しか受けず（`mha_train.rs`）、MHA と dense ノードの混在が要る（BackendOps の layout 引数の追加が必要で、#4491 の申し送りと同じく所有者の割り当てが要る）。さらに、(a) 系列出力のトークン単位 CE の意味論が未定（#4489）、(b) ホストの `Linear` が rank 3 を拒否するため系列分類は Embedding→MHA→`Mean`→Linear になり、`Mean` プーリングは常駐チェーンにない。この境界は `chain_unsupported_configs_are_rejected_by_e1_before_any_write` が `Embedding → MHA → Linear` の E1 拒否として固定している（混在が実装されたらこのテストを更新する）。
- **Adam・AdamW のノード版**は #4490 の承認後（本 issue では SGD だけ。E1 が理由文に「SGD だけ対応」と書いて拒否する）。
- **#4494（Conv 系の E1 解除）との関係**: 同じ基盤（`FitOnLayerPlan`・`DeviceFitCaps`・`fit_on_loop.rs` の学習 step の分岐）を変えたため、後でマージした本 PR が衝突を解消した。CNN 経路は `FitOnRoute::Conv`（`route`）、ノード経路は `nodes: Some(..)`（`route` は `Dense` のまま）で、別の経路として並ぶ。Conv 系と LayerNorm・Embedding・MHA を同じモデルに置く構成は E1 が `Unsupported` で拒否する。
- **未検証**: CUDA・Metal・ROCm（層フラグ false のまま。実機は未実測）。E1 が拒否する構成の一部（MHA の混在・活性化の位置規則など）は、チェーンの規則を読んで facade へ写したもので、拒否側をチェーンの実判定と突き合わせるテストは未整備（受理側は全構成が実チェーンで学習できることを実測）。ホストの LayerNorm・MHA の shape 不一致は E1 側で同じ型（`Shape`）で返すが、variant の中身までの一致は固定していない。

### #4536 の実装結果（常駐チェーンで MHA と Linear・LayerNorm・Embedding・Flatten を混在。規範ではない）

- **範囲**: 常駐学習チェーン（`crates/autodiff/src/optim/device_store/train_chain/mha_train.rs`）が、MHA を 1 つ以上含み、MHA・Linear・LayerNorm・Embedding・Flatten(1, 2) で組んだ列を CPU で学習できるようにした（損失は MSE〈mean〉・更新は SGD）。あわせて `fit_on` の E1 が、CPU デバイスに限ってその混在モデルを受理する（#4495 の未達分「embedding→MHA→linear 系の `fit_on` 結合テスト」を引き継ぐ）。CUDA・Metal・ROCm は `DeviceFitCaps` の層フラグが false のまま拒否する。P5 の公開入口・`contains_resident_unsupported_layer`・`api_surface` の許可リスト・公開 API は変えていない。
- **方式（BackendOps を変えない）**: #4495 の申し送りにあった「layout 引数の追加」は要らなかった。#4385（`conv_train.rs`）と同じ部品で、全体を**行優先**で通す。Linear の dW は `gemm_fp32_strict_into_device_tracked(src, Transposed, g, RowMajor)`、dX は `gemm_resident_lhs_device_tracked(g, W, Transposed)` の行優先 `[rows, k]`。LayerNorm・Embedding・ReLU マスクの backward は既存の `g_layout` 引数へ `RowMajor` を渡す。MHA の部品は `&DeviceBuffer` を取るので、直前に所有バッファを `reshape_in_place`（metadata のみ）で `[B, L, E]` へ付け替える。系列の領域は行空間 `[B*L, d]` で扱い、Flatten(1, 2) は計画上の層にせず次の層の入力 shape `[B, L*d]` として吸収する。
- **受理する構成（チェーン）**: 先頭は Embedding（ids `[B, L]`）・LayerNorm（rank 3 の x）・MHA。Linear の活性化は `None`・`Relu`（末尾の `Relu` は `allow_final_activation` に従う）。Flatten は系列領域で 1 回だけで、直後に Linear か LayerNorm が要り、後ろに MHA は置けない。ホストの `nn::Linear` は rank 3 を拒否するため、`fit_on` で通る「embedding→MHA→linear」は `Embedding → MHA → Flatten(1, 2) → Linear`（y は `[B, n]`）。トークンごとの `Embedding → MHA → Linear`（行空間）はチェーン単体では学習でき、`fit_on` ではホストの `fit` と同じ `Shape` エラーを最初の更新より前に返す。
- **拒否する構成（デバイス演算の発行前・`self` 不変の型付きエラー）**: Conv2d・MaxPool2d との混在（Residual は #4497 で受理に変わった）、CrossEntropy（`InvalidArgument`。トークン単位 CE は #4537）、Adam 系、Linear の Sigmoid・Tanh・Gelu、Flatten の他の次元・2 回目・先頭・末尾・MHA の前、MHA を含まない列の Flatten、先頭 Linear、検証済み ids でない x、パラメータの被覆の不足と重複（weight tying）、y の shape の不一致。書き込み後の `Unsupported` は `KernelLaunchFailed` へ変換して poison し、encode 済みバッファは `train_chain_hold` へ退避する（従来の契約）。
- **E1（facade）**: `Flatten` をノード計画に加え（`FitOnNode::Flatten`）、ノード層と同居する Flatten は CNN 経路ではなくノード経路で扱う（Conv2d・MaxPool2d とノード層の同居は従来どおり `Unsupported`）。`validate_nodes` は MHA 列の規則（Flatten の位置・次元・回数、Linear の活性化）をチェーンの規則の写しとして持つ。`eval_chain_is_buildable` は Flatten を含むノード計画で偽を返し、**検証データ付きの `fit_on` は store を作る前に `Unsupported`**（eval チェーンは MHA と Flatten の混在を受けない。1 epoch 目の更新後に eval で落ちるのを防ぐ）。MHA 列の CrossEntropy は E1 でも `Unsupported`。
- **実測（CPU。Linux x86_64）**: `crates/backend-cpu/tests/mha_mixed_train_chain_parity.rs`。参照は同じ CPU の独立した Tape 経路（`Var::embedding`・`MultiheadAttentionVars::forward`・`reshape`→`matmul`→`add`→活性化・`layer_norm`・`flatten(1, 2)`→`mse_loss`→`backward`→`step`）。Embedding→MHA→Linear（トークンごと。`B=1・L=1` の端を含み step ごとに `(B, L)` を替える）、Embedding→MHA→Flatten→Linear(ReLU)→Linear（plain・momentum・nesterov＋weight decay）、LayerNorm→MHA→LayerNorm→Linear、Embedding→Linear(ReLU)→MHA→LayerNorm、MHA→MHA→Flatten→LayerNorm→Linear、Embedding〈padding_idx〉→LayerNorm→bias なし MHA→Flatten→bias なし Linear、末尾 Linear(ReLU) で、step ごとの loss・全パラメータ勾配・最終パラメータが**すべて bit 一致**した。REQ-2 判定へ切り替えた構成はなく、所有者へ戻す対象はない。`fit_on` は `crates/facade/src/compat/training/fit_on_mha_mix_tests_4536.rs` で、ホストの CPU `fit` と同じシード・同じデータの `History`・実バッチ列・最終パラメータが REQ-2 統一複合判定を満たすことを確かめた（shuffle なし・あり・端数バッチ・`drop_last`）。tolerance・判定式・baseline は変えていない。
- **新規 `unsafe`・依存**: なし。
- **未検証・対象外（起票していない）**: 系列出力・MHA 列の CrossEntropy（#4537）、eval チェーンの MHA と Flatten の混在（`dense_seq_eval` の Flatten 対応まで E1 が検証データ付きを拒否する）、Mean・GlobalPool 等のプーリング、MHA 列の Linear の Sigmoid・Tanh・Gelu、MHA と Residual・Conv2d・MaxPool2d の混在、Adam・AdamW（#4490）、CUDA・Metal・ROCm の部品と実機 parity、`_into`・Graph capture・確保の再利用。

### #4497 の実装結果（常駐チェーンで TransformerEncoderLayer を内部合成で学習。規範ではない）

- **範囲**: `TransformerEncoderLayer` 1 層を、既存のノード variant だけで表した 7 ノード列 `MultiheadAttention → Residual{start=k} → LayerNorm → Linear(Relu) → Linear(None) → Residual{start=k+3} → LayerNorm`（post-norm・dropout = 0。`k` は先行ノードの数）として常駐チェーンで forward・backward・SGD 更新できるようにした（CPU・MSE・SGD 系）。変更は `mha_train.rs` に `MixOp::Residual { start }` を足したことだけで、新しい pub・variant・依存・`unsafe` はない。facade の本番コード（`sequential.rs`・`fit_on_*`・`training/*`）・P5 の公開入口・`contains_resident_unsupported_layer`・`api_surface` は変えていない。**`fit_on` の E1 の解除・`FitOnNode` への Residual の写し・TEL からノード列への展開・M2 の反転は #4498 の担当**で、本 issue では `Sequential::add_transformer_encoder` は引き続き `fit_on` で `Unsupported`。
- **方式**: 計画段階の規則は dense チェーン（`train_chain.rs`）の Residual と同じ順・同じエラー種別（`i == 0`・`start >= i` は `InvalidArgument`、先頭 Embedding で `start == 0`・入れ子や重なり・直後が LayerNorm でも列末尾でもない残差は `Unsupported`、2 経路の幅の不一致は `ShapeMismatch`）に、MHA 列固有の規則として **Flatten より後ろの残差は `Unsupported`**（ノードの添字と層の添字を一致させるため）を足した。残差の forward は確保版の `residual_add_device_tracked` だけを使い（`_into`・新しい `PART_*` ラッチ・step を跨ぐ再利用は使わない）、skip 側・ブロック側の view は**明示 shape `[rows, 幅]`** で作る（MHA の前後で所有バッファが rank 3 に付け替わっていても、残差部品は rank 2 しか受けないため）。加算の左辺は skip（Tape の `input.add(&attn_out)` と同じ順）。backward は「上流勾配は最終層なら dPred、それ以外は `dxs.last()`」という暗黙の規約を、添字で持つ所在（`Up`）に置き換えた（挙動不変。既存のモックテストは全件そのまま通る）。残差ノードは部品を呼ばず、受けた上流勾配 `g_R` を控え、skip 元（`start == i`、`start >= 1`）でノード `i` の d_input と `g_R + d_input`（Tape の `accumulate(existing = g_R, contribution = d_input)` と同じ順）に合流する。
- **失敗の境界（A08）**: forward の残差の `Unsupported` は書き込み前なので poison しない（CUDA・Metal・ROCm は残差部品が既定の `Unsupported` でここで止まる）。合流の `Unsupported` は勾配書き込み後なので `KernelLaunchFailed` へ変換して poison する。中間バッファ（合流バッファを含む）はすべて `MhaScratch` に入れ、`train_chain_hold` へ退避する。
- **実測（CPU。Linux x86_64）**: `crates/backend-cpu/tests/transformer_encoder_train_chain_parity.rs`。参照は同じ CPU の独立した Tape 経路（`MultiheadAttentionVars::forward(cur, cur, cur)`・`Var::add`〈skip が左辺〉・`reshape`→`matmul`→`add`→活性化・`layer_norm`→`mse_loss`→`backward`→`step`）で、チェーンの部品を共有しない。この参照が TEL の意味論と同じ計算であることは、同じパラメータから作った `TransformerEncoderLayer::bind(..).forward` の loss と全 16 パラメータの勾配との bit 一致で固定した。
  - **bit 一致した構成**（step ごとの loss・全勾配・最終パラメータ）: TEL 単独（head 数 1・2・4、bias あり・なし、`B=1・L=1` の端を含み step ごとに `(B, L)` を替える）、TEL→Linear、TEL→Flatten→Linear(ReLU)→Linear、momentum・nesterov＋weight decay の SGD。
  - **REQ-2 統一複合判定へ切り替えた構成**: MHA を先頭に持つブロックの skip 元より前にパラメータがある列（Embedding→TEL〈padding_idx あり・なし〉、LayerNorm→TEL、TEL×2〈Embedding→TEL→TEL→Flatten→Linear を含む〉）。理由は結合順の違いで、Tape は skip 元の勾配を `((g_R + dv) + dk) + dq` の順に累積するのに対し、チェーンは MHA backward 部品の内部で `(dv + dk) + dq`（`ops_train_chain_mha.rs`）を作ってから `g_R + (…)` と合流する。MHA backward 部品の和の順・引数・合流のオペランドの順は変えていない。切り替えたのは skip 元より前のパラメータの勾配と、2 step 目以降の loss・勾配・パラメータだけで、**step 0 の loss と skip 元より後ろのパラメータの勾配・更新後の値は bit で比べ続けている**。`fandhe_ai_backend_cpu::compare` の fail は全構成で 0。定数（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・判定式は変えていない。
  - 実測値（REQ-2 で比べた要素のみ。`compared` は比べた要素数、`differing` は bit が違った要素数）: emb-tel〈padding_idx なし〉compared=1822・differing=26・最大絶対誤差 7.45e-9・最大相対誤差 8.38e-6、emb-tel〈padding_idx=1〉compared=1822・differing=24・同 7.45e-9・8.38e-6、ln-tel compared=1662・differing=22・同 7.45e-9・1.34e-6、tel-tel compared=3726・differing=2045・同 8.94e-8・1.91、emb-tel-tel-flat-lin compared=2925・differing=1357・同 1.30e-7・1.82（相対誤差が大きい要素は絶対誤差が 1e-5 未満で救済された値）。
  - 感度確認: 参照側だけ残差を 1 本落とすと loss の時点で不一致になる（テストで固定）。
- **モックテスト**（`mha_train.rs`）: TEL 1 層の部品の呼び出し順（forward の残差 2 回・合流 1 回〈`start == 0` は合流しない〉・各部品へ渡る明示 shape `[rows, 幅]`）、2 層重ね、末尾の残差（上流勾配が dPred）と Embedding 出力への合流、計画段階の拒否（全件で部品呼び出し 0・`step_count` 不変・非 poison）、forward の残差の `Unsupported`（書き込み前・非 poison）、合流の `Unsupported`（`KernelLaunchFailed`・poison）。#4536 のテストにあった「MHA との Residual 混在は `Unsupported`」の拒否の確認は、被覆漏れで拒否されていただけで残差の検査を見ていなかったため、上の不正配置のケースへ置き換えた。
- **対象外・申し送り（起票していない）**: `fit_on` の E1 解除・`FitOnNode` への Residual の写し・TEL→ノード列の展開・slot の対応付け（TEL の `named_parameters` の順は self_attn → linear1 → linear2 → norm1 → norm2 で、ノード順とは違う）・M2 の反転 → #4498。eval チェーン（`mha_eval.rs`・`dense_seq_eval.rs`）は残差を受けないため、#4498 では TEL を含むモデルへの検証データ付き `fit_on` を E1 で拒否するか、別 issue で eval に残差を足す必要がある。Mean（系列平均）→ #4499。CUDA・Metal・ROCm の残差部品と実機 parity（新しい `unsafe` には §14 の監査と所有者の確認が要る）。Flatten より後ろの残差・pre-norm・入れ子の残差。MHA 列の CrossEntropy（#4537）。Adam 系（#4490）。`_into`・Graph capture・バッファの再利用。skip 元より前にパラメータがある構成を bit 一致にするには MHA backward 部品の契約変更（dx の初期値を受ける等）が要り、所有者の判断事項になる。
- **記録の食い違い**: #4497 の本文と承認コメントは「`docs/compat-api-scope.md` の §9 の表」と書くが、同ファイルに §9 はなく、「保留・`Unsupported`・判断 9」の行を持つ表は本記録の §9 である。そのため本記録の §9 を改めた。`compat-api-scope.md` は変えていない（l.232 の「デバイス常駐経路は fail-closed 拒否のまま」は P5 の公開入口と E1 については #4497 の後も事実のまま）。

### #4498 の実装結果（fit_on の E1 を TransformerEncoderLayer〈Mean を含まない構成〉について CPU で解除。規範ではない）

- **範囲**: `add_transformer_encoder`（層型 `TransformerEncoderLayer`）を含み Mean を含まないモデルを、`Device::Cpu` の `fit_on` で SGD（`momentum = 0`）・`Mse`・検証データなしで学習できるようにした。計画型に `FitOnNode::TransformerEncoder`（まとまり 1 ノード）を足し、チェーン入力の組み立て（`fit_on_loop::chain_nodes`）の中だけで 7 ノード列（#4497）へ展開する。`DeviceFitCaps` に専用フラグ `transformer_encoder` を足し、CPU だけ true（`multihead_attention && layer_norm` から導出しない。#4510・#4521 で CUDA・Metal の MHA・LayerNorm が開いても、残差部品のない TEL が黙って開かないため）。MHA 系の述語は `has_mha_chain_node` に 1 か所へ集め、Linear の活性化規則・CE の拒否・Adam 系の拒否・Flatten の後ろの配置の拒否が MHA と TEL で同じ判定になる。`contains_fit_on_unsupported_layer`（fit_on 専用）から TEL だけを外し、`contains_resident_unsupported_layer`・P5 の公開入口は変えていない（`init_device_param_store` は TEL を拒否したまま。テストで固定）。新しい unsafe・依存・pub はない。
- **slot の対応付け**: 葉は `named_parameters` の順（self_attn〈q・k・v・out の各 weight・bias〉→ linear1 → linear2 → norm1 → norm2）に並び、ノード順（MHA → Residual → norm1 → linear1 → linear2 → Residual → norm2）とは違うため、`chain_nodes` の TEL の腕は先に葉を名前付きで取り出してからノードを組む。skip 元 `k` は展開前に出力済みのノード数（Flatten より後ろの TEL は E1 が拒否するので、チェーンのノード添字と一致する）。
- **eval（検証データ）**: eval チェーン（`mha_eval.rs`・`dense_seq_eval.rs`）は残差を受けないため、TEL を含む計画の `eval_chain_is_buildable` を false にし、検証データ付き・`validation_split` 付きの `fit_on` は store 生成前に `Unsupported` で拒否する（1 epoch 目の更新後に eval で落ちるのを防ぐ）。eval への残差対応は別 issue（起票していない）。
- **実測（CPU。Linux）**: `crates/facade/src/compat/training/fit_on_transformer_encoder_tests_4498.rs`。比較先はホストの CPU `fit`（同じシード・同じデータ）で、`History`・実際の学習バッチ列・最終パラメータを REQ-2 統一複合判定（`composite_close_f32`。tolerance・判定式は不変）で比べる。構成: TEL 単独（系列出力）・TEL→Flatten→Linear（受け入れ形）・TEL→Flatten→Linear(ReLU)→Linear・Embedding→TEL→Flatten→Linear・TEL→TEL・LayerNorm→TEL。shuffle あり・なし・端数バッチ・`drop_last` を含む。全構成で一致。**計画との差**: 計画は同一デバイスの独立参照との bit 一致（NaN はクラス一致）を既定としたが、facade 側では同じ構成のホスト `fit` との REQ-2 比較にとどめた（bit 一致の実測値〈REQ2-STATS〉は取っていない）。チェーン単体の bit 一致と、skip 元より前にパラメータがある構成が bit 一致しない実測は #4497 の `backend-cpu/tests/transformer_encoder_train_chain_parity.rs` が担う。葉の取り違え（norm1・norm2 の γ・β、q・k・v の入れ替え）は複数 epoch 学習後のパラメータ比較で検出する。
- **拒否（store 生成前・パラメータは bit 不変）**: 検証データ・`validation_split`・CrossEntropy（MHA 列は #4537）・Adam・AdamW・momentum != 0 の SGD・TEL → Mean（理由 "Mean"。#4499）・Flatten → TEL・CUDA・ROCm・Metal（`DeviceFitCaps::transformer_encoder`。実機は未実測。**その後 #5319 で Metal は受理に変えた**。CUDA・ROCm は拒否のまま）。ホストと同じ形状エラー（rank 2 の x・最終軸が d_model と違う x）は `ForwardCheck::TransformerEncoder` が `TransformerEncoderLayerVars::forward` と同じ variant・payload で返す。
- **issue 本文との食い違い**: issue は「M2 を受理側へ反転する」と書くが、M2（`encoder_only_model`）も `add_mean(1, false)` を含むため、そのままでは反転できない。CPU の受理テストを Mean を含まない M2'（TEL → Flatten → Linear）で足し、M2 は理由 "Mean" で拒否されることを固定する形にした（`tests/compat_sequential_fit_on_transformer_encoder.rs`）。分類（Mean）は `check_device_layers` より先に走るため、Mean を含むモデルは CUDA・Metal でも理由 "Mean" で止まる。`#[ignore]` の実機テストは M1・M2 を "Mean"、M2' を "TransformerEncoder" で確認する形に直した（実機は未実測。M2' の Metal は #5319 で受理に変わった）。
- **対象外・申し送り（起票していない）**: eval チェーンへの残差対応（TEL を含むモデルの検証データ）。CUDA・Metal・ROCm の残差部品と実機 parity、`DeviceFitCaps::transformer_encoder` を開くこと（新しい unsafe には §14 の監査が要る）。Mean（#4499）・MHA 列の CE（#4537）・MHA・TEL の Adam 系。skip 元より前にパラメータがある構成の bit 一致化（所有者判断）。pre-norm・Gelu FFN・dropout > 0。

### #4499 の実装結果（常駐チェーンの Mean〈系列軸の平均〉と、fit_on の E1 の Mean 解除。規範ではない）

- **承認の所在**: 所有者が #4499 のコメント（<https://github.com/Fandhe-AI/fandhe-ai/issues/4499#issuecomment-7237565131>、2026-11-28）で、対応範囲への Mean の追加、Mean の forward・backward の常駐チェーン対応、ハンズオン構成の CPU での解除を承認した。条件は (1) bit 一致を既定にし、成り立たない構成は実測してから REQ-2 に切り替える、(2) P5 の公開入口は変えない、(3) tolerance は変えない。本実装はその範囲に限る。
- **範囲**: `Mean(dim = 1, keepdim = false)`（`[B, L, D]` → `[B, D]`）を、MHA・TransformerEncoder を含む列で 1 回だけ、`Device::Cpu` の `fit_on` で SGD（`momentum = 0`）・`Mse`・検証データなしで学習できるようにした。解除する範囲は MHA 列の既存の制約と同じで、**CrossEntropy（#4537）・Adam 系・検証データ・`validation_split` は引き続き E1 が拒否する**。ハンズオン（Embedding → TransformerEncoder → Mean → Linear）は分類器の形だが、CE での学習は本 issue では開かない。
- **部品**: `BackendOps` に `mean_seq_forward_device_tracked`・`mean_seq_backward_device_tracked` を足した（既定は `Unsupported`・CPU だけ実装・`unsafe` なし・`_into` 版と新しい `PART_*` ラッチなし）。bit 契約は Tape と同じ計算順: forward は backend-cpu の `reduction::sum`（`f64` アキュムレータ。`CpuBackendOps::sum` の実体）をそのまま呼び、`f32` の結果を `/ L as f32` で 1 回だけ割る（`reduce_dims::mean_value` と同じ。逆数の乗算にも `f64` 除算にもしない）。backward は `g / L as f32` を L 方向へ複製する（`grad.rs::mean_vjp` と同じ）。境界検査（rank・デバイス・ハンドル型・`checked_mul` による要素数・`B`／`L`／`D` が 0 でないこと・view が論理形を覆うこと）はすべて書き込み前で、違反は型付きエラー（出力は作らない）。
- **常駐チェーン**: `ResidentChainNode::Mean { dim, keepdim }` を足した（`#[non_exhaustive]` で facade は再公開しないため SemVer は壊れない）。受けるのは `mha_train.rs` だけで、計画上の 1 層として数える（Flatten と違いノードの添字と層の添字は一致）。規則: `dim == 1 && !keepdim` 以外・先頭・列内 2 回目・Flatten との同居（どちらの順でも）・後ろの MHA／Residual は `Unsupported`（書き込み前・`self` 不変）。直後は Linear・LayerNorm か列末尾。Mean より後ろの行空間は `[B, 幅]` で、最終 shape は Flatten 後と同じ `[B, n]`。MHA を含まない列（dense・conv の計画）の Mean は `Unsupported`（fail-closed）。失敗の境界は残差と同じ: forward の `Unsupported` は書き込み前なので poison しない・backward の `Unsupported` は後段の Linear の dW を書いた後なら `KernelLaunchFailed` へ変換して poison。
- **E1（fit_on）**: `LayerSpec::Mean` を拒否リストから外し、`Class::Mean`・`FitOnNode::Mean`・`ForwardCheck::Mean`（ホストの `nn::Mean::forward` と同じ判定順〈軸範囲外 → 縮約長 0〉・同じ variant・payload）を足した。`DeviceFitCaps` に専用フラグ `mean` を足し、CPU だけ true（他のフラグから導出しない。CUDA・Metal で MHA・TEL が開いても Mean の部品がないまま黙って開かないため）。`eval_chain_is_buildable` は Mean を含む計画で false（eval チェーンは Mean を受けないので、検証データ付きは store 生成前に拒否）。多層防御の `Sequential::contains_fit_on_unsupported_layer`（fit_on 専用）は `is_pooling()` 項から spec が Mean の層だけを除外し、層と spec の長さが食い違えば拒否する。**`contains_resident_unsupported_layer`・`layer_is_resident_unsupported`・P5 の公開入口（`init_device_param_store` ほか）は変えていない**（Mean を含むモデルは引き続き拒否。`tests/compat_sequential_mean.rs` は無変更で通る）。MHA を含まない列の Mean は従来どおり理由に "Mean" を含む `Unsupported`。
- **実測（CPU。Linux x86_64）**:
  - 部品単体（`crates/backend-cpu/tests/mean_seq_device_parity.rs`）: forward・backward とも Tape の `Var::mean_dims(&[1], false)` の値・勾配と **bit 一致**（NaN・±inf・相殺・`B=1`・`L=1`・非 2 のべきの L を含む 7 形状）。
  - チェーン（`crates/backend-cpu/tests/transformer_encoder_train_chain_parity.rs`。参照は #4497 と同じ独立した Tape 経路で、Mean は `Var::mean_dims(&[1], false)`）: **bit 一致した構成**は MHA→Mean→Linear・TEL→Mean（末尾）・TEL→Mean→Linear(ReLU)→Linear・TEL→Mean→LayerNorm→Linear・momentum／nesterov の SGD（step ごとの loss・全勾配・最終パラメータ）。**REQ-2 統一複合判定へ切り替えた構成**はハンズオン形 Embedding→TEL→Mean→Linear のみ（理由は #4497 と同じ結合順の差。skip 元より前に Embedding のパラメータがあり、Tape は `((g_R + dv) + dk) + dq`、チェーンは `g_R + ((dv + dk) + dq)`）。bit 一致で比べると step 0 の Embedding の勾配で不一致になることを先に確認した（`-0.51730984` vs `-0.5173099`）。切り替えたのは skip 元より前のパラメータの勾配と 2 step 目以降だけで、step 0 の loss と skip 元より後ろは bit で比べ続けている。`fandhe_ai_backend_cpu::compare` の fail は 0。実測値（REQ-2 で比べた要素のみ）: padding_idx なし compared=1903・differing=35・最大絶対誤差 5.96e-8・最大相対誤差 4.31e-6、padding_idx=1 compared=1903・differing=25・同 5.96e-8・4.33e-7。定数（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・判定式は変えていない。
  - 公開の `fit_on`（`crates/facade/src/compat/training/fit_on_mean_tests_4499.rs`）: ホストの CPU `fit`（同じシード・同じデータ）と、TEL→Mean→Linear・MHA→Mean→Linear・TEL→Mean・TEL→Mean→LayerNorm→Linear の `History.loss`・`lr`・最終パラメータが **bit 一致**（shuffle あり・なし・端数バッチ・`drop_last`）。ハンズオン形は REQ-2（`composite_close_f32`）で一致。#4498 から持ち越した P2（PR #4585 の Codex 指摘）として、TEL 単独・TEL→Flatten→Linear も公開の `fit_on` 経由で bit 比較を足した。`TRAIN_STEP_LOSS_LOG` は `fit_on` 側にしか記録されないので step ごとの loss は比べていない。
- **モックテスト**（`mha_train.rs`）: MHA→Mean→Linear・MHA→Mean（末尾）の部品の呼び出し順と各部品へ渡る明示 shape、計画段階の拒否 8 種（全件で部品呼び出し 0・`step_count` 不変・非 poison）、forward の `Unsupported`（書き込み前・非 poison）、backward の `Unsupported`（`KernelLaunchFailed`・poison）、MHA なしの Mean の拒否。
- **反転したテスト**: `tests/compat_sequential_fit_on_transformer_encoder.rs` の M1（ハンズオン形）・M2 の CPU 拒否固定を受理へ反転し（MSE＋SGD が通りパラメータが更新される）、CE・Adam・検証データは引き続き拒否されることを固定した。`#[ignore]` の実機テストは理由の語を `Embedding`・`TransformerEncoder`・`Mean` のいずれかに直した（実機は未実測）。`fit_on_precheck_tests_4375`・`fit_on_tests_4375`・`fit_on_transformer_encoder_tests_4498` の「TEL→Mean は拒否」も受理側へ移した。
- **記録の食い違い**: #4499 の承認コメントは「`compat-api-scope.md` の §9」と書くが、同ファイルに §9 はなく、対応範囲の表は本記録の §9 である（#4497 と同じ食い違い）。そのため本記録の §9 を改めた。`compat-api-scope.md` は変えていない。
- **issue の粒度**: 本 issue は 2h の目安を超える（部品・チェーン・E1・テスト・文書）。切れ目は (A) 部品とチェーン（`BackendOps`・`mha_train.rs`・parity テスト）と (B) E1 と facade のテスト・文書だった。1 PR の中でコミットを分けて実装した。
- **対象外・申し送り（起票していない）**: CUDA・Metal・ROCm の Mean の部品と実機 parity、`DeviceFitCaps::mean` を開くこと（新しい `unsafe` には §14 の監査が要る）。eval チェーン（`mha_eval.rs`・`dense_seq_eval.rs`）への Mean・残差の対応（Mean または TEL を含むモデルの検証データ付き学習）。MHA 列の CrossEntropy（#4537。ハンズオンを CE で学習するにはこれが要る）、MHA・TEL 列の Adam・AdamW。`dim != 1`・`keepdim = true`・MHA 系列の外の Mean、padding マスク付きの平均。skip 元より前にパラメータがある構成の bit 一致化（MHA backward 部品の契約変更が要り、所有者の判断になる）。

### #4518 の実装結果（常駐チェーンの MultiheadAttention forward の Metal 部品。規範ではない）

- **範囲**: `MetalBackendOps` に `multihead_attention_forward_device_tracked` を実装した（`prepare_multihead_attention_device` は既定の何もしない実装のまま。scale はカーネル内で乗算するため準備データがない）。起動は承認済み MT-11（softmax）・MT-16（GEMM の byte offset・strided 経路）・MT-18（head 分割は strided GEMM・結合は新設シェーダー）で、`unsafe {` の数は前後で同数（184）。詳細・確認事項は `docs/backend-metal-resident-stage23-unsafe-audit.md` §17。backward は #4519、`fit_on` の Metal 解除（E1）と `DeviceFitCaps` は #4521 で、`check_device_layers(Device::Metal)`・`layer_is_resident_unsupported`・P5 の公開入口は変えていない。公開経路から Metal の MHA 学習チェーンには到達しない。
- **検査・順序**: CPU・CUDA 部品と同じ検査・同じエラー型・同じ順序。出力の確保・最初の encode より前にすべて検査し、空形状と Tape の射影 GEMM が split-K へ振り向ける形状は書き込み前に `Unsupported`（確保版へ任せる）。
- **未実測**: Metal 実機では未実行（MSL のコンパイルを含む）。実機テストは `crates/backend-metal/tests/mha_forward_device_real_device.rs`（`#[ignore]`）。実測と記録は #4520。

### #4519 の実装結果（常駐チェーンの MultiheadAttention backward の Metal 部品。規範ではない）

- **範囲**: `MetalBackendOps` に `multihead_attention_backward_device_tracked` を実装した。forward の段（射影・scale・QKᵀ・softmax・AV・head 結合）を再計算し、CPU 部品と同じ順で out 射影 → AV → softmax → QKᵀ → scale → head 分割 → q・k・v 射影の逆を待たずに積む。8 本の勾配は 1 回の encode で weight と bias を grads の offset へ書き（`encode_weight_and_bias_grad_with_offsets`）、`dx` は `((dx_v + dx_k) + dx_q)`。新設は MSL 2 本（`shaders/mha_backward.metal` の `mha_softmax_vjp_f32`〈MT-12・soft-f64〉・`mha_add_f32`）だけで、新規 `unsafe` はない。
- **検査・順序**: forward と同じ検査（`plan_mha_forward_device`）に、upstream の shape・長さ、bias offset の all-or-none、8 区間の範囲・重なり（`plan_mha_backward_device`）を加え、確保・最初の encode より前にすべて検査する。**backward が拒否する形状の集合は forward と同じ**（空形状・Tape の射影／head GEMM が split-K へ振り向ける形状は書き込み前に `Unsupported`）。backward 固有の GEMM は Tape 側も classic の strided カーネル（NT／TN・`gemm_batched`）なので追加の拒否はなく、学習チェーンの「書き込み後の `Unsupported` → poison」を新たに作らない。
- **検証（Linux）**: `mha_device_model` の単体テスト 12 件（softmax VJP のホスト模型とホスト f64 実装の bit 一致、backward の offset・layout の写像と Tape の合成〈contiguous 化・`d_k_t` の転置・permute〉の bit 一致、検査の順序）と証跡テスト。
- **未実測**: Metal 実機では未実行（MSL のコンパイルを含む）。実機テストは `crates/backend-metal/tests/mha_backward_device_real_device.rs`（`#[ignore]`）。実測と記録は #4520。bit 不一致が出ても判定は緩めず所有者へ戻す。
- **対象外**: Metal の `fit_on` の E1 解除・`DeviceFitCaps`（#4521）、性能最適化（batched 化・中間値の保存・`_into`・Graph capture）、CUDA・ROCm の MHA backward。

### #4490 の実装結果（常駐チェーンのノード列の Adam・AdamW と、fit_on の E1 の部分解除。規範ではない）

- **承認の所在**: 所有者が #4490 のコメント（<https://github.com/Fandhe-AI/fandhe-ai/issues/4490#issuecomment-7237619418>、2026-11-28）で、optimizer を `ResidentChainOptimizer` の enum で受ける内部入口を 1 本足すこと、facade には出さないこと、`api_surface` の 2 か所に登録することを承認した。本実装はその範囲に限る。
- **範囲**: ノード列（Conv2d・MaxPool2d・Flatten・LayerNorm・Embedding・Residual）の常駐学習チェーンに、SGD・Adam・AdamW を選べる内部入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_optimizer` を足した。宣言は `crates/autodiff/src/optim/device_store/train_chain_optim.rs`（ChainStep 版 `train_step_device_chain_with_optimizer` の直後）。引数は `(store, tape, x, y, nodes, optimizer, loss)`。本体は `ChainMode { optimizer_entry: true }` を組んで既存のノード列の本体へ委譲するだけで、Adam の更新段・状態種別ガード・失敗と poison の規則は ChainStep 版と同じ共通の尾部を共有する（式を二重に書いていない）。Adam 履歴つき store への SGD は部品を呼ぶ前に拒否し、書き込み後の `Unsupported` は `KernelLaunchFailed` へ変換する。検証専用の入口は足していない。
- **`api_surface`**: 変更は承認どおり 2 か所の 1 行追加だけ（`workspace_keeps_resident_train_chain_optimizer_entry_internal` の `FNS` 10 → 11、`resident_train_chain_facade_violations` の `NAMES` 13 → 14）。facade の `mention` 許可リスト（5 ファイル）と `workspace_keeps_resident_train_chain_entry_internal` は変えていない。
- **fit_on の結線**: `crates/facade/src/compat/training/fit_on_loop.rs` の CNN 経路・ノード経路が、SGD も含めて新入口を呼ぶ（Dense 経路が `optimizer_entry: true` の入口を SGD でも使うのと揃えた。fit_on の store は新規作成で Adam 履歴がないため拒否は増えない）。E1（`fit_on_precheck` の 5) optimizer）は CPU の CNN・LayerNorm・Embedding の Adam・AdamW を受理する。GPU は層フラグ（3)）が先に拒否するため、GPU に新しい構成は開いていない。
- **MultiheadAttention を含む計画の Adam・AdamW は拒否のまま**: `mha_train.rs` の `plan_mha_train_chain` と更新の尾部が SGD 専用で、チェーンは `InvalidArgument` を返す。Adam の尾部（モーメント確保・状態更新・失敗と poison・mock テスト・MHA 参照経路の bit 一致テスト）を足すには規模が大きいため本 issue では扱わず、E1 が store を作る前に `Unsupported`（理由文に「SGD」を含む）で拒否する。後続の起票は所有者の判断に委ねる（起票していない）。
- **実測（CPU。Linux x86_64。`cargo test -p fandhe-ai --lib node_adam_4490`）**: 参照は同じ CPU の独立した Tape 経路（`register_resident_leaves` → Tape の演算を層ごとに組む → `backward_device_param_store` → `step_device_param_store_adam`／`_adamw`）。構成は LayerNorm を含む MLP（中間・末尾）、Embedding 先頭（rank 1 ids）、Conv2d×2→MaxPool2d→Flatten→Linear。それぞれ Adam・AdamW、`weight_decay` 0 と 0.01、MSE と CE（Linear で終わる構成）を 3 step、加えて epoch ごとに lr を変える列。**step ごとの loss と全パラメータが全構成で bit 一致**した（`bit_mismatch=0`、REQ-2 へ切り替えた構成はなく、所有者へ戻す対象はない）。感度確認として、チェーン側の lr だけ 1% ずらすと不一致が検出されることを `sensitivity_changed_chain_lr_is_detected` で固定した。mock 部品のテスト（Adam 部品を 1 step に 1 回だけ呼ぶこと、Adam 履歴つき store への SGD の拒否、書き込み後の `Unsupported` の変換）は `train_chain.rs` の `node_chain_*`。`fit_on(Device::Cpu)` の Adam・AdamW は、ホストの CPU `fit` と REQ-2 統一複合判定で合う（CNN: `fit_on_cnn_tests_4494`、Embedding→Linear→LayerNorm→Linear の CE: `fit_on_seq_layers_tests_4495`）。tolerance・判定式・baseline は変えていない。
- **反転したテスト**: A6（`fit_on_cnn_tests_4494`）の Adam・AdamW 拒否と A7（`fit_on_seq_layers_tests_4495`）の `model_a` × Adam の拒否を受理へ反転した。MHA × Adam の拒否は固定として残した（パラメータは bit 不変）。
- **新規 `unsafe`・依存**: なし。
- **未検証・対象外（起票していない）**: CUDA・Metal・ROCm のノード版 Adam の実機 parity は未実測（GPU の E1 は層フラグで拒否のまま。#4510・#4521）。MHA を含む列の Adam・AdamW（上記）。

### #4580 の実装結果（常駐チェーンの MHA 列を CUDA のノード列で学習。規範ではない）

- **範囲**: autodiff のノード列のロジックは変えていない。`mha_train.rs` は `&dyn BackendOps` 越しに部品を呼ぶだけで、#4579 で CUDA の MHA backward が実装に変わった時点で CUDA でも MHA 列が流れる。ここでは `crates/backend-cuda/tests/mha_train_chain_real_device.rs`（`#[ignore]`）で実機 parity と契約を固め、doc の「CPU のみ」記述を直した。上の #4390 の節の「CUDA・Metal・ROCm は未実装」は当時の記録で、CUDA はこの節で上書きされる（Residual を除く）。
- **判定**: 同一デバイス（CUDA）の Tape 経路と、step ごとの loss・全勾配・更新後パラメータを `to_bits()` で比べた 10 構成がすべて bit 一致（RTX 3060 の参考実行）。REQ-2 統一複合判定への切り替えは不要。
- **契約**: Residual を含む列は CUDA では書き込み前に `Unsupported`（poison しない。自動の fallback はなく、呼び出し側が Tape の経路を選ぶ）。`B*L` が転置の grid.y 上限を超える形は、MHA が末尾なら書き込み前の `Unsupported`、後ろに Linear があれば書き込み後なので `KernelLaunchFailed` と poison。書き込み前に拒否する backward 専用 prepare フックは所有者判断。詳細は監査記録 §21.11。
- **公開経路は閉じたまま**: `DeviceFitCaps` の CUDA の MHA・LayerNorm・Embedding フラグ、`layer_is_resident_unsupported`、P5 入口は変えていない。
- **新規 `unsafe`・依存**: なし。
- **未検証・対象外（起票していない）**: GB10 の正式実測（#4509）、`fit_on` の E1 の CUDA 解放（#4510）、CUDA の Residual と TEL の学習、MHA 列の Adam・AdamW・CE、Metal・ROCm のノード列の実機 parity。

### #4510 の実装結果（`fit_on` の E1 を CUDA で段階 2・3 の層について開く。規範ではない）

- **開いたフラグ**: CUDA の `DeviceFitCaps` の `cnn_layers`（Conv2d・MaxPool2d・Flatten）・`layer_norm`・`embedding`・`multihead_attention` を true にした。上の #4494・#4495・#4387・#4388・#4390 の節と §9 の段階表にある「CUDA は #4510 まで拒否」は当時の記録で、この節で上書きされる。
- **閉じたままのフラグ**: `transformer_encoder`・`mean` は CUDA で false のまま。CUDA に `residual_add_device_tracked`・`mean_seq_{forward,backward}_device_tracked` の部品がないため（`crates/backend-cuda/src/ops.rs` の override と、autodiff の学習・検証チェーンが呼ぶ `BackendOps` のフックを突き合わせて確認）。Metal・ROCm・未登録デバイスも変えていない。TEL・Mean が黙って開かないことは `fit_on_precheck_tests_4375`・`fit_on_mean_tests_4499` が純関数で、`fit_on_cuda_seq_tests_4510` が実機で固定する。
- **Adam・AdamW のガード**: 層フラグを開くだけだと、#4490 で CPU 向けに受理した CNN・ノード経路の Adam・AdamW が、未実測の CUDA で黙って開く。専用フラグ `DeviceFitCaps::node_chain_adam`（CPU だけ true）と `FitOnLayerPlan::check_device_optimizer` を足し、E1 の optimizer 判定（store 生成前）で CNN 経路・ノード経路の Adam 系を CUDA・ROCm では「SGD（momentum = 0）だけ対応」の `Unsupported` にした。Dense 経路（段階 1 の CUDA Adam。#4369）は対象外で退行しない。CUDA の CNN・ノード経路の Adam は A2 の承認と実測の後に開く（要件 5）。
- **形状依存の CUDA 制約は E1 へ写さない**: MHA の `B*L*E` ホストバッファ上限・転置 grid.y の上限 `B*L <= 2_097_120`・Conv の出力 numel の i32 上限・MaxPool の index 範囲は、段階 1 の Dense 経路と同じく実行時の型付きエラー（書き込み前の `Unsupported`、書き込み後は `KernelLaunchFailed` と poison。E2 でホストの重みは戻る）のままにした。理由は、backend-cuda の `pub(crate)` 定数を facade へ二重に持つとドリフトすること、書き込み前に拒否する prepare フックには tensor-core の trait 変更が要り所有者判断事項であること（監査記録 §21.11 項 4。本 issue では採らない）。`K_g == 0` は `add_conv2d` が `in_channels == 0` を拒否し、`kernel_size` 0 も `Conv2d::new` が拒否するため構築できず、E1 の静的拒否は足していない。
- **反転・修正したテスト（CI で実行）**: `fit_on_precheck_tests_4375`（`device_layer_flags_open_cuda_for_stage23`。TEL 系の拒否理由を TEL に限定・`emb_mha_flatten_linear` の CUDA を受理・Mean 系の理由を TEL か Mean に限定）、`fit_on_cnn_tests_4494`（`device_layer_flags_open_cnn_for_cpu_and_cuda`）、`resident_conv_forward_tests_4380`（CPU と CUDA が通る）、`train_step_chain_layer_norm_tests_4387`・`train_step_chain_embedding_tests_4388`（CUDA は `Ok`・ROCm は拒否。P5 入口の拒否は不変）。CUDA の有無に依存していた `fit_on_seq_layers_tests_4495`・`fit_on_mha_mix_tests_4536` の `unopened_devices_never_reach_*` は ROCm を使う形に直した。`fit_on_mean_tests_4499` に「MHA が開いても `MHA→Mean→Linear` は Mean で拒否」を足した。新規の純関数テスト `node_and_cnn_adam_is_gated_by_the_dedicated_device_flag` は Adam ガードを固定する。
- **実機結合テスト（`#[ignore]`）**: `fit_on_cnn_tests_4494::cuda`（CNN）と新規 `fit_on_cuda_seq_tests_4510`（Embedding・MHA・LayerNorm の系列）。同一デバイス（CUDA）の Tape 参照（テスト内で層ごとに組む）との比較と、ホストの CPU `fit` との REQ-2 統一複合判定（短い学習が合否。15 epoch の学習は観測のみ）。
- **実測**（RTX 3060・driver 595.91.07・CUDA 13.2・NVRTC 13.0.88〈pip wheel〉・`origin/main` `e61200031`・`cargo test -p fandhe-ai --release --locked --lib <モジュール> -- --ignored --nocapture --test-threads=1`・GEMM 精度 `Fp32Strict`・Graph capture なし）。判定は bit 一致を既定とし、bit 不一致が出た構成だけを実測してから BitOrComposite に切り替えた。比較した要素数は step 損失・step 勾配・History・最終パラメータ・検証 logits の合計。

  | 構成 | 判定 | 要素数 | bit 不一致 | 最大絶対差 |
  |---|---|---|---|---|
  | CNN（conv2d×2・maxpool・flatten・linear）MSE（shuffle なし／あり） | bit 一致 | 1042 | 0 | 0 |
  | CNN MSE・検証データつき | bit 一致 | 1042 | 0 | 0 |
  | CNN CE・StepLr（shuffle なし／あり） | BitOrComposite | 1172 | 389／422 | 1.19e-7 |
  | CNN CE・検証データ・accuracy | BitOrComposite | 1172 | 476 | 1.19e-7 |
  | CNN CE の EarlyStopping（restore_best_weights）・ModelCheckpoint | BitOrComposite | — | — | 停止 epoch・保存 epoch・保存重みが参照と一致 |
  | Embedding→MHA→Flatten→Linear MSE（shuffle なし／あり） | bit 一致 | 1692 | 0 | 0 |
  | Embedding→MHA→Flatten→Linear(ReLU)→Linear MSE | bit 一致 | 2092 | 0 | 0 |
  | Embedding→MHA→LayerNorm MSE・検証データ | bit 一致 | 1471 | 0 | 0 |
  | Embedding→Linear(ReLU)→LayerNorm→Linear CE・検証・accuracy（shuffle なし／あり） | BitOrComposite | 1599 | 405／583 | 4.77e-7／2.09e-7 |
  | Embedding→LayerNorm→LayerNorm 系列 MSE・検証データ | bit 一致 | 751 | 0 | 0 |

  CE を含む構成の bit 不一致は CUDA の `expf` とホストの差による既知の挙動（#4364・#4509）で、REQ-2 統一複合判定（定数・判定式は不変）の内側に収まった。CE の離散結果（予測クラス・停止 epoch・保存 epoch）は同一デバイス Tape 参照と完全一致した。CPU `fit` との比較は、既存の CPU 用本体テスト（`fit_on_seq_layers_tests_4495`・`fit_on_mha_mix_tests_4536`）を CUDA に替えて回し、すべて REQ-2 を満たした。CNN の 2 epoch（MSE・CE）も満たし、15 epoch も `req2=true` だった。
- **回帰（RTX 3060）**: `fit_on_parity_tests_4378::cuda`・`train_step_chain_{embedding_4388,layer_norm_4387,flatten_4385,conv_parity_4382,adam_4368}::cuda`・`compat_sequential_fit_on_transformer_encoder`（CUDA で TEL・Mean が拒否のまま）・`compat_sequential_fit_on_validation_split` の CUDA 版がすべて通った。
- **変えていないもの**: P5 の公開入口（`init_device_param_store` ほか）と `contains_resident_unsupported_layer`・tolerance・判定式・baseline・autodiff と backend の挙動（doc コメントのみ更新）。
- **新規 `unsafe`・依存**: なし（`unsafe` は backend-cuda 206・autodiff 4 で不変。facade は 0 増）。
- **未検証・対象外（起票していない）**: GB10 での本 issue の結合テストの正式な実測（所有者の作業）。CUDA の CNN・ノード経路の Adam・AdamW（A2 の承認後）。CUDA の Residual・Mean の部品（TEL・Mean の解放の前提）。#4592（bias なし Conv2d の dW の grid.y 上限の実機確認）。Metal 版は #4521。

### #4521 の実装結果（fit_on の E1 を Metal で段階 2・3 の層について解除。規範ではない）

- **開けたもの**: Metal の `DeviceFitCaps` で `cnn_layers`・`layer_norm`・`embedding`・`multihead_attention` を true にした（表は cfg を外した `metal_fit_caps()` に集約し、Linux CI でも固定する）。#4520 の Mac mini（Apple M4）実測で M1〜M7 が同一デバイスの Tape と bit 一致したことが根拠。
- **新設ゲート**: (1) `node_chain_adam`（CNN・ノード経路の Adam・AdamW の更新段。CPU だけ true。層フラグから導出しない。E1 の optimizer 検査が store 生成前に `Unsupported`）。Adam 系の Metal 解除は A2 の承認後。(2) `layer_norm_max_hidden`（Metal は `hidden <= 2^24`。`backend-metal` の `LN_DEVICE_MAX_HIDDEN_EXACT_F32` の写し。E1 が層の添字つきで拒否）。
- **Metal で拒否のまま**: `TransformerEncoder`（`residual_add_device_tracked` が Metal に無い）・`Mean`（`mean_seq_*` が無い）・Sigmoid／Tanh／GELU（`resident_activations`。→ #4606 で Sigmoid・GELU を開いた。Tanh は拒否のまま。監査記録 §19.4 は「#4520／#4521 で true」と書くが、本 issue の受け入れ条件と結合テストの範囲外のため false のまま。開けるかは所有者の判断）・MHA 列の CE と Adam・Flatten を含む MHA モデルの検証データ・Adam × 段階 2・3。
- **E5 扱い（E1 で判定しない）**: MHA の fwd／bwd で Tape 側の GEMM が split-K へ振り向けられる形状は、書き込み前の `Unsupported` になる（`MetalGemm::auto_route_is_split_k` は `pub(crate)`。E1 で拒否するには新しい `pub` かフックが要るため所有者判断）。`fit_on` は `Err` のときホストのモデル・optimizer を呼び出し前の状態へ戻す。
- **テスト**: Linux CI の純関数テスト（`fit_on_precheck_tests_4375` の `metal_caps_*`・`adam_family_is_gated_*`、拒否固定テストの Metal 分の反転）。Metal 実機の `#[ignore]` テストは `fit_on_cnn_tests_4494::metal`（CNN 7 件。同一デバイスの Tape 参照と bit 一致）・`fit_on_seq_layers_tests_4495::metal`・`fit_on_mha_mix_tests_4536::metal`（ホストの CPU `fit` と REQ-2 判定。MHA 列の拒否の bit 不変確認を含む）。
- **未了（Mac 実測）**: 上記の Metal 実機テストは Linux でコンパイルと clippy（`aarch64-apple-darwin`）を通しただけで未実行。bit 不一致が出た構成は実測を記録してから所有者の決定で REQ-2 判定へ切り替える（測定済みリストは空のまま。判定は緩めていない）。非 MHA 系列モデルの同一デバイス Tape 参照との bit 比較（`compare_tape_retry`・Metal ラッパー）は比較コードを実装済みで、実機での確認は未了（Mac 実測待ち。検証データを使う構成の比較は含まない）。
- **新規 `unsafe`・依存**: なし（facade のみの変更）。

### #4523 の実装結果（CNN・Transformer の GPU fit parity の事前登録と集約テスト。規範ではない）

- **事前登録**: 合否基準を実機で測る前に `docs/perf/logs/gpu-fit-parity-4392/RULE-cnn-transformer-4523.txt` へ固定した（実機値を含まない。(ii) 浮動小数点値・(iii) 離散結果・前提を分け、同一デバイス参照とは bit 一致を既定、CPU の `fit` とは短い学習を REQ-2・長い学習を観測のみにする）。tolerance・判定式・`REQ2_MEASURED`・baseline は変えていない。
- **集約テスト**: `crates/facade/src/compat/training/fit_on_parity_tests_4523.rs`。#4378 の `Rec`（`FIT_ON_PARITY ... class=ii|iii|pre`）で、CNN（MSE・MSE+検証・CE+検証+accuracy）と系列（Emb→Lin→LN→Lin の CE+検証、Emb→LN→LN の MSE+検証、MHA→MHA の MSE+検証、Emb→MHA→LN の MSE+検証、Emb→MHA→Flatten→Linear の MSE）を同一デバイスの Tape 参照（4494 の `ref_run`・4495 の `tape_reference`）とホストの CPU `fit` に対して比べる。CPU 版は CI で実行し、CUDA・Metal は同じ本体の `#[ignore]` 版（RULE の M1〜M6・C1〜C5）。判定方式の表 `REQ2_MEASURED_4523` は**空**（§17 の #4510 の実測は構成〈callback・データ〉が完全に同じと確認できないため流用せず、外れたら実測を記録して人間の承認で足す）。
- **持ち越し P2（#4594 のコメント 7257224440）**: 4495 の `tape_reference` に検証データ・epoch ごとの重み・step loss を足し、検証つきの `fit_on` と `val_loss`・検証 logits・step loss・最終重みまで比べる CPU テスト（感度確認つき）と Metal 行を追加した。既存の `compare_tape_retry` は `val = None` を渡し挙動を変えない。
- **拒否の固定（parity は測れない）**: TransformerEncoderLayer・Mean は CUDA・Metal に残差・Mean の部品がなく E1 が拒否する。CNN・ノード経路の Adam 系・MHA 列の CE・Flatten／TEL を含む計画の検証データ・Metal の Tanh も同様。拒否が store 生成前の `Unsupported` でパラメータ bit 不変であることだけを固定した。**部品の追加・開放は所有者判断で、承認は未取得**（Metal の TEL は後に #5319 で所有者が承認し受理に変えた。RULE は事前登録の記録のため書き換えない）。
- **転送記録**: Metal は facade から診断カウンタの差分を取る記録専用テスト（callback なし・c_e = 0。合否は健全性のみ）。CUDA の転送記録（backend-cuda 内の呼び出し列の再現）は本 issue では用意していない。
- **変えていないもの**: P5 の公開入口・`contains_resident_unsupported_layer`・tolerance・判定式・baseline・公開 API。新規 `unsafe`・依存なし。既存テストは可視性を `pub(super)` に広げただけ。
- **未検証**: CUDA・Metal の実機行は実行していない（Linux CI ホストには機材なし。コンパイルと clippy〈`aarch64-apple-darwin` を含む〉だけ確認）。GB10・Apple M4・RTX 3060 での実測は所有者の作業。
- **既存テストとの食い違い（本 issue では変えない）**: `fit_on_cnn_tests_4494::metal::on_metal_ce` と `fit_on_seq_layers_tests_4495` の Metal の CE は、本記録に実測のない「Apple M4 で bit 不一致」を根拠に REQ-2 を使っている（#4521 の節は Mac 実測待ちと書く）。所有者の確認事項。

#### #4523 の実機実測と登録（2026-11-29。main 0d1732afa）

- **結果（pass/fail）**: GB10（`cuda:NVIDIA GB10:sm_121`）は `fit_on_parity_tests_4523::cuda` が 3 pass・2 fail（`same_device_tape_cnn`・`same_device_tape_seq`）、ほかに `fit_on_cuda_seq_tests_4510`（7）・`fit_on_cnn_tests_4494::cuda`（7）・`fit_on_parity_tests_4378::cuda`（4）は pass。Apple M4（`metal:Apple M4`）は `fit_on_parity_tests_4523::metal` が 4 pass・2 fail（同 2 件）、`fit_on_seq_layers_tests_4495::metal` が 5 pass・1 fail（検証つき Tape 比較。`val_loss 0.94240046 / 0.9424005`）、`fit_on_cnn_tests_4494::metal`（7）・`fit_on_parity_tests_4378::metal`（5）・`fit_on_mha_mix_tests_4536::metal`（3）は pass。MSE の全構成は bit 一致。
- **失敗の内容**: CE の 2 構成（`cnn_ce_val_acc_shuffle=false`・`seq_a_emb_lin_ln_lin_ce_val_shuffle=false`）が同一デバイス Tape 参照と bit 不一致（`judge=bits verdict=FAIL`）。REQ-2 統一複合判定の外れは全量 0。
- **登録した 4 組（`REQ2_MEASURED_4523`。追加後は計 8 組）と実測（bit 不一致 / 総数。最大絶対誤差はすべて 1.8e-7 以下）**:
  - GB10 `cnn_ce_val_acc_shuffle=false`: step_loss 5/9・final_params 7/116・val_logits 9/45（loss・val_loss は一致）。
  - GB10 `seq_a_emb_lin_ln_lin_ce_val_shuffle=false`: step_loss 3/9・loss 1/3・val_loss 2/3・final_params 16/153・val_logits 3/54。
  - M4 `cnn_ce_val_acc_shuffle=false`: step_loss 4/9・loss 1/3・val_loss 2/3・final_params 6/116・val_logits 12/45。
  - M4 `seq_a_emb_lin_ln_lin_ce_val_shuffle=false`: step_loss 3/9・loss 1/3・val_loss 1/3・final_params 18/153・val_logits 5/54。
  - shuffle=true の同名構成は、最初の測定では同じテスト関数が shuffle=false の FAIL で先に止まり未実測だったため登録しなかった。登録後に測り直し（main 666303094・2026-11-29）、次の 4 組を追加登録した（すべて `judge=bits verdict=FAIL`・REQ-2 外れ 0）。
  - 追加 GB10 `cnn_ce_val_acc_shuffle=true`: step_loss 3/9・loss 1/3・final_params 14/116・val_logits 20/45、最大絶対誤差 1.19e-7。
  - 追加 GB10 `seq_a_emb_lin_ln_lin_ce_val_shuffle=true`: step_loss 1/9・val_loss 1/3・final_params 24/153・val_logits 28/54、最大絶対誤差 1.34e-7。
  - 追加 M4 `cnn_ce_val_acc_shuffle=true`: step_loss 7/9・loss 3/3・val_loss 2/3・final_params 11/116・val_logits 20/45、最大絶対誤差 1.19e-7。
  - 追加 M4 `seq_a_emb_lin_ln_lin_ce_val_shuffle=true`: step_loss 3/9・loss 1/3・val_loss 3/3・final_params 28/153・val_logits 29/54、最大絶対誤差 1.49e-7。
- **承認**: 2026-11-29 に所有者がチャットで登録を承認した（原文「4 組を登録して直す (推奨)」）。shuffle=true の追加 4 組も同日にチャットで承認した（原文「4 組を追加登録 (推奨)」）。根拠は RULE `RULE-cnn-transformer-4523.txt` §6 と承認記録 #4361 issuecomment-7088709078 の決定 2（CE が Tape と bit 一致しない場合は同一デバイスの Tape 参照と REQ-2 統一複合判定）。tolerance 定数・判定式・MSE 構成の判定は変えていない。未実測機材（M4 Max・RTX 3060・unknown）は Bits のまま。登録内容は CPU の CI で回るテスト `req2_measured_table_is_fixed_to_recorded_pairs_and_other_keys_default_to_bits` が固定する。
- **4495 の Metal 検証つき比較**: `a_with_validation_matches_tape_reference` は CE のため、CPU は bit 一致のまま、CPU 以外は bit 一致または REQ-2 統一複合判定に改めた（`compare_tape_retry` の `req2` と同じ。決定 2）。離散結果（バッチ列・件数）は完全一致のまま。
- **CE の REQ-2 切り替えの対象機材（Codex P1 への対応）**: 4494・4495・4510 の CE を REQ-2 判定へ切り替えるのは実測済み機材 `cuda:NVIDIA GeForce RTX 3060:sm_86`・`cuda:NVIDIA GB10:sm_121`・`metal:Apple M4` に限る（表 `CE_REQ2_MEASURED_KEYS`・`device_key()` で引く）。未登録機材（M4 Max・unknown 等）は bit 一致のまま。純関数テスト `ce_req2_switch_is_limited_to_registered_device_keys` が CPU の CI で固定する。tolerance・判定式は不変。
- **#4521 の Metal CE を REQ-2 にした根拠**: M4 の実測記録は `docs/backend-metal-resident-stage23-unsafe-audit.md` §24 にある（上の「既存テストとの食い違い」の指摘は、本節の実測と登録で解消した）。
- **security-auditor の事後監査（#4596）**: unsafe の増減は 0。本番コード・依存・workflow の変更なし。判定は P0 0・P1 0・P2 2。tolerance 定数・判定式は不変。RULE は実機値を含まない事前登録。CPU fit との比較は短い学習だけ REQ-2、長い学習は観測だけ。P2 の内訳: Metal CE の実測記録の参照（§24 で解消）／CUDA の転送記録が未実装（RULE §5・§8。残件）。
- **残件（#4523 へ持ち越した P2 の残り）**: どちらも対応した。`fit_on_mha_mix_tests_4536.rs` の validation の Tape 参照比較は #4600、CUDA の転送記録は #4601 で足した（下の 2 節）。

#### #5319 の実装結果（Metal の fit_on で TransformerEncoderLayer を受け付ける。規範ではない）

- **所有者決定（2026-12-21。#5319 本文「決定事項」）**: Metal で TEL の fit を許可する。対象は MSE と SGD（momentum = 0）の範囲に限り、Mean・CE・Adam 系・検証データ付きの fit・Flatten→TEL は拒否のまま。CUDA・ROCm は残差部品が無く拒否のまま。同一デバイスの Tape と bit 一致しない構成は、実測した構成に限り `REQ2_MEASURED_4523` へ登録してよい（tolerance の値は変えない）。想定と違う不一致（CPU で bit 一致した構成が不一致、REQ-2 にも通らない等）は登録せず止めて報告する。#5206 の「TEL は閉じたまま」と #4521・#4523 の「Metal は TEL を拒否」はこの決定で置き換わった（RULE `RULE-cnn-transformer-4523.txt` は事前登録の記録のため書き換えない）。
- **変更**: `metal_fit_caps().transformer_encoder` を true にし、Metal で拒否を固定していたテスト（`fit_on_transformer_encoder_tests_4498`・`fit_on_precheck_tests_4375`・`compat_sequential_fit_on_transformer_encoder`・`fit_on_parity_tests_4523` の `run_rejections`）を受理側へ書き換えた。Tape 参照の `RefLayer` に TEL を足し、`fit_on_parity_tests_4523::metal` に TEL の構成を shuffle あり・なしの両方で足した。
- **実測（Mac mini〈M4、`device=metal:Apple_M4`〉。commit d947d1ed8・`--release`・`--test-threads=1`）**:
  - **bit 一致**（final_params・loss・val 系のすべてで bit_mismatch = 0。shuffle false・true とも）: TEL 単独、TEL→Flatten→Linear、TEL→Flatten→Linear(ReLU)→Linear。
  - **REQ-2 に切り替えた構成**（`req2_fail = 0`）: final_params の bit_mismatch（shuffle = false / true）と最大絶対誤差は次のとおり。
    - Embedding→TEL→Flatten→Linear: 46 / 13・5.96e-8 / 1.49e-8
    - TEL→TEL: 26 / 7・5.96e-8 / 7.45e-9
    - LayerNorm→TEL: 1 / 4・4.66e-10 / 1.86e-9
  - CPU の `fit` との短い学習（`cpu_fit_short_run_tel`）: 6 構成とも REQ-2 で `req2_fail = 0`、最大絶対誤差は 1.19e-7。
  - 長い学習の観測（`long_run_observation_tel`。15 epoch（11 サンプル・batch 4 で 1 epoch 3 batch）。観測のみで合否に使わない）: 全 12 ケースで `req2_fail = 0`。最大は TEL→Flatten→Linear・shuffle = false の final_params で最大絶対誤差 5.36e-6・最大相対誤差 3.18e-4。
  - テスト: `fit_on_parity_tests_4523::metal` 12 passed、`compat_sequential_fit_on_transformer_encoder` 2 passed、lib の `fit_on` フィルタ `--ignored` 42 passed。
- **登録**: `REQ2_MEASURED_4523` に上の 3 構成 × shuffle 2 通り = 6 組を `metal:Apple M4` で追加した（計 14 組）。CPU（#4497）と同じく、skip 元より前にパラメータがある構成（Embedding→TEL・LayerNorm→TEL・TEL→TEL）が REQ-2 になる。理由は CPU（#4497）と同じ残差の勾配の結合順の違いと見ている（CPU では Tape が `((g_R + dv) + dk) + dq`、チェーンが `g_R + ((dv + dk) + dq)`。Metal 側の和の順の個別確認はしていない）。想定外の不一致（CPU で bit 一致の構成が不一致、REQ-2 外れ）は出ていない。tolerance 定数・判定式・MSE・SGD 以外の拒否は変えていない。未実測機材（M4 Max・unknown 等）は bit 一致のまま。

### #4600 の実装結果（MHA 混在構成の validation・predict・callback 重みの Tape 参照比較。規範ではない）

上の「残件」のうち、`fit_on_mha_mix_tests_4536.rs` の validation 比較を本節で対応した（CUDA の転送記録は #4601、Metal の `resident_activations` は #4602 のまま）。

- **範囲**: `tape_reference_with_validation_and_callbacks_cases`（CPU の `#[test]` と Metal の `#[ignore]` テスト `metal_mha_mix_validation_and_callbacks_match_tape_reference` が共有）。比べる値は `History.loss`・step loss・`val_loss`・検証 logits・`EarlyStopping(restore_best_weights)` の復元重み・`ModelCheckpoint` の保存ファイルと in-memory の重み・`predict`。浮動小数点は bit 一致（NaN はクラス一致）、離散結果（バッチ列の先頭一致・停止 epoch・epoch 数・最良 epoch の index）は完全一致。
- **Flatten を含む 3 構成は検証データなし**: E1 が Flatten を含むモデルへの検証データを store 生成前に `Unsupported` とする（RULE §7。eval チェーンが MHA と Flatten の混在を受けない）ため、validation を付けられるのは Embedding→MHA→LayerNorm だけ。Flatten 構成は `Monitor::Loss` で callback を動かし、predict と保存・復元重みを比べる。E1・eval チェーンは変えていない。
- **CE の構成はない**: MHA 列の CrossEntropy は E1 が拒否する（#4537）。構成はすべて MSE で、判定は bit 一致だけ（`req2` は CE かつ `CE_REQ2_MEASURED_KEYS` 登録機材のときだけ真になる 4495 と同じ式を使うため、本構成では常に偽）。
- **不変**: tolerance・判定式・`CE_REQ2_MEASURED_KEYS`・`REQ2_MEASURED_4523`・RULE。unsafe・依存・本番コード・workflow の追加なし。
- **Metal 実機の実測（2026-11-30、HEAD 0d122be6b。Mac mini・Apple M4・macOS 27.0.1・rustc 1.100.0）**: `fit_on_mha_mix_tests_4536` は 4 件すべて pass（`--release --ignored --test-threads=1`。他の重い計算プロセスはなかった）。Tape 参照比較は、4 構成 × 2 回、validation・callback つきの 5 ケースともすべて bit 一致だった。離散結果（3 epoch・`stopped_epoch=Some(2)`・バッチ列）も完全一致した。REQ-2 の経路は一度も使っていない。回帰では `fit_on_cnn_tests_4494::metal`（7 件）と `fit_on_seq_layers_tests_4495`（6 件）がすべて pass した。bit 一致を外れたのは CE の構成だけで、その件数は 2026-11-29 の登録時と同じだった（登録済みの `metal:Apple M4` の REQ-2 で pass）。RULE §6 の登録が要る新しい bit 不一致は出ていない。

### #4601 の実装結果（CNN・Transformer の CUDA fit_on の転送・待ち回数の記録テスト。規範ではない）

- **方式**: facade の `fit_on` から診断カウンタへ届かないため、#4393 の MLP 記録（C5）と同じく `fit_on_loop.rs` の呼び出し列を backend-cuda の中で 1 スレッドに再現して数える（`crates/backend-cuda/src/fit_on_transfer_diag_tests_4601.rs`。#4393 の共通ヘルパーを `pub(super)` で再利用）。facade から直接数えた値ではない。出力は既存の `FIT_ON_TRANSFER`（`device=cuda-repro`）の形式。
- **ケース**: Metal M6 と同じラベルの `cnn_ce_val_acc`・`seq_a_ce_val`（要素数の合計 116・153 を前提として固定）と、MHA の `seq_d_mha_mha_mse_val`。upload の順序は経路どおり（CNN は y→x、ノード経路は x→y）。
- **観測できない範囲**: 診断カウンタを経ない `clone_htod`・`synchronize`（`pooling.rs` の解放リングの同期、`mha.rs` のスケール定数の初回 H2D 等）は数えられず、過少計数の可能性がある。`within` を合否として解釈しない。
- **記録専用**: 合否は健全性（確保・H2D・待ちが数えられる・loss が有限）だけ。新しい baseline にしない。§12 の上限を超えた場合は事実として記録し所有者へ戻す。
- **変えていないもの**: tolerance・§12 の上限と式・RULE（RULE-cnn-transformer-4523・RULE-mlp-4393）・依存・公開 API・本番コード。unsafe 0。
- **GB10 の実測（2026-11-30、HEAD 2e59ef3cd。NVIDIA GB10・driver 580.173.02・CUDA／NVRTC 13.0.88）**: `fit_on_transfer_diag_tests_4601` と回帰の `fit_on_transfer_diag_tests_4393` は、どちらも pass（`--ignored --test-threads=1`。他の GPU ジョブなし）。NVRTC を積んだ環境で回したのは初めて。実行条件は debug ビルド（`--release` なし）。`--release` でも 1 回回して pass し、回数は同じで、違ったのは `h2d_wall_us`（upload の壁時計時間）だけだった（#4608 の記載）。回帰の `fit_on_transfer_diag_tests_4393` は、RULE-mlp-4393 の C5 行の共通引数（`--release`・`--exact`）どおりの実行ではなく、回帰確認として回した（RULE は変えない）。3 ケースとも健全性検査を通った。total 行は次のとおりで、§12 の上限を超えた区間は無い（区間ごとも上限内）。`within` は合否に使っていない。
  - `cnn_ce_val_acc`: h2d=31・d2h=22・waits=16・allocs=129（上限 36・27・22）
  - `seq_a_ce_val`: h2d=31・d2h=16・waits=16・allocs=86（上限 37・22・16。waits は上限ちょうど）
  - `seq_d_mha_mha_mse_val`: h2d=31・d2h=16・waits=16・allocs=74（上限 46・31・16。waits は上限ちょうど）
  - CNN と MHA は、診断カウンタを経ない転送を数えていない（上の「観測できない範囲」）。そのため実際の回数はこれより多い可能性がある。
- **C6 行は登録しない**（記録専用のまま。2026-11-30 所有者判断。#4602 のコメントに記録）。理由は、診断カウンタを経ない転送を数えていない過少計数であること（上の「観測できない範囲」）と、§12 が実機の回数を記録だけにし新しい baseline にしないとしていること。
- 実装時のホスト（RTX 3060）は NVRTC を積んでおらず、コンパイルしか確かめていない。

### #4606 の実装結果（Metal の fit_on で Sigmoid・GELU の resident_activations を開く。規範ではない）

- **開けたもの**: `metal_fit_caps()` の `resident_activations` を true にした（Dense 経路・ノード経路・検証データの eval チェーン）。人の作業 #4602 の所有者決定（案 (a)）に従う。
- **拒否のまま**: Metal の Tanh（専用フラグ `resident_tanh = false`。`resident_activations` から導出しない）・TEL（#5319 で Metal は受理に変えた）・Mean・Adam × 段階 2・3。ROCm・未登録デバイスは 2 つのフラグとも false。拒否は store 生成前の `Unsupported`（層の添字と活性化名つき）。
- **テスト**: `fit_on_precheck_tests_4375`（Metal の表が Dense・ノード経路・混在計画で Sigmoid・GELU を受け Tanh を拒否することを Linux CI で固定）、`fit_on_parity_tests_4378` の `metal_act_cases`（SGD の 4 構成。CPU は bit 一致を CI で、Metal は `act_*` を実機で）、`fit_on_seq_layers_tests_4495` の `compare_tape_full_retry`（loss・step loss・val loss・検証 logits・最終パラメータ・`predict`・予測クラスを同一デバイスの Tape 参照と比べる）。CE×Adam×GELU は判定が `LossGrad` で受け入れ条件と合わないため Metal の新テストに含めない。
- **判定方式**: 浮動小数点値は bit 一致。CE の構成に限り `CE_REQ2_MEASURED_KEYS` の機材だけ REQ-2。離散結果は完全一致。
- **不変**: tolerance・判定式・既存の登録表 3 つ（4495 には #4606 のノード経路 MSE 用に 1 件の表 `REQ2_MEASURED_4606_NODE_MSE` を新設した。下の Mac 実測を参照）・RULE 2 本・backend・autodiff・シェーダー・依存・公開 API。`unsafe` 純増 0。
- **Mac 実測**: 測ったツリー `7179cb2ab`（main + #4610 + #4611）・Apple M4・`--release --ignored --test-threads=1` で実測した（2026-11-30）。bit 一致を外れたのは `fit_on_seq_layers_tests_4495::act_node_mse_matches_tape_reference` の `C-sigmoid-tape` だけで、`final_params` 60 要素のうち 1 要素が不一致、最大絶対誤差 5.820766091346741e-11（REQ-2 内）。loss・step_loss・val_loss・val_logits・predict・予測クラスは bit 一致。3 回測って 3 回とも同じ。`C-gelu-tape` と Dense 経路（4378 `act_*`）の MSE 2 構成は bit 一致、CE（`A-*-tape`・4378 の CE）は `CE_REQ2_MEASURED_KEYS` の範囲で REQ-2 合格、回帰（4494・4523・4536・4371・4372・4373 の Metal）は pass。RULE-mlp-4393 §6 に従って所有者へ戻し、2026-11-30 に所有者が `C-sigmoid-tape` の 1 構成だけを REQ-2 判定へ登録することを承認した（記録 https://github.com/Fandhe-AI/fandhe-ai/issues/4606#issuecomment-7267755361 、チャットでの選択の原文「C-sigmoid を登録 (推奨)」）。登録は `fit_on_seq_layers_tests_4495.rs` の `REQ2_MEASURED_4606_NODE_MSE`（`("metal:Apple M4", "C-sigmoid-tape")` の 1 件。CPU の CI で中身と引き当てを固定）。C-gelu と Dense の MSE は bit 一致のため登録しない。

### #4449 の実装結果（公開面検査の optim グループ glob の見逃しと `nn::{optim}` の誤検出。規範ではない）

- **直した 2 件**: `reexports_autodiff_optim_parent`（`crates/facade/tests/api_surface.rs`）が、グループ内の先頭以外にある glob（`optim::{Sgd as ChainSgd, *}`）と接頭辞のない入れ子（`optim::{Sgd, {*}}`）を見逃していた点、`nn::{optim}`・`nn::{optim as nn_optim}`・`nn::{optim::{Adam, *}}` を検出側へ倒していた点（#4368 の持ち越し P2）。
- **下限の仕組み**: 判定は「従来のトークン隣接走査 OR use ツリーの葉の展開」とした。従来走査のヒットを取り消せるのは、文がきれいに解析でき、use ツリーの判定が偽で、全ヒットが `nn` 直後の `optim` のときだけ。解析不能・別名の衝突・別の枝の `optim` は従来どおり検出側に倒れる。判定の前に生識別子を正規化するため、`r#fandhe_ai_autodiff::optim::*` も検出する（#4444 の後退を起こさない）。
- **変わる形**: `nn::r#optim::*` は検出から非検出へ変わる（`nn::{optim}` の修正と同種。`nn::optim` は別モジュール）。
- **据え置き**: 所有者承認済みの対象外（グループ内の `self`・別名経由・マクロ展開・`#[path]`・`pub mod` 内部）は広げていない。共有の `parse_use_tree_entries` も変えていない（専用の展開器を新設）。
- **テスト**: `workspace_keeps_resident_train_chain_entry_internal` と `..._optimizer_entry_internal` に正・負・下限の例を追加した。

### #4457 の実装結果（常駐チェーンの鍵変更時の解放。規範ではない）

- **変更の動機**: 上の「鍵の変更による解放は従来どおりその場で行う（別 issue）」の別 issue。端数バッチ（例: 11 行・バッチ 4 → 4,4,3 の繰り返し）では epoch ごとに鍵 `(m, 層幅, 種別)` が変わり、古い組をその場で drop すると CUDA managed 配置では `UnifiedSlice::drop` のイベント完了待ちが encode 区間に入りうる。この記述は旧挙動を指す履歴であり、本節で置き換える。
- **設計**: `DeviceParamStore` に代替スロット 1 組（`train_chain_bufs_alt`）・退避組（`train_chain_retired`。上限 `TRAIN_CHAIN_RETIRED_MAX_SETS = 2`）・同期の観測回数（`device_sync_epoch`）を足した。鍵が合わない現行の組は代替スロットへ移し、合えば入れ替える（A→B→A→B は確保 0・解放 0）。代替から追い出された組は退避組へ積み、`read_train_step_loss`／`wait_device` の成功後（epoch が進んだ後）の次の step の入口で解放する。同じ store の仕事は in-order のキューに積まれる前提で、退避後に成功した同期は退避前の仕事の完了を意味する。
- **保持量**: 同時に最大 4 組（この step 1 + 代替 1 + 退避 2）。鍵を恒久的に変えた後も代替スロットは 1 組残る。
- **残余ケース**: 同期なしに 3 種類以上の鍵が続いて退避組が上限を超えると、最古の組をその場で解放する（managed 配置では待ちうる）。Conv2d 列・`_into` 未対応の部品・MHA 列の hold 経由の解放も従来どおり（別 issue 候補）。
- **不変**: 数値（再利用バッファは書き込み前に全要素を上書きする既存契約）・tolerance・公開 API・失敗 step のバッファはキャッシュへ戻さず hold へ退避する契約・capture の適用条件。
- **テスト**: `train_chain` の mock テスト `fractional_batch_alternation_neither_allocates_nor_releases_after_warmup`・`third_key_retires_until_a_sync_and_releases_after_it`・`retired_sets_are_bounded_without_sync`・`alt_slot_survives_repeated_key_changes`（drop 数を区間で数える）。CPU の bit 一致回帰（`fit_on`・`train_step_chain`）は無変更で pass。
- **未実測**: CUDA 実機（GB10 を含む）での managed 配置の計測は未実施。受け入れ条件 (a) は mock で「チェーン区間の解放 0」を示した。実機の診断カウンタ（バッファ解放の計数）は別 issue 候補。

### #4622 の実装結果（GPU fit の step ごとの loss 読み出し時間の記録テスト。規範ではない）

#4435（loss を epoch 単位で読む方式を入れるか）の判断材料として、step ごとの `read_train_step_loss` が学習時間に占める割合を測る記録テストを足した。値は下の「実測」に記す（GB10・Mac mini。main セッションが測った）。§12 の上限・式・tolerance・判定式・RULE・依存・公開 API・本番の挙動は変えない（計時は `cfg(test)` 限定。unsafe の増減 0）。

- 方式: `fit_on_loop.rs` の `FIT_ON_TIMING_LOG`（`cfg(test)` のスレッドローカル。`None` なら `Instant` もデバイス呼び出しも足さない）。3 か所の読み出し（CNN・Linear・ノード経路）は private helper `read_step_loss` に集約した。分母は epoch の (2) バッチループの壁時計、分子は同じ窓の Σread。参考値として epoch 全体も出す。
- 既存カウンタで足りない理由: Metal の診断カウンタは回数・バイト数だけで時間を持たない。CUDA の `FIT_ON_TRANSFER`（#4393・#4601）は呼び出し列の再現で、facade の `fit_on` からは届かない。
- 構成: `mlp_relu_mse`・`cnn_ce`・`seq_mha_mha_mse`（MSE/CE・SGD 0.05・検証なし・callback なし）。E1 が GPU で拒否する TransformerEncoderLayer の代わりに MHA→MHA を使う。行数 256・バッチ 4（Bt=64）と 32（Bt=8）・3 epoch。構成ごとに warm-up 1 回の後、5 回計測して中央値を出す。
- 解釈: read には GPU の実行待ちが入り、純粋な D2H だけではない。`issue = step - read`（upload・encode のホスト側時間）と組で読み、ratio は epoch 単位の読み出しで減らせる時間の上限とする。
- 健全性（CI の CPU で固定）: step 数 = Bt、read ≤ step、Σstep ≤ train_loop ≤ epoch_total、計時の有無で loss と最終パラメータが bit 一致。合否の閾値は持たない。
- 実行: GB10 `cargo test -p fandhe-ai --release --lib fit_on_d2h_timing_tests_4622::cuda -- --ignored --test-threads=1 --nocapture`、Mac mini は `...::metal ...`。出力は `FIT_ON_D2H_TIMING` 行。

実測（2026-11-30。HEAD は main 4dc1b5eef に #4625・#4627・#4628 を重ねた tree。前後で他の GPU ジョブがないことを確かめた）:

- GB10（`cuda:NVIDIA GB10:sm_121`）: driver 580.173.02・CUDA 13.0
- Mac mini（`metal:Apple M4`）: macOS 27.0.1。1 回目は転送直後の Spotlight の索引作成（`mds_stores` が CPU 230〜330%）と重なったため捨て、索引作成が収まってから測り直した値を載せる（1 回目の ratio も 0.77〜0.95 で同じ傾向）

値は 5 回の中央値。train_loop・read は 3 epoch 分の合計、µs/step は read ÷（Bt × E）。

| 機材キー | 構成 | batch（Bt） | train_loop (us) | read (us) | issue (us) | ratio | read µs/step |
|---|---|---|---|---|---|---|---|
| GB10 | mlp_relu_mse | 4（64） | 10351 | 1799 | 8311 | 0.1738 | 9.4 |
| GB10 | mlp_relu_mse | 32（8） | 1641 | 442 | 1063 | 0.2691 | 18.4 |
| GB10 | cnn_ce | 4（64） | 49825 | 13461 | 36169 | 0.2702 | 70.1 |
| GB10 | cnn_ce | 32（8） | 33386 | 14382 | 18849 | 0.4306 | 599.3 |
| GB10 | seq_mha_mha_mse | 4（64） | 281422 | 107837 | 173445 | 0.3832 | 561.7 |
| GB10 | seq_mha_mha_mse | 32（8） | 231873 | 70115 | 161586 | 0.3024 | 2921.5 |
| Mac mini | mlp_relu_mse | 4（64） | 58665 | 55422 | 3076 | 0.9467 | 288.7 |
| Mac mini | mlp_relu_mse | 32（8） | 6091 | 5520 | 426 | 0.9153 | 230.0 |
| Mac mini | cnn_ce | 4（64） | 83530 | 77802 | 5528 | 0.9318 | 405.2 |
| Mac mini | cnn_ce | 32（8） | 30835 | 28588 | 2143 | 0.9273 | 1191.2 |
| Mac mini | seq_mha_mha_mse | 4（64） | 150420 | 134069 | 16048 | 0.8912 | 698.3 |
| Mac mini | seq_mha_mha_mse | 32（8） | 63954 | 50260 | 13545 | 0.7859 | 2094.2 |

読み方（事実の整理。判断は #4435）:

- read は「その step の GPU の実行待ち + 4 バイトの D2H」で、純粋な D2H はこのうちのごく一部である。
- CUDA は issue（ホスト側の upload・起動。issue ÷ train_loop）が 56〜80% を占め、read は 17〜43%。カーネルは起動と並行して進むので、read は step の末尾に残った GPU の仕事の待ちになる。
- Metal は read が 79〜95% を占め、issue（encode）は 5〜21%。encode が短く、GPU の実行の大半を read の完了待ちで受けていると読める（内訳は測っていない）。
- ratio は「read がすべて消えた場合」の緩い上限である（上の「解釈」と同じ）。実際には step ごとの同期をやめても GPU の仕事は残り、減るのは次の step の issue と重なる分だけとみられる。この見方での削減は min(issue, read) 程度（CUDA は read 側、Metal は issue 側）と見積もれるが、**見積りであり測っていない**。
- いずれも 256 行の小さな構成で、step あたりの固定費が大きく出る条件である。

### #4435 の所有者判断（2026-11-30。loss を epoch 単位で読む方式）

上の実測を材料に、所有者は**今回は実装しない**と決めた。§12 の「D2H ≤ 1／step」の設計と転送上限はそのまま保つ。

- 理由: ratio は緩い上限で、実際の削減は見積り（未測定）に留まる。値は 256 行の小さな構成でのもので、step あたりの固定費が大きく出ている。実装には train_chain 側でデバイス上に loss を貯める仕組み、§12 の改定、両方の機材での parity の測り直しが要る。
- 再検討の条件: 実際の学習で step ごとの同期が律速だと示す測定が出たら、改めて起票する（その時は、同期を外した試作で実際の削減量を先に測る）。

## #4639 の実装結果（fit_on の理由文を対応表へ向け、静的な未対応をまとめて報告。規範ではない）

- 利用者向けの理由文から本記録の節番号（「§9 段階 N」等）を外し、先頭に件数と `site/guides/gpu-training.md` の
  「対応範囲」節への案内を置く。節番号は各関数のドキュメンテーションコメントにだけ残る。
- E1 の静的検査（層・損失・optimizer・組合せ・eval 経路）は最初の 1 件で打ち切らず、1 つの `Unsupported` に集める
  （`compat/sequential/fit_on_report.rs`・`training.rs` の `fit_on_static_check`）。デバイスの解決と `MemoryOps` の能力は
  従来どおり単独で先に返す。`Unsupported` 以外のエラーは、先に集まった `Unsupported` がなければそのまま返す。
- 層は全層を分類して拒否を集める。計画が作れないあいだは層の並びの規則を評価できないため、その旨を報告文に付ける。
  分類済みの層だけで決まるデバイス能力・Adam・CrossEntropy の拒否は計画なしでも出す。
- 拒否する構成の集合・エラーの型・公開シグネチャは変えない。列挙は 20 件まで、残りは「ほか N 件」。


## #4659 の実装結果（Adam・AdamW の拒否理由を 1 件にまとめる。規範ではない）

- Adam・AdamW の拒否は、MHA・TransformerEncoder を含む場合も、CNN・LayerNorm・Embedding を CUDA・Metal・ROCm へ渡す場合も、
  計画あり・計画なしのどちらでも、利用者向けの 1 行（「Adam・AdamW は、<層の種類> を含むモデルでは GPU の学習ループで未対応」）にする。
  ヘッダの件数も 1 件分になる。層の種類は実モデルから出す（`fit_on_precheck.rs` の `AdamBlockingKinds`）。
  CPU で MHA・TransformerEncoder が原因のときは、CPU で通る CNN・LayerNorm・Embedding を並べない。
- 拒否する構成の集合は変えない（旧式 `adam && (mha || (non_dense && !node_chain_adam))` のまま）。
  テスト（`fit_on_adam_reason_tests_4659.rs`）に期待表を直書きして固定する。
- 利用者向けの optimizer の文で `FitOnLayerPlan::summary()` を使わない（空の名前の原因）。`summary()` は Dense 経路の
  `check_chain_static` の理由文に残り、その「結線計画」は本件の対象外とする。

## #5206 の実装結果（Metal の残差加算を forward 用と合流用に分ける。規範ではない）

- **部品**: tensor-core に `BackendOps::residual_merge_add_device_tracked`（既定は `residual_add_device_tracked` への委譲）を足した。autodiff の勾配合流（`train_chain.rs` の `PART_RES_MERGE`・`replay/run.rs` の dX 合流）だけがこちらを呼ぶ。CPU・CUDA・ROCm は委譲のままで挙動は不変。
- **Metal の数値方式**: forward 用（`residual_add_device_tracked`）は GPU のネイティブ f32 加算で `MetalBackendOps::add` と bit 一致する。合流用は binary64 へ広げて足し 1 回だけ f32 へ丸める soft-f64（`ebc_f64_*` を共有）で、eager の勾配合流（ホストの f32 加算）と bit 一致する。両者は非正規化数で異なるため部品を分けた。いずれも encode-only の確保版だけで、`_into_tracked` は既定の `Unsupported` のまま（呼び出し側が確保版へ落ちる）。
- **TEL は閉じたまま**（本 issue の時点。その後 #5319 で `transformer_encoder` を true にした）: `metal_fit_caps().transformer_encoder` は false を維持する。TEL の Metal 学習が Tape と bit 一致することは実測していないため。`mean` も部品なしで false。
- **検証**: `replay_residual_add_real_device_tests_5206.rs`（`#[ignore]`・Mac 実機）が、合流用のホスト・CPU 一致、forward 用の `BackendOps::add` 一致（非正規化数を含む）、契約エラー時に encode しないことを固定する。実機の実行は main セッションの担当。
