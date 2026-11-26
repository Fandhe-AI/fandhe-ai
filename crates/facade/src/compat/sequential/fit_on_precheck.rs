//! `Sequential::fit_on` 系の GPU 固有の静的事前検査（E1）のうち、モデル構造に関わる部分
//! （イシュー #4375。`docs/compat-gpu-fit-entry-decision.md` §4 E1・§9 段階 1）。
//!
//! # 役割
//! - 層の許可リスト判定: 段階 1 の表（Linear と ReLU・Sigmoid・Tanh・GELU）以外を
//!   `BackendError::Unsupported` で拒否し、通る場合は Linear ごとの結線計画
//!   （[`FitOnLayerPlan`]）を返す。`LayerSpec` を `_` 腕なしの網羅 match で分類するため、
//!   新しい層を足すとここがコンパイルエラーになり、判定の更新が強制される（許可リスト方式。
//!   `contains_resident_unsupported_layer` は拒否リスト方式で素通りがあるため、多層防御の
//!   併用にとどめる）。
//! - 常駐チェーンの静的検証（[`FitOnLayerPlan::check_chain_static`]）: チェーンの `plan_train_chain` が
//!   データを見ずに `Unsupported` にする条件（末尾以外に活性化がない中間 Linear・最終出力幅 0）を、
//!   autodiff の同じ述語（`check_chain_static_layout`）で判定する。述語が 1 か所のため両者は食い違わない。
//! - eval 経路（検証データ）の静的判定: `build_device_chain_steps` に相当する条件を store なしで
//!   判定する。ただし E1 は恒等層（p = 0 の Dropout 系）を除いた計画を検査するため
//!   `Linear → Dropout(0)` を通すのに対し、既存ビルダーは元の層列を見て `None` を返すという差がある。
//!   その計画は GPU の検証（`fit_on_evaluate`）が `chain_steps` として使う（#4377 で結線済み）。
//! - デバイス能力（`MemoryOps`）の判定。
//!
//! # 呼び出し元
//! `compat/training.rs` の `fit_with_callbacks_named_path_to`（E1 の差し込み位置）だけ。
//! store の生成・転送・モデルとロガーへの副作用は一切ない（副作用なしの純関数）。
//! 計画からチェーンの `ChainStep` を組むのは #4376 の担当。

use super::*;
use fandhe_ai_autodiff::optim::resident_train_chain::check_chain_static_layout;
use fandhe_ai_tensor_core::{BackendOps, Device};

/// 結線計画の 1 要素（Linear 1 層と、その直後の活性化 1 つ）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::compat) struct FitOnLinearStep {
    /// `inner.layers()` 上の Linear 層の添字。
    pub(in crate::compat) layer_index: usize,
    /// bias を持つか（leaves の消費数が変わる）。
    pub(in crate::compat) has_bias: bool,
    /// 出力幅（重みの形状 `[in, out]` の `out`。最終層の幅 0 の静的拒否に使う）。
    pub(in crate::compat) out_features: usize,
    /// 直後の活性化（無ければ `Activation::None`）。
    pub(in crate::compat) activation: Activation,
}

/// E1 を通ったモデルの結線計画（p = 0 の Dropout 系は恒等写像として列から外してある）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::compat) struct FitOnLayerPlan {
    pub(in crate::compat) steps: Vec<FitOnLinearStep>,
    /// ホスト forward が形状検査をする層（Linear と、p = 0 でも rank 4 を要求する Dropout2d）を
    /// 元の層順に並べたもの。`run_fit_on` が「ホストの `fit` と同じ形状エラー」を同じバッチ位置で返す
    /// ために使う（決定記録 §9。恒等層を列から外した `steps` だけでは再現できない）。
    pub(in crate::compat) forward_checks: Vec<ForwardCheck>,
}

/// ホスト forward の形状検査の対象（[`FitOnLayerPlan::forward_checks`]）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::compat) enum ForwardCheck {
    /// Linear（重み `[in, out]`）。入力は rank 2 で列数が `in` と一致する必要がある。
    Linear {
        in_features: usize,
        out_features: usize,
    },
    /// p = 0 の Dropout2d。恒等写像だが `dropout2d_forward` は p = 0 でも rank 4 を要求する。
    Dropout2d,
}

impl FitOnLayerPlan {
    /// 検証データの eval 経路が、恒等層（p = 0 の Dropout 系）を除いたこの結線計画で組めるか。
    /// eval チェーンは Linear と直後の ReLU・Sigmoid・Tanh・GELU（または活性化なし）に対応する
    /// （学習チェーンが許す集合と同じ。Sigmoid・Tanh・GELU は eval チェーンが `Linear(None)` →
    /// 活性化部品の 2 段で実行する。#4377。デバイスごとの可否は E1 の `check_device_activations` が先に判定する）。学習側と同じく
    /// 恒等層を外した列で判定する（決定記録 §9。`predict_chain_layout_is_buildable` は元の層列を
    /// 見るため p = 0 の Dropout を含むモデルを誤って拒否する。P1 指摘の是正）。
    pub(in crate::compat) fn eval_chain_is_buildable(&self) -> bool {
        !self.steps.is_empty()
            && self.steps.iter().all(|s| {
                matches!(
                    s.activation,
                    Activation::None
                        | Activation::Relu
                        | Activation::Sigmoid
                        | Activation::Tanh
                        | Activation::Gelu
                )
            })
    }

    /// ホストの `fit` の最初の forward と同じ形状エラーを、`x_batch` の形状から静的に再現する
    /// （`gemm_out_shape`・`dropout2d_forward` と同じ関数・同じ variant。決定記録 §9）。
    /// 通れば最終出力の形状を返す（損失の y の形状検査に使う）。バッチごとに呼ぶ（形状はバッチ内の行数以外で変わらない）。
    pub(in crate::compat) fn host_forward_shape_check(
        &self,
        x_shape: &[usize],
    ) -> Result<Vec<usize>, AutodiffError> {
        let mut cur: Vec<usize> = x_shape.to_vec();
        for c in &self.forward_checks {
            match *c {
                ForwardCheck::Linear {
                    in_features,
                    out_features,
                } => {
                    cur = fandhe_ai_tensor_core::gemm_out_shape(&cur, &[in_features, out_features])
                        .map_err(AutodiffError::Shape)?;
                }
                ForwardCheck::Dropout2d => {
                    if cur.len() != 4 {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::RankMismatch {
                                expected: 4,
                                actual: cur.len(),
                            },
                        ));
                    }
                }
            }
        }
        Ok(cur)
    }

    /// 計画（恒等層を除いた Linear＋活性化の列）から、常駐チェーンの `ChainStep` 列を組む。
    /// `leaves` は `snapshot_resident_params` が返す、`trainable_parameters()` と同じ順
    /// （層順に weight → bias〈ある場合のみ〉）の葉。過不足があれば `None`（呼び出し元は内部エラー扱い）。
    /// 既存の `build_device_chain_steps` は元の層列を見るため p = 0 の Dropout 系を含むモデルで `None` に
    /// なる（§17 項目 4）。学習・評価とも計画側で組んでその差を吸収する。
    pub(in crate::compat) fn chain_steps<'a, 't>(
        &self,
        leaves: &'a [ResidentLeaf<'t>],
    ) -> Option<
        Vec<(
            &'a ResidentLeaf<'t>,
            Option<&'a ResidentLeaf<'t>>,
            Activation,
        )>,
    > {
        let mut cursor = leaves.iter();
        let mut out = Vec::with_capacity(self.steps.len());
        for s in &self.steps {
            let weight = cursor.next()?;
            let bias = if s.has_bias {
                Some(cursor.next()?)
            } else {
                None
            };
            out.push((weight, bias, s.activation));
        }
        cursor.next().is_none().then_some(out)
    }

    /// 理由文・ログ用の 1 行要約（層添字・bias・活性化）。
    pub(in crate::compat) fn summary(&self) -> String {
        self.steps
            .iter()
            .map(|s| {
                format!(
                    "{}:{}:{:?}",
                    s.layer_index,
                    if s.has_bias { "bias" } else { "nobias" },
                    s.activation
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn unsupported(msg: String) -> BackendError {
    BackendError::Unsupported(msg)
}

/// `LayerSpec` の Debug 表記から種別名（バリアント名）だけを取り出す。
fn spec_kind(spec: &LayerSpec) -> String {
    format!("{spec:?}")
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

/// 層 1 つの分類結果。
enum Class {
    Linear,
    Act(Activation),
    /// p = 0 の Dropout 系（恒等写像として列から外す）。
    Identity,
}

/// デバイス種別ごとの常駐学習チェーン向け静的能力（実装の有無だけ。初期化は伴わない）。
/// 決定記録 §4 E1・§6。バックエンドの実装状況（`memory_ops` と活性化フックの上書き）を写した表で、
/// `Device` は `non_exhaustive` で `_` 腕が新しいデバイスも受けるため、デバイスを足してもコンパイル
/// エラーにはならない。未登録のデバイスは既定で未対応（fail-closed）となり、対応するときは
/// 明示の腕を足す。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::compat) struct DeviceFitCaps {
    /// `MemoryOps` を実装するか（ROCm は未実装）。
    pub(in crate::compat) memory_ops: bool,
    /// 常駐チェーンの Sigmoid・Tanh・Gelu 用フック（`activation_forward_device_tracked` と
    /// backward）を実装するか。Metal・ROCm は既定の `Unsupported` のまま（#4376 の暫定エラーに
    /// 落とさず E1 で拒否する）。
    pub(in crate::compat) resident_activations: bool,
}

pub(in crate::compat) fn device_fit_caps(device: Device) -> DeviceFitCaps {
    match device {
        Device::Cpu | Device::Cuda(_) => DeviceFitCaps {
            memory_ops: true,
            resident_activations: true,
        },
        #[cfg(target_os = "macos")]
        Device::Metal => DeviceFitCaps {
            memory_ops: true,
            resident_activations: false,
        },
        // 未実装の ROCm と、将来増えるデバイス（`Device` は `non_exhaustive`）は fail-closed で
        // 未対応として扱う（対応を足すときはここへ明示の腕を足す）。
        _ => DeviceFitCaps {
            memory_ops: false,
            resident_activations: false,
        },
    }
}

/// デバイス能力（`MemoryOps`）の判定。静的な対応可否（[`device_fit_caps`]）と、対応するデバイスの
/// 初期化結果を分ける: 未実装は `Unsupported`、実装済みなのに `memory_ops()` が `None`
/// （CUDA・Metal の初期化失敗）は `DeviceUnavailable`。
///
/// 注意（初期化の範囲）: `BackendOps::memory_ops()` の呼び出しは、CUDA・Metal では共有リソース
/// （コンテキスト・デバイスハンドルのプロセス内キャッシュ）を初めて使うときに初期化しうる。
/// 初期化はプロセス内の共有キャッシュに限られ、モデル・コールバック・ロガーへの副作用はない。
pub(in crate::compat) fn check_memory_ops(
    ops: &dyn BackendOps,
    device: Device,
    ctx: &str,
) -> Result<(), BackendError> {
    if !device_fit_caps(device).memory_ops {
        return Err(unsupported(format!(
            "{ctx}: このデバイスのバックエンドは MemoryOps を実装しないため GPU の学習ループ\
             （常駐 store）を構築できない（暗黙の CPU フォールバックはしない）"
        )));
    }
    if ops.memory_ops().is_none() {
        return Err(BackendError::DeviceUnavailable(format!(
            "{ctx}: デバイスの MemoryOps の初期化に失敗した（バックエンドは対応しているが\
             デバイスを使える状態にできない）"
        )));
    }
    Ok(())
}

impl FitOnLayerPlan {
    /// 常駐チェーンの静的検証（`plan_train_chain` が呼ぶ述語と同じ関数。活性化の位置規則と最終層の
    /// 出力幅 0。データ・バッファに触れない純粋な検査）を計画へ掛ける。`Linear → Linear`（末尾以外に
    /// 活性化がない）と最終出力幅 0 を store 生成前に `Unsupported` で拒否する（決定記録 §4 E1・§6）。
    /// 末尾活性化は fit の入口が許す側（`allow_final_activation = true`）で判定する。
    pub(in crate::compat) fn check_chain_static(&self, ctx: &str) -> Result<(), BackendError> {
        let layers: Vec<(Activation, usize)> = self
            .steps
            .iter()
            .map(|s| (s.activation, s.out_features))
            .collect();
        check_chain_static_layout(&layers, true).map_err(|e| match e {
            BackendError::Unsupported(m) => unsupported(format!(
                "{ctx}: 常駐チェーンの静的検証で未対応（結線計画 {}）: {m}",
                self.summary()
            )),
            other => other,
        })
    }

    /// 計画中の Sigmoid・Tanh・Gelu が、対象デバイスの常駐チェーンのフックで処理できるか。
    /// できなければ層と活性化を示す `Unsupported` を返す（store 生成前。#4376 の暫定エラーに
    /// 落とさない）。
    pub(in crate::compat) fn check_device_activations(
        &self,
        device: Device,
        ctx: &str,
    ) -> Result<(), BackendError> {
        if device_fit_caps(device).resident_activations {
            return Ok(());
        }
        for s in &self.steps {
            if matches!(
                s.activation,
                Activation::Sigmoid | Activation::Tanh | Activation::Gelu
            ) {
                return Err(unsupported(format!(
                    "{ctx}: 層 {}（Linear 直後の活性化 {:?}）はこのデバイスのバックエンドが常駐チェーンの\
                     活性化フックを実装しないため GPU の学習ループでは未対応（決定記録 §4 E1・§6）",
                    s.layer_index, s.activation
                )));
            }
        }
        Ok(())
    }
}

impl Sequential {
    /// E1 の層判定。許可する構成だけ [`FitOnLayerPlan`] を返し、それ以外は `Unsupported`。
    pub(in crate::compat) fn fit_on_layer_plan(
        &self,
        ctx: &str,
    ) -> Result<FitOnLayerPlan, BackendError> {
        let layers = self.inner.layers();
        if self.specs.len() != layers.len() {
            return Err(unsupported(format!(
                "{ctx}: 層の構成記録（{}）と層数（{}）が一致しない（fail-closed）",
                self.specs.len(),
                layers.len()
            )));
        }
        let reject = |i: usize, spec: &LayerSpec, why: &str| {
            unsupported(format!(
                "{ctx}: 層 {i}（{}）は {why}（決定記録 `docs/compat-gpu-fit-entry-decision.md` §9 \
                 段階 1 の対象外）",
                spec_kind(spec)
            ))
        };
        let dropout = |i: usize, spec: &LayerSpec, p: f32| {
            if p == 0.0 {
                Ok(Class::Identity)
            } else {
                Err(reject(
                    i,
                    spec,
                    "学習中に p > 0 のため GPU の学習ループでは未対応",
                ))
            }
        };

        // 1) 層ごとの分類（網羅 match。`_` 腕を使わない）。
        let mut kept: Vec<(usize, Class)> = Vec::new();
        for (i, spec) in self.specs.iter().enumerate() {
            let layer = &layers[i];
            let class = match spec {
                LayerSpec::Linear { .. } => {
                    // 多層防御: spec と実体の食い違い・再パラメータ化は拒否する。
                    match layer.as_linear() {
                        Some(l) if !l.is_parametrized() => Class::Linear,
                        _ => {
                            return Err(reject(
                                i,
                                spec,
                                "実体が Linear でない、または再パラメータ化されているため未対応",
                            ));
                        }
                    }
                }
                LayerSpec::Relu if layer.as_relu() => Class::Act(Activation::Relu),
                LayerSpec::Sigmoid if layer.as_sigmoid() => Class::Act(Activation::Sigmoid),
                // Tanh は trait に判別子がないため spec だけで判別する。
                LayerSpec::Tanh => Class::Act(Activation::Tanh),
                // `as_gelu()` は誤差関数版だけ true（`GeluTanh` を GELU に写さない。#4372）。
                LayerSpec::Gelu if layer.as_gelu() => Class::Act(Activation::Gelu),
                LayerSpec::Relu | LayerSpec::Sigmoid | LayerSpec::Gelu => {
                    return Err(reject(i, spec, "構成記録と実体が食い違うため未対応"));
                }
                LayerSpec::Dropout { p }
                | LayerSpec::Dropout2d { p }
                | LayerSpec::AlphaDropout { p } => dropout(i, spec, *p)?,
                LayerSpec::Silu
                | LayerSpec::Hardswish
                | LayerSpec::GeluTanh
                | LayerSpec::LeakyRelu { .. }
                | LayerSpec::Elu { .. }
                | LayerSpec::Softmax { .. }
                | LayerSpec::LogSoftmax { .. }
                | LayerSpec::Softplus { .. }
                | LayerSpec::Flatten { .. }
                | LayerSpec::Conv2d { .. }
                | LayerSpec::Conv3d { .. }
                | LayerSpec::ConvTranspose2d { .. }
                | LayerSpec::ConvTranspose3d { .. }
                | LayerSpec::Conv1d { .. }
                | LayerSpec::ConvTranspose1d { .. }
                | LayerSpec::Unflatten { .. }
                | LayerSpec::Permute { .. }
                | LayerSpec::Transpose { .. }
                | LayerSpec::LayerNorm { .. }
                | LayerSpec::RmsNorm { .. }
                | LayerSpec::BatchNorm1d { .. }
                | LayerSpec::BatchNorm2d { .. }
                | LayerSpec::BatchNorm3d { .. }
                | LayerSpec::Embedding { .. }
                | LayerSpec::Mish
                | LayerSpec::Selu
                | LayerSpec::Softsign
                | LayerSpec::Hardsigmoid
                | LayerSpec::LogSigmoid
                | LayerSpec::Tanhshrink
                | LayerSpec::Celu { .. }
                | LayerSpec::Hardshrink { .. }
                | LayerSpec::Softshrink { .. }
                | LayerSpec::Softmin { .. }
                | LayerSpec::Threshold { .. }
                | LayerSpec::RRelu { .. }
                | LayerSpec::Hardtanh { .. }
                | LayerSpec::Relu6
                | LayerSpec::Glu { .. }
                | LayerSpec::PRelu { .. }
                | LayerSpec::EmbeddingBag { .. }
                | LayerSpec::MultiheadAttention { .. }
                | LayerSpec::MultiheadAttentionConfig { .. }
                | LayerSpec::TransformerEncoder { .. }
                | LayerSpec::TransformerDecoderLayer { .. }
                | LayerSpec::Transformer { .. }
                | LayerSpec::MaxPool2d { .. }
                | LayerSpec::MaxPool1d { .. }
                | LayerSpec::MaxPool3d { .. }
                | LayerSpec::AvgPool3d { .. }
                | LayerSpec::AvgPool2d { .. }
                | LayerSpec::AvgPool1d { .. }
                | LayerSpec::AdaptiveAvgPool2d { .. }
                | LayerSpec::AdaptiveAvgPool1d { .. }
                | LayerSpec::AdaptiveMaxPool2d { .. }
                | LayerSpec::AdaptiveMaxPool1d { .. }
                | LayerSpec::AdaptiveAvgPool3d { .. }
                | LayerSpec::AdaptiveMaxPool3d { .. }
                | LayerSpec::FractionalMaxPool2d { .. }
                | LayerSpec::FractionalMaxPool3d { .. }
                | LayerSpec::GlobalPool { .. }
                | LayerSpec::Mean { .. }
                | LayerSpec::Upsample { .. }
                | LayerSpec::UpsampleScaleFactor { .. }
                | LayerSpec::ZeroPad2d { .. }
                | LayerSpec::Identity
                | LayerSpec::GroupNorm { .. }
                | LayerSpec::InstanceNorm { .. }
                | LayerSpec::LpPool1d { .. }
                | LayerSpec::LpPool2d { .. }
                | LayerSpec::LpPool3d { .. }
                | LayerSpec::ChannelShuffle { .. }
                | LayerSpec::PixelShuffle { .. }
                | LayerSpec::PixelUnshuffle { .. }
                | LayerSpec::Unfold { .. }
                | LayerSpec::Fold { .. }
                | LayerSpec::LocalResponseNorm { .. }
                | LayerSpec::Reparam { .. }
                | LayerSpec::Unsupported { .. } => {
                    return Err(reject(i, spec, "GPU の学習ループでは未対応"));
                }
            };
            kept.push((i, class));
        }

        // 2) 多層防御: 拒否リスト方式の既存判定にも掛ける。
        if self.contains_resident_unsupported_layer() {
            return Err(unsupported(format!(
                "{ctx}: 常駐経路が対応しない層を含む（決定記録 §9 段階 1 の対象外）"
            )));
        }

        // 3) 構造の検査（p = 0 の Dropout 系を外した列）。
        let mut steps: Vec<FitOnLinearStep> = Vec::new();
        let mut iter = kept
            .iter()
            .filter(|(_, c)| !matches!(c, Class::Identity))
            .peekable();
        if iter.peek().is_none() {
            return Err(unsupported(format!(
                "{ctx}: 学習対象の層がない空モデルは GPU の学習ループでは未対応"
            )));
        }
        while let Some((i, class)) = iter.next() {
            match class {
                Class::Linear => {
                    let has_bias = layers[*i].as_linear().is_some_and(|l| l.bias().is_some());
                    // 再パラメータ化は分類で拒否済みで、重みは `[in, out]`。形状が想定外なら
                    // 幅 0 扱い（fail-closed。最終層なら静的検査が拒否する）。
                    let out_features = layers[*i]
                        .as_linear()
                        .and_then(|l| l.weight().shape().get(1).copied())
                        .unwrap_or(0);
                    let activation = match iter.peek() {
                        Some((_, Class::Act(a))) => {
                            let a = *a;
                            iter.next();
                            a
                        }
                        _ => Activation::None,
                    };
                    steps.push(FitOnLinearStep {
                        layer_index: *i,
                        has_bias,
                        out_features,
                        activation,
                    });
                }
                Class::Act(_) => {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {i} の活性化が Linear の直後にない（先頭または連続する活性化は \
                         GPU の学習ループでは未対応。決定記録 §9 段階 1）"
                    )));
                }
                Class::Identity => {}
            }
        }
        // 4) ホスト forward の形状検査の対象を元の層順に並べる（Linear と Dropout2d）。
        let mut forward_checks = Vec::new();
        for (i, spec) in self.specs.iter().enumerate() {
            match spec {
                LayerSpec::Linear { .. } => {
                    if let Some(l) = layers[i].as_linear() {
                        let w = l.weight().shape();
                        forward_checks.push(ForwardCheck::Linear {
                            in_features: w.first().copied().unwrap_or(0),
                            out_features: w.get(1).copied().unwrap_or(0),
                        });
                    }
                }
                LayerSpec::Dropout2d { .. } => forward_checks.push(ForwardCheck::Dropout2d),
                _ => {}
            }
        }
        Ok(FitOnLayerPlan {
            steps,
            forward_checks,
        })
    }

    /// 検証データの eval 経路（`predict_device_chain`）が使えるかを store なしで判定する。
    /// 条件は `build_device_chain_steps` と同じ（層が空でなく、各層が Linear で、直後の ReLU だけ
    /// 融合できる）。#4377 で広げたのは fit の検証用（`Loss` 末尾）の eval だけで、Logits 末尾のこのビルダーは ReLU のまま変えない。
    #[cfg(test)]
    pub(in crate::compat) fn predict_chain_layout_is_buildable(&self) -> bool {
        let layers = self.inner.layers();
        if layers.is_empty() {
            return false;
        }
        let mut i = 0;
        while i < layers.len() {
            if layers[i].as_linear().is_none_or(|l| l.is_parametrized()) {
                return false;
            }
            i += if layers.get(i + 1).is_some_and(|n| n.as_relu()) {
                2
            } else {
                1
            };
        }
        true
    }
}
