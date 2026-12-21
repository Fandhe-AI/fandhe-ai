//! 記録と再生（段 2a）の入口: eager で 1 step 流した後の `Tape` を読み、構造キーと再生計画を組み立てる。
//!
//! - `Tape` は読むだけ。並べ替え・値の実体化（`materialize_*`）・確保・RNG 消費はしない。
//! - 表にない形は `UnsupportedReason` を返し、計画を作らない（fail-closed）。
//! - 計画は `!Send`（後続で `DeviceBuffer` を持つ。`unsafe impl Send` は足さない）。
//!
//! 常駐状態（params・m・v・grads・AdamW のスカラー・予備・計画ごとの中間値）は `state`。
//! 再生ループは `run`、形ごとの計画と影の突き合わせは `set`、診断入口は `diag`。下ろし方は `ReplaySet::new` が記録時に自動で決める（Metal は B〈融合部品〉、ほかは A）。`with_lowering` で明示もできる。
//! 設計は `docs/metal-train-step-single-wait-design.md` §4・§6・§11.1・§12・§13。

pub(crate) mod diag;
#[cfg(test)]
mod diag_tests;
mod key;
mod lower;
pub(crate) mod nonfinite_switch;
mod prefetch_mask;
pub(crate) mod prefetch_switch;
#[cfg(test)]
mod prefetch_tests;
mod run;
#[cfg(test)]
mod run_tests;
mod set;
mod state;
#[cfg(test)]
mod state_tests;
#[cfg(test)]
mod tests;
pub(crate) mod wait_switch;

use crate::nn::optim::AdamW;
use crate::tape::NodeId;

/// 下ろし方（設計 §4.4）。キーに入れ、別の下ろし方の計画を取り違えない。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Lowering {
    A,
    B,
}

/// 計画を作らなかった理由。戻った理由ごとの回数（#5176）の鍵になる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnsupportedReason {
    UnsupportedOp(&'static str),
    DenseBwd,
    Hook,
    Checkpoint,
    Custom,
    CreateGraph,
    GateRejected,
    PrecheckRejected,
    PrecisionFlag,
    Poisoned,
    PatternMismatch,
    ParamMismatch,
    DropoutMismatch,
    Backend,
    LoweringUnsupported,
}

impl UnsupportedReason {
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Self::UnsupportedOp(name) => name,
            Self::DenseBwd => "dense_bwd",
            Self::Hook => "hook",
            Self::Checkpoint => "checkpoint",
            Self::Custom => "custom",
            Self::CreateGraph => "create_graph",
            Self::GateRejected => "gate_rejected",
            Self::PrecheckRejected => "precheck_rejected",
            Self::PrecisionFlag => "precision_flag",
            Self::Poisoned => "poisoned",
            Self::PatternMismatch => "pattern_mismatch",
            Self::ParamMismatch => "param_mismatch",
            Self::DropoutMismatch => "dropout_mismatch",
            Self::Backend => "backend",
            Self::LoweringUnsupported => "lowering_unsupported",
        }
    }
}

/// optimizer の構成（キーに入れる分だけ。lr・weight_decay は step ごとに変わりうるため入れない）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct OptimizerKey {
    pub(crate) beta1_bits: u32,
    pub(crate) beta2_bits: u32,
    pub(crate) eps_bits: u32,
    pub(crate) bias_correction: bool,
}

impl OptimizerKey {
    /// decoupled weight decay の AdamW 固定。
    pub(crate) fn from_adamw(opt: &AdamW) -> Self {
        let c = opt.config();
        Self {
            beta1_bits: c.beta1.to_bits(),
            beta2_bits: c.beta2.to_bits(),
            eps_bits: c.eps.to_bits(),
            bias_correction: opt.bias_correction(),
        }
    }
}

/// 組み立ての入力。
pub(crate) struct RecordSpec<'a> {
    /// optimizer の順に並べた学習対象の葉。
    pub(crate) params: &'a [NodeId],
    pub(crate) loss: NodeId,
    pub(crate) optimizer: OptimizerKey,
    /// `Op::Dropout` は p を持たないため呼び出し元が渡す（記録済みマスクと照合する）。
    pub(crate) dropout_p: Option<f32>,
    pub(crate) lowering: Lowering,
    /// 装置の世代（常駐バッファの世代。取得は #5174 以降）。
    pub(crate) device_generation: u64,
    pub(crate) create_graph: bool,
}
