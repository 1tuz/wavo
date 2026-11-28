// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Checked metadata for the offline GigaAM-v4 Zapformer encoder.

use crate::error::{Result, bail};
use crate::gguf::Gguf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
  Silu,
  Swish,
}

#[derive(Debug, Clone)]
pub struct Stack {
  pub downsample: usize,
  pub dim: usize,
  pub layers: usize,
  pub heads: usize,
  pub qdim: usize,
  pub vdim: usize,
  /// Full feed-forward hidden width, not the multiplier from the source config.
  pub ff: usize,
  /// Zero omits both the convolution module and the second feed-forward module.
  pub kernel: usize,
}

#[derive(Debug, Clone)]
pub struct Config {
  pub mels: usize,
  pub embed: usize,
  pub channels: [usize; 3],
  pub stacks: Vec<Stack>,
  pub causal_frontend: bool,
  pub activation: Activation,
  pub theta: f32,
  pub max_seq_len: usize,
  pub joint: usize,
  pub hidden: usize,
  pub classes: usize,
  pub max_symbols: usize,
}

impl Config {
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &["gigaam_v4"])?;
    g.check("stt.gigaam_v4.schema", &[1u32])?;
    g.check("stt.gigaam_v4.head_kind", &["rnnt"])?;
    g.check("stt.gigaam_v4.output", &["e2e"])?;
    g.check("stt.gigaam_v4.predictor.n_layers", &[1u32])?;
    g.check("stt.gigaam_v4.joint.activation", &["relu"])?;
    g.check("stt.gigaam_v4.max_symbols", &[10u32])?;
    g.check("stt.gigaam_v4.encoder.projection_weights_scaled", &[true])?;
    g.check("stt.frontend.sample_rate", &[16000u32])?;
    g.check("stt.frontend.n_fft", &[320u32])?;
    g.check("stt.frontend.win_length", &[320u32])?;
    g.check("stt.frontend.hop_length", &[160u32])?;
    g.check("stt.frontend.center", &[false])?;
    let key = |s: &str| format!("stt.gigaam_v4.encoder.{s}");
    let array = |s: &str| -> Result<Vec<usize>> {
      Ok(g.array::<u32>(&key(s))?.into_iter().map(|v| v as usize).collect())
    };
    let arrays = [
      "downsampling_factor",
      "encoder_dim",
      "num_encoder_layers",
      "num_heads",
      "query_head_dim",
      "value_head_dim",
      "feedforward_multiple",
      "conv_params",
    ]
    .map(array);
    let arrays = arrays.into_iter().collect::<Result<Vec<_>>>()?;
    let count = arrays[0].len();
    if count == 0 || arrays.iter().any(|a| a.len() != count) {
      bail!("GigaAM-v4 encoder stack metadata arrays have different lengths or are empty");
    }
    let channels = array("frontend_channels")?;
    let Ok(channels) = <[usize; 3]>::try_from(channels) else {
      bail!("GigaAM-v4 frontend_channels must have three entries");
    };
    let activation = match g.get::<&str>(&key("activation"))? {
      "silu" => Activation::Silu,
      "swish" => Activation::Swish,
      a => bail!("unsupported GigaAM-v4 activation {a:?}"),
    };
    let u = |s: &str| g.get::<u32>(&format!("stt.gigaam_v4.{s}")).map(|v| v as usize);
    let mut stacks = Vec::with_capacity(count);
    for i in 0..count {
      let ff = arrays[1][i].checked_mul(arrays[6][i]);
      let Some(ff) = ff else { bail!("GigaAM-v4 feed-forward width overflows") };
      stacks.push(Stack {
        downsample: arrays[0][i],
        dim: arrays[1][i],
        layers: arrays[2][i],
        heads: arrays[3][i],
        qdim: arrays[4][i],
        vdim: arrays[5][i],
        ff,
        kernel: arrays[7][i],
      });
    }
    let cfg = Self {
      mels: g.get::<u32>("stt.frontend.num_mels")? as usize,
      embed: u("encoder.embed_dim")?,
      channels,
      stacks,
      causal_frontend: g.get::<bool>(&key("causal_frontend"))?,
      activation,
      theta: g.get::<f32>(&key("rope_theta"))?,
      max_seq_len: u("encoder.max_seq_len")?,
      joint: u("joint.hidden")?,
      hidden: u("predictor.hidden")?,
      classes: u("joint.num_classes")?,
      max_symbols: u("max_symbols")?,
    };
    cfg.validate()?;
    Ok(cfg)
  }

  fn validate(&self) -> Result<()> {
    if self.mels < 7
      || self.embed == 0
      || self.channels.contains(&0)
      || self.joint == 0
      || self.hidden == 0
      || self.classes < 2
      || self.max_symbols == 0
      || self.max_seq_len == 0
      || !self.theta.is_finite()
      || self.theta <= 0.0
    {
      bail!("unsupported GigaAM-v4 frontend, head, or rotary dimensions");
    }
    let max = self.stacks.iter().map(|s| s.downsample).max().unwrap_or(0);
    for (i, s) in self.stacks.iter().enumerate() {
      if s.downsample == 0
        || !max.is_multiple_of(s.downsample)
        || s.dim == 0
        || s.layers == 0
        || s.heads == 0
        || s.qdim == 0
        || !s.qdim.is_multiple_of(2)
        || s.vdim == 0
        || s.ff == 0
        || (s.kernel != 0 && s.kernel.is_multiple_of(2))
      {
        bail!("unsupported GigaAM-v4 stack {i}: {s:?}");
      }
    }
    if self.stacks.is_empty() {
      bail!("GigaAM-v4 has no encoder stacks");
    }
    Ok(())
  }
}

/// Per-position cosines followed by sines. Preserve the checkpoint's rounded RoPE tables.
pub fn rope_table(g: &Gguf, cfg: &Config, qdim: usize) -> Result<Vec<f32>> {
  g.tensor(&format!("encoder.rope.{qdim}"), &[qdim, cfg.max_seq_len])?.to_f32()
}

#[cfg(test)]
mod tests {
  use super::*;

  fn tiny() -> Config {
    Config {
      mels: 8,
      embed: 4,
      channels: [2, 2, 2],
      stacks: vec![Stack {
        downsample: 2,
        dim: 4,
        layers: 1,
        heads: 2,
        qdim: 2,
        vdim: 3,
        ff: 8,
        kernel: 3,
      }],
      causal_frontend: true,
      activation: Activation::Silu,
      theta: 10000.0,
      max_seq_len: 10000,
      joint: 4,
      hidden: 4,
      classes: 5,
      max_symbols: 10,
    }
  }

  #[test]
  fn checks_stack_geometry() {
    let mut c = tiny();
    c.validate().unwrap(); // Q/K and V widths need not be equal.
    c.stacks[0].qdim = 3;
    assert!(c.validate().is_err());
    c = tiny();
    c.stacks.push(Stack { downsample: 3, ..c.stacks[0].clone() });
    assert!(c.validate().is_err());
    c = tiny();
    c.stacks[0].kernel = 0;
    c.validate().unwrap(); // Transformer-only stacks are present in v4.
  }
}
