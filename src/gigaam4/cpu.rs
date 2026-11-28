// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Offline GigaAM-v4 Zapformer encoder, with resident F32 reference weights.
// Adapted from gigaam/encoder.py (SberDevices/GigaAM). Zapformer operations derive from
// Xiaomi Corp., Daniel Povey / Zengwei Yao, licensed under Apache-2.0; see NOTICE.

use super::config::{Activation, Config, Stack, rope_table};
use crate::cpu::{dot, matmul, par_each, rows4};
use crate::error::{Result, bail};
use crate::gguf::Gguf;

struct Linear {
  input: usize,
  output: usize,
  weights: Vec<f32>,
  bias: Vec<f32>,
}

impl Linear {
  fn load(g: &Gguf, name: &str, input: usize, output: usize, bias: bool) -> Result<Self> {
    let weights = g.tensor(&format!("{name}.weight"), &[input, output])?.to_f32()?;
    let bias = if bias {
      g.tensor(&format!("{name}.bias"), &[output])?.to_f32()?
    } else {
      vec![0.0; output]
    };
    Ok(Self { input, output, weights: rows4(weights, input), bias })
  }

  /// The reverse stack projection uses the very same scaled weights, transposed.
  fn transpose(&self) -> Self {
    let mut weights = vec![0.0; self.input * self.output];
    for i in 0..self.input {
      for o in 0..self.output {
        weights[i * self.output + o] = self.weights[o * self.input + i];
      }
    }
    Self {
      input: self.output,
      output: self.input,
      weights: rows4(weights, self.output),
      bias: vec![0.0; self.input],
    }
  }

  fn run(&self, x: &[f32]) -> Vec<f32> {
    let mut output = vec![0.0; x.len() / self.input * self.output];
    let padded = self.weights.len() / self.input;
    par_each(
      output.chunks_mut(8 * self.output).enumerate(),
      || (),
      |_, (block, y)| {
        let frames = y.len() / self.output;
        let v =
          matmul(&self.weights, &x[8 * block * self.input..][..frames * self.input], self.input);
        for (y, v) in y.chunks_exact_mut(self.output).zip(v.chunks_exact(padded)) {
          for ((y, &v), &b) in y.iter_mut().zip(v).zip(&self.bias) {
            *y = v + b;
          }
        }
      },
    );
    output
  }
}

struct Feature {
  /// Channel-major [channel, time, frequency], with batch size one.
  data: Vec<f32>,
  time: usize,
  freq: usize,
}

struct Conv2d {
  input: usize,
  output: usize,
  kernel: [usize; 2],
  stride: [usize; 2],
  /// Time before/after, frequency before/after.
  padding: [usize; 4],
  groups: usize,
  weights: Vec<f32>,
  bias: Vec<f32>,
}

impl Conv2d {
  fn load(
    g: &Gguf,
    name: &str,
    channels: [usize; 2],
    kernel: usize,
    stride: usize,
    padding: [usize; 4],
    groups: usize,
  ) -> Result<Self> {
    let [input, output] = channels;
    Ok(Self {
      input,
      output,
      kernel: [kernel; 2],
      stride: [stride; 2],
      padding,
      groups,
      weights: g
        .tensor(&format!("{name}.weight"), &[kernel, kernel, input / groups, output])?
        .to_f32()?,
      bias: g.tensor(&format!("{name}.bias"), &[output])?.to_f32()?,
    })
  }

  fn run(&self, x: &Feature) -> Feature {
    let [kt, kf] = self.kernel;
    let [st, sf] = self.stride;
    let [pt, pb, pl, pr] = self.padding;
    let time = (x.time + pt + pb - kt) / st + 1;
    let freq = (x.freq + pl + pr - kf) / sf + 1;
    let mut data = vec![0.0; self.output * time * freq];
    let in_group = self.input / self.groups;
    let out_group = self.output / self.groups;
    par_each(
      data.chunks_exact_mut(time * freq).enumerate(),
      || (),
      |_, (oc, y)| {
        let ic0 = oc / out_group * in_group;
        let weights = &self.weights[oc * in_group * kt * kf..];
        for ot in 0..time {
          for of in 0..freq {
            let mut sum = self.bias[oc];
            for ic in 0..in_group {
              for t in 0..kt {
                let it = (ot * st + t).wrapping_sub(pt);
                if it >= x.time {
                  continue;
                }
                for f in 0..kf {
                  let inf = (of * sf + f).wrapping_sub(pl);
                  if inf < x.freq {
                    let value = x.data[((ic0 + ic) * x.time + it) * x.freq + inf];
                    sum += value * weights[(ic * kt + t) * kf + f];
                  }
                }
              }
            }
            y[ot * freq + of] = sum;
          }
        }
      },
    );
    Feature { data, time, freq }
  }
}

struct Frontend {
  conv: [Conv2d; 3],
  depthwise: Conv2d,
  pointwise1: Conv2d,
  pointwise2: Conv2d,
  out: Linear,
}

impl Frontend {
  fn load(g: &Gguf, c: &Config) -> Result<Self> {
    let p = "encoder.encoder_embed";
    let [c1, c2, c3] = c.channels;
    let (kernel, padding) = if c.causal_frontend { (3, [2, 0, 1, 1]) } else { (7, [3; 4]) };
    let first = if c.causal_frontend { [2, 0, 1, 1] } else { [1; 4] };
    let freq = ((c.mels - 1) / 2 - 1) / 2;
    Ok(Self {
      conv: [
        Conv2d::load(g, &format!("{p}.conv1"), [1, c1], 3, 1, first, 1)?,
        Conv2d::load(g, &format!("{p}.conv2"), [c1, c2], 3, 2, [1, 1, 0, 0], 1)?,
        Conv2d::load(g, &format!("{p}.conv3"), [c2, c3], 3, 2, [1, 1, 0, 0], 1)?,
      ],
      depthwise: Conv2d::load(
        g,
        &format!("{p}.convnext.depthwise_conv"),
        [c3, c3],
        kernel,
        1,
        padding,
        c3,
      )?,
      pointwise1: Conv2d::load(
        g,
        &format!("{p}.convnext.pointwise_conv1"),
        [c3, 3 * c3],
        1,
        1,
        [0; 4],
        1,
      )?,
      pointwise2: Conv2d::load(
        g,
        &format!("{p}.convnext.pointwise_conv2"),
        [3 * c3, c3],
        1,
        1,
        [0; 4],
        1,
      )?,
      out: Linear::load(g, &format!("{p}.out"), c3 * freq, c.embed, true)?,
    })
  }

  fn run(&self, mel: &[f32], c: &Config) -> Vec<f32> {
    let mut x = Feature { data: mel.to_vec(), time: mel.len() / c.mels, freq: c.mels };
    for conv in &self.conv {
      x = conv.run(&x);
      activate(&mut x.data, c.activation, false);
    }
    let mut branch = self.pointwise1.run(&self.depthwise.run(&x));
    activate(&mut branch.data, c.activation, true);
    let branch = self.pointwise2.run(&branch);
    add(&mut x.data, &branch.data);
    let channels = c.channels[2];
    let mut rows = vec![0.0; x.data.len()];
    for t in 0..x.time {
      for ch in 0..channels {
        let dst = (t * channels + ch) * x.freq;
        let src = (ch * x.time + t) * x.freq;
        rows[dst..][..x.freq].copy_from_slice(&x.data[src..][..x.freq]);
      }
    }
    self.out.run(&rows)
  }
}

struct FeedForward {
  input: Linear,
  output: Linear,
}

impl FeedForward {
  fn load(g: &Gguf, p: &str, c: &Stack) -> Result<Self> {
    Ok(Self {
      input: Linear::load(g, &format!("{p}.in_proj"), c.dim, c.ff, true)?,
      output: Linear::load(g, &format!("{p}.out_proj"), c.ff, c.dim, true)?,
    })
  }

  fn run(&self, x: &[f32], activation: Activation) -> Vec<f32> {
    let mut y = self.input.run(x);
    activate(&mut y, activation, false);
    self.output.run(&y)
  }
}

struct Attention {
  norm: Vec<f32>,
  qk: Linear,
  vg: Linear,
  out: Linear,
}

impl Attention {
  fn load(g: &Gguf, p: &str, c: &Stack) -> Result<Self> {
    Ok(Self {
      norm: g.tensor(&format!("{p}.in_norm.weight"), &[c.dim])?.to_f32()?,
      qk: Linear::load(g, &format!("{p}.qk_in_proj"), c.dim, 2 * c.heads * c.qdim, true)?,
      vg: Linear::load(g, &format!("{p}.vg_in_proj"), c.dim, 3 * c.heads * c.vdim, true)?,
      out: Linear::load(g, &format!("{p}.out_proj"), c.heads * c.vdim, c.dim, true)?,
    })
  }

  fn run(
    &self,
    qk_input: &[f32],
    vg_input: &[f32],
    c: &Stack,
    valid: usize,
    positions: &[f32],
  ) -> Vec<f32> {
    let mut normalized = qk_input.to_vec();
    rms_norm(&mut normalized, &self.norm);
    let mut qk = self.qk.run(&normalized);
    rotate(&mut qk, c.heads, c.qdim, positions);
    let vg = self.vg.run(vg_input);
    let values = attention(&qk, &vg, c.heads, c.qdim, c.vdim, valid);
    self.out.run(&values)
  }
}

struct Convolution {
  input: Linear,
  weights: Vec<f32>,
  bias: Vec<f32>,
  mean_weight: Vec<f32>,
  output: Linear,
}

impl Convolution {
  fn load(g: &Gguf, p: &str, c: &Stack) -> Result<Self> {
    Ok(Self {
      input: Linear::load(g, &format!("{p}.in_proj"), c.dim, 2 * c.dim, true)?,
      weights: g.tensor(&format!("{p}.depthwise_conv.weight"), &[c.kernel, 1, c.dim])?.to_f32()?,
      bias: g.tensor(&format!("{p}.depthwise_conv.bias"), &[c.dim])?.to_f32()?,
      mean_weight: g.tensor(&format!("{p}.weighted_mean.weights"), &[c.dim])?.to_f32()?,
      output: Linear::load(g, &format!("{p}.out_proj"), c.dim, c.dim, true)?,
    })
  }

  fn run(&self, x: &[f32], c: &Stack, valid: usize, activation: Activation) -> Vec<f32> {
    let projected = self.input.run(x);
    let mut mean = vec![0.0; c.dim];
    for row in projected.chunks_exact(2 * c.dim).take(valid) {
      add(&mut mean, &row[..c.dim]);
    }
    for (m, w) in mean.iter_mut().zip(&self.mean_weight) {
      *m = (*m / valid as f32) * w;
    }
    let mut convolved = vec![0.0; x.len()];
    par_each(
      convolved.chunks_exact_mut(c.dim).enumerate(),
      || (),
      |_, (t, row)| {
        for (d, y) in row.iter_mut().enumerate() {
          let mut value = self.bias[d];
          for tap in 0..c.kernel {
            let at = (t + tap).wrapping_sub(c.kernel / 2);
            if at < valid {
              value += projected[at * 2 * c.dim + d] * self.weights[d * c.kernel + tap];
            }
          }
          *y = (value + mean[d]) * sigmoid(projected[t * 2 * c.dim + c.dim + d]);
        }
      },
    );
    activate(&mut convolved, activation, false);
    self.output.run(&convolved)
  }
}

struct Layer {
  ff1: FeedForward,
  attention: Attention,
  conv: Option<Convolution>,
  ff2: Option<FeedForward>,
  norm: Vec<f32>,
}

impl Layer {
  fn load(g: &Gguf, p: &str, c: &Stack) -> Result<Self> {
    Ok(Self {
      ff1: FeedForward::load(g, &format!("{p}.feed_forward1"), c)?,
      attention: Attention::load(g, &format!("{p}.self_attn"), c)?,
      conv: if c.kernel > 0 {
        Some(Convolution::load(g, &format!("{p}.conv_module"), c)?)
      } else {
        None
      },
      ff2: if c.kernel > 0 {
        Some(FeedForward::load(g, &format!("{p}.feed_forward2"), c)?)
      } else {
        None
      },
      norm: g.tensor(&format!("{p}.norm.weight"), &[c.dim])?.to_f32()?,
    })
  }

  fn run(
    &self,
    original: &[f32],
    c: &Stack,
    valid: usize,
    positions: &[f32],
    activation: Activation,
  ) -> Vec<f32> {
    let mut x = self.ff1.run(original, activation);
    add(&mut x, original);
    let branch = self.attention.run(original, &x, c, valid, positions);
    add(&mut x, &branch);
    if let Some(conv) = &self.conv {
      let branch = conv.run(&x, c, valid, activation);
      add(&mut x, &branch);
    }
    if let Some(ff) = &self.ff2 {
      let branch = ff.run(&x, activation);
      add(&mut x, &branch);
    }
    for (x, &r) in x.iter_mut().zip(original) {
      *x = r + 0.25 * (*x - r);
    }
    rms_norm(&mut x, &self.norm);
    x
  }
}

struct EncoderStack {
  proj: Linear,
  reverse: Linear,
  scales: Vec<f32>,
  input_scale: f32,
  layers: Vec<Layer>,
  positions: Vec<f32>,
}

impl EncoderStack {
  fn load(g: &Gguf, index: usize, c: &Stack, cfg: &Config) -> Result<Self> {
    let p = format!("encoder.encoder.encoders.{index}");
    let proj = Linear::load(g, &format!("{p}.proj"), cfg.embed * c.downsample, c.dim, false)?;
    let reverse = proj.transpose();
    Ok(Self {
      proj,
      reverse,
      scales: g.tensor(&format!("{p}.residual_scales"), &[c.layers + 1])?.to_f32()?,
      input_scale: g.tensor(&format!("{p}.input_scale"), &[1])?.to_f32()?[0],
      layers: (0..c.layers)
        .map(|i| Layer::load(g, &format!("{p}.layers.{i}"), c))
        .collect::<Result<_>>()?,
      positions: rope_table(g, cfg, c.qdim)?,
    })
  }

  fn run(&self, original: &[f32], c: &Stack, valid: usize, activation: Activation) -> Vec<f32> {
    let mut x = self.proj.run(original);
    let mut bypass = x.iter().map(|&x| x * self.scales[0]).collect::<Vec<_>>();
    for x in &mut x {
      *x *= self.input_scale;
    }
    let positions = &self.positions[..x.len() / c.dim * c.qdim];
    for (i, layer) in self.layers.iter().enumerate() {
      x = layer.run(&x, c, valid, positions, activation);
      for (bypass, &x) in bypass.iter_mut().zip(&x) {
        *bypass += self.scales[i + 1] * x;
      }
    }
    let mut output = self.reverse.run(&bypass);
    add(&mut output, original);
    output
  }
}

pub struct Encoder {
  cfg: Config,
  frontend: Frontend,
  stacks: Vec<EncoderStack>,
  out_scale: f32,
  out_eps: f32,
  head: Linear,
}

impl Encoder {
  pub fn new(g: &Gguf, cfg: Config) -> Result<Self> {
    let frontend = Frontend::load(g, &cfg)?;
    let stacks = cfg
      .stacks
      .iter()
      .enumerate()
      .map(|(i, c)| EncoderStack::load(g, i, c, &cfg))
      .collect::<Result<_>>()?;
    Ok(Self {
      frontend,
      stacks,
      out_scale: g.tensor("encoder.encoder.out_norm.scale", &[1])?.to_f32()?[0],
      out_eps: g.tensor("encoder.encoder.out_norm.eps", &[1])?.to_f32()?[0],
      head: Linear::load(g, "joint.enc", cfg.embed, cfg.joint, true)?,
      cfg,
    })
  }

  /// Time-major log-mels in; time-major encoder projection to the RNN-T joint out.
  pub fn run(&self, mel: &[f32]) -> Result<Vec<f32>> {
    let c = &self.cfg;
    if !mel.len().is_multiple_of(c.mels) {
      bail!("GigaAM-v4 log-mel input is not a whole number of frames");
    }
    if mel.is_empty() {
      return Ok(Vec::new());
    }
    let frames = (mel.len() / c.mels).div_ceil(4);
    let max_ds = c.stacks.iter().map(|s| s.downsample).max().unwrap();
    let padded = frames.next_multiple_of(max_ds);
    if c.stacks.iter().any(|s| padded / s.downsample > c.max_seq_len) {
      bail!("GigaAM-v4 input exceeds the rotary table length {}", c.max_seq_len);
    }
    let mut x = self.frontend.run(mel, c);
    x.resize(padded * c.embed, 0.0);
    for (stack, s) in self.stacks.iter().zip(&c.stacks) {
      if s.downsample > 1 {
        x[frames * c.embed..].fill(0.0);
      }
      // Contiguous frame pairs are the folded feature dimension, not an average.
      x = stack.run(&x, s, frames.div_ceil(s.downsample), c.activation);
    }
    x.truncate(frames * c.embed);
    for row in x.chunks_exact_mut(c.embed) {
      let variance = dot(row, row) / c.embed as f32;
      let scale = self.out_scale / (variance + self.out_eps * self.out_eps).sqrt();
      for x in row {
        *x *= scale;
      }
    }
    Ok(self.head.run(&x))
  }
}

fn add(x: &mut [f32], y: &[f32]) {
  for (x, y) in x.iter_mut().zip(y) {
    *x += y;
  }
}

fn sigmoid(x: f32) -> f32 {
  1.0 / (1.0 + (-x).exp())
}

fn activate(x: &mut [f32], activation: Activation, left: bool) {
  for x in x {
    *x = match activation {
      Activation::Silu => *x * sigmoid(*x),
      Activation::Swish if left => {
        let z = 0.639_521_6 * *x - 2.087_040_7;
        z * sigmoid(z) - 0.021_007_253 * *x + 0.230_331_64
      }
      Activation::Swish => {
        let z = 0.683_202_86 * *x - 0.316_02;
        z * sigmoid(z) - 0.012_898_006 * *x + 0.133_248_58
      }
    };
  }
}

fn rms_norm(x: &mut [f32], weights: &[f32]) {
  for row in x.chunks_exact_mut(weights.len()) {
    let inv = (dot(row, row) / weights.len() as f32 + 1e-6).sqrt().recip();
    for (x, w) in row.iter_mut().zip(weights) {
      *x = *x * inv * w;
    }
  }
}

fn rotate(qk: &mut [f32], heads: usize, qdim: usize, positions: &[f32]) {
  for (row, pos) in qk.chunks_exact_mut(2 * heads * qdim).zip(positions.chunks_exact(qdim)) {
    let (cos, sin) = pos.split_at(qdim / 2);
    for head in row.chunks_exact_mut(qdim) {
      for (pair, (&c, &s)) in head.as_chunks_mut::<2>().0.iter_mut().zip(cos.iter().zip(sin)) {
        let [a, b] = [pair[0], pair[1]];
        pair[0] = a * c - b * s;
        pair[1] = a * s + b * c;
      }
    }
  }
}

/// Full-context attention masks padded keys while retaining padded query rows for stack bypasses.
fn attention(
  qk: &[f32],
  vg: &[f32],
  heads: usize,
  qdim: usize,
  vdim: usize,
  valid: usize,
) -> Vec<f32> {
  let qwidth = heads * qdim;
  let vwidth = heads * vdim;
  let frames = qk.len() / (2 * qwidth);
  let mut values = vec![0.0; frames * vwidth];
  for (v, row) in values.chunks_exact_mut(vwidth).zip(vg.chunks_exact(3 * vwidth)) {
    for (i, v) in v.iter_mut().enumerate() {
      *v = row[i] * sigmoid(row[vwidth + i]);
    }
  }
  let mut out = vec![0.0; values.len()];
  let scale = (qdim as f32).sqrt().recip();
  par_each(
    out.chunks_exact_mut(vwidth).enumerate(),
    || vec![0.0; valid],
    |scores, (t, y)| {
      for h in 0..heads {
        let q = &qk[t * 2 * qwidth + h * qdim..][..qdim];
        let mut max = f32::NEG_INFINITY;
        for (k, score) in scores.iter_mut().enumerate() {
          let key = &qk[k * 2 * qwidth + qwidth + h * qdim..][..qdim];
          *score = dot(q, key) * scale;
          max = max.max(*score);
        }
        let mut sum = 0.0;
        for score in &mut *scores {
          *score = (*score - max).exp();
          sum += *score;
        }
        let result = &mut y[h * vdim..][..vdim];
        for (k, score) in scores.iter().enumerate() {
          let probability = score / sum;
          let v = &values[k * vwidth + h * vdim..][..vdim];
          for (y, v) in result.iter_mut().zip(v) {
            *y += probability * v;
          }
        }
        let gate = &vg[t * 3 * vwidth + 2 * vwidth + h * vdim..][..vdim];
        for (y, &gate) in result.iter_mut().zip(gate) {
          *y *= sigmoid(gate);
        }
      }
    },
  );
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn projection_transpose_and_bias_use_unpadded_dimensions() {
    let linear = Linear {
      input: 2,
      output: 3,
      weights: rows4(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2),
      bias: vec![0.5, 1.0, -1.0],
    };
    assert_eq!(linear.run(&[2.0, -1.0, 1.0, 3.0]), [0.5, 3.0, 3.0, 7.5, 16.0, 22.0]);
    let reverse = linear.transpose();
    assert_eq!(reverse.run(&[2.0, -1.0, 3.0]), [14.0, 18.0]);
  }

  #[test]
  fn causal_grouped_convolution_keeps_time_and_channel_boundaries() {
    let conv = Conv2d {
      input: 2,
      output: 2,
      kernel: [3, 1],
      stride: [1, 1],
      padding: [2, 0, 0, 0],
      groups: 2,
      weights: vec![1.0, 10.0, 100.0, -1.0, -10.0, -100.0],
      bias: vec![1.0, 2.0],
    };
    let x = Feature { data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], time: 3, freq: 1 };
    let y = conv.run(&x);
    assert_eq!(y.time, 3);
    assert_eq!(y.data, [101.0, 211.0, 322.0, -398.0, -538.0, -652.0]);
  }

  #[test]
  fn rotary_pairs_are_adjacent_in_every_q_and_k_head() {
    let mut qk = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    rotate(&mut qk, 1, 4, &[0.0, 1.0, 1.0, 0.0]);
    assert_eq!(qk, [-2.0, 1.0, 3.0, 4.0, -6.0, 5.0, 7.0, 8.0]);
  }

  #[test]
  fn attention_masks_keys_and_applies_both_gates_with_distinct_head_widths() {
    // Zero Q/K give uniform attention over two valid keys. The third key must not contribute.
    let qk = vec![0.0; 3 * 2 * 2];
    let vg = vec![
      2.0, 4.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 8.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      1000.0, 1000.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let y = attention(&qk, &vg, 1, 2, 3, 2);
    assert_eq!(y, [1.0, 1.5, 2.5, 1.0, 1.5, 2.5, 1.0, 1.5, 2.5]);
  }

  #[test]
  fn depthwise_mean_excludes_padded_rows_before_gating() {
    let identity = || Linear { input: 1, output: 1, weights: rows4(vec![1.0], 1), bias: vec![0.0] };
    let conv = Convolution {
      input: Linear { input: 1, output: 2, weights: rows4(vec![1.0, 0.0], 1), bias: vec![0.0; 2] },
      weights: vec![1.0; 3],
      bias: vec![0.0],
      mean_weight: vec![2.0],
      output: identity(),
    };
    let c =
      Stack { downsample: 1, dim: 1, layers: 1, heads: 1, qdim: 2, vdim: 1, ff: 1, kernel: 3 };
    let y = conv.run(&[2.0, 4.0, 1000.0], &c, 2, Activation::Silu);
    let expected = [6.0 * sigmoid(6.0), 6.0 * sigmoid(6.0), 5.0 * sigmoid(5.0)];
    for (got, want) in y.into_iter().zip(expected) {
      assert!((got - want).abs() < 1e-6);
    }
  }
}
