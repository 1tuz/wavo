// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The offline Zapformer as a fixed 15 s Core ML program. Masks preserve the dynamic frontend,
//! attention and convolution semantics for shorter recordings. Core ML chooses the supported
//! Neural Engine operations under the existing CPUAndNeuralEngine execution policy.
// Zapformer formulas adapted from GigaAM gigaam/encoder.py, whose Zapformer section is
// adapted from Xiaomi Corp., Daniel Povey / Zengwei Yao under Apache-2.0.

use super::config::{Activation, Config, Stack, rope_table};
use crate::ane::{self, Graph, Program, Var};
use crate::error::{Result, bail};
use crate::gguf::Gguf;

const MEL: usize = (ane::WINDOW - 320) / 160 + 1;
const T1: usize = MEL.div_ceil(2);
const T: usize = MEL.div_ceil(4);
const EMBED: &str = "encoder.encoder_embed";
const ENCODER: &str = "encoder.encoder";

pub fn build(g: &Gguf, p: &mut Program) -> Result<Vec<Var>> {
  let cfg = Config::load(g)?;
  let multiple = cfg.stacks.iter().map(|s| s.downsample).max().unwrap();
  let padded = T.next_multiple_of(multiple);
  if padded > cfg.max_seq_len {
    bail!("GigaAM-v4 Core ML window exceeds the rotary table");
  }
  let mel = p.input("mel", &[1, 1, MEL, cfg.mels]);
  let m0 = p.input("m0", &[1, 1, MEL, 1]);
  let m1 = p.input("m1", &[1, 1, T1, 1]);
  let m2 = p.input("m2", &[1, 1, T, 1]);
  let embed_mask = p.input("embed_mask", &[T, 1]);
  let base_mask = p.input("base_mask", &[padded, 1]);
  let mut masks = Vec::new();
  for (i, s) in cfg.stacks.iter().enumerate() {
    let t = padded / s.downsample;
    masks.push((
      p.input(&format!("mask_{i}"), &[t, 1]),
      p.input(&format!("keys_{i}"), &[1, 1, t]),
      p.input(&format!("reciprocal_{i}"), &[1]),
    ));
  }
  let mut gr = Graph { p, g, int8: true, tanh_silu: false };
  let causal = cfg.causal_frontend;
  let mut x = gr.binary("mul", &mel, &m0);
  let pads = if causal { [2, 0, 1, 1] } else { [1, 1, 1, 1] };
  x = conv2d(&mut gr, &x, &format!("{EMBED}.conv1"), cfg.channels[0], 3, 1, pads, 1)?;
  x = activation(&mut gr, &x, cfg.activation, false);
  x = gr.binary("mul", &x, &m0);
  x = conv2d(&mut gr, &x, &format!("{EMBED}.conv2"), cfg.channels[1], 3, 2, [1, 1, 0, 0], 1)?;
  x = activation(&mut gr, &x, cfg.activation, false);
  x = gr.binary("mul", &x, &m1);
  x = conv2d(&mut gr, &x, &format!("{EMBED}.conv3"), cfg.channels[2], 3, 2, [1, 1, 0, 0], 1)?;
  x = activation(&mut gr, &x, cfg.activation, false);
  x = gr.binary("mul", &x, &m2);
  let residual = x.clone();
  let (kernel, pads) = if causal { (3, [2, 0, 1, 1]) } else { (7, [3, 3, 3, 3]) };
  x = conv2d(
    &mut gr,
    &x,
    &format!("{EMBED}.convnext.depthwise_conv"),
    cfg.channels[2],
    kernel,
    1,
    pads,
    cfg.channels[2],
  )?;
  x = conv2d(
    &mut gr,
    &x,
    &format!("{EMBED}.convnext.pointwise_conv1"),
    3 * cfg.channels[2],
    1,
    1,
    [0; 4],
    1,
  )?;
  x = activation(&mut gr, &x, cfg.activation, true);
  x = conv2d(
    &mut gr,
    &x,
    &format!("{EMBED}.convnext.pointwise_conv2"),
    cfg.channels[2],
    1,
    1,
    [0; 4],
    1,
  )?;
  x = gr.binary("add", &residual, &x);
  let frequency = x.shape[3];
  x = gr.transpose(&x, &[0, 2, 1, 3]);
  x = gr.reshape(&x, &[T, cfg.channels[2] * frequency]);
  x = gr.linear(&x, &format!("{EMBED}.out"), &[cfg.channels[2] * frequency, cfg.embed], true)?;
  x = gr.binary("mul", &x, &embed_mask);
  if padded != T {
    let zeros = gr.p.tensor(&[padded - T, cfg.embed], &vec![0.0; (padded - T) * cfg.embed]);
    x = concat(&mut gr, &[&x, &zeros], 0);
  }
  for (i, c) in cfg.stacks.iter().enumerate() {
    let base = format!("{ENCODER}.encoders.{i}");
    if c.downsample > 1 {
      x = gr.binary("mul", &x, &base_mask);
    }
    let t = padded / c.downsample;
    x = gr.reshape(&x, &[t, cfg.embed * c.downsample]);
    let residual = x.clone();
    x = gr.linear(&x, &format!("{base}.proj"), &[cfg.embed * c.downsample, c.dim], false)?;
    let scales = gr.f32s(&format!("{base}.residual_scales"), &[c.layers + 1])?;
    let scale = gr.f32s(&format!("{base}.input_scale"), &[1])?[0];
    let mut bypass = gr.scale(&x, scales[0]);
    x = gr.scale(&x, scale);
    let table = rope_table(g, &cfg, c.qdim)?;
    let half = c.qdim / 2;
    let cos = table[..t * c.qdim]
      .chunks_exact(c.qdim)
      .flat_map(|r| r[..half].iter().copied())
      .collect::<Vec<_>>();
    let sin = table[..t * c.qdim]
      .chunks_exact(c.qdim)
      .flat_map(|r| r[half..].iter().copied())
      .collect::<Vec<_>>();
    let cos = gr.p.tensor(&[t, 1, half, 1], &cos);
    let sin = gr.p.tensor(&[t, 1, half, 1], &sin);
    let (mask, keys, reciprocal) = &masks[i];
    for j in 0..c.layers {
      let name = format!("{base}.layers.{j}");
      let residual = x.clone();
      x = feed_forward(&mut gr, &x, &format!("{name}.feed_forward1"), c, cfg.activation)?;
      x = attention(&mut gr, &residual, &x, &name, c, keys, &cos, &sin)?;
      if c.kernel > 0 {
        x = convolution(&mut gr, &x, &name, c, mask, reciprocal, cfg.activation)?;
        x = feed_forward(&mut gr, &x, &format!("{name}.feed_forward2"), c, cfg.activation)?;
      }
      let difference = gr.binary("sub", &x, &residual);
      let difference = gr.scale(&difference, 0.25);
      x = gr.binary("add", &residual, &difference);
      let weight = gr.constant(&format!("{name}.norm.weight"), &[c.dim], &[c.dim])?;
      x = rms(&mut gr, &x, &weight, 1e-6);
      let branch = gr.scale(&x, scales[j + 1]);
      bypass = gr.binary("add", &bypass, &branch);
    }
    let branch = gr.linear(
      &bypass,
      &format!("{base}.proj_transpose"),
      &[c.dim, cfg.embed * c.downsample],
      false,
    )?;
    x = gr.binary("add", &residual, &branch);
    x = gr.reshape(&x, &[padded, cfg.embed]);
  }
  let scale = gr.constant(&format!("{ENCODER}.out_norm.scale"), &[1], &[1])?;
  let eps = gr.f32s(&format!("{ENCODER}.out_norm.eps"), &[1])?[0];
  x = rms(&mut gr, &x, &scale, eps * eps);
  x = gr.slice(&x, &[0, 0], &[T, cfg.embed]);
  gr.p.name_next("enc");
  Ok(vec![gr.linear(&x, "joint.enc", &[cfg.embed, cfg.joint], true)?])
}

fn concat(gr: &mut Graph, values: &[&Var], axis: usize) -> Var {
  let mut shape = values[0].shape.clone();
  shape[axis] = values.iter().map(|v| v.shape[axis]).sum();
  let axis = gr.p.int(axis as i64);
  let interleave = gr.p.boolean(false);
  gr.p.op(
    "concat",
    &[("values", values), ("axis", &[&axis]), ("interleave", &[&interleave])],
    shape,
  )
}

#[allow(clippy::too_many_arguments)]
fn conv2d(
  gr: &mut Graph,
  x: &Var,
  name: &str,
  output: usize,
  kernel: usize,
  stride: usize,
  pads: [usize; 4],
  groups: usize,
) -> Result<Var> {
  let input = x.shape[1] / groups;
  let w = gr.constant(
    &format!("{name}.weight"),
    &[kernel, kernel, input, output],
    &[output, input, kernel, kernel],
  )?;
  let b = gr.constant(&format!("{name}.bias"), &[output], &[output])?;
  let strides = gr.p.list(&[stride as i64; 2]);
  let pad = gr.p.list(&pads.map(|v| v as i64));
  let dilations = gr.p.list(&[1, 1]);
  let pad_type = gr.p.string("custom");
  let groups = gr.p.int(groups as i64);
  let shape = vec![
    1,
    output,
    (x.shape[2] + pads[0] + pads[1] - kernel) / stride + 1,
    (x.shape[3] + pads[2] + pads[3] - kernel) / stride + 1,
  ];
  Ok(gr.op(
    "conv",
    &[
      ("x", x),
      ("weight", &w),
      ("bias", &b),
      ("strides", &strides),
      ("pad_type", &pad_type),
      ("pad", &pad),
      ("dilations", &dilations),
      ("groups", &groups),
    ],
    shape,
  ))
}

fn activation(gr: &mut Graph, x: &Var, activation: Activation, left: bool) -> Var {
  if activation == Activation::Silu {
    return gr.unary("silu", x);
  }
  let (a, b, c, d) = if left {
    (0.639_521_6, -2.087_040_7, -0.021_007_253, 0.230_331_64)
  } else {
    (0.683_202_86, -0.316_02, -0.012_898_006, 0.133_248_58)
  };
  let z = gr.scale(x, a);
  let b = gr.p.scalar(b);
  let z = gr.binary("add", &z, &b);
  let z = gr.unary("silu", &z);
  let linear = gr.scale(x, c);
  let z = gr.binary("add", &z, &linear);
  let d = gr.p.scalar(d);
  gr.binary("add", &z, &d)
}

fn reduce(gr: &mut Graph, ty: &str, x: &Var, axis: usize) -> Var {
  let axes = gr.p.list(&[axis as i64]);
  let keep = gr.p.boolean(true);
  let mut shape = x.shape.clone();
  shape[axis] = 1;
  gr.op(ty, &[("x", x), ("axes", &axes), ("keep_dims", &keep)], shape)
}

fn rms(gr: &mut Graph, x: &Var, weight: &Var, eps: f32) -> Var {
  let square = gr.binary("mul", x, x);
  let variance = reduce(gr, "reduce_mean", &square, x.shape.len() - 1);
  let eps = gr.p.scalar(eps);
  let variance = gr.binary("add", &variance, &eps);
  let zero = gr.p.scalar(0.0);
  let inverse = gr.op("rsqrt", &[("x", &variance), ("epsilon", &zero)], variance.shape.clone());
  let normalized = gr.binary("mul", x, &inverse);
  gr.binary("mul", &normalized, weight)
}

fn feed_forward(gr: &mut Graph, x: &Var, name: &str, c: &Stack, act: Activation) -> Result<Var> {
  let y = gr.linear(x, &format!("{name}.in_proj"), &[c.dim, c.ff], true)?;
  let y = activation(gr, &y, act, false);
  let y = gr.linear(&y, &format!("{name}.out_proj"), &[c.ff, c.dim], true)?;
  Ok(gr.binary("add", x, &y))
}

fn rotary(gr: &mut Graph, x: &Var, c: &Stack, cos: &Var, sin: &Var) -> Var {
  let t = x.shape[0];
  let half = c.qdim / 2;
  let x = gr.reshape(x, &[t, c.heads, half, 2]);
  let even = gr.slice(&x, &[0, 0, 0, 0], &[t, c.heads, half, 1]);
  let odd = gr.slice(&x, &[0, 0, 0, 1], &[t, c.heads, half, 2]);
  let ec = gr.binary("mul", &even, cos);
  let os = gr.binary("mul", &odd, sin);
  let es = gr.binary("mul", &even, sin);
  let oc = gr.binary("mul", &odd, cos);
  let a = gr.binary("sub", &ec, &os);
  let b = gr.binary("add", &es, &oc);
  let x = concat(gr, &[&a, &b], 3);
  let x = gr.reshape(&x, &[t, c.heads, c.qdim]);
  gr.transpose(&x, &[1, 0, 2])
}

#[allow(clippy::too_many_arguments)]
fn attention(
  gr: &mut Graph,
  qk_input: &Var,
  x: &Var,
  name: &str,
  c: &Stack,
  keys: &Var,
  cos: &Var,
  sin: &Var,
) -> Result<Var> {
  let (t, qwidth, width) = (x.shape[0], c.heads * c.qdim, c.heads * c.vdim);
  let base = format!("{name}.self_attn");
  let weight = gr.constant(&format!("{base}.in_norm.weight"), &[c.dim], &[c.dim])?;
  let normalized = rms(gr, qk_input, &weight, 1e-6);
  let qk = gr.linear(&normalized, &format!("{base}.qk_in_proj"), &[c.dim, 2 * qwidth], true)?;
  let q = gr.slice(&qk, &[0, 0], &[t, qwidth]);
  let k = gr.slice(&qk, &[0, qwidth], &[t, 2 * qwidth]);
  let q = rotary(gr, &q, c, cos, sin);
  let k = rotary(gr, &k, c, cos, sin);
  let vg = gr.linear(x, &format!("{base}.vg_in_proj"), &[c.dim, 3 * width], true)?;
  let v = gr.slice(&vg, &[0, 0], &[t, width]);
  let gi = gr.slice(&vg, &[0, width], &[t, 2 * width]);
  let go = gr.slice(&vg, &[0, 2 * width], &[t, 3 * width]);
  let gi = gr.unary("sigmoid", &gi);
  let v = gr.binary("mul", &v, &gi);
  let v = gr.reshape(&v, &[t, c.heads, c.vdim]);
  let v = gr.transpose(&v, &[1, 0, 2]);
  let scores = gr.matmul(&q, &k, true);
  let scores = gr.scale(&scores, 1.0 / (c.qdim as f32).sqrt());
  let scores = gr.binary("add", &scores, keys);
  let axis = gr.p.int(-1);
  let scores = gr.op("softmax", &[("x", &scores), ("axis", &axis)], scores.shape.clone());
  let out = gr.matmul(&scores, &v, false);
  let out = gr.transpose(&out, &[1, 0, 2]);
  let out = gr.reshape(&out, &[t, width]);
  let go = gr.unary("sigmoid", &go);
  let out = gr.binary("mul", &out, &go);
  let out = gr.linear(&out, &format!("{base}.out_proj"), &[width, c.dim], true)?;
  Ok(gr.binary("add", x, &out))
}

#[allow(clippy::too_many_arguments)]
fn convolution(
  gr: &mut Graph,
  x: &Var,
  name: &str,
  c: &Stack,
  mask: &Var,
  reciprocal: &Var,
  act: Activation,
) -> Result<Var> {
  let t = x.shape[0];
  let base = format!("{name}.conv_module");
  let y = gr.linear(x, &format!("{base}.in_proj"), &[c.dim, 2 * c.dim], true)?;
  let z = gr.slice(&y, &[0, 0], &[t, c.dim]);
  let gate = gr.slice(&y, &[0, c.dim], &[t, 2 * c.dim]);
  let z = gr.binary("mul", &z, mask);
  let mean = reduce(gr, "reduce_sum", &z, 0);
  let mean = gr.binary("mul", &mean, reciprocal);
  let weights = gr.constant(&format!("{base}.weighted_mean.weights"), &[c.dim], &[c.dim])?;
  let mean = gr.binary("mul", &mean, &weights);
  let z = gr.transpose(&z, &[1, 0]);
  let z = gr.reshape(&z, &[1, c.dim, t]);
  let z = gr.conv_layer(
    &z,
    &format!("{base}.depthwise_conv"),
    &[c.kernel, 1, c.dim],
    &[c.dim, 1, c.kernel],
    (1, c.kernel / 2, c.dim),
  )?;
  let z = gr.reshape(&z, &[c.dim, t]);
  let z = gr.transpose(&z, &[1, 0]);
  let z = gr.binary("add", &z, &mean);
  let gate = gr.unary("sigmoid", &gate);
  let z = gr.binary("mul", &z, &gate);
  let z = activation(gr, &z, act, false);
  let z = gr.linear(&z, &format!("{base}.out_proj"), &[c.dim, c.dim], true)?;
  Ok(gr.binary("add", x, &z))
}

pub fn run(model: &ane::Model, mel: &[f32], cfg: &Config) -> Result<Vec<f32>> {
  let n = mel.len() / cfg.mels;
  if !mel.len().is_multiple_of(cfg.mels) || n > MEL {
    bail!("GigaAM-v4 Core ML mel exceeds its 15 s window or has an incomplete frame");
  }
  if n == 0 {
    return Ok(vec![]);
  }
  let frames = n.div_ceil(4);
  let padded = T.next_multiple_of(cfg.stacks.iter().map(|s| s.downsample).max().unwrap());
  let mut input = vec![0.0; MEL * cfg.mels];
  input[..mel.len()].copy_from_slice(mel);
  let mut inputs = vec![
    ("mel".into(), vec![1, 1, MEL, cfg.mels], input),
    ("m0".into(), vec![1, 1, MEL, 1], ane::mask(MEL, n)),
    ("m1".into(), vec![1, 1, T1, 1], ane::mask(T1, n.div_ceil(2))),
    ("m2".into(), vec![1, 1, T, 1], ane::mask(T, frames)),
    ("embed_mask".into(), vec![T, 1], ane::mask(T, frames)),
    ("base_mask".into(), vec![padded, 1], ane::mask(padded, frames)),
  ];
  for (i, c) in cfg.stacks.iter().enumerate() {
    let (t, valid) = (padded / c.downsample, frames.div_ceil(c.downsample));
    inputs.push((format!("mask_{i}"), vec![t, 1], ane::mask(t, valid)));
    inputs.push((format!("keys_{i}"), vec![1, 1, t], ane::key_mask(t, valid)));
    inputs.push((format!("reciprocal_{i}"), vec![1], vec![1.0 / valid as f32]));
  }
  let inputs = inputs
    .iter()
    .map(|(name, shape, data)| (name.as_str(), shape.as_slice(), data.as_slice()))
    .collect::<Vec<_>>();
  let output = model.predict(&inputs, "enc")?;
  Ok(output[..frames * cfg.joint].to_vec())
}
