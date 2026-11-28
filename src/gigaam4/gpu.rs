// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Native Zapformer encoder: portable frontend, RMSNorm, gated rotary attention and convolution
//! kernels around wavo's typed GEMMs. No encoder activations are evaluated on the CPU.
// Zapformer formulas adapted from GigaAM gigaam/encoder.py, whose Zapformer section is
// adapted from Xiaomi Corp., Daniel Povey / Zengwei Yao under Apache-2.0.

use std::sync::{Mutex, PoisonError};

use super::config::{Activation, Config, Stack, rope_table};
use crate::error::{Result, bail};
use crate::gguf::{Gguf, Type};
use crate::gpu::{Buffer, Epilogue, Gpu, Groups, Linear, Pass};

const EMBED: &str = "encoder.encoder_embed";
const ENCODER: &str = "encoder.encoder";

struct Conv2d {
  w: Buffer,
  b: Buffer,
  input: usize,
  output: usize,
  kernel: usize,
  depthwise: bool,
}

struct FeedForward {
  input: Linear,
  output: Linear,
}

struct Convolution {
  input: Linear,
  output: Linear,
  weight: Buffer,
  bias: Buffer,
  mean: Buffer,
}

struct Layer {
  index: usize,
  ff1: FeedForward,
  ff2: Option<FeedForward>,
  norm: Buffer,
  att_norm: Buffer,
  qk: Linear,
  vg: Linear,
  att_out: Linear,
  conv: Option<Convolution>,
}

struct EncoderStack {
  cfg: Stack,
  projection: Linear,
  transpose: Linear,
  input_scale: f32,
  residual_scales: Vec<f32>,
  layers: Vec<Layer>,
}

struct Kernels {
  conv: wgpu::ComputePipeline,
  flatten: wgpu::ComputePipeline,
  mix: wgpu::ComputePipeline,
  transform: wgpu::ComputePipeline,
  rms: wgpu::ComputePipeline,
  rope: wgpu::ComputePipeline,
  values: wgpu::ComputePipeline,
  gate: wgpu::ComputePipeline,
  scores: wgpu::ComputePipeline,
  softmax: wgpu::ComputePipeline,
  attended: wgpu::ComputePipeline,
  mean: wgpu::ComputePipeline,
  depthwise: wgpu::ComputePipeline,
}

pub struct Encoder {
  cfg: Config,
  frontend: [Conv2d; 3],
  convnext: [Conv2d; 3],
  embed: Linear,
  stacks: Vec<EncoderStack>,
  out_norm: Buffer,
  out_eps: f32,
  head: Linear,
  positions: Vec<Vec<f32>>,
  kernels: Kernels,
  arena: Mutex<Option<Arena>>,
}

struct Buffers {
  mel: Buffer,
  front: [Buffer; 3],
  enc: Buffer,
  x: Buffer,
  original: Buffer,
  norm: Buffer,
  bypass: Buffer,
  ff: Buffer,
  qk: Buffer,
  vg: Buffer,
  values: Buffer,
  attended: Buffer,
  mean: Buffer,
  scores: Buffer,
  rope: Vec<Buffer>,
  out: Buffer,
  read: Buffer,
}

struct Arena {
  mel_frames: usize,
  bufs: Buffers,
  groups: Groups,
}

fn linear(
  gpu: &Gpu,
  g: &Gguf,
  name: &str,
  input: usize,
  output: usize,
  bias: bool,
) -> Result<Linear> {
  // All published v4 encoder matrices have these dimensions. Reject incompatible variants
  // instead of interpreting padded GEMM outputs with an incorrect stride.
  if !input.is_multiple_of(32) || !output.is_multiple_of(32) {
    bail!("GigaAM-v4 GPU linear {name}: dimensions {input}→{output} must be multiples of 32");
  }
  let weight = g.tensor(&format!("{name}.weight"), &[input, output])?;
  let bias = if bias { g.tensor(&format!("{name}.bias"), &[output])?.to_f32()? } else { vec![] };
  gpu.linear(&[weight], &bias)
}

fn small(gpu: &Gpu, g: &Gguf, name: &str, dims: &[usize]) -> Result<Buffer> {
  gpu.upload(&g.tensor(name, dims)?.to_f32()?)
}

impl Conv2d {
  fn load(
    gpu: &Gpu,
    g: &Gguf,
    name: &str,
    input: usize,
    output: usize,
    kernel: usize,
    depthwise: bool,
  ) -> Result<Self> {
    let channels = if depthwise { 1 } else { input };
    let t = g.tensor(&format!("{name}.weight"), &[kernel, kernel, channels, output])?;
    if t.ty != Type::F32 {
      bail!(
        "GigaAM-v4 frontend convolution {name} must be F32; export it with convert-gigaam-v4.py"
      );
    }
    Ok(Self {
      w: gpu.upload(&t.to_f32()?)?,
      b: small(gpu, g, &format!("{name}.bias"), &[output])?,
      input,
      output,
      kernel,
      depthwise,
    })
  }
}

impl FeedForward {
  fn load(gpu: &Gpu, g: &Gguf, name: &str, c: &Stack) -> Result<Self> {
    Ok(Self {
      input: linear(gpu, g, &format!("{name}.in_proj"), c.dim, c.ff, true)?,
      output: linear(gpu, g, &format!("{name}.out_proj"), c.ff, c.dim, true)?,
    })
  }
}

impl Encoder {
  pub fn new(gpu: &Gpu, g: &Gguf, cfg: Config) -> Result<Self> {
    let [a, b, c] = cfg.channels;
    let conv = |name: &str, input, output, kernel, depthwise| {
      Conv2d::load(gpu, g, &format!("{EMBED}.{name}"), input, output, kernel, depthwise)
    };
    let frontend = [
      conv("conv1", 1, a, 3, false)?,
      conv("conv2", a, b, 3, false)?,
      conv("conv3", b, c, 3, false)?,
    ];
    let convnext = [
      conv("convnext.depthwise_conv", c, c, if cfg.causal_frontend { 3 } else { 7 }, true)?,
      conv("convnext.pointwise_conv1", c, 3 * c, 1, false)?,
      conv("convnext.pointwise_conv2", 3 * c, c, 1, false)?,
    ];
    let freq = ((cfg.mels - 1) / 2 - 1) / 2;
    let embed = linear(gpu, g, &format!("{EMBED}.out"), c * freq, cfg.embed, true)?;
    let mut stacks = Vec::new();
    for (i, c) in cfg.stacks.iter().enumerate() {
      let base = format!("{ENCODER}.encoders.{i}");
      let projection =
        linear(gpu, g, &format!("{base}.proj"), cfg.embed * c.downsample, c.dim, false)?;
      let transpose =
        linear(gpu, g, &format!("{base}.proj_transpose"), c.dim, cfg.embed * c.downsample, false)?;
      let residual_scales =
        g.tensor(&format!("{base}.residual_scales"), &[c.layers + 1])?.to_f32()?;
      let input_scale = g.tensor(&format!("{base}.input_scale"), &[1])?.to_f32()?[0];
      let mut layers = Vec::new();
      for j in 0..c.layers {
        let name = format!("{base}.layers.{j}");
        let conv = if c.kernel == 0 {
          None
        } else {
          let n = format!("{name}.conv_module");
          let t = g.tensor(&format!("{n}.depthwise_conv.weight"), &[c.kernel, 1, c.dim])?;
          if t.ty != Type::F32 {
            bail!("GigaAM-v4 depthwise convolution {n} must be F32");
          }
          Some(Convolution {
            input: linear(gpu, g, &format!("{n}.in_proj"), c.dim, 2 * c.dim, true)?,
            output: linear(gpu, g, &format!("{n}.out_proj"), c.dim, c.dim, true)?,
            weight: gpu.upload(&t.to_f32()?)?,
            bias: small(gpu, g, &format!("{n}.depthwise_conv.bias"), &[c.dim])?,
            mean: small(gpu, g, &format!("{n}.weighted_mean.weights"), &[c.dim])?,
          })
        };
        layers.push(Layer {
          index: j,
          ff1: FeedForward::load(gpu, g, &format!("{name}.feed_forward1"), c)?,
          ff2: if c.kernel == 0 {
            None
          } else {
            Some(FeedForward::load(gpu, g, &format!("{name}.feed_forward2"), c)?)
          },
          norm: small(gpu, g, &format!("{name}.norm.weight"), &[c.dim])?,
          att_norm: small(gpu, g, &format!("{name}.self_attn.in_norm.weight"), &[c.dim])?,
          qk: linear(
            gpu,
            g,
            &format!("{name}.self_attn.qk_in_proj"),
            c.dim,
            2 * c.heads * c.qdim,
            true,
          )?,
          vg: linear(
            gpu,
            g,
            &format!("{name}.self_attn.vg_in_proj"),
            c.dim,
            3 * c.heads * c.vdim,
            true,
          )?,
          att_out: linear(
            gpu,
            g,
            &format!("{name}.self_attn.out_proj"),
            c.heads * c.vdim,
            c.dim,
            true,
          )?,
          conv,
        });
      }
      stacks.push(EncoderStack {
        cfg: c.clone(),
        projection,
        transpose,
        input_scale,
        residual_scales,
        layers,
      });
    }
    let scale = g.tensor(&format!("{ENCODER}.out_norm.scale"), &[1])?.to_f32()?[0];
    let out_eps = g.tensor(&format!("{ENCODER}.out_norm.eps"), &[1])?.to_f32()?[0];
    let out_norm = gpu.upload(&vec![scale; cfg.embed])?;
    let head = linear(gpu, g, "joint.enc", cfg.embed, cfg.joint, true)?;
    let positions =
      cfg.stacks.iter().map(|s| rope_table(g, &cfg, s.qdim)).collect::<Result<Vec<_>>>()?;
    let entries = [
      "conv2d",
      "flatten",
      "mix",
      "transform",
      "rms",
      "rope",
      "values",
      "output_gate",
      "scores",
      "softmax",
      "attended",
      "weighted_mean",
      "depthwise",
    ];
    let mut pipelines = gpu.model_pipelines(include_str!("ops.wgsl"), &entries).into_iter();
    let mut next = || pipelines.next().unwrap();
    let kernels = Kernels {
      conv: next(),
      flatten: next(),
      mix: next(),
      transform: next(),
      rms: next(),
      rope: next(),
      values: next(),
      gate: next(),
      scores: next(),
      softmax: next(),
      attended: next(),
      mean: next(),
      depthwise: next(),
    };
    Ok(Self {
      cfg,
      frontend,
      convnext,
      embed,
      stacks,
      out_norm,
      out_eps: out_eps * out_eps,
      head,
      positions,
      kernels,
      arena: Mutex::new(None),
    })
  }

  pub fn run(&self, gpu: &Gpu, mel: &[f32]) -> Result<Vec<f32>> {
    let n = mel.len() / self.cfg.mels;
    if !mel.len().is_multiple_of(self.cfg.mels) {
      bail!("GigaAM-v4 mel has an incomplete frame");
    }
    if n == 0 {
      return Ok(Vec::new());
    }
    let frames = n.div_ceil(4);
    let multiple = self.cfg.stacks.iter().map(|s| s.downsample).max().unwrap();
    if frames.next_multiple_of(multiple) > self.cfg.max_seq_len {
      bail!("GigaAM-v4 encoder exceeds its rotary position table");
    }
    let mut arena = self.arena.lock().unwrap_or_else(PoisonError::into_inner);
    let a = match arena.take() {
      Some(a) if a.mel_frames >= n => arena.insert(a),
      old => {
        drop(old);
        arena.insert(self.allocate(gpu, n.next_multiple_of(256))?)
      }
    };
    gpu.write(&a.bufs.mel, mel);
    let Arena { bufs, groups, .. } = a;
    gpu.run(groups, &bufs.out, &bufs.read, frames * self.cfg.joint, |p| self.record(p, bufs, n))
  }

  fn allocate(&self, gpu: &Gpu, mel_frames: usize) -> Result<Arena> {
    let c = &self.cfg;
    let multiple = c.stacks.iter().map(|s| s.downsample).max().unwrap();
    let frames = mel_frames.div_ceil(4).next_multiple_of(multiple);
    let max = |f: fn(&Stack) -> usize| c.stacks.iter().map(f).max().unwrap();
    let dim = max(|s| s.dim);
    let front = (mel_frames * c.mels * c.channels[0])
      .max(mel_frames.div_ceil(2) * ((c.mels - 1) / 2) * c.channels[1])
      .max(frames * (((c.mels - 1) / 2 - 1) / 2) * 3 * c.channels[2]);
    let positions = c
      .stacks
      .iter()
      .zip(&self.positions)
      .map(|(s, table)| gpu.upload(&table[..(frames / s.downsample).min(c.max_seq_len) * s.qdim]))
      .collect::<Result<Vec<_>>>()?;
    let bufs = Buffers {
      mel: gpu.buffer(mel_frames * c.mels),
      front: std::array::from_fn(|_| gpu.buffer(front)),
      enc: gpu.buffer(frames * c.embed),
      x: gpu.buffer(frames * dim),
      original: gpu.buffer(frames * dim),
      norm: gpu.buffer(frames * dim),
      bypass: gpu.buffer(frames * dim),
      ff: gpu.buffer(frames * max(|s| s.ff)),
      qk: gpu.buffer(frames * max(|s| 2 * s.heads * s.qdim)),
      vg: gpu.buffer(frames * max(|s| (3 * s.heads * s.vdim).max(2 * s.dim))),
      values: gpu.buffer(frames * max(|s| s.heads * s.vdim)),
      attended: gpu.buffer(frames * max(|s| s.heads * s.vdim)),
      mean: gpu.buffer(dim),
      scores: gpu
        .buffer(c.stacks.iter().map(|s| s.heads * (frames / s.downsample).pow(2)).max().unwrap()),
      rope: positions,
      out: gpu.buffer(frames * c.joint),
      read: gpu.readback(frames * c.joint),
    };
    Ok(Arena { mel_frames, bufs, groups: Vec::new() })
  }

  fn activation(&self, left: bool) -> u32 {
    match (self.cfg.activation, left) {
      (Activation::Silu, _) => 1,
      (Activation::Swish, true) => 2,
      (Activation::Swish, false) => 3,
    }
  }

  fn record(&self, p: &mut Pass, b: &Buffers, mel_frames: usize) {
    let c = &self.cfg;
    let k = &self.kernels;
    let (t1, t) = (mel_frames.div_ceil(2), mel_frames.div_ceil(4));
    let (f1, f) = ((c.mels - 1) / 2, ((c.mels - 1) / 2 - 1) / 2);
    let padded = t.next_multiple_of(c.stacks.iter().map(|s| s.downsample).max().unwrap());
    let causal_pad = if c.causal_frontend { 2 } else { 1 };
    self.conv(
      p,
      &self.frontend[0],
      &b.mel,
      &b.front[0],
      [mel_frames, c.mels, mel_frames, c.mels],
      [1, causal_pad, 1],
      self.activation(false),
    );
    self.conv(
      p,
      &self.frontend[1],
      &b.front[0],
      &b.front[1],
      [mel_frames, c.mels, t1, f1],
      [2, 1, 0],
      self.activation(false),
    );
    self.conv(
      p,
      &self.frontend[2],
      &b.front[1],
      &b.front[0],
      [t1, f1, t, f],
      [2, 1, 0],
      self.activation(false),
    );
    let pad = if c.causal_frontend { [1, 2, 1] } else { [1, 3, 3] };
    self.conv(p, &self.convnext[0], &b.front[0], &b.front[1], [t, f, t, f], pad, 0);
    self.conv(
      p,
      &self.convnext[1],
      &b.front[1],
      &b.front[2],
      [t, f, t, f],
      [1, 0, 0],
      self.activation(true),
    );
    self.conv(p, &self.convnext[2], &b.front[2], &b.front[1], [t, f, t, f], [1, 0, 0], 0);
    self.mix(p, &b.front[1], &b.front[0], t * f * c.channels[2], 1.0, 1.0);
    dispatch(
      p,
      &k.flatten,
      &[&b.front[0], &b.front[1]],
      &[t as u32, f as u32, c.channels[2] as u32],
      [(t * f * c.channels[2]).div_ceil(256), 1, 1],
    );
    p.gemm(&b.front[1], &self.embed, &b.enc, t, Epilogue::Bias);
    self.transform(p, &b.enc, padded * c.embed, 4, (t * c.embed) as u32);
    for (stack_index, stack) in self.stacks.iter().enumerate() {
      let sc = &stack.cfg;
      let rows = padded / sc.downsample;
      let valid = t.div_ceil(sc.downsample);
      if sc.downsample > 1 {
        self.transform(p, &b.enc, padded * c.embed, 4, (t * c.embed) as u32);
      }
      p.gemm(&b.enc, &stack.projection, &b.x, rows, Epilogue::Bias);
      self.mix(p, &b.x, &b.bypass, rows * sc.dim, stack.residual_scales[0], 0.0);
      self.transform(p, &b.x, rows * sc.dim, 5, stack.input_scale.to_bits());
      p.layers(&stack.layers, |p, layer| {
        self.mix(p, &b.x, &b.original, rows * sc.dim, 1.0, 0.0);
        self.feed_forward(p, b, &layer.ff1, rows, sc);
        self.mix(p, &b.original, &b.norm, rows * sc.dim, 1.0, 0.0);
        self.rms(p, &b.norm, &layer.att_norm, rows, sc.dim, 1e-6);
        p.gemm(&b.norm, &layer.qk, &b.qk, rows, Epilogue::Bias);
        dispatch(
          p,
          &k.rope,
          &[&b.rope[stack_index], &b.qk],
          &[rows as u32, sc.heads as u32, sc.qdim as u32],
          [(rows * sc.heads * sc.qdim).div_ceil(256), 1, 1],
        );
        p.gemm(&b.x, &layer.vg, &b.vg, rows, Epilogue::Bias);
        let width = sc.heads * sc.vdim;
        let vparams = [rows as u32, width as u32];
        let vdispatch = [(rows * width).div_ceil(256), 1, 1];
        dispatch(p, &k.values, &[&b.vg, &b.values], &vparams, vdispatch);
        dispatch(
          p,
          &k.scores,
          &[&b.qk, &b.scores],
          &[rows as u32, valid as u32, sc.heads as u32, sc.qdim as u32],
          [rows.div_ceil(8), rows.div_ceil(8), sc.heads],
        );
        dispatch(p, &k.softmax, &[&b.scores], &[rows as u32], [rows * sc.heads, 1, 1]);
        dispatch(
          p,
          &k.attended,
          &[&b.scores, &b.values, &b.attended],
          &[rows as u32, sc.heads as u32, sc.vdim as u32],
          vdispatch,
        );
        dispatch(p, &k.gate, &[&b.vg, &b.attended], &vparams, vdispatch);
        p.gemm(&b.attended, &layer.att_out, &b.x, rows, Epilogue::Residual(1.0));
        if let Some(conv) = &layer.conv {
          p.gemm(&b.x, &conv.input, &b.vg, rows, Epilogue::Bias);
          dispatch(
            p,
            &k.mean,
            &[&b.vg, &conv.mean, &b.mean],
            &[valid as u32, sc.dim as u32],
            [sc.dim.div_ceil(256), 1, 1],
          );
          dispatch(
            p,
            &k.depthwise,
            &[&b.vg, &conv.weight, &conv.bias, &b.mean, &b.norm],
            &[rows as u32, valid as u32, sc.dim as u32, sc.kernel as u32, self.activation(false)],
            [(rows * sc.dim).div_ceil(256), 1, 1],
          );
          p.gemm(&b.norm, &conv.output, &b.x, rows, Epilogue::Residual(1.0));
        }
        if let Some(ff) = &layer.ff2 {
          self.feed_forward(p, b, ff, rows, sc);
        }
        self.mix(p, &b.original, &b.x, rows * sc.dim, 0.75, 0.25);
        self.rms(p, &b.x, &layer.norm, rows, sc.dim, 1e-6);
        self.mix(p, &b.x, &b.bypass, rows * sc.dim, stack.residual_scales[layer.index + 1], 1.0);
        &b.bypass
      });
      p.gemm(&b.bypass, &stack.transpose, &b.enc, rows, Epilogue::Residual(1.0));
    }
    self.rms(p, &b.enc, &self.out_norm, t, c.embed, self.out_eps);
    p.gemm(&b.enc, &self.head, &b.out, t, Epilogue::Bias);
  }

  fn feed_forward(&self, p: &mut Pass, b: &Buffers, ff: &FeedForward, rows: usize, c: &Stack) {
    if self.cfg.activation == Activation::Silu {
      p.gemm(&b.x, &ff.input, &b.ff, rows, Epilogue::Silu);
    } else {
      p.gemm(&b.x, &ff.input, &b.ff, rows, Epilogue::Bias);
      self.transform(p, &b.ff, rows * c.ff, self.activation(false), 0);
    }
    p.gemm(&b.ff, &ff.output, &b.x, rows, Epilogue::Residual(1.0));
  }

  #[allow(clippy::too_many_arguments)]
  fn conv(
    &self,
    p: &mut Pass,
    c: &Conv2d,
    x: &Buffer,
    y: &Buffer,
    shape: [usize; 4],
    pad: [usize; 3],
    act: u32,
  ) {
    let [t, f, ot, of] = shape;
    let packed = pad[0] as u32
      | (pad[1] as u32) << 8
      | (pad[2] as u32) << 16
      | (c.depthwise as u32) << 24
      | act << 25;
    let params = [
      t as u32,
      f as u32,
      c.input as u32,
      c.output as u32,
      ot as u32,
      of as u32,
      c.kernel as u32,
      packed,
    ];
    dispatch(
      p,
      &self.kernels.conv,
      &[x, &c.w, &c.b, y],
      &params,
      [(ot * of * c.output).div_ceil(256), 1, 1],
    );
  }

  fn mix(&self, p: &mut Pass, x: &Buffer, y: &Buffer, n: usize, alpha: f32, beta: f32) {
    dispatch(
      p,
      &self.kernels.mix,
      &[x, y],
      &[n as u32, alpha.to_bits(), beta.to_bits()],
      [n.div_ceil(256), 1, 1],
    );
  }

  fn transform(&self, p: &mut Pass, x: &Buffer, n: usize, mode: u32, value: u32) {
    dispatch(p, &self.kernels.transform, &[x], &[n as u32, mode, value], [n.div_ceil(256), 1, 1]);
  }

  fn rms(&self, p: &mut Pass, x: &Buffer, w: &Buffer, rows: usize, cols: usize, eps: f32) {
    dispatch(
      p,
      &self.kernels.rms,
      &[x, w],
      &[rows as u32, cols as u32, eps.to_bits()],
      [rows, 1, 1],
    );
  }
}

fn dispatch(
  p: &mut Pass,
  kernel: &wgpu::ComputePipeline,
  buffers: &[&Buffer],
  values: &[u32],
  size: [usize; 3],
) {
  let mut params = [0; 8];
  params[..values.len()].copy_from_slice(values);
  p.run(kernel, buffers, &params, size);
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn portable_shader_validates() {
    let module = wgpu::naga::front::wgsl::parse_str(include_str!("ops.wgsl"))
      .unwrap_or_else(|e| panic!("{}", e.emit_to_string(include_str!("ops.wgsl"))));
    let mut validator = wgpu::naga::valid::Validator::new(
      wgpu::naga::valid::ValidationFlags::all(),
      wgpu::naga::valid::Capabilities::all(),
    );
    validator.validate(&module).unwrap();
  }

  /// Checks two easy-to-miss source semantics together: RoPE rotates adjacent coordinates,
  /// and an invalid key contributes neither its score nor its deliberately large value.
  #[test]
  fn rotary_attention_masks_keys() {
    let gpu = Gpu::new(false, None).unwrap();
    let kernels =
      gpu.model_pipelines(include_str!("ops.wgsl"), &["rope", "scores", "softmax", "attended"]);
    let (rows, heads, qdim, vdim) = (3usize, 1usize, 4usize, 2usize);
    let qk = gpu.buffer(rows * 2 * heads * qdim);
    // Identical q and k initially; frame 1's two pairs rotate by pi/2 and pi.
    gpu.write(
      &qk,
      &[
        1., 2., 3., 4., 1., 2., 3., 4., 1., 2., 3., 4., 1., 2., 3., 4., 90., 80., 70., 60., 90.,
        80., 70., 60.,
      ],
    );
    let table = gpu.upload(&[1., 1., 0., 0., 0., -1., 1., 0., 1., 1., 0., 0.]).unwrap();
    let values = gpu.upload(&[2., -3., 6., 1., 1e6, -1e6]).unwrap();
    let scores = gpu.buffer(rows * rows);
    let output = gpu.buffer(rows * vdim);
    let read = gpu.readback(rows * vdim);
    let got = gpu
      .run(&mut vec![], &output, &read, rows * vdim, |p| {
        dispatch(
          p,
          &kernels[0],
          &[&table, &qk],
          &[rows as u32, heads as u32, qdim as u32],
          [1, 1, 1],
        );
        dispatch(
          p,
          &kernels[1],
          &[&qk, &scores],
          &[rows as u32, 2, heads as u32, qdim as u32],
          [1, 1, 1],
        );
        dispatch(p, &kernels[2], &[&scores], &[rows as u32], [rows * heads, 1, 1]);
        dispatch(
          p,
          &kernels[3],
          &[&scores, &values, &output],
          &[rows as u32, heads as u32, vdim as u32],
          [1, 1, 1],
        );
      })
      .unwrap();
    // q0.k0=30, q0.k1=-25, divided by sqrt(4). q1 has those scores reversed.
    let other = (-27.5f32).exp();
    let expected = [
      (2. + 6. * other) / (1. + other),
      (-3. + other) / (1. + other),
      (6. + 2. * other) / (1. + other),
      (1. - 3. * other) / (1. + other),
    ];
    for (&a, &b) in got[..4].iter().zip(&expected) {
      assert!((a - b).abs() < 1e-5, "{got:?}");
    }
    assert!(got.iter().all(|v| v.is_finite() && v.abs() < 7.0), "{got:?}");
  }

  #[test]
  fn causal_frontend_keeps_time_alignment() {
    let gpu = Gpu::new(false, None).unwrap();
    let kernels = gpu.model_pipelines(include_str!("ops.wgsl"), &["conv2d"]);
    let x = gpu.upload(&[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
    let w = gpu.upload(&[1.; 9]).unwrap();
    let bias = gpu.upload(&[0.]).unwrap();
    let out = gpu.buffer(9);
    let read = gpu.readback(9);
    // Three rows, two rows of past context, one frequency bin of symmetric padding.
    let params = [3, 3, 1, 1, 3, 3, 3, 1 | 2 << 8 | 1 << 16];
    let got = gpu
      .run(&mut vec![], &out, &read, 9, |p| {
        dispatch(p, &kernels[0], &[&x, &w, &bias, &out], &params, [1, 1, 1]);
      })
      .unwrap();
    assert_eq!(got, [3., 6., 5., 12., 21., 16., 27., 45., 33.]);
  }

  #[test]
  fn convolution_mean_ignores_padded_rows() {
    let gpu = Gpu::new(false, None).unwrap();
    let kernels = gpu.model_pipelines(include_str!("ops.wgsl"), &["weighted_mean", "depthwise"]);
    let x = gpu.upload(&[2., 4., 0., 0., 6., 8., 0., 0., 1e6, 1e6, 0., 0.]).unwrap();
    let scale = gpu.upload(&[1., -1.]).unwrap();
    let weight = gpu.upload(&[1.; 6]).unwrap();
    let bias = gpu.upload(&[0.; 2]).unwrap();
    let mean = gpu.buffer(2);
    let out = gpu.buffer(6);
    let read = gpu.readback(6);
    let got = gpu
      .run(&mut vec![], &out, &read, 6, |p| {
        dispatch(p, &kernels[0], &[&x, &scale, &mean], &[2, 2], [1, 1, 1]);
        dispatch(p, &kernels[1], &[&x, &weight, &bias, &mean, &out], &[3, 2, 2, 3, 0], [1, 1, 1]);
      })
      .unwrap();
    assert_eq!(got, [6., 3., 6., 3., 5., 1.]);
  }
}
