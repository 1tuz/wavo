// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Zapformer formulas adapted from GigaAM gigaam/encoder.py, whose Zapformer section is
// adapted from Xiaomi Corp., Daniel Povey / Zengwei Yao under Apache-2.0.
// The row-major encoder keeps its large matrix weights in the shared GEMM's GGUF format.

struct Params { a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32 }
var<immediate> p: Params;

fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn activate(x: f32, mode: u32) -> f32 {
  if (mode == 0u) { return x; }
  if (mode == 1u) { return x * sigmoid(x); }
  if (mode == 2u) {
    let z = 0.639521598815918 * x - 2.087040662765503;
    return z * sigmoid(z) - 0.021007252857089043 * x + 0.2303316444158554;
  }
  let z = 0.683202862739563 * x - 0.31602001190185547;
  return z * sigmoid(z) - 0.012898006476461887 * x + 0.133248575988922;
}

// NCHW conv, including the small frontend's pointwise and depthwise convolutions.
// Params: input T,F,C; output C,T,F; square kernel; packed stride,padT,padF,groups,activation.
@group(0) @binding(0) var<storage, read> cv_x: array<f32>;
@group(0) @binding(1) var<storage, read> cv_w: array<f32>;
@group(0) @binding(2) var<storage, read> cv_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> cv_y: array<f32>;
@compute @workgroup_size(256)
fn conv2d(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.d * p.e * p.f) { return; }
  let oc = i / (p.e * p.f);
  let ot = (i / p.f) % p.e;
  let freq = i % p.f;
  let stride = p.h & 255u;
  let pt = i32((p.h >> 8u) & 255u);
  let pf = i32((p.h >> 16u) & 255u);
  let depthwise = ((p.h >> 24u) & 1u) != 0u;
  let mode = (p.h >> 25u) & 3u;
  let channels = select(p.c, 1u, depthwise);
  var acc = cv_b[oc];
  for (var c = 0u; c < channels; c++) {
    let ic = select(c, oc, depthwise);
    for (var kt = 0u; kt < p.g; kt++) {
      let t = i32(ot * stride + kt) - pt;
      for (var kf = 0u; kf < p.g; kf++) {
        let f = i32(freq * stride + kf) - pf;
        if (t >= 0 && t < i32(p.a) && f >= 0 && f < i32(p.b)) {
          let wi = ((oc * channels + c) * p.g + kt) * p.g + kf;
          let xi = (ic * p.a + u32(t)) * p.b + u32(f);
          acc += cv_x[xi] * cv_w[wi];
        }
      }
    }
  }
  cv_y[i] = activate(acc, mode);
}

@group(0) @binding(0) var<storage, read> fl_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> fl_y: array<f32>;
@compute @workgroup_size(256)
fn flatten(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.a * p.b * p.c) { return; }
  let t = i / (p.b * p.c);
  let c = (i / p.b) % p.c;
  fl_y[i] = fl_x[(c * p.a + t) * p.b + i % p.b];
}

// y = alpha*x + beta*y; copy and accumulation are special cases. No read/write aliasing.
@group(0) @binding(0) var<storage, read> mx_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> mx_y: array<f32>;
@compute @workgroup_size(256)
fn mix(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.a) { return; }
  let alpha = bitcast<f32>(p.b);
  let beta = bitcast<f32>(p.c);
  if (beta == 0.0) { mx_y[i] = alpha * mx_x[i]; }
  else { mx_y[i] = alpha * mx_x[i] + beta * mx_y[i]; }
}

@group(0) @binding(0) var<storage, read_write> un_x: array<f32>;
@compute @workgroup_size(256)
fn transform(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.a) { return; }
  if (p.b == 4u) {
    if (i >= p.c) { un_x[i] = 0.0; }
  } else if (p.b == 5u) { un_x[i] *= bitcast<f32>(p.c); }
  else { un_x[i] = activate(un_x[i], p.b); }
}

var<workgroup> reduce: array<f32, 256>;
@group(0) @binding(0) var<storage, read_write> rn_x: array<f32>;
@group(0) @binding(1) var<storage, read> rn_w: array<f32>;
@compute @workgroup_size(256)
fn rms(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let row = group.x;
  var sum = 0.0;
  for (var d = lane; d < p.b; d += 256u) {
    let x = rn_x[row * p.b + d];
    sum += x * x;
  }
  reduce[lane] = sum;
  workgroupBarrier();
  for (var step = 128u; step > 0u; step /= 2u) {
    if (lane < step) { reduce[lane] += reduce[lane + step]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(reduce[0] / f32(p.b) + bitcast<f32>(p.c));
  for (var d = lane; d < p.b; d += 256u) {
    rn_x[row * p.b + d] *= inv * rn_w[d];
  }
}

// qk [T][2*H*D], adjacent coordinate pairs; table [T][cos(D/2)|sin(D/2)].
@group(0) @binding(0) var<storage, read> rp_table: array<f32>;
@group(0) @binding(1) var<storage, read_write> rp_qk: array<f32>;
@compute @workgroup_size(256)
fn rope(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.a * p.b * p.c) { return; }
  let half = p.c / 2u;
  let t = i / (p.b * p.c);
  let f = i % half;
  let co = rp_table[t * p.c + f];
  let si = rp_table[t * p.c + half + f];
  let a = rp_qk[2u * i];
  let b = rp_qk[2u * i + 1u];
  rp_qk[2u * i] = a * co - b * si;
  rp_qk[2u * i + 1u] = a * si + b * co;
}

@group(0) @binding(0) var<storage, read> vg_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> vg_y: array<f32>;
@compute @workgroup_size(256)
fn values(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.a * p.b) { return; }
  let at = (i / p.b) * (3u * p.b) + i % p.b;
  vg_y[i] = vg_x[at] * sigmoid(vg_x[at + p.b]);
}
@compute @workgroup_size(256)
fn output_gate(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.a * p.b) { return; }
  let at = (i / p.b) * (3u * p.b) + 2u * p.b + i % p.b;
  vg_y[i] *= sigmoid(vg_x[at]);
}

// Attention's invalid keys are excluded; padded queries retain their normal attention result.
@group(0) @binding(0) var<storage, read> as_qk: array<f32>;
@group(0) @binding(1) var<storage, read_write> as_s: array<f32>;
@compute @workgroup_size(8, 8)
fn scores(@builtin(global_invocation_id) id: vec3<u32>) {
  let q = id.x;
  let k = id.y;
  let h = id.z;
  if (q >= p.a || k >= p.a) { return; }
  let out = (h * p.a + q) * p.a + k;
  if (k >= p.b) { as_s[out] = -1e30; return; }
  let width = p.c * p.d;
  let qi = q * 2u * width + h * p.d;
  let ki = k * 2u * width + width + h * p.d;
  var dot = 0.0;
  for (var d = 0u; d < p.d; d++) { dot += as_qk[qi + d] * as_qk[ki + d]; }
  as_s[out] = dot * inverseSqrt(f32(p.d));
}

@group(0) @binding(0) var<storage, read_write> sm_s: array<f32>;
@compute @workgroup_size(256)
fn softmax(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let base = group.x * p.a;
  var maximum = -1e30;
  for (var i = lane; i < p.a; i += 256u) { maximum = max(maximum, sm_s[base + i]); }
  reduce[lane] = maximum;
  workgroupBarrier();
  for (var step = 128u; step > 0u; step /= 2u) {
    if (lane < step) { reduce[lane] = max(reduce[lane], reduce[lane + step]); }
    workgroupBarrier();
  }
  maximum = reduce[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var i = lane; i < p.a; i += 256u) {
    let value = exp(sm_s[base + i] - maximum);
    sm_s[base + i] = value;
    sum += value;
  }
  reduce[lane] = sum;
  workgroupBarrier();
  for (var step = 128u; step > 0u; step /= 2u) {
    if (lane < step) { reduce[lane] += reduce[lane + step]; }
    workgroupBarrier();
  }
  let inv = 1.0 / reduce[0];
  for (var i = lane; i < p.a; i += 256u) { sm_s[base + i] *= inv; }
}

@group(0) @binding(0) var<storage, read> av_s: array<f32>;
@group(0) @binding(1) var<storage, read> av_v: array<f32>;
@group(0) @binding(2) var<storage, read_write> av_y: array<f32>;
@compute @workgroup_size(256)
fn attended(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let width = p.b * p.c;
  if (i >= p.a * width) { return; }
  let q = i / width;
  let h = (i / p.c) % p.b;
  let d = i % p.c;
  var value = 0.0;
  for (var k = 0u; k < p.a; k++) {
    value += av_s[(h * p.a + q) * p.a + k] * av_v[k * width + h * p.c + d];
  }
  av_y[i] = value;
}

// Conv-module mean over valid rows only, per channel, with its learned multiplier.
@group(0) @binding(0) var<storage, read> cm_x: array<f32>;
@group(0) @binding(1) var<storage, read> cm_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> cm_y: array<f32>;
@compute @workgroup_size(256)
fn weighted_mean(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  if (c >= p.b) { return; }
  var sum = 0.0;
  for (var t = 0u; t < p.a; t++) { sum += cm_x[t * 2u * p.b + c]; }
  cm_y[c] = sum * cm_w[c] / f32(max(p.a, 1u));
}

@group(0) @binding(0) var<storage, read> dw_x: array<f32>;
@group(0) @binding(1) var<storage, read> dw_w: array<f32>;
@group(0) @binding(2) var<storage, read> dw_b: array<f32>;
@group(0) @binding(3) var<storage, read> dw_mean: array<f32>;
@group(0) @binding(4) var<storage, read_write> dw_y: array<f32>;
@compute @workgroup_size(256)
fn depthwise(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.a * p.c) { return; }
  let t = i / p.c;
  let c = i % p.c;
  var value = dw_b[c] + dw_mean[c];
  for (var k = 0u; k < p.d; k++) {
    let at = i32(t + k) - i32(p.d / 2u);
    if (at >= 0 && at < i32(p.b)) {
      value += dw_x[u32(at) * 2u * p.c + c] * dw_w[c * p.d + k];
    }
  }
  value *= sigmoid(dw_x[t * 2u * p.c + p.c + c]);
  dw_y[i] = activate(value, p.e);
}
