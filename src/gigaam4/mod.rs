// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM-v4 e2e RNN-T: the shared 64-bin log-mel frontend, a native Zapformer
//! encoder on CPU, GPU or Core ML, and the single-layer RNN-T predictor on CPU.
//! This is the offline, full-context mode of the bilingual Russian/English model.

pub mod ane;
mod config;
mod cpu;
mod gpu;

use config::Config;

use crate::ane::{Backend, Target};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gigaam::decoder::Decoder;
use crate::gigaam::frontend::Frontend;
use crate::hotwords::{self, Boost};
use crate::sentencepiece::Tokenizer;
use crate::{Token, Transcript};

/// A bounded offline window; longer recordings use `Model::transcribe_long`.
pub const WINDOW_MS: u32 = 25_000;
const FRAME_MS: u32 = 40;

pub struct GigaamV4 {
  backend: Backend<gpu::Encoder, cpu::Encoder>,
  cfg: Config,
  frontend: Frontend,
  decoder: Decoder,
  tok: Tokenizer,
}

impl GigaamV4 {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = Config::load(g)?;
    g.check("tokenizer.ggml.model", &["bpe"])?;
    let vocab = g.array::<&str>("tokenizer.ggml.tokens")?;
    let blank = g.get::<u32>("tokenizer.ggml.blank_token_id")? as usize;
    if vocab.len() != cfg.classes || blank + 1 != cfg.classes {
      bail!(
        "GigaAM-v4 vocabulary has {} tokens, {} classes, blank {blank}",
        vocab.len(),
        cfg.classes
      );
    }
    let tok = Tokenizer::new(&vocab);
    let frontend = Frontend::new(g, cfg.mels)?;
    // Keep the legacy converter's timing. A mid-phrase blank penalty moves token boundaries.
    let decoder = Decoder::new(g, cfg.hidden, cfg.joint, cfg.classes, blank, 0.0)?;
    let backend = Backend::new(
      target,
      |gpu| gpu::Encoder::new(gpu, g, cfg.clone()),
      || cpu::Encoder::new(g, cfg.clone()),
    )?;
    Ok(Self { backend, cfg, frontend, decoder, tok })
  }

  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  pub fn boost(&self, terms: &[String]) -> Option<Boost> {
    hotwords::build(&self.tok, terms, crate::gigaam::BOOST_SHORT, 0)
  }

  pub fn transcribe(&self, pcm: &[f32], boost: Option<&Boost>) -> Result<Transcript> {
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Transcript::default());
    }
    let enc = match &self.backend {
      Backend::Gpu(gpu) => gpu.1.run(&gpu.0, &mel)?,
      Backend::Ane(model) => ane::run(model, &mel, &self.cfg)?,
      Backend::Cpu(encoder) => encoder.run(&mel)?,
    };
    let (ids, frames): (Vec<usize>, Vec<u32>) =
      self.decoder.decode(&enc, boost).into_iter().map(|(id, frame)| (id as usize, frame)).unzip();
    let pieces = self.tok.pieces(&ids);
    let text = text(&pieces);
    let tokens = ids
      .into_iter()
      .zip(frames)
      .zip(pieces)
      .map(|((id, frame), piece)| Token { id: id as u32, piece, start_ms: frame * FRAME_MS })
      .collect();
    Ok(Transcript { text, tokens, language: None })
  }
}

/// SentencePiece removes its dummy word-boundary marker, not the literal leading
/// space of the unknown token's configured surface (" ⁇ " in this vocabulary).
fn text(pieces: &[String]) -> String {
  let joined = pieces.concat();
  joined.strip_prefix('▁').unwrap_or(&joined).replace('▁', " ")
}

#[cfg(test)]
mod tests {
  use super::text;

  #[test]
  fn preserves_the_sentencepiece_unknown_surface() {
    let decode = |pieces: &[&str]| text(&pieces.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert_eq!(decode(&[" ⁇ "]), " ⁇ ");
    assert_eq!(decode(&["▁Важно", "▁различать", "."]), "Важно различать.");
    assert_eq!(decode(&["▁", " ⁇ "]), " ⁇ ");
    assert_eq!(decode(&[" ⁇ ", "▁Важно"]), " ⁇  Важно");
  }
}
