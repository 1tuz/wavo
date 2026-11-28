// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM v3: log-mel frontend on the CPU, Conformer encoder with rotary attention on the GPU or
//! the Neural Engine, and one of two heads: RNN-T (greedy decoding on the CPU) or CTC (logits as
//! the encoder's last layer, greedy collapse on the CPU). The e2e variants use SentencePiece
//! pieces, the others characters.

pub mod ane;
mod cpu;
pub(super) mod decoder;
mod encoder;
pub(super) mod frontend;

use decoder::Decoder;
use encoder::Encoder;
use frontend::Frontend;

use crate::ane::{Backend, Target};
use crate::conformer::{self, Attention};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::sentencepiece::{self, Tokenizer};
use crate::{Token, Transcript};

/// Encoder frame length: 10 ms hop × subsampling 4.
const FRAME_MS: u32 = 40;

enum Head {
  /// The encoder outputs the joint's encoder projection.
  Rnnt(Box<Decoder>),
  /// The encoder outputs the logits.
  Ctc { blank: usize },
}

pub struct Gigaam {
  backend: Backend<Encoder, cpu::Encoder>,
  frontend: Frontend,
  head: Head,
  tok: Tokenizer,
  /// A character vocabulary (`ctc`, `rnnt`): words have no `▁`, a space token goes between them.
  chars: bool,
}

/// The encoder's checked metadata.
struct Config {
  conformer: conformer::Config,
  mels: usize,
  /// RoPE base: GigaAM passes `pos_emb_max_len` (5000) as theta.
  theta: f64,
  /// `rnnt` or `ctc`.
  rnnt: bool,
  /// The head's last linear layer and its weight's dims.
  head: (&'static str, Vec<usize>),
}

fn config(g: &Gguf) -> Result<Config> {
  g.check("general.architecture", &["gigaam"])?;
  g.check("stt.gigaam.encoder.self_attention_model", &["rotary"])?;
  g.check("tokenizer.ggml.model", &["bpe", "char"])?;
  g.check("stt.gigaam.encoder.subs_kernel_size", &[5u32])?;
  g.check("stt.gigaam.encoder.subsampling_factor", &[4u32])?;
  g.check("stt.frontend.sample_rate", &[16000u32])?;
  g.check("stt.frontend.n_fft", &[frontend::N_FFT as u32])?;
  g.check("stt.frontend.win_length", &[frontend::N_FFT as u32])?;
  g.check("stt.frontend.hop_length", &[frontend::HOP as u32])?;
  let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
  let cfg = conformer::Config::load(g, "gigaam", Attention::Rotary, true)?;
  let d = cfg.d;
  let kind = g.get::<&str>("stt.gigaam.head_kind")?;
  let (rnnt, head) = match kind {
    "rnnt" => (true, ("joint.enc", vec![d, u("joint.hidden")?])),
    "ctc" => {
      g.check("stt.gigaam.head.feat_in", &[d as u32])?;
      (false, ("head.ctc", vec![1, d, u("head.num_classes")?]))
    }
    _ => bail!("stt.gigaam.head_kind is {kind:?}, only \"rnnt\" and \"ctc\" are supported"),
  };
  Ok(Config {
    conformer: cfg,
    mels: g.get::<u32>("stt.frontend.num_mels")? as usize,
    theta: u("encoder.pos_emb_max_len")? as f64,
    rnnt,
    head,
  })
}

/// The rotary table for `frames` positions: per position head_dim / 2 cosines, then as many sines.
/// Computed in f64 because Metal's fast-math sin/cos are inaccurate for large angles.
fn rope(frames: usize, hd: usize, theta: f64) -> Vec<f32> {
  (0..frames)
    .flat_map(|t| {
      let angles: Vec<f64> =
        (0..hd / 2).map(|i| t as f64 * theta.powf(-2.0 * i as f64 / hd as f64)).collect();
      let cos = angles.iter().map(|a| a.cos() as f32);
      cos.chain(angles.iter().map(|a| a.sin() as f32)).collect::<Vec<_>>()
    })
    .collect()
}

impl Gigaam {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = config(g)?;
    let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
    let tok = Tokenizer::new(&g.array("tokenizer.ggml.tokens")?);
    let chars = g.get::<&str>("tokenizer.ggml.model")? == "char";
    let blank = g.get::<u32>("tokenizer.ggml.blank_token_id")? as usize;
    let classes = if cfg.rnnt { u("joint.num_classes")? } else { u("head.num_classes")? };
    if tok.len() != classes || blank >= classes {
      bail!("vocabulary of {} tokens, {classes} classes, blank {blank}", tok.len());
    }
    let head = if cfg.rnnt {
      g.check("stt.gigaam.joint.activation", &["relu"])?;
      g.check("stt.gigaam.predictor.n_layers", &[1u32])?;
      g.check("stt.gigaam.predictor.vocab", &[classes as u32])?;
      let joint = u("joint.hidden")?;
      Head::Rnnt(Box::new(Decoder::new(g, u("predictor.hidden")?, joint, classes, blank)?))
    } else {
      Head::Ctc { blank }
    };
    let frontend = Frontend::new(g, cfg.mels)?;
    let backend = Backend::new(
      target,
      |gpu| {
        let (name, dims) = &cfg.head;
        Encoder::new(gpu, g, cfg.conformer, cfg.mels, cfg.theta, (name, dims))
      },
      || cpu::Encoder::new(g, config(g)?),
    )?;
    Ok(Self { backend, frontend, head, tok, chars })
  }

  pub fn chars(&self) -> bool {
    self.chars
  }

  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  pub fn transcribe(&self, pcm: &[f32]) -> Result<Transcript> {
    let enc = self.encode(pcm)?;
    if enc.is_empty() {
      return Ok(Transcript::default());
    }
    let ids = match &self.head {
      Head::Rnnt(decoder) => decoder.decode(&enc),
      Head::Ctc { blank } => decoder::ctc(&enc, self.tok.len(), *blank),
    };
    let (ids, frames): (Vec<usize>, Vec<u32>) =
      ids.into_iter().map(|(id, frame)| (id as usize, frame)).unzip();
    let pieces = self.tok.pieces(&ids);
    // Character vocabularies have a plain space and no `▁`.
    let text = sentencepiece::text(&pieces);
    let tokens: Vec<Token> = (ids.iter().zip(frames).zip(pieces))
      .map(|((&id, frame), piece)| Token { id: id as u32, piece, start_ms: frame * FRAME_MS })
      .collect();
    Ok(Transcript { text, tokens, language: None })
  }

  pub fn align_words(&self, pcm: &[f32], text: &str) -> Result<Vec<crate::WordAlignment>> {
    let Head::Ctc { blank } = &self.head else {
      return Err(crate::error::Error::Alignment("model is not CTC".into()));
    };
    let blank = *blank;
    if !self.chars {
      return Err(crate::error::Error::Alignment(
        "model does not use a character CTC vocabulary".into(),
      ));
    }
    if pcm.is_empty() {
      return Err(crate::error::Error::Alignment("audio is empty".into()));
    }

    let (target, ranges, words) = target_words(&self.tok, blank, text)?;
    let max_frames = pcm.len().div_ceil(FRAME_MS as usize * 16);
    let repeated = target.windows(2).filter(|pair| pair[0] == pair[1]).count();
    if target.len() + repeated > max_frames {
      return Err(crate::error::Error::Alignment("text is longer than the audio can align".into()));
    }
    let enc = self.encode(pcm)?;
    let frames = enc.len() / self.tok.len();
    if frames == 0 {
      return Err(crate::error::Error::Alignment("audio is too short to align".into()));
    }
    let aligned = decoder::align_ctc(&enc, self.tok.len(), blank, &target)
      .map_err(|error| crate::error::Error::Alignment(error.to_string()))?;
    let duration_ms = (pcm.len() as u64).div_ceil(16).min(u32::MAX as u64) as u32;
    let mut output = Vec::with_capacity(words.len());
    for (word, range) in words.into_iter().zip(ranges) {
      let first = aligned[range.start..range.end]
        .iter()
        .map(|span| span.0)
        .min()
        .ok_or_else(|| crate::error::Error::Alignment("word has no aligned CTC frames".into()))?;
      let last = aligned[range.start..range.end]
        .iter()
        .map(|span| span.1)
        .max()
        .ok_or_else(|| crate::error::Error::Alignment("word has no aligned CTC frames".into()))?;
      let start_ms = first.saturating_mul(FRAME_MS);
      let end_ms = last.saturating_add(1).saturating_mul(FRAME_MS).min(duration_ms);
      output.push(crate::WordAlignment { word, start_ms, end_ms });
    }
    Ok(output)
  }

  fn encode(&self, pcm: &[f32]) -> Result<Vec<f32>> {
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Vec::new());
    }
    match &self.backend {
      Backend::Gpu(gpu) => gpu.1.run(&gpu.0, &mel),
      Backend::Ane(model) => ane::run(model, &mel, self.frontend.mels()),
      Backend::Cpu(encoder) => Ok(encoder.run(&mel)),
    }
  }
}

fn target_words(tokenizer: &Tokenizer, blank: usize, text: &str) -> Result<WordTarget> {
  let Some(space) = tokenizer.id(" ") else {
    return Err(crate::error::Error::Alignment("CTC vocabulary has no space label".into()));
  };
  let mut target = Vec::new();
  let mut ranges = Vec::new();
  let mut words = Vec::new();
  for original in text.split_whitespace() {
    let mut labels = Vec::new();
    for character in original.chars() {
      if character.is_numeric() {
        return Err(crate::error::Error::Alignment(format!(
          "unsupported numeric character U+{:04X}; spell numbers out before alignment",
          character as u32
        )));
      }
      if character.is_alphabetic() {
        for lowered in character.to_lowercase() {
          let spelling = lowered.to_string();
          let Some(id) = tokenizer.id(&spelling) else {
            return Err(crate::error::Error::Alignment(format!(
              "unsupported character U+{:04X} in alignment text",
              lowered as u32
            )));
          };
          if id == blank {
            return Err(crate::error::Error::Alignment("blank label in target text".into()));
          }
          labels.push(id);
        }
      } else if !is_supported_punctuation(character) {
        return Err(crate::error::Error::Alignment(format!(
          "unsupported character U+{:04X} in alignment text",
          character as u32
        )));
      }
    }
    if labels.is_empty() {
      continue;
    }
    if !target.is_empty() {
      target.push(space);
    }
    let start = target.len();
    target.extend(labels);
    ranges.push(start..target.len());
    words.push(original.to_string());
  }
  if target.is_empty() {
    return Err(crate::error::Error::Alignment("text contains no supported letters".into()));
  }
  Ok((target, ranges, words))
}

type WordTarget = (Vec<usize>, Vec<std::ops::Range<usize>>, Vec<String>);

fn is_supported_punctuation(character: char) -> bool {
  character.is_ascii_punctuation()
    || matches!(character, '«' | '»' | '‘' | '’' | '“' | '”' | '–' | '—' | '…')
}

#[cfg(test)]
mod alignment_text_tests {
  use super::target_words;
  use crate::sentencepiece::Tokenizer;

  fn tokenizer() -> Tokenizer {
    let vocabulary: Vec<String> = std::iter::once(" ".to_string())
      .chain(
        "abcdefghijklmnopqrstuvwxyzабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
          .chars()
          .map(|c| c.to_string()),
      )
      .collect();
    let pieces: Vec<&str> = vocabulary.iter().map(String::as_str).collect();
    Tokenizer::new(&pieces)
  }

  #[test]
  fn keeps_latin_and_cyrillic_in_their_native_scripts() {
    let tokenizer = tokenizer();
    let (target, ranges, words) =
      target_words(&tokenizer, tokenizer.len(), "CI/CD Kubernetes kubectl кубернетес").unwrap();
    assert_eq!(words, ["CI/CD", "Kubernetes", "kubectl", "кубернетес"]);
    assert_eq!(ranges, [0..4, 5..15, 16..23, 24..34]);
    assert_eq!(target.len(), 34);
  }

  #[test]
  fn reports_digits_and_unknown_letters_instead_of_rewriting_them() {
    let tokenizer = tokenizer();
    assert!(
      target_words(&tokenizer, tokenizer.len(), "K8s").unwrap_err().to_string().contains("numeric")
    );
    assert!(target_words(&tokenizer, tokenizer.len(), "résumé").is_err());
  }
}
