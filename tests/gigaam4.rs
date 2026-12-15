// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Explicit local-model regression, independent of the download catalog.
//! Fetch inputs with `uv run scripts/samples-gigaam-v4.py`.
//! Run with WAVO_GIGAAM_V4_GGUF pointing to convert-gigaam-v4.py's F32/F16/Q8_0 GGUF:
//! `cargo test --no-default-features --test gigaam4 cpu -- --ignored --nocapture`.
//! The fixture comes from GigaAM e9bbf2e's CPU e2e head, with the pinned HF checkpoint.
//! Audio stays in 3rd/samples: ru.wav and jfk.wav from transcribe.cpp 5bb2deb2a4,
//! gigaam-v4-example.wav from https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/example.wav.
//! Silence is synthesized; no model, audio or intermediate tensors are bundled in the patch.

use std::path::Path;

const SAMPLES: &[&str] = &["ru", "gigaam-v4-example", "jfk", "gigaam-v4-silence"];

fn audio(sample: &str) -> Vec<f32> {
  if sample == "gigaam-v4-silence" {
    return vec![0.0; 16000];
  }
  let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("3rd/samples/{sample}.wav"));
  let mut wav =
    hound::WavReader::open(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
  assert_eq!(
    (wav.spec().channels, wav.spec().sample_rate, wav.spec().bits_per_sample),
    (1, 16000, 16)
  );
  wav.samples::<i16>().map(|sample| sample.unwrap() as f32 / 32768.0).collect()
}

fn check(backend: wavo::Backend) {
  let path = std::env::var_os("WAVO_GIGAAM_V4_GGUF")
    .expect("set WAVO_GIGAAM_V4_GGUF to a converted GigaAM-v4 e2e GGUF");
  let model = wavo::Model::load_with(path, backend).unwrap();
  assert_eq!(model.architecture(), "gigaam_v4");
  let fixture = include_str!("fixtures/gigaam-v4-fork-legacy.txt");
  for sample in SAMPLES {
    let header = format!("## {sample}");
    let mut lines = fixture.lines().skip_while(|line| *line != header);
    assert!(lines.next().is_some(), "missing fixture {header}");
    let mut lines =
      lines.take_while(|line| !line.starts_with("## ")).filter(|line| !line.is_empty());
    let expected = lines.next().unwrap().strip_prefix("text: ").unwrap();
    let expected = if expected == "(empty)" { "" } else { expected };
    let got = model.transcribe(&audio(sample)).unwrap();
    println!("{sample}: {}", got.text);
    assert_eq!(got.text, expected, "{sample}: text");
    if expected.is_empty() {
      assert!(got.tokens.is_empty(), "{sample}: silence emitted tokens");
      continue;
    }
    let count: usize = lines.next().unwrap().strip_prefix("tokens: ").unwrap().parse().unwrap();
    assert_eq!(got.tokens.len(), count, "{sample}: token count");
    let expected = lines
      .map(|line| {
        let (span, piece) = line.split_once("] p=0.000 ").unwrap();
        let seconds: f64 =
          span.strip_prefix("  [").unwrap().split_once("->").unwrap().0.trim().parse().unwrap();
        (piece, (seconds * 1000.0).round() as u32)
      })
      .collect::<Vec<_>>();
    assert_eq!(expected.len(), count, "{sample}: fixture count");
    for (token, (piece, time)) in got.tokens.iter().zip(expected) {
      assert_eq!(token.piece, piece, "{sample}: token");
      assert!(
        token.start_ms.abs_diff(time) <= 40,
        "{sample}: {piece}: {} vs {time}ms",
        token.start_ms
      );
    }
  }
  assert!(model.transcribe(&[]).unwrap().tokens.is_empty());
  assert!(model.transcribe(&[0.0; 319]).unwrap().tokens.is_empty());
  let overlong = vec![0.0; 25_000 * 16 + 1];
  assert!(matches!(model.transcribe(&overlong), Err(wavo::Error::AudioTooLong { .. })));
}

#[test]
#[ignore = "requires an explicitly converted model and the three reference audio samples"]
fn cpu() {
  check(wavo::Backend::Cpu);
}

#[test]
#[ignore = "requires an explicitly converted model, reference samples, and a GPU"]
fn gpu() {
  check(wavo::Backend::Gpu);
}
