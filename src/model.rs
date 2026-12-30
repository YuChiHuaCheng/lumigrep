use crate::manifest::ResolvedModel;
use anyhow::{Result, anyhow};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use tokenizers::{EncodeOptions, Tokenizer};

/// Lazy dual-tower ONNX inference engine.
/// Vision and Text sessions are loaded independently on first use and can be unloaded to save RAM.
pub struct InferenceEngine {
    pub model: ResolvedModel,
    env: Environment,
    intra_threads: usize,
    vision: Option<Session>,
    text: Option<Session>,
    tokenizer: Option<Tokenizer>,
}

impl InferenceEngine {
    pub fn new(model: ResolvedModel, intra_threads: usize) -> Result<Self> {
        let env = ort::init()
            .with_name("lumigrep")
            .build()
            .map_err(|e| anyhow!("failed initializing ONNX Runtime environment: {}", e))?;
        let threads = if intra_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(2, 8))
                .unwrap_or(4)
        } else {
            intra_threads
        };
        Ok(Self {
            model,
            env,
            intra_threads: threads,
            vision: None,
            text: None,
            tokenizer: None,
        })
    }

    pub fn ensure_vision(&mut self) -> Result<()> {
        if self.vision.is_some() {
            return Ok(());
        }
        let path = self.model.vision_path();
        let sess = Session::builder(&self.env)
            .map_err(|e| anyhow!("ort Session::builder failed: {}", e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("ort optimization_level failed: {}", e))?
            .with_intra_threads(self.intra_threads)
            .map_err(|e| anyhow!("ort intra_threads failed: {}", e))?
            .commit_from_file(&path)
            .map_err(|e| anyhow!("failed loading vision model {}: {}", path.display(), e))?;
        self.vision = Some(sess);
        Ok(())
    }

    pub fn ensure_text(&mut self) -> Result<()> {
        if self.text.is_none() {
            let path = self.model.text_path();
            let sess = Session::builder(&self.env)
                .map_err(|e| anyhow!("ort Session::builder failed: {}", e))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("ort optimization_level failed: {}", e))?
                .with_intra_threads(self.intra_threads.min(4))
                .map_err(|e| anyhow!("ort intra_threads failed: {}", e))?
                .commit_from_file(&path)
                .map_err(|e| anyhow!("failed loading text model {}: {}", path.display(), e))?;
            self.text = Some(sess);
        }
        if self.tokenizer.is_none() {
            let tok_path = self.model.tokenizer_path();
            let tok = tokenizers::from_file(&tok_path)
                .map_err(|e| anyhow!("failed loading tokenizer {}: {}", tok_path.display(), e))?;
            self.tokenizer = Some(tok);
        }
        Ok(())
    }

    pub fn unload_text(&mut self) {
        self.text = None;
        self.tokenizer = None;
    }

    pub fn unload_all(&mut self) {
        self.vision = None;
        self.text = None;
        self.tokenizer = None;
    }

    pub fn is_vision_loaded(&self) -> bool {
        self.vision.is_some()
    }

    pub fn is_text_loaded(&self) -> bool {
        self.text.is_some()
    }

    /// Run vision encoder on a batch of preprocessed CHW f32 tensors (`[3 * S * S]` each).
    /// Returns L2-normalized vectors of length `manifest.embed_dim`.
    pub fn embed_images(&mut self, batch: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_vision()?;
        let size = self.model.manifest.image_size as usize;
        let per_img = 3 * size * size;
        let b = batch.len();

        let mut flat = Vec::with_capacity(b * per_img);
        for t in batch {
            if t.len() != per_img {
                return Err(anyhow!(
                    "tensor size mismatch: got {}, expected {}",
                    t.len(),
                    per_img
                ));
            }
            flat.extend_from_slice(t);
        }

        let input_tensor = Tensor::from_array(([b, 3, size, size], flat))
            .map_err(|e| anyhow!("failed building vision tensor: {}", e))?;
        let sess = self.vision.as_mut().unwrap();
        let outputs = sess
            .run(ort::inputs!["pixel_values" => input_tensor])
            .map_err(|e| anyhow!("vision inference failed: {}", e))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("failed extracting vision output: {}", e))?;
        let dim = self.model.manifest.embed_dim;
        if shape.len() != 2 || shape[0] as usize != b || shape[1] as usize != dim {
            return Err(anyhow!(
                "unexpected vision output shape {:?}, expected [{}, {}]",
                shape,
                b,
                dim
            ));
        }

        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            let mut v = data[i * dim..(i + 1) * dim].to_vec();
            l2_normalize(&mut v);
            out.push(v);
        }
        Ok(out)
    }

    /// Run text encoder on a single query string. Returns L2-normalized embedding.
    pub fn embed_text(&mut self, query: &str) -> Result<Vec<f32>> {
        self.ensure_text()?;
        let m = &self.model.manifest;
        let q = if m.lowercase_text {
            query.to_lowercase()
        } else {
            query.to_string()
        };

        let tok = self.tokenizer.as_ref().unwrap();
        let max_len = m.max_text_len;
        let opts = EncodeOptions::default()
            .with_add_special_tokens(!m.append_eos)
            .without_padding()
            .without_truncation();

        let encodings = tok
            .encode(q.as_str(), &opts)
            .wait()
            .map_err(|e| anyhow!("tokenize failed: {}", e))?;
        let raw_ids = encodings.first().map(|e| e.ids()).unwrap_or(&[]);

        let mut ids_i64: Vec<i64> = if m.append_eos {
            let cap = max_len.saturating_sub(1);
            let mut v: Vec<i64> = raw_ids.iter().take(cap).map(|&x| x as i64).collect();
            if let Some(eos) = m.eos_token_id {
                v.push(eos as i64);
            }
            v
        } else {
            raw_ids.iter().take(max_len).map(|&x| x as i64).collect()
        };

        let mut attn_i64: Vec<i64> = vec![1i64; ids_i64.len()];
        if m.pad_to_max_len {
            while ids_i64.len() < max_len {
                ids_i64.push(m.pad_token_id as i64);
                attn_i64.push(0);
            }
        }

        let seq_len = ids_i64.len();
        let needs_mask = m.text_inputs.iter().any(|s| s == "attention_mask");
        let sess = self.text.as_mut().unwrap();

        let outputs = if needs_mask {
            let ids_t = Tensor::from_array(([1usize, seq_len], ids_i64))
                .map_err(|e| anyhow!("failed building input_ids tensor: {}", e))?;
            let mask_t = Tensor::from_array(([1usize, seq_len], attn_i64))
                .map_err(|e| anyhow!("failed building attention_mask tensor: {}", e))?;
            sess.run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t])
                .map_err(|e| anyhow!("text inference failed: {}", e))?
        } else {
            let ids_t = Tensor::from_array(([1usize, seq_len], ids_i64))
                .map_err(|e| anyhow!("failed building input_ids tensor: {}", e))?;
            sess.run(ort::inputs!["input_ids" => ids_t])
                .map_err(|e| anyhow!("text inference failed: {}", e))?
        };

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("failed extracting text output: {}", e))?;
        let dim = m.embed_dim;
        if shape.len() != 2 || shape[0] != 1 || shape[1] as usize != dim {
            return Err(anyhow!(
                "unexpected text output shape {:?}, expected [1, {}]",
                shape,
                dim
            ));
        }
        let mut vec = data[..dim].to_vec();
        l2_normalize(&mut vec);
        Ok(vec)
    }
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}
