# Garhwali LLM

A LoRA fine-tune of Qwen3-0.6B that generates text in Garhwali (गढ़वळी) — a low-resource language spoken in the Garhwal region of Uttarakhand, India, written in Devanagari. Most large models barely know Garhwali exists. This one is trained to speak it.

## 🛠️ Technologies
`Python` `PyTorch` `Hugging Face Transformers` `hand-written LoRA` `datasets` `Kaggle (free GPU T4 x2)`

## ✨ Features
- Fine-tunes the pretrained Qwen3-0.6B base model with plain LoRA — the dense fp16 base weights stay frozen, only small adapters are trained (r=16, alpha=32)
- Trains on real Garhwali speech transcripts (VAANI data, CC-BY-4.0)
- Saves only the LoRA adapter (18 MB), so the result is small and easy to share
- Generates Garhwali text from a prompt after training

## 🔨 How I built it
1. **Data:** loaded Garhwali text from `rushilrawat/garhwali-corpus` on Hugging Face — a repackaging of the VAANI Garhwali transcripts (source: ARTPARK-IISc/Vaani, CC-BY-4.0). The `text` config, about 9,000 examples after filtering (8,975 train / 998 eval), is the training text.
2. **Tokenizer:** Hugging Face `Qwen/Qwen3-0.6B` tokenizer, with a round-trip check (text → tokens → text).
3. **Model:** loaded Qwen3-0.6B in fp16 on a free Kaggle GPU (T4 x2), added my own hand-written LoRA layers (r=16, alpha=32) on the attention projections (q, k, v, o).
4. **Training:** 3 epochs, learning rate 2e-4, effective batch 32, 843 steps, with a rolling checkpoint every 100 steps — then saved the adapter only.
5. I designed and built this project with AI assistance — the LoRA layers are my own hand-written implementation.
6. **V2 (second stage):** 46 hand-written Garhwali Q&A pairs, trained on top of the merged v1. It memorises those answers but does not generalise to unseen topics yet — the honest next problem to fix.

## 📚 What I learned
- How LoRA actually works: freezing a model and training two small matrices beside it
- The Qwen3 architecture from the inside — GQA, KV cache, RoPE, RMSNorm
- How little data a low-resource language has, and why fine-tuning (not training from scratch) is the right call for it
- That a finished rough version beats a perfect one that never runs

## 🔮 How it could be improved
- More Garhwali data — the transcript set is small, so the model can only learn so much
- Measure it properly: perplexity on held-out Garhwali text, and a tokenizer fertility check against the English baseline
- A bigger validation set — the v2 test used only 8 held-out examples, too few to trust
- Try a bigger base model (Qwen3-4B with plain LoRA fits on the same free T4)

## ▶️ How to run it
1. Open the notebook on Kaggle and turn the GPU (T4) on.
2. Run the data cell — it loads the Garhwali corpus and builds the training text.
3. Run the training cell — it loads Qwen3-0.6B, adds LoRA, trains for 3 epochs, and saves the adapter to `/kaggle/working/garhwali_lora`.
4. Generate text from a Garhwali prompt and compare it with the base model.

## 📊 Results
- Final train loss **1.40**, down from 2.38 over 3 epochs (843 steps) on 8,975 Garhwali examples.
- The model writes Garhwali-looking text and reproduces its training lines well; on questions it has never seen, it still stitches together memorised chunks instead of really answering.
