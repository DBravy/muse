# MusicGen → Text: Language Model from Music-Trained Transformer

An experiment in training a text language model starting from a music-trained transformer, rather than the conventional approach of training on text first.

## The Hypothesis

Music likely preceded language evolutionarily. The neural machinery for:
- Long-range temporal dependencies
- Hierarchical structure (note → phrase → section)
- Repetition with variation
- Tension and resolution

...may be more fundamental than language-specific capabilities. By starting with a music-trained model and fine-tuning on text, we might discover different (possibly better?) attention patterns than conventional text-first training.

## Requirements

- macOS with Apple Silicon (M1/M2/M3) - 8GB RAM minimum
- Python 3.9+
- ~4GB disk space for models

## Setup

```bash
# Create environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Note: If you hit memory issues, install torch first:
pip install torch>=2.1.0
pip install -r requirements.txt
```

### Tokenizer Access

The training script uses the LLaMA tokenizer by default (32k vocab). You have options:

**Option A: Use LLaMA tokenizer (requires HuggingFace access)**
1. Get access at https://huggingface.co/meta-llama/Llama-2-7b-hf
2. Login: `huggingface-cli login`

**Option B: Use an open tokenizer**
Edit `train.py` line ~95 to use:
```python
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")  # 50k vocab
# or
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")  # 32k vocab
```

Then update `extract_musicgen_lm.py` `--vocab_size` to match.

## Usage

### Step 1: Extract and Adapt MusicGen

This downloads MusicGen-small (~300M params) and replaces the audio tokenizer interface with a text tokenizer interface, keeping all transformer weights.

```bash
python extract_musicgen_lm.py --output_dir ./musicgen_text_adapted --vocab_size 32000
```

Output:
```
Loading MusicGen-small...
MusicGen LM config:
  - d_model: 1024
  - num_heads: 16
  - num_layers: 24
  - original vocab: 2048 codes × 4 codebooks

Adapting for text (vocab size: 32000)...

Adapted model:
  - Total parameters: ~300M
  - Trainable parameters: ~300M

Saved to ./musicgen_text_adapted
```

### Step 2: Fine-tune on Text

```bash
python train.py \
    --model_dir ./musicgen_text_adapted \
    --output_dir ./musicgen_text_finetuned \
    --dataset wikitext \
    --num_samples 10000 \
    --epochs 3 \
    --batch_size 1 \
    --grad_accum 8 \
    --max_length 256 \
    --lr 1e-4
```

**Memory-constrained settings** (if you get OOM):
```bash
python train.py \
    --max_length 128 \
    --batch_size 1 \
    --grad_accum 16
```

**Using your own text data:**
```bash
python train.py --dataset /path/to/your/text_file.txt
```
(One text sample per line, samples > 100 chars used)

### Step 3: Generate Text

```bash
# Single generation
python generate.py --prompt "The meaning of life is"

# Interactive mode
python generate.py --interactive

# Compare with GPT-2
python generate.py --compare
```

## Files

```
music_lm_text/
├── requirements.txt        # Dependencies
├── extract_musicgen_lm.py  # Extract & adapt MusicGen for text
├── train.py                # Fine-tuning script
├── generate.py             # Inference & comparison
└── README.md               # This file
```

## Analysis Ideas

Once you have a fine-tuned model, interesting experiments include:

1. **Intrinsic dimension comparison**: Use the PHD method from the Tulchinskii paper to measure intrinsic dimension of outputs. Does a music-derived text model produce different ID than GPT-2/LLaMA?

2. **Attention pattern analysis**: Visualize attention heads. Do music-trained attentions show different long-range patterns?

3. **Repetition & structure**: Does the model produce more repetitive/structured text (reflecting musical training)?

4. **Prosody & rhythm**: Analyze the rhythmic properties of generated text (syllable patterns, sentence lengths).

5. **Learning dynamics**: Track loss curves. Does music pre-training provide useful inductive bias for language?

## Troubleshooting

**Out of memory on MPS:**
- Reduce `--max_length` to 128 or 64
- Reduce `--batch_size` to 1 (already default)
- Increase `--grad_accum` to compensate
- Close other applications

**Tokenizer errors:**
- Make sure you have access to the tokenizer you're using
- Or switch to an open tokenizer (see Setup section)

**Slow generation:**
- MPS is slower than CUDA but works
- First generation is slow (compilation)
- Subsequent generations faster

**"MusicGen not found" errors:**
- Make sure audiocraft installed correctly
- Try: `pip install -U audiocraft`

## Citation

If you use this for research:

```bibtex
@misc{musicgen_text_2025,
  title={Language Model from Music-Trained Transformer},
  year={2025},
  note={Experimental codebase for training text LMs from music-pretrained transformers}
}
```

## License

Code: MIT
MusicGen weights: CC-BY-NC 4.0 (Meta's license)
