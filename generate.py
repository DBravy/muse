"""
Generate text using the fine-tuned MusicGen-based LM.

This script loads the fine-tuned model and generates text,
allowing comparison with standard text-trained LLMs.
"""

import torch
import argparse
from pathlib import Path
import json

# Device selection
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


def load_finetuned_model(model_dir: str):
    """Load the fine-tuned model and tokenizer."""
    from transformers import AutoTokenizer
    from extract_musicgen_lm import load_adapted_model

    model_path = Path(model_dir)

    # Load config
    with open(model_path / "config.json") as f:
        config = json.load(f)

    # Load tokenizer
    tokenizer_path = model_path / "tokenizer"
    if tokenizer_path.exists():
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        # Fallback to default
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    # We need to reconstruct from the base architecture
    from audiocraft.models import MusicGen
    from extract_musicgen_lm import TextAdaptedMusicLM
    import torch.nn as nn

    print("Loading model architecture...")
    musicgen = MusicGen.get_pretrained('facebook/musicgen-small', device='cpu')

    model = TextAdaptedMusicLM(
        musicgen_lm=musicgen.lm,
        text_vocab_size=config["vocab_size"],
    )

    # Load fine-tuned weights
    print("Loading fine-tuned weights...")
    state_dict = torch.load(model_path / "model.pt", map_location="cpu")
    model.load_state_dict(state_dict)

    return model, tokenizer, config


def load_from_checkpoint(checkpoint_dir: str, base_model_dir: str = "./musicgen_text_adapted"):
    """Load model from a training checkpoint."""
    from transformers import AutoTokenizer
    from audiocraft.models import MusicGen
    from extract_musicgen_lm import TextAdaptedMusicLM

    checkpoint_path = Path(checkpoint_dir) / "checkpoint.pt"
    base_path = Path(base_model_dir)

    # Load config from base model
    with open(base_path / "config.json") as f:
        config = json.load(f)

    # Load tokenizer (check checkpoint dir first, then base dir, then fallback)
    tokenizer_path = Path(checkpoint_dir).parent / "tokenizer"
    if not tokenizer_path.exists():
        tokenizer_path = base_path / "tokenizer"

    if tokenizer_path.exists():
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Build model
    print("Loading model architecture...")
    musicgen = MusicGen.get_pretrained('facebook/musicgen-small', device='cpu')
    model = TextAdaptedMusicLM(
        musicgen_lm=musicgen.lm,
        text_vocab_size=len(tokenizer),
    )

    # Load checkpoint weights
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    # Add checkpoint info to config
    config["checkpoint_step"] = checkpoint.get("global_step", "unknown")
    config["checkpoint_epoch"] = checkpoint.get("epoch", "unknown")

    return model, tokenizer, config


def generate(
    model_dir: str = "./musicgen_text_finetuned",
    prompt: str = "The meaning of life is",
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    num_samples: int = 1,
):
    """Generate text from a prompt."""
    
    print(f"Using device: {DEVICE}")
    
    # Load model
    model, tokenizer, config = load_finetuned_model(model_dir)
    model = model.to(DEVICE)
    model.eval()
    
    print(f"\nModel: {config.get('source', 'unknown')}")
    print(f"Vocab size: {config['vocab_size']}")
    print(f"\nPrompt: {prompt}")
    print(f"Generating {num_samples} sample(s) with max {max_new_tokens} tokens...")
    print("-" * 50)
    
    # Tokenize prompt
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(DEVICE)
    
    for i in range(num_samples):
        # Generate
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        # Decode
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        if num_samples > 1:
            print(f"\n--- Sample {i+1} ---")
        print(generated_text)
    
    print("-" * 50)
    
    return generated_text


def interactive_mode(
    model_dir: str = "./musicgen_text_finetuned",
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
):
    """Interactive generation mode."""
    
    print(f"Using device: {DEVICE}")
    print("Loading model...")
    
    model, tokenizer, config = load_finetuned_model(model_dir)
    model = model.to(DEVICE)
    model.eval()
    
    print(f"\nModel loaded: {config.get('source', 'unknown')}")
    print("Enter prompts to generate text. Type 'quit' to exit.")
    print("Commands: /temp <value>, /topk <value>, /topp <value>, /length <value>")
    print("-" * 50)
    
    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        
        if not prompt:
            continue
        
        if prompt.lower() == "quit":
            print("Goodbye!")
            break
        
        # Handle commands
        if prompt.startswith("/"):
            parts = prompt.split()
            cmd = parts[0].lower()
            
            if cmd == "/temp" and len(parts) > 1:
                temperature = float(parts[1])
                print(f"Temperature set to {temperature}")
                continue
            elif cmd == "/topk" and len(parts) > 1:
                top_k = int(parts[1])
                print(f"Top-k set to {top_k}")
                continue
            elif cmd == "/topp" and len(parts) > 1:
                top_p = float(parts[1])
                print(f"Top-p set to {top_p}")
                continue
            elif cmd == "/length" and len(parts) > 1:
                max_new_tokens = int(parts[1])
                print(f"Max length set to {max_new_tokens}")
                continue
            else:
                print("Unknown command")
                continue
        
        # Tokenize and generate
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(DEVICE)
        
        print("\nGenerating...")
        
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(f"\n{generated_text}")
        
        # Memory cleanup for MPS
        if DEVICE == "mps":
            torch.mps.empty_cache()


def compare_with_baseline(
    model_dir: str = "./musicgen_text_finetuned",
    prompts: list = None,
    max_new_tokens: int = 50,
):
    """
    Compare outputs with a standard text-trained LLM.
    Useful for qualitative analysis of how music-trained attention differs.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    if prompts is None:
        prompts = [
            "The quick brown fox",
            "In the beginning, there was",
            "Music and language share",
            "The rhythm of the sentence",
            "Once upon a time",
        ]
    
    print("Loading MusicGen-text model...")
    music_model, music_tokenizer, _ = load_finetuned_model(model_dir)
    music_model = music_model.to(DEVICE)
    music_model.eval()
    
    print("Loading baseline model (GPT-2 small)...")
    baseline_model = AutoModelForCausalLM.from_pretrained("gpt2")
    baseline_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    baseline_model = baseline_model.to(DEVICE)
    baseline_model.eval()
    
    if baseline_tokenizer.pad_token is None:
        baseline_tokenizer.pad_token = baseline_tokenizer.eos_token
    
    print("\n" + "=" * 70)
    print("COMPARISON: MusicGen-text vs GPT-2")
    print("=" * 70)
    
    for prompt in prompts:
        print(f"\nPrompt: {prompt}")
        print("-" * 50)
        
        # MusicGen-text generation
        inputs = music_tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(DEVICE)
        
        with torch.no_grad():
            music_output = music_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                top_k=50,
            )
        
        music_text = music_tokenizer.decode(music_output[0], skip_special_tokens=True)
        
        # Baseline generation
        baseline_inputs = baseline_tokenizer(prompt, return_tensors="pt")
        baseline_input_ids = baseline_inputs["input_ids"].to(DEVICE)
        
        with torch.no_grad():
            baseline_output = baseline_model.generate(
                baseline_input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                top_k=50,
                pad_token_id=baseline_tokenizer.pad_token_id,
            )
        
        baseline_text = baseline_tokenizer.decode(baseline_output[0], skip_special_tokens=True)
        
        print(f"MusicGen-text: {music_text}")
        print()
        print(f"GPT-2:         {baseline_text}")
        print()
        
        # Memory cleanup
        if DEVICE == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text with fine-tuned MusicGen")

    parser.add_argument("--model_dir", type=str, default="./musicgen_text_finetuned",
                        help="Path to fine-tuned model")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint directory (e.g., ./musicgen_text_finetuned/checkpoint-500)")
    parser.add_argument("--base_model_dir", type=str, default="./musicgen_text_adapted",
                        help="Path to base adapted model (used with --checkpoint)")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Text prompt for generation")
    parser.add_argument("--max_tokens", type=int, default=100,
                        help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50,
                        help="Top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="Top-p (nucleus) sampling")
    parser.add_argument("--num_samples", type=int, default=1,
                        help="Number of samples to generate")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive mode")
    parser.add_argument("--compare", action="store_true",
                        help="Compare with GPT-2 baseline")
    
    args = parser.parse_args()
    
    # Determine which loader to use
    if args.checkpoint:
        load_fn = lambda: load_from_checkpoint(args.checkpoint, args.base_model_dir)
    else:
        load_fn = lambda: load_finetuned_model(args.model_dir)

    if args.compare:
        compare_with_baseline(args.model_dir)
    elif args.interactive:
        interactive_mode(
            model_dir=args.model_dir,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    elif args.prompt or args.checkpoint:
        # Direct generation with checkpoint or prompt
        prompt = args.prompt or "The meaning of"
        print(f"Using device: {DEVICE}")

        model, tokenizer, config = load_fn()
        model = model.to(DEVICE)
        model.eval()

        print(f"\nModel: {config.get('source', 'unknown')}")
        if 'checkpoint_step' in config:
            print(f"Checkpoint: step {config['checkpoint_step']}, epoch {config['checkpoint_epoch']}")
        print(f"Vocab size: {config['vocab_size']}")
        print(f"\nPrompt: {prompt}")
        print("-" * 50)

        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(DEVICE)

        for i in range(args.num_samples):
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    eos_token_id=tokenizer.eos_token_id,
                )
            generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            if args.num_samples > 1:
                print(f"\n--- Sample {i+1} ---")
            print(generated_text)

        print("-" * 50)
    else:
        # Default demo
        generate(
            model_dir=args.model_dir,
            prompt="The relationship between music and language",
            max_new_tokens=100,
        )
