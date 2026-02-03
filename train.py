"""
Fine-tune the adapted MusicGen LM on text data.

Optimized for MacBook Pro M3 with 8GB RAM:
- Gradient checkpointing
- Small batch size with gradient accumulation
- Mixed precision (where supported)
- Efficient data loading
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import json
import argparse
from tqdm import tqdm
import math

# For M1/M2/M3 Macs
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


class TextDataset(torch.utils.data.Dataset):
    """Simple text dataset that tokenizes on-the-fly."""
    
    def __init__(self, texts, tokenizer, max_length=512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        # Labels are same as input_ids for causal LM (shifted internally)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # Ignore padding in loss
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def load_wikitext_sample(num_samples=10000):
    """Load a sample of WikiText for training."""
    from datasets import load_dataset
    
    print("Loading WikiText-103...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    
    # Filter out empty lines and very short texts
    texts = [t for t in dataset["text"] if len(t.strip()) > 100]
    
    # Take a sample
    texts = texts[:num_samples]
    print(f"Loaded {len(texts)} text samples")
    
    return texts


def load_openwebtext_sample(num_samples=10000):
    """Load a sample of OpenWebText."""
    from datasets import load_dataset
    
    print("Loading OpenWebText (this may take a while on first run)...")
    dataset = load_dataset("openwebtext", split="train", streaming=True)
    
    texts = []
    for i, example in enumerate(dataset):
        if i >= num_samples:
            break
        if len(example["text"].strip()) > 100:
            texts.append(example["text"])
    
    print(f"Loaded {len(texts)} text samples")
    return texts


def train(
    model_dir: str = "./musicgen_text_adapted",
    output_dir: str = "./musicgen_text_finetuned",
    dataset_name: str = "wikitext",
    num_samples: int = 10000,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 1e-4,
    num_epochs: int = 3,
    max_length: int = 256,  # Shorter sequences for memory
    warmup_steps: int = 100,
    save_steps: int = 500,
    log_steps: int = 10,
    use_wandb: bool = False,
    use_fp16: bool = True,
    freeze_layers: int = 0,  # Freeze first N transformer layers
):
    """
    Fine-tune the adapted model on text.
    
    Effective batch size = batch_size × gradient_accumulation_steps
    With defaults: 1 × 8 = 8
    """
    
    if use_wandb:
        import wandb
        wandb.init(project="musicgen-text", config=locals())
    
    print(f"Using device: {DEVICE}")
    
    # Load tokenizer (using LLaMA tokenizer for 32k vocab)
    from transformers import AutoTokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    # If you don't have access to LLaMA tokenizer, use this instead:
    # tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
    # Or for a fully open option:
    # tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    print("Loading adapted model...")
    from extract_musicgen_lm import load_adapted_model
    model = load_adapted_model(model_dir, device="cpu")  # Load to CPU first
    
    # Verify vocab sizes match
    if model.vocab_size != len(tokenizer):
        print(f"Warning: Model vocab ({model.vocab_size}) != tokenizer vocab ({len(tokenizer)})")
        print("Resizing model embeddings...")
        # Resize embeddings if needed
        old_embeddings = model.embed_tokens
        new_embeddings = nn.Embedding(len(tokenizer), model.d_model, padding_idx=tokenizer.pad_token_id)
        
        # Copy over what we can
        min_vocab = min(old_embeddings.num_embeddings, new_embeddings.num_embeddings)
        new_embeddings.weight.data[:min_vocab] = old_embeddings.weight.data[:min_vocab]
        
        model.embed_tokens = new_embeddings
        model.lm_head = nn.Linear(model.d_model, len(tokenizer), bias=False)
        model.lm_head.weight = model.embed_tokens.weight  # Tie weights
        model.vocab_size = len(tokenizer)
    
    # Enable gradient checkpointing
    model.enable_gradient_checkpointing()

    # Freeze early layers to save memory and speed up training
    if freeze_layers > 0:
        for i, layer in enumerate(model.transformer.layers):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False
        print(f"Froze first {freeze_layers} transformer layers")

    # Move to device
    model = model.to(DEVICE)
    model.train()
    
    # Load dataset
    if dataset_name == "wikitext":
        texts = load_wikitext_sample(num_samples)
    elif dataset_name == "openwebtext":
        texts = load_openwebtext_sample(num_samples)
    else:
        # Load from local file (one text per line)
        with open(dataset_name) as f:
            texts = [line.strip() for line in f if len(line.strip()) > 100]
        texts = texts[:num_samples]
    
    # Create dataset and dataloader
    dataset = TextDataset(texts, tokenizer, max_length=max_length)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # MPS doesn't play well with multiprocessing
        pin_memory=False,
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )
    
    # Learning rate scheduler with warmup
    total_steps = len(dataloader) * num_epochs // gradient_accumulation_steps
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.1, 1.0 - (step - warmup_steps) / (total_steps - warmup_steps))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Training loop
    global_step = 0
    accumulated_loss = 0
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\nTraining config:")
    print(f"  - Samples: {len(texts)}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Gradient accumulation: {gradient_accumulation_steps}")
    print(f"  - Effective batch size: {batch_size * gradient_accumulation_steps}")
    print(f"  - Max sequence length: {max_length}")
    print(f"  - Learning rate: {learning_rate}")
    print(f"  - Epochs: {num_epochs}")
    print(f"  - Total steps: {total_steps}")
    print(f"  - Mixed precision (fp16): {use_fp16}")
    print(f"  - Frozen layers: {freeze_layers}")
    print()

    # Set up mixed precision
    if use_fp16 and DEVICE == "mps":
        autocast_dtype = torch.float16
    elif use_fp16 and DEVICE == "cuda":
        autocast_dtype = torch.float16
    else:
        autocast_dtype = None
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        num_batches = 0
        
        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch_idx, batch in enumerate(progress):
            # Move batch to device
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            
            # Forward pass with optional mixed precision
            if autocast_dtype is not None:
                with torch.autocast(device_type=DEVICE, dtype=autocast_dtype):
                    outputs = model(input_ids, attention_mask, labels)
                    loss = outputs["loss"] / gradient_accumulation_steps
            else:
                outputs = model(input_ids, attention_mask, labels)
                loss = outputs["loss"] / gradient_accumulation_steps

            # Backward pass
            loss.backward()
            
            accumulated_loss += loss.item()
            epoch_loss += loss.item() * gradient_accumulation_steps
            num_batches += 1
            
            # Gradient accumulation step
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                # Update weights
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                global_step += 1
                
                # Logging
                if global_step % log_steps == 0:
                    avg_loss = accumulated_loss / log_steps
                    current_lr = scheduler.get_last_lr()[0]
                    
                    progress.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "lr": f"{current_lr:.2e}",
                        "ppl": f"{math.exp(avg_loss):.2f}",
                    })
                    
                    if use_wandb:
                        wandb.log({
                            "loss": avg_loss,
                            "perplexity": math.exp(avg_loss),
                            "learning_rate": current_lr,
                            "epoch": epoch,
                            "step": global_step,
                        })
                    
                    accumulated_loss = 0
                
                # Save checkpoint
                if global_step % save_steps == 0:
                    checkpoint_path = output_path / f"checkpoint-{global_step}"
                    checkpoint_path.mkdir(exist_ok=True)
                    
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                    }, checkpoint_path / "checkpoint.pt")
                    
                    print(f"\nSaved checkpoint to {checkpoint_path}")
            
            # Memory management for MPS
            if DEVICE == "mps" and batch_idx % 100 == 0:
                torch.mps.empty_cache()
        
        # End of epoch
        avg_epoch_loss = epoch_loss / num_batches
        print(f"\nEpoch {epoch+1} complete. Average loss: {avg_epoch_loss:.4f}, Perplexity: {math.exp(avg_epoch_loss):.2f}")
    
    # Save final model
    print("\nSaving final model...")
    torch.save(model.state_dict(), output_path / "model.pt")
    
    # Save config
    config = {
        "d_model": model.d_model,
        "num_heads": model.num_heads,
        "num_layers": model.num_layers,
        "vocab_size": model.vocab_size,
        "source": "musicgen-small-finetuned",
        "training": {
            "dataset": dataset_name,
            "num_samples": num_samples,
            "epochs": num_epochs,
            "learning_rate": learning_rate,
            "max_length": max_length,
        }
    }
    with open(output_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    # Save tokenizer reference
    tokenizer.save_pretrained(output_path / "tokenizer")
    
    print(f"\nTraining complete! Model saved to {output_path}")
    
    if use_wandb:
        wandb.finish()
    
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune adapted MusicGen on text")
    
    parser.add_argument("--model_dir", type=str, default="./musicgen_text_adapted",
                        help="Path to adapted model")
    parser.add_argument("--output_dir", type=str, default="./musicgen_text_finetuned",
                        help="Where to save fine-tuned model")
    parser.add_argument("--dataset", type=str, default="wikitext",
                        help="Dataset name (wikitext, openwebtext) or path to text file")
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="Number of text samples to train on")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (keep small for 8GB RAM)")
    parser.add_argument("--grad_accum", type=int, default=8,
                        help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of epochs")
    parser.add_argument("--max_length", type=int, default=256,
                        help="Max sequence length")
    parser.add_argument("--wandb", action="store_true",
                        help="Use Weights & Biases logging")
    
    args = parser.parse_args()
    
    train(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        dataset_name=args.dataset,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        max_length=args.max_length,
        use_wandb=args.wandb,
    )
