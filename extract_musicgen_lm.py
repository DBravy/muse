"""
Extract MusicGen's transformer LM and adapt it for text generation.

This script:
1. Loads MusicGen-small's pretrained weights
2. Extracts just the transformer LM (discarding EnCodec)
3. Replaces embedding/output layers for text vocabulary
4. Saves the adapted model
"""

import torch
import torch.nn as nn
from pathlib import Path
import json


class TextAdaptedMusicLM(nn.Module):
    """
    MusicGen's transformer LM adapted for text generation.
    
    We keep all the attention layers, MLPs, and layer norms from the 
    music-trained model. Only the input embeddings and output projection
    are replaced to handle text tokens instead of audio codes.
    """
    
    def __init__(
        self,
        musicgen_lm,
        text_vocab_size: int = 32000,
        pad_token_id: int = 0,
        tie_weights: bool = True,
    ):
        super().__init__()
        
        # Extract config from the original model
        self.d_model = musicgen_lm.cfg.transformer_lm.dim
        self.num_heads = musicgen_lm.cfg.transformer_lm.num_heads
        self.num_layers = musicgen_lm.cfg.transformer_lm.num_layers
        self.vocab_size = text_vocab_size
        self.pad_token_id = pad_token_id
        
        # New text embedding layer (randomly initialized)
        self.embed_tokens = nn.Embedding(text_vocab_size, self.d_model, padding_idx=pad_token_id)
        
        # Keep the transformer layers from MusicGen
        # The transformer is in musicgen_lm.transformer
        self.transformer = musicgen_lm.transformer

        # Disable cross-attention since we're doing text-only LM (no conditioning)
        for layer in self.transformer.layers:
            layer.cross_attention = None
            if hasattr(layer, 'norm_cross'):
                layer.norm_cross = None
            if hasattr(layer, 'layer_scale_cross'):
                layer.layer_scale_cross = None

        # New output projection for text vocabulary
        self.lm_head = nn.Linear(self.d_model, text_vocab_size, bias=False)
        
        # Optionally tie input/output embeddings (common in LLMs)
        if tie_weights:
            self.lm_head.weight = self.embed_tokens.weight
        
        # Enable gradient checkpointing for memory efficiency
        self.gradient_checkpointing = False
        
    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
    ):
        """
        Args:
            input_ids: (batch, seq_len) token ids
            attention_mask: (batch, seq_len) mask for padding
            labels: (batch, seq_len) for computing loss (shifted internally)
        
        Returns:
            dict with 'logits' and optionally 'loss'
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embed tokens
        hidden_states = self.embed_tokens(input_ids)
        
        # Create causal mask
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1
        )
        
        # Apply transformer layers
        # MusicGen's transformer expects (batch, seq, dim) and returns same
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointed_forward(hidden_states, causal_mask)
        else:
            hidden_states = self._transformer_forward(hidden_states, causal_mask)
        
        # Project to vocabulary
        logits = self.lm_head(hidden_states)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift for causal LM: predict next token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1)
            )
        
        return {"logits": logits, "loss": loss}
    
    def _transformer_forward(self, hidden_states, causal_mask):
        """Forward through transformer layers."""
        # MusicGen uses a custom transformer - we need to adapt to its interface
        # The transformer.layers is a ModuleList of transformer blocks
        for layer in self.transformer.layers:
            hidden_states = layer(hidden_states, cross_attention_src=None)
        
        # Final layer norm
        if hasattr(self.transformer, 'norm'):
            hidden_states = self.transformer.norm(hidden_states)
            
        return hidden_states
    
    def _gradient_checkpointed_forward(self, hidden_states, causal_mask):
        """Forward with gradient checkpointing for memory efficiency."""
        from torch.utils.checkpoint import checkpoint
        
        for layer in self.transformer.layers:
            hidden_states = checkpoint(
                layer,
                hidden_states,
                None,  # cross_attention_src
                use_reentrant=False
            )
        
        if hasattr(self.transformer, 'norm'):
            hidden_states = self.transformer.norm(hidden_states)
            
        return hidden_states
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        eos_token_id: int = None,
    ):
        """Simple autoregressive generation."""
        self.eval()
        
        for _ in range(max_new_tokens):
            # Forward pass
            outputs = self.forward(input_ids)
            logits = outputs["logits"][:, -1, :]  # Last position
            
            # Apply temperature
            logits = logits / temperature
            
            # Top-k filtering
            if top_k > 0:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float('-inf')
            
            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Check for EOS
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break
        
        return input_ids


def extract_and_adapt_musicgen(
    output_dir: str = "./musicgen_text_adapted",
    text_vocab_size: int = 32000,
):
    """
    Load MusicGen-small, extract its LM, and adapt for text.
    
    Args:
        output_dir: Where to save the adapted model
        text_vocab_size: Size of text vocabulary (default matches LLaMA/Mistral)
    """
    from audiocraft.models import MusicGen
    
    print("Loading MusicGen-small...")
    musicgen = MusicGen.get_pretrained('facebook/musicgen-small', device='cpu')
    
    # The language model is in musicgen.lm
    musicgen_lm = musicgen.lm
    
    print(f"MusicGen LM config:")
    print(f"  - d_model: {musicgen_lm.cfg.transformer_lm.dim}")
    print(f"  - num_heads: {musicgen_lm.cfg.transformer_lm.num_heads}")
    print(f"  - num_layers: {musicgen_lm.cfg.transformer_lm.num_layers}")
    print(f"  - original vocab: {musicgen_lm.cfg.transformer_lm.card} codes × {musicgen_lm.cfg.transformer_lm.n_q} codebooks")
    
    print(f"\nAdapting for text (vocab size: {text_vocab_size})...")
    adapted_model = TextAdaptedMusicLM(
        musicgen_lm=musicgen_lm,
        text_vocab_size=text_vocab_size,
        tie_weights=True,
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in adapted_model.parameters())
    trainable_params = sum(p.numel() for p in adapted_model.parameters() if p.requires_grad)
    
    print(f"\nAdapted model:")
    print(f"  - Total parameters: {total_params:,}")
    print(f"  - Trainable parameters: {trainable_params:,}")
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save model weights
    torch.save(adapted_model.state_dict(), output_path / "model.pt")
    
    # Save config
    config = {
        "d_model": adapted_model.d_model,
        "num_heads": adapted_model.num_heads,
        "num_layers": adapted_model.num_layers,
        "vocab_size": adapted_model.vocab_size,
        "pad_token_id": adapted_model.pad_token_id,
        "source": "musicgen-small",
    }
    with open(output_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"\nSaved to {output_path}")
    print(f"  - model.pt ({(output_path / 'model.pt').stat().st_size / 1e6:.1f} MB)")
    print(f"  - config.json")
    
    return adapted_model


def load_adapted_model(
    model_dir: str = "./musicgen_text_adapted",
    device: str = "cpu",
):
    """Load a previously saved adapted model."""
    from audiocraft.models import MusicGen
    
    model_path = Path(model_dir)
    
    # Load config
    with open(model_path / "config.json") as f:
        config = json.load(f)
    
    # Need to load MusicGen to get the architecture, then replace weights
    print("Loading MusicGen architecture...")
    musicgen = MusicGen.get_pretrained('facebook/musicgen-small', device='cpu')
    
    # Create adapted model
    adapted_model = TextAdaptedMusicLM(
        musicgen_lm=musicgen.lm,
        text_vocab_size=config["vocab_size"],
    )
    
    # Load trained weights
    print("Loading adapted weights...")
    state_dict = torch.load(model_path / "model.pt", map_location=device)
    adapted_model.load_state_dict(state_dict)
    
    return adapted_model.to(device)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract and adapt MusicGen for text")
    parser.add_argument("--output_dir", type=str, default="./musicgen_text_adapted")
    parser.add_argument("--vocab_size", type=int, default=32000)
    
    args = parser.parse_args()
    
    extract_and_adapt_musicgen(
        output_dir=args.output_dir,
        text_vocab_size=args.vocab_size,
    )
