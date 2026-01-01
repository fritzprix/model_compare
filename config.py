"""
Model configuration for comparison experiments
"""

# Model definitions
MODELS = {
    "A": {
        "name": "Llama-2-7b (Base)",
        "id": "meta-llama/Llama-2-7b-hf",
        "description": "Original Meta Llama-2 base model"
    },
    "A_prime": {
        "name": "Llama-2-7b-chat (Fine-tuned)",
        "id": "meta-llama/Llama-2-7b-chat-hf",
        "description": "RLHF fine-tuned version of Model A"
    },
    "B": {
        "name": "OpenLLaMA-7b-v2 (Independent Pre-train)",
        "id": "openlm-research/open_llama_7b_v2",
        "description": "Independent pre-training from scratch with same architecture"
    }
}

# Comparison pairs
COMPARISON_PAIRS = [
    ("A", "A_prime", "Base vs Fine-tuned (Same lineage)"),
    ("A", "B", "Base vs Independent (Different lineage)")
]

# Architecture parameters to compare
ARCH_PARAMS = [
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "vocab_size",
    "intermediate_size",
    "max_position_embeddings"
]

# Layer types to analyze
LAYER_TYPES = [
    "embed_tokens",  # Embedding layer
    "layers",        # Transformer blocks
    "norm",          # Final layer norm
    "lm_head"        # Output head
]

# Output settings
OUTPUT_DIR = "results"
REPORT_FILE = "model_comparison_report.md"
