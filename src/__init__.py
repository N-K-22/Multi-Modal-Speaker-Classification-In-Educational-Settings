"""Teacher/Student speaker classification: audio + text multimodal code base (PyTorch only)."""
import os

# Make sure HuggingFace never pulls in TensorFlow/Flax even if they are installed.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
