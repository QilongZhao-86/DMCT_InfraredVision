"""Read checkpoint metadata using PyTorch's restricted weights-only loader."""
from pathlib import Path
import torch

path = Path(__file__).parent / "best.pt"
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
print("checkpoint_type:", type(checkpoint).__name__)
if not isinstance(checkpoint, dict):
    raise TypeError("Expected a state-dict-like checkpoint")
print("top_level_keys:", list(checkpoint.keys())[:40])
state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
if not isinstance(state, dict):
    raise TypeError("No state dict found in checkpoint")
print("state_dict_entries:", len(state))
keys = list(state.keys())
print("first_keys:", keys[:30])
for token in (
    "core.core.pretrained.",
    "core.core.depth_head.",
    "core.core.pretrained_extra.",
    "core.core.depth_head_extra.",
    "adapter",
    "conf_net",
    "conv2_extra",
):
    matched = [key for key in keys if token in key]
    print(f"contains_{token!r}_count:", len(matched))
    print(f"contains_{token!r}_examples:", matched[:5])
print("epoch:", checkpoint.get("epoch"))
print("best_abs_rel:", checkpoint.get("best_abs_rel"))
