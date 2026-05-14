import sys
from pathlib import Path

import torch
from torch import nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_camo_lora import (
    get_visual_output_path,
    load_lora_weights,
    parse_args,
    save_overlay_visualization,
)


def test_save_overlay_visualization_writes_mask_overlay(tmp_path):
    image = Image.new("RGB", (4, 3), (10, 20, 30))
    mask = torch.zeros((3, 4), dtype=torch.bool)
    mask[1, 2] = True
    box = torch.tensor([[1.0, 0.0, 3.0, 2.0]])
    output_path = tmp_path / "overlay.png"

    save_overlay_visualization(image, mask, box, output_path)

    saved = Image.open(output_path).convert("RGB")
    assert saved.size == image.size
    assert saved.getpixel((2, 1)) != image.getpixel((2, 1))


def test_load_lora_weights_loads_saved_lora_tensor(tmp_path):
    model = nn.Module()
    model.linear_a_q = nn.Linear(2, 1, bias=False)
    model.linear_b_q = nn.Linear(1, 2, bias=False)
    lora_path = tmp_path / "lora.pth"
    torch.save(
        {
            "linear_a_q.weight": torch.tensor([[3.0, 4.0]]),
            "linear_b_q.weight": torch.tensor([[5.0], [6.0]]),
        },
        lora_path,
    )

    load_lora_weights(model, lora_path)

    assert torch.equal(model.linear_a_q.weight, torch.tensor([[3.0, 4.0]]))
    assert torch.equal(model.linear_b_q.weight, torch.tensor([[5.0], [6.0]]))


def test_get_visual_output_path_uses_one_folder_per_sample(tmp_path):
    output_path = get_visual_output_path(tmp_path, "camourflage_00061", 50)

    assert output_path == tmp_path / "visuals" / "camourflage_00061" / "step_000050.png"


def test_parse_args_defaults_to_memory_safe_dataloader(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_camo_lora.py"])

    args = parse_args()

    assert args.num_workers == 0
    assert args.pin_memory is False
