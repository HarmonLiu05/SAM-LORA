import argparse
import os
from copy import deepcopy
from pathlib import Path
from types import MethodType
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torch.utils.checkpoint import checkpoint
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from configs.base_config import base_config
from losses import DiceLoss, FocalLoss
from model import Model
from sam_lora import LoRA_Sam


def to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


def build_cfg(args):
    cfg_dict = deepcopy(base_config)
    cfg_dict.update(
        dataset="CAMO",
        prompt="box",
        augment=False,
        visual=False,
        batch_size=args.batch_size,
        val_batchsize=args.val_batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        out_dir=args.out_dir,
    )
    cfg_dict["model"].update(
        type=args.model_type,
        checkpoint=args.checkpoint_dir,
        freeze={
            "image_encoder": True,
            "prompt_encoder": True,
            "mask_decoder": True,
        },
    )
    cfg = to_namespace(cfg_dict)
    cfg.datasets.CAMO.train = args.train_dir
    cfg.datasets.CAMO.test = args.val_dir
    cfg.datasets.CAMO.GT = args.gt_dir
    return cfg


def get_resize_pad_geometry(width, height, image_size):
    scale = image_size / max(height, width)
    new_height = int(height * scale + 0.5)
    new_width = int(width * scale + 0.5)
    pad_left = (image_size - new_width) // 2
    pad_top = (image_size - new_height) // 2
    pad_right = image_size - new_width - pad_left
    pad_bottom = image_size - new_height - pad_top
    return {
        "new_height": new_height,
        "new_width": new_width,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "pad_right": pad_right,
        "pad_bottom": pad_bottom,
        "orig_height": height,
        "orig_width": width,
    }


class CamoDataset(Dataset):
    def __init__(self, image_dir, gt_dir, image_size):
        self.image_dir = image_dir
        self.gt_dir = gt_dir
        self.image_size = image_size
        self.images = sorted(
            os.path.join(image_dir, name)
            for name in os.listdir(image_dir)
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if not self.images:
            raise FileNotFoundError(f"No images found in {image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        stem = os.path.splitext(os.path.basename(image_path))[0]
        gt_path = os.path.join(self.gt_dir, f"{stem}.png")
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"GT mask not found for {image_path}: {gt_path}")

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(gt_path).convert("L")
        image, mask = self.resize_and_pad(image, mask)

        image = TF.to_tensor(image)
        mask = (TF.pil_to_tensor(mask).squeeze(0) > 0).float()
        bboxes = self.mask_to_box(mask)
        return image, bboxes, mask.unsqueeze(0)

    def resize_and_pad(self, image, mask):
        width, height = image.size
        geometry = get_resize_pad_geometry(width, height, self.image_size)
        new_height = geometry["new_height"]
        new_width = geometry["new_width"]

        image = TF.resize(image, [new_height, new_width], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [new_height, new_width], interpolation=InterpolationMode.NEAREST)

        padding = [
            geometry["pad_left"],
            geometry["pad_top"],
            geometry["pad_right"],
            geometry["pad_bottom"],
        ]

        image = TF.pad(image, padding, fill=0)
        mask = TF.pad(mask, padding, fill=0)
        return image, mask

    @staticmethod
    def mask_to_box(mask):
        ys, xs = torch.where(mask > 0)
        if len(xs) == 0:
            return torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float32)
        x1 = xs.min().float()
        y1 = ys.min().float()
        x2 = xs.max().float() + 1
        y2 = ys.max().float() + 1
        return torch.stack([x1, y1, x2, y2]).unsqueeze(0)


def collate_camo(batch):
    images, bboxes, masks = zip(*batch)
    return torch.stack(images), bboxes, masks


def load_camo_datasets(cfg, image_size):
    train_dataset = CamoDataset(cfg.datasets.CAMO.train, cfg.datasets.CAMO.GT, image_size)
    val_dataset = CamoDataset(cfg.datasets.CAMO.test, cfg.datasets.CAMO.GT, image_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        collate_fn=collate_camo,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.val_batchsize,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        collate_fn=collate_camo,
    )
    return train_loader, val_loader


def lora_state_dict(model):
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if ".linear_a_" in key or ".linear_b_" in key
    }


def load_lora_weights(model, lora_path):
    if not os.path.exists(lora_path):
        raise FileNotFoundError(f"LoRA checkpoint not found: {lora_path}")

    lora_state = torch.load(lora_path, map_location="cpu")
    if "lora" in lora_state:
        lora_state = lora_state["lora"]

    missing, unexpected = model.load_state_dict(lora_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in LoRA checkpoint: {unexpected}")
    return missing


def trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]


def enable_image_encoder_checkpointing(sam_model):
    encoder = sam_model.image_encoder

    def checkpointed_forward(self, x):
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + self.pos_embed

        for block in self.blocks:
            if self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.neck(x.permute(0, 3, 1, 2))
        return x

    encoder.forward = MethodType(checkpointed_forward, encoder)


def get_box_prompts(bboxes):
    return bboxes


def calc_iou(pred_mask, gt_mask):
    pred_mask = (pred_mask >= 0.5).float()
    gt_mask = gt_mask.float()
    intersection = torch.sum(pred_mask * gt_mask, dim=(1, 2))
    union = torch.sum(pred_mask, dim=(1, 2)) + torch.sum(gt_mask, dim=(1, 2)) - intersection
    return (intersection / (union + 1e-7)).unsqueeze(1)


def save_overlay_visualization(original_image, pred_mask, box, output_path, alpha=0.45):
    os.makedirs(os.path.dirname(os.fspath(output_path)), exist_ok=True)
    image = original_image.convert("RGB")
    mask = pred_mask.detach().cpu().bool().to(torch.uint8) * 255
    mask_image = Image.fromarray(mask.numpy(), mode="L").resize(image.size, Image.Resampling.NEAREST)
    color_layer = Image.new("RGB", image.size, (255, 40, 40))
    blended = Image.blend(image, color_layer, alpha)
    result = Image.composite(blended, image, mask_image)

    draw = ImageDraw.Draw(result)
    box_tensor = box.detach().cpu().float().reshape(-1, 4)
    line_width = max(2, min(image.size) // 256)
    for x1, y1, x2, y2 in box_tensor.tolist():
        draw.rectangle([x1, y1, x2, y2], outline=(20, 255, 80), width=line_width)

    result.save(output_path)


def parse_visual_names(value):
    return [os.path.splitext(name.strip())[0] for name in value.split(",") if name.strip()]


def get_visual_output_path(output_dir, sample_name, global_step):
    return Path(output_dir) / "visuals" / sample_name / f"step_{global_step:06d}.png"


def find_image_by_stem(image_paths, stem):
    for image_path in image_paths:
        if os.path.splitext(os.path.basename(image_path))[0] == stem:
            return image_path
    raise FileNotFoundError(f"Visualization image not found in validation dir: {stem}")


def prepare_visual_sample(args, image_size, device):
    dataset = CamoDataset(args.val_dir, args.gt_dir, image_size)
    visual_names = parse_visual_names(args.vis_names)
    if visual_names:
        stem = visual_names[0]
        image_path = find_image_by_stem(dataset.images, stem)
        index = dataset.images.index(image_path)
    else:
        index = min(max(args.vis_index, 0), len(dataset) - 1)
        image_path = dataset.images[index]
    stem = os.path.splitext(os.path.basename(image_path))[0]
    gt_path = os.path.join(args.gt_dir, f"{stem}.png")

    original_image = Image.open(image_path).convert("RGB")
    original_mask_image = Image.open(gt_path).convert("L")
    width, height = original_image.size
    geometry = get_resize_pad_geometry(width, height, image_size)

    image, bboxes, _ = dataset[index]
    original_mask = (TF.pil_to_tensor(original_mask_image).squeeze(0) > 0).float()
    original_box = CamoDataset.mask_to_box(original_mask)
    return {
        "image": image.unsqueeze(0).to(device),
        "prompt": bboxes,
        "original_image": original_image,
        "original_box": original_box,
        "geometry": geometry,
        "name": stem,
    }


def prepare_visual_samples(args, image_size, device):
    visual_names = parse_visual_names(args.vis_names)
    if not visual_names:
        return [prepare_visual_sample(args, image_size, device)]

    samples = []
    dataset = CamoDataset(args.val_dir, args.gt_dir, image_size)
    image_by_stem = {
        os.path.splitext(os.path.basename(image_path))[0]: image_path
        for image_path in dataset.images
    }
    for stem in visual_names:
        if stem not in image_by_stem:
            raise FileNotFoundError(f"Visualization image not found in validation dir: {stem}")

        image_path = image_by_stem[stem]
        gt_path = os.path.join(args.gt_dir, f"{stem}.png")
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"Visualization GT mask not found: {gt_path}")

        original_image = Image.open(image_path).convert("RGB")
        original_mask_image = Image.open(gt_path).convert("L")
        width, height = original_image.size
        geometry = get_resize_pad_geometry(width, height, image_size)

        index = dataset.images.index(image_path)
        image, bboxes, _ = dataset[index]
        original_mask = (TF.pil_to_tensor(original_mask_image).squeeze(0) > 0).float()
        original_box = CamoDataset.mask_to_box(original_mask)
        samples.append(
            {
                "image": image.unsqueeze(0).to(device),
                "prompt": bboxes,
                "original_image": original_image,
                "original_box": original_box,
                "geometry": geometry,
                "name": stem,
            }
        )
    return samples


def mask_logits_to_original_size(mask_logits, geometry):
    prob = torch.sigmoid(mask_logits.detach().float().cpu())
    if prob.ndim == 3:
        prob = prob[0]

    top = geometry["pad_top"]
    left = geometry["pad_left"]
    bottom = top + geometry["new_height"]
    right = left + geometry["new_width"]
    prob = prob[top:bottom, left:right]
    prob = F.interpolate(
        prob.unsqueeze(0).unsqueeze(0),
        size=(geometry["orig_height"], geometry["orig_width"]),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    return prob > 0.5


@torch.no_grad()
def save_training_visualization(model, visual_sample, output_dir, global_step, device, use_amp):
    was_training = model.training
    model.eval()

    with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
        _, pred_masks, _, _ = model(visual_sample["image"], [visual_sample["prompt"]])

    pred_mask = mask_logits_to_original_size(pred_masks[0], visual_sample["geometry"])
    output_path = get_visual_output_path(output_dir, visual_sample["name"], global_step)
    save_overlay_visualization(
        visual_sample["original_image"],
        pred_mask,
        visual_sample["original_box"],
        output_path,
    )

    if was_training:
        model.train()
    return output_path


def save_training_visualizations(model, visual_samples, output_dir, global_step, device, use_amp):
    output_paths = []
    for visual_sample in visual_samples:
        output_paths.append(
            save_training_visualization(
                model,
                visual_sample,
                output_dir,
                global_step,
                device,
                use_amp,
            )
        )
    return output_paths


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    cfg,
    device,
    epoch,
    args,
    scaler,
    use_amp,
    global_step,
    visual_samples,
):
    model.train()
    focal_loss = FocalLoss()
    dice_loss = DiceLoss()
    running_loss = 0.0

    for step, (images, bboxes, gt_masks) in enumerate(dataloader, start=1):
        images = images.to(device, non_blocking=True)
        gt_masks = [mask.to(device, non_blocking=True) for mask in gt_masks]
        prompts = get_box_prompts(bboxes)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
            _, pred_masks, iou_predictions, _ = model(images, prompts)

        loss = torch.zeros((), device=device)
        for pred_mask, gt_mask, iou_prediction in zip(pred_masks, gt_masks, iou_predictions):
            pred_mask = pred_mask.float()
            gt_mask = gt_mask.float()
            iou_prediction = iou_prediction.float()
            loss = loss + args.focal_weight * focal_loss(pred_mask, gt_mask)
            loss = loss + args.dice_weight * dice_loss(pred_mask, gt_mask)

            if args.iou_weight > 0:
                batch_iou = calc_iou(torch.sigmoid(pred_mask), gt_mask)
                loss = loss + args.iou_weight * F.mse_loss(iou_prediction, batch_iou)

        loss = loss / max(len(pred_masks), 1)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        global_step += 1
        running_loss += loss.item()
        if visual_samples and args.vis_interval > 0 and global_step % args.vis_interval == 0:
            output_paths = save_training_visualizations(
                model,
                visual_samples,
                args.out_dir,
                global_step,
                device,
                use_amp,
            )
            print("Saved visualizations: " + ", ".join(os.fspath(path) for path in output_paths))

        if step % args.log_interval == 0 or step == len(dataloader):
            avg_loss = running_loss / step
            print(f"Epoch {epoch:03d} | Step {step:04d}/{len(dataloader)} | Loss {avg_loss:.4f}")

    return running_loss / max(len(dataloader), 1), global_step


@torch.no_grad()
def evaluate(model, dataloader, cfg, device, use_amp):
    model.eval()
    total_iou = 0.0
    total_f1 = 0.0
    count = 0

    for images, bboxes, gt_masks in dataloader:
        images = images.to(device, non_blocking=True)
        gt_masks = [mask.to(device, non_blocking=True) for mask in gt_masks]
        prompts = get_box_prompts(bboxes)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
            _, pred_masks, _, _ = model(images, prompts)

        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            pred_mask = torch.sigmoid(pred_mask) > 0.5
            gt_mask = gt_mask > 0.5

            intersection = (pred_mask & gt_mask).sum(dim=(1, 2)).float()
            pred_area = pred_mask.sum(dim=(1, 2)).float()
            gt_area = gt_mask.sum(dim=(1, 2)).float()
            union = pred_area + gt_area - intersection

            iou = (intersection / (union + 1e-7)).mean()
            f1 = ((2 * intersection) / (pred_area + gt_area + 1e-7)).mean()

            total_iou += iou.item()
            total_f1 += f1.item()
            count += 1

    return total_iou / max(count, 1), total_f1 / max(count, 1)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    cfg = build_cfg(args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = Model(cfg)
    checkpoint = model.get_checkpoint(cfg.model.type)
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"SAM checkpoint not found: {checkpoint}. "
            "Download it first or pass --checkpoint-dir."
        )

    model.setup()
    LoRA_Sam(model.model, args.lora_rank)
    if args.resume_lora:
        load_lora_weights(model, args.resume_lora)
        print(f"Loaded LoRA weights: {args.resume_lora}")
    if args.grad_checkpoint:
        enable_image_encoder_checkpointing(model.model)
    model.to(device)

    params = trainable_parameters(model)
    print(f"Trainable parameters: {sum(p.numel() for p in params):,}")
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    if args.grad_checkpoint:
        print("Gradient checkpointing: enabled")
    if use_amp:
        print("AMP: enabled")

    train_loader, val_loader = load_camo_datasets(cfg, model.model.image_encoder.img_size)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    visual_samples = None
    if args.vis_interval > 0:
        visual_samples = prepare_visual_samples(args, model.model.image_encoder.img_size, device)
        print("Visualization samples: " + ", ".join(sample["name"] for sample in visual_samples))

    best_iou = -1.0
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        train_loss, global_step = train_one_epoch(
            model,
            train_loader,
            optimizer,
            cfg,
            device,
            epoch,
            args,
            scaler,
            use_amp,
            global_step,
            visual_samples,
        )
        val_iou, val_f1 = evaluate(model, val_loader, cfg, device, use_amp)
        print(
            f"Epoch {epoch:03d} done | Train Loss {train_loss:.4f} "
            f"| Val IoU {val_iou:.4f} | Val F1 {val_f1:.4f}"
        )

        torch.save(lora_state_dict(model), os.path.join(args.out_dir, "last_lora_only.pth"))

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(lora_state_dict(model), os.path.join(args.out_dir, "best_lora_only.pth"))


def parse_args():
    parser = argparse.ArgumentParser(description="Supervised LoRA finetuning on CAMO with SAM.")
    parser.add_argument("--train-dir", default="./data/CAMO-V.1.0-CVIU2019/Images/Train")
    parser.add_argument("--val-dir", default="./data/CAMO-V.1.0-CVIU2019/Images/Test")
    parser.add_argument("--gt-dir", default="./data/CAMO-V.1.0-CVIU2019/GT")
    parser.add_argument("--checkpoint-dir", default="./checkpoint")
    parser.add_argument("--out-dir", default="./output/camo_lora")
    parser.add_argument("--model-type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--focal-weight", type=float, default=20.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--iou-weight", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vis-interval", type=int, default=50)
    parser.add_argument("--vis-index", type=int, default=0)
    parser.add_argument(
        "--vis-names",
        default="camourflage_00061,camourflage_00114,camourflage_00473",
    )
    parser.add_argument("--resume-lora", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
