#!/usr/bin/env python
# coding: utf-8
"""
QCS Inference & Compression (>=70% on-disk reduction target)

What this file does
-------------------
1) FP32 evaluation [GPU if available, else CPU]
2) INT8 dynamic quantization for Linear layers (eval on CPU)
3) FP16 weights-for-storage (no CPU eval)
4) Weight-only INT8 pack (Conv + Linear) with per-channel scales, saved as a single
   compressed .npz. A loader rehydrates back to FP32 and we re-evaluate to verify accuracy.

Notes
-----
- INT8 dynamic quant (PyTorch/torchao) changes the model for CPU inference and we also save its state_dict.
- Weight-only INT8 pack is a STORAGE format (custom .npz) for >70% size reduction.
  It does NOT change your Python model code. To use it, call `load_int8npz_into_model(...)`
  which dequantizes back to float32 state_dict before loading.
- Expect small accuracy delta from weight-only INT8; usually acceptable. Evaluate to confirm.

Saved files (in ./resources)
----------------------------
- qcs_fp32_state.pth              (baseline)
- qcs_int8_state.pth              (dynamic-quant linears)
- qcs_fp16_state.pth              (half-precision weights-for-storage)
- qcs_int8pack_weights.npz        (custom packed INT8 weights + per-channel scales)
"""

import os
import sys
import time
import warnings
import platform
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import Dataset, DataLoader

# ==============================
# Optional: torchao (preferred) or fallback to torch.quantization
# ==============================
USE_TORCHAO = False
Int8DynamicActivation = None
try:
    from torchao.quantization import quantize_  # type: ignore
    try:
        from torchao.quantization.qconfigs import Int8DynamicActivation  # type: ignore[attr-defined]
    except Exception:
        try:
            from torchao.quantization.qconfig import Int8DynamicActivation  # type: ignore[attr-defined]
        except Exception:
            Int8DynamicActivation = None
    USE_TORCHAO = Int8DynamicActivation is not None
except Exception:
    quantize_ = None  # will fallback

# ==============================
# Config
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UNIFIED_BATCH_SIZE = 64  # consistent batch size for all evals

FERPLUS_LABELS = [
    "Neutral", "Happy", "Surprise", "Sad",
    "Anger", "Disgust", "Fear", "Contempt"
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

os.makedirs("resources", exist_ok=True)

# Reduce noisy warnings
warnings.filterwarnings("ignore", message="Importing from timm.models.layers", category=FutureWarning)
warnings.filterwarnings("ignore", message="Importing from timm.models.registry", category=FutureWarning)

# ==============================
# Safe checkpoint loading (PyTorch 2.6+)
# ==============================
from torch.serialization import add_safe_globals
try:
    import numpy as _np
    add_safe_globals([_np._core.multiarray._reconstruct])  # modern NumPy
except Exception:
    try:
        from numpy.core import multiarray as _ma  # legacy
        add_safe_globals([_ma._reconstruct])
    except Exception:
        pass

class RecorderMeter_matrix:
    def __init__(self, *args, **kwargs): ...
class RecorderMeter_loss:
    def __init__(self, *args, **kwargs): ...
add_safe_globals([RecorderMeter_matrix, RecorderMeter_loss])

# ==============================
# Model loader
# ==============================
def load_qcs_model(ckpt_path: str, dataset: str = "ferplus", device: torch.device = device) -> nn.Module:
    sys.path.append("./QCS-main")

    if dataset == "ferplus":
        from models.QCS_8cls_ferplus import pyramid_trans_expr
        num_classes = 8
    elif dataset == "rafdb":
        from models.QCS_7cls_rafdb import pyramid_trans_expr
        num_classes = 7
    elif dataset == "affectnet7":
        from models.QCS_7cls_affectnet import pyramid_trans_expr
        num_classes = 7
    elif dataset == "affectnet8":
        from models.QCS_8cls_affectnet import pyramid_trans_expr
        num_classes = 8
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    model = pyramid_trans_expr(img_size=224, num_classes=num_classes)
    model = torch.nn.DataParallel(model).to(device)

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(ckpt_path)

    try:
        raw = torch.load(ckpt_path, map_location="cpu")  # PyTorch 2.6+ defaults to weights_only=True
    except Exception as e:
        print("[safe-load fallback]", e)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(raw, dict):
        for key in ("state_dict", "model", "net", "module"):
            if key in raw and isinstance(raw[key], dict):
                sd = raw[key]
                break
        else:
            sd = {k: v for k, v in raw.items() if isinstance(v, torch.Tensor)}
    else:
        sd = raw

    cur_keys = list(model.state_dict().keys())
    has_module_in_model = any(k.startswith("module.") for k in cur_keys)
    has_module_in_ckpt = any(k.startswith("module.") for k in sd.keys())
    if has_module_in_ckpt and not has_module_in_model:
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    elif not has_module_in_ckpt and has_module_in_model:
        sd = {f"module.{k}": v for k, v in sd.items()}

    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("Model loaded | Missing:", len(missing), "Unexpected:", len(unexpected))
    model.eval()
    return model

# ==============================
# Dataset + Batched Evaluation
# ==============================
class FERPlusDataset(Dataset):
    def __init__(self, txt_file: str, img_root: str, transform=None):
        t0 = time.time()
        with open(txt_file, "r") as f:
            self.samples = [line.strip().split() for line in f if line.strip()]
        self.img_root = img_root
        self.transform = transform
        print(f"Loaded dataset list: {len(self.samples)} samples ({time.time()-t0:.2f}s)")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        fname, label_str = self.samples[idx]
        img_path = os.path.join(self.img_root, fname)
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(label_str)

def evaluate_batched(
    txt_file: str,
    img_root: str,
    model: nn.Module,
    labels,
    device: torch.device,
    tag: str = "Model",
    batch_size: int = UNIFIED_BATCH_SIZE,
    num_workers: Optional[int] = None,
    save_confusion: bool = True,
) -> float:
    print(f"\nStarting evaluation [{tag}] ...")
    if num_workers is None:
        num_workers = 0 if platform.system() == "Windows" else 4

    dataset = FERPlusDataset(txt_file, img_root, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if device.type == "cpu" and isinstance(model, torch.nn.DataParallel):
        model = model.module
    model = model.to(device).eval()

    all_preds, all_trues = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, (imgs, labels_true) in enumerate(loader, 1):
            imgs = imgs.to(device, non_blocking=True)
            try:
                logits = model(imgs, None, None, None)
            except TypeError:
                logits = model(imgs)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_trues.extend(labels_true.tolist())
            if i % 10 == 0 or i == len(loader):
                print(f"   Processed batch {i}/{len(loader)}")

    acc = accuracy_score(all_trues, all_preds)
    print(f"Accuracy [{tag}]: {acc*100:.2f}% (Inference {time.time()-t0:.2f}s)")

    if save_confusion:
        cm = confusion_matrix(all_trues, all_preds, labels=list(range(len(labels))))
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted"); plt.ylabel("True")
        plt.title(f"Confusion Matrix ({tag})")
        save_path = os.path.join("resources", f"cm_{tag}.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Confusion matrix saved to {save_path}")

    return acc

# ==============================
# Profiling
# ==============================
def profile_model(model: nn.Module, device: torch.device = device) -> None:
    num_params = sum(p.numel() for p in model.parameters())
    model_size_mb = (num_params * 4) / (1024**2)
    print(f"Params: {num_params/1e6:.2f}M | Size (FP32 est.): {model_size_mb:.2f} MB")

    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(50):
            _ = model(dummy_input, None, None, None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_ms = (time.time() - start) / 50 * 1000.0
    print(f"Latency: {avg_ms:.2f} ms")

# ==============================
# Save helpers
# ==============================
def _unwrap_to_cpu(model: nn.Module) -> nn.Module:
    core = model.module if isinstance(model, torch.nn.DataParallel) else model
    return core.to(torch.device("cpu")).eval()

def _save_state_dict_get_size_mb(model: nn.Module, path: str) -> float:
    torch.save(model.state_dict(), path)
    return os.path.getsize(path) / (1024**2)

def _save_state_dict_half_from_fp32_model(model: nn.Module, path: str) -> float:
    """
    Cast floating tensors in state_dict to FP16 and save, without mutating the model.
    For storage ONLY (CPU inference in FP16 is unsupported for convs).
    """
    sd = model.state_dict()
    sd_half = {}
    for k, v in sd.items():
        if torch.is_floating_point(v):
            sd_half[k] = v.half()
        else:
            sd_half[k] = v
    torch.save(sd_half, path)
    return os.path.getsize(path) / (1024**2)

# ==============================
# Weight-only INT8 pack (Conv + Linear) with per-channel scales
# ==============================
def _per_channel_int8_pack(t: torch.Tensor, axis: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantize weight tensor t per output channel (axis) to int8.
    Returns (int8_weights[n,...], scales[n]) where:
      t_approx[c, ...] ≈ int8_weights[c,...].astype(float32) * scales[c]
    """
    assert t.dtype in (torch.float32, torch.float16, torch.bfloat16)
    x = t.detach().cpu().float()
    # reshape to (C, -1)
    x_flat = x.transpose(0, axis).contiguous().view(x.shape[axis], -1)
    max_abs = x_flat.abs().amax(dim=1) + 1e-12
    scales = (max_abs / 127.0).numpy().astype(np.float16)  # store as float16
    # quantize
    q = torch.round((x_flat / torch.from_numpy(scales).float().unsqueeze(1))).clamp_(-127, 127).to(torch.int8)
    q = q.view_as(x.transpose(0, axis)).transpose(0, axis).contiguous()
    return q.numpy(), scales

def save_int8npz_from_state_dict(sd: Dict[str, torch.Tensor], npz_path: str) -> float:
    """
    Create a compressed .npz file with:
      - For weight tensors of Conv/Linear-like shapes (ndim >= 2): per-channel int8 + float16 scales
      - For biases/BN/running stats and others: stored as float16 for size
    """
    arrays: Dict[str, Any] = {}
    meta: Dict[str, Any] = {}
    for k, v in sd.items():
        if torch.is_floating_point(v) and v.ndim >= 2:
            # heuristic: quantize "weights" (Conv/Linear)—per-channel on axis 0
            q, s = _per_channel_int8_pack(v, axis=0)
            arrays[f"{k}__int8"] = q
            arrays[f"{k}__scale"] = s
            meta[k] = ("int8_per_channel", v.shape)
        elif torch.is_floating_point(v):
            arrays[k] = v.detach().cpu().numpy().astype(np.float16)
            meta[k] = ("float16", v.shape)
        else:
            arrays[k] = v.detach().cpu().numpy()
            meta[k] = ("raw", v.shape)
    # store meta as bytes (np.savez_compressed cannot handle nested dicts nicely)
    meta_bytes = np.frombuffer(repr(meta).encode("utf-8"), dtype=np.uint8)
    arrays["_meta"] = meta_bytes
    np.savez_compressed(npz_path, **arrays)
    return os.path.getsize(npz_path) / (1024**2)

def load_int8npz_into_state_dict(npz_path: str) -> Dict[str, torch.Tensor]:
    """
    Load the custom .npz and dequantize back to float32 tensors to rebuild a PyTorch state_dict.
    """
    data = np.load(npz_path, allow_pickle=False)
    meta = eval(bytes(data["_meta"].astype(np.uint8).tobytes()).decode("utf-8"))  # safe enough for our own files
    sd: Dict[str, torch.Tensor] = {}
    for k, (kind, shape) in meta.items():
        if kind == "int8_per_channel":
            q = data[f"{k}__int8"].astype(np.int8)
            s = data[f"{k}__scale"].astype(np.float16).astype(np.float32)  # dequant scales to fp32
            # dequantize: per-channel on axis 0
            q_t = torch.from_numpy(q).contiguous().view(shape)
            s_t = torch.from_numpy(s).float().view(shape[0], *([1] * (len(shape) - 1)))
            w = (q_t.float() * s_t).contiguous()
            sd[k] = w
        elif kind == "float16":
            sd[k] = torch.from_numpy(data[k].astype(np.float16)).float()
        else:  # raw
            arr = data[k]
            # attempt to map back to correct dtype
            if arr.dtype.kind in ("i", "u"):
                sd[k] = torch.from_numpy(arr)
            else:
                sd[k] = torch.from_numpy(arr)
    return sd

def load_int8npz_into_model(model: nn.Module, npz_path: str) -> nn.Module:
    """Dequantize packed .npz into fp32 state_dict and load into model."""
    sd = load_int8npz_into_state_dict(npz_path)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"Loaded with missing={len(missing)} unexpected={len(unexpected)}")
    return model

# ==============================
# Quantization + compression and comparison
# ==============================
def compress_and_compare(
    model: nn.Module,
    txt_file: str,
    img_root: str,
    labels,
    fp32_acc_cached: Optional[float] = None,
    save_dir: str = "resources",
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    cpu = torch.device("cpu")
    core = _unwrap_to_cpu(model)

    # FP32 baseline (accuracy + size)
    if fp32_acc_cached is None:
        acc_fp32 = evaluate_batched(txt_file, img_root, core, labels, cpu, tag="FP32-CPU")
    else:
        acc_fp32 = fp32_acc_cached
        print(f"\nUsing cached FP32 accuracy: {acc_fp32*100:.2f}%")
    size_fp32 = _save_state_dict_get_size_mb(core, os.path.join(save_dir, "qcs_fp32_state.pth"))
    print(f"Saved FP32 state_dict: {size_fp32:.2f} MB")

    # FP16 weights-for-storage (no CPU eval)
    print("Saving FP16 compressed weights (storage only; no CPU inference)...")
    size_fp16 = _save_state_dict_half_from_fp32_model(core, os.path.join(save_dir, "qcs_fp16_state.pth"))
    print(f"Saved FP16 state_dict: {size_fp16:.2f} MB")

    # INT8 dynamic quant for Linear layers (evaluate on CPU)
    print("Creating INT8 quantized model (Linear layers) ...")
    if USE_TORCHAO:
        int8_core = quantize_(core, Int8DynamicActivation())  # type: ignore
    else:
        # Fallback: deprecated in future, but available today
        from torch.quantization import quantize_dynamic
        int8_core = quantize_dynamic(core, {nn.Linear}, dtype=torch.qint8)
    acc_int8 = evaluate_batched(txt_file, img_root, int8_core, labels, cpu, tag="INT8-CPU")
    size_int8 = _save_state_dict_get_size_mb(int8_core, os.path.join(save_dir, "qcs_int8_state.pth"))
    print(f"Saved INT8 state_dict: {size_int8:.2f} MB")

    # Weight-only INT8 PACK for Conv + Linear (storage format) + accuracy check via reload
    print("Packing Conv + Linear weights to per-channel INT8 .npz (storage) ...")
    int8npz_path = os.path.join(save_dir, "qcs_int8pack_weights.npz")
    size_int8npz = save_int8npz_from_state_dict(core.state_dict(), int8npz_path)
    print(f"Saved INT8-packed .npz: {size_int8npz:.2f} MB")

    # Verify accuracy by loading packed weights back (dequantizing) and evaluating
    print("Verifying INT8-packed weights by reloading into a fresh model ...")
    fresh = _unwrap_to_cpu(model)  # fresh instance on CPU
    fresh.load_state_dict(core.state_dict(), strict=False)  # make sure arch matches
    fresh = load_int8npz_into_model(fresh, int8npz_path)
    acc_int8npz = evaluate_batched(txt_file, img_root, fresh, labels, cpu, tag="INT8PACK-CPU", save_confusion=False)

    print("\n=== Model Comparison (CPU) ===")
    print(f"FP32     | Acc: {acc_fp32*100:.2f}% | Size: {size_fp32:.2f} MB")
    print(f"FP16     | Acc: N/A (CPU unsupported) | Size: {size_fp16:.2f} MB  | Reduction: {(1 - size_fp16/size_fp32)*100:.1f}%")
    print(f"INT8 Lin | Acc: {acc_int8*100:.2f}% | Size: {size_int8:.2f} MB  | Reduction: {(1 - size_int8/size_fp32)*100:.1f}%")
    print(f"INT8Pack | Acc: {acc_int8npz*100:.2f}% | Size: {size_int8npz:.2f} MB | Reduction: {(1 - size_int8npz/size_fp32)*100:.1f}%")

# ==============================
# Main
# ==============================
if __name__ == "__main__":
    ckpt = "./QCS-main/checkpoints/ferplus/qcs_ferplus_best.pth"
    txt_file = "./datas/FERPlus/ferplus_test.txt"
    img_root = "./datas/FERPlus/img"

    model = load_qcs_model(ckpt, dataset="ferplus", device=device)

    # FP32 eval on best device (GPU if available), cached for later
    acc_qcs = evaluate_batched(
        txt_file, img_root, model, FERPLUS_LABELS, device,
        tag="QCS", batch_size=UNIFIED_BATCH_SIZE, save_confusion=True
    )

    # quick profile
    profile_model(model, device)

    # Compression + save files (and verification)
    compress_and_compare(
        model, txt_file, img_root, FERPLUS_LABELS,
        fp32_acc_cached=acc_qcs,
        save_dir="resources",
    )
