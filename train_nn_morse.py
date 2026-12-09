#!/usr/bin/env python3
"""
Trains WindowConvMorse jointly on clean character windows (x -> 38 classes)
and per-tick keying/gap windows (x_key -> 3 classes).
"""
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

NUM_CLASSES = 38
KEY_CLASSES = 3
WIN_TICKS = 96
FEAT_DIM = 8


def select_device():
    if torch.cuda.is_available():
        print(f"[TRAIN] Using GPU (CUDA/ROCm): {torch.cuda.get_device_name(0)}", flush=True)
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        print(f"[TRAIN] Using GPU (Intel XPU): {torch.xpu.get_device_name(0)}", flush=True)
        return torch.device("cpu")
    print("[TRAIN] Using 4-thread CPU (Decoupled Char + Keying Dataset)", flush=True)
    return torch.device("cpu")


def load_c_dataset(path="nn_train_data.bin"):
    with open(path, "rb") as f:
        n_samples, win_ticks, feat_dim = struct.unpack("<III", f.read(12))
        rec_dtype = np.dtype([("y", "<i4"), ("key_state", "<i4"),
                              ("x", "<f4", (win_ticks, feat_dim)),
                              ("x_key", "<f4", (win_ticks, feat_dim))])
        data = np.frombuffer(f.read(n_samples * rec_dtype.itemsize), dtype=rec_dtype)
    x = np.ascontiguousarray(data["x"], dtype=np.float32)
    xk = np.ascontiguousarray(data["x_key"], dtype=np.float32)
    y = np.ascontiguousarray(data["y"], dtype=np.int64)
    k = np.ascontiguousarray(data["key_state"], dtype=np.int64)
    print(f"[TRAIN] Loaded {len(y)} dual windows ({win_ticks}x{feat_dim}) from {path}", flush=True)
    return x, xk, y, k


class WindowConvMorse(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(FEAT_DIM, 24, kernel_size=5, stride=2, padding=2)
        self.c2 = nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2)
        self.fc = nn.Linear(32 * 24, NUM_CLASSES)
        self.key_fc = nn.Linear(24, KEY_CLASSES)

    def forward_char(self, x):
        h1 = F.relu(self.c1(x.transpose(1, 2)))
        h2 = F.relu(self.c2(h1))
        return self.fc(h2.reshape(h2.size(0), -1))

    def forward_key(self, xk):
        h1 = F.relu(self.c1(xk.transpose(1, 2)))
        return self.key_fc(h1[:, :, -1])


def export_c_header(model, path="nn_weights.h"):
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    def fmt_arr(name, arr):
        dims = "".join(f"[{d}]" for d in arr.shape)
        flat = ", ".join(f"{val:.6f}f" for val in arr.reshape(-1))
        return f"static const float {name}{dims} = {{{flat}}};\n"

    with open(path, "w") as f:
        f.write("#ifndef NN_WEIGHTS_H\n#define NN_WEIGHTS_H\n\n")
        f.write("static const int NN_HAS_WEIGHTS = 1;\n")
        f.write(fmt_arr("W_C1", np.transpose(sd["c1.weight"], (0, 2, 1))))
        f.write(fmt_arr("B_C1", sd["c1.bias"]))
        f.write(fmt_arr("W_C2", np.transpose(sd["c2.weight"], (0, 2, 1))))
        f.write(fmt_arr("B_C2", sd["c2.bias"]))
        f.write(fmt_arr("W_OUT", sd["fc.weight"]))
        f.write(fmt_arr("B_OUT", sd["fc.bias"]))
        f.write(fmt_arr("W_KEY", sd["key_fc.weight"]))
        f.write(fmt_arr("B_KEY", sd["key_fc.bias"]))
        f.write("\n#endif\n")
    print(f"[TRAIN] Exported trained weights (char + key heads) to {path}", flush=True)


def train(epochs=22, batch_size=128):
    if not os.path.exists("nn_train_data.bin"):
        raise FileNotFoundError("nn_train_data.bin not found; run ./gen_nn_data first.")

    device = select_device()
    x_np, xk_np, y_np, k_np = load_c_dataset("nn_train_data.bin")
    perm_all = np.random.RandomState(42).permutation(len(y_np))
    n_val = max(1500, len(y_np) // 10)
    x_val, xk_val, y_val, k_val = x_np[perm_all[:n_val]], xk_np[perm_all[:n_val]], y_np[perm_all[:n_val]], k_np[perm_all[:n_val]]
    x_tr, xk_tr, y_tr, k_tr = x_np[perm_all[n_val:]], xk_np[perm_all[n_val:]], y_np[perm_all[n_val:]], k_np[perm_all[n_val:]]
    n_train = len(y_tr)

    model = WindowConvMorse().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    total_steps = epochs * (n_train // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-4)
    ce_char = nn.CrossEntropyLoss(label_smoothing=0.05)
    ce_key = nn.CrossEntropyLoss(label_smoothing=0.03)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        perm = np.random.permutation(n_train)
        x_shuf, xk_shuf, y_shuf, k_shuf = x_tr[perm], xk_tr[perm], y_tr[perm], k_tr[perm]
        ep_loss, n_batches = 0.0, 0

        for start in range(0, n_train - batch_size + 1, batch_size):
            xb = torch.from_numpy(x_shuf[start:start + batch_size]).to(device)
            xkb = torch.from_numpy(xk_shuf[start:start + batch_size]).to(device)
            yb = torch.from_numpy(y_shuf[start:start + batch_size]).to(device)
            kb = torch.from_numpy(k_shuf[start:start + batch_size]).to(device)
            xb = xb + torch.randn_like(xb) * 0.015
            xkb = xkb + torch.randn_like(xkb) * 0.015

            loss = ce_char(model.forward_char(xb), yb) + 0.45 * ce_key(model.forward_key(xkb), kb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

            ep_loss += loss.item()
            n_batches += 1

        with torch.no_grad():
            vx = torch.from_numpy(x_val).to(device)
            vxk = torch.from_numpy(xk_val).to(device)
            vy = torch.from_numpy(y_val).to(device)
            vk = torch.from_numpy(k_val).to(device)
            char_acc = (model.forward_char(vx).argmax(dim=1) == vy).float().mean().item() * 100.0
            key_acc = (model.forward_key(vxk).argmax(dim=1) == vk).float().mean().item() * 100.0

        print(f"Epoch {ep:2d}/{epochs} | loss = {ep_loss / max(1, n_batches):.4f} | char_acc = {char_acc:.2f}% | key_acc = {key_acc:.2f}% | elapsed = {time.time() - t0:.1f}s", flush=True)

    export_c_header(model)


if __name__ == "__main__":
    train()
