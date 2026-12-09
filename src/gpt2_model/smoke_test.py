import os
import sys
import tempfile
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from architecture import GPT2
from completion_loss_evaluator import get_most_likely_row
from config import GPTConfig
from data_loader import DataLoader
from lr_decay import get_lr


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    device = get_device()
    print(f"Running smoke test on device: {device}")

    cfg = GPTConfig(vocab_size=50304)
    model = GPT2(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Initialized GPT2(vocab_size={cfg.vocab_size}) with {param_count:,} parameters")

    # Verify DataLoader using temporary synthetic shards
    with tempfile.TemporaryDirectory() as tmpdir:
        cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            shard_dir = os.path.join(tmpdir, "edu_fineweb10B")
            os.makedirs(shard_dir, exist_ok=True)
            tokens = np.random.randint(0, cfg.vocab_size, size=(512,), dtype=np.uint16)
            np.save(os.path.join(shard_dir, "edufineweb_train_000001.npy"), tokens)
            np.save(os.path.join(shard_dir, "edufineweb_val_000000.npy"), tokens)

            train_loader = DataLoader(B=2, T=32, process_rank=0, num_processes=1, split="train", master_process=True)
            val_loader = DataLoader(B=2, T=32, process_rank=0, num_processes=1, split="val", master_process=True)
            x, y = train_loader.next_batch()
            vx, vy = val_loader.next_batch()
        finally:
            os.chdir(cwd)

    x, y = x.to(device), y.to(device)
    vx, vy = vx.to(device), vy.to(device)

    optimizer = model.configure_optimizers(
        weight_decay=0.1,
        learning_rate=6e-4,
        device_type="cuda" if device == "cuda" else "cpu",
        master_process=True,
    )

    model.train()
    optimizer.zero_grad()
    _, loss = model(x, y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(0)
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    optimizer.step()

    model.eval()
    with torch.no_grad():
        _, val_loss = model(vx, vy)
        cand_tokens = torch.randint(0, cfg.vocab_size, (4, 16), device=device)
        cand_mask = torch.zeros((4, 16), dtype=torch.long, device=device)
        cand_mask[:, 8:] = 1
        cand_logits, _ = model(cand_tokens)
        pred_idx = get_most_likely_row(cand_tokens, cand_mask, cand_logits)

    print(
        f"Smoke test passed! train_loss={loss.item():.4f}, "
        f"val_loss={val_loss.item():.4f}, grad_norm={norm:.4f}, "
        f"lr={lr:.6e}, hellaswag_pred={pred_idx}"
    )


if __name__ == "__main__":
    main()
