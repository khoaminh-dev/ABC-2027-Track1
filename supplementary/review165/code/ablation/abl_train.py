"""Train one ablation run (arm, seed) with the context/control recipe.

Recipe (training_steps/10, context/control arm): 30 epochs, 2048 windows/epoch,
batch 8, AdamW 3e-4 -> 3e-5 cosine with 2 warm-up epochs, wd 1e-4, clip 5, float32,
fixed D08 decoder for checkpoint selection (official order: F1, start median, FA/h).

Per run directory:
  history.csv            per-epoch D08 development metrics
  probs/eXX.npz          per-epoch validation probabilities (float16)
  best.pt / best_val_probabilities.npz (float32) / summary.json
  last.pt                resume state (model, optimizer, RNG, history)
"""
import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abl_common as C


class Windows(Dataset):
    """Original StreamWindowDataset sampler over the precomputed normalized cache."""

    def __init__(self, cache, manifest, gt, split, rep, context_kind, seed, samples_per_epoch=2048):
        self.cache, self.rep, self.context_kind = Path(cache), rep, context_kind
        self.rows = sorted([r for r in manifest["streams"] if r["split"] == split], key=lambda r: r["stream_id"])
        self.by_id = {r["stream_id"]: r for r in self.rows}
        self.split, self.seed, self.epoch = split, int(seed), 0
        self.samples_per_epoch = int(samples_per_epoch)
        self.mask = (C.context_mask(manifest["context_names"], context_kind) if context_kind else None)
        self.arrays = {}
        if split == "train":
            self.events = [e for e in gt if e["stream_id"] in self.by_id and not e["ignore"]]
            self.start_counts = np.asarray([int(r["frames"]) - C.CORE_FRAMES + 1 for r in self.rows])
            self.stream_probabilities = self.start_counts / self.start_counts.sum()
        else:
            self.grid = [(r["stream_id"], s, min(C.CORE_FRAMES, int(r["frames"]) - s))
                         for r in self.rows for s in range(0, int(r["frames"]), C.CORE_FRAMES)]

    def __len__(self):
        return self.samples_per_epoch if self.split == "train" else len(self.grid)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _maps(self, sid):
        if sid not in self.arrays:
            key = "xmag" if self.rep == "mag" else "xnorm"
            x = np.load(self.cache / f"{sid}_{key}.npy", mmap_mode="r")
            y = np.load(self.cache / f"{sid}_y.npy", mmap_mode="r")
            ctx = None
            if self.context_kind:
                ctx = np.load(self.cache / f"{sid}_ctx.npy") * self.mask[None, :]
                if self.context_kind == "shuffled":
                    ctx = ctx[C.shuffle_permutation(len(ctx), sid)]
                ctx = np.ascontiguousarray(ctx, dtype=np.float32)
            self.arrays[sid] = (x, y, ctx)
        return self.arrays[sid]

    def _window(self, sid, input_start, core_length, sampling):
        x_map, y_map, ctx_map = self._maps(sid)
        n = len(x_map)
        left, right = max(0, input_start), min(n, input_start + C.INPUT_FRAMES)
        offset = left - input_start
        bins = x_map.shape[-1]
        x = np.zeros((C.INPUT_FRAMES, 3, 2, bins), dtype=np.float32)
        y_full = np.full(C.INPUT_FRAMES, -1, dtype=np.int8)
        x[offset:offset + right - left] = x_map[left:right]
        y_full[offset:offset + right - left] = y_map[left:right]
        x = x.transpose(1, 2, 0, 3)                                     # (3, 2, T, bins)
        if self.rep == "iq4":                                           # (3, [eI, eQ, dI, dQ], T, 184)
            x = x.reshape(3, 2, C.INPUT_FRAMES, 2, 184).transpose(0, 1, 3, 2, 4).reshape(3, 4, C.INPUT_FRAMES, 184)
        sample = {"x": torch.from_numpy(np.ascontiguousarray(x)),
                  "y": torch.from_numpy(y_full[C.CONTEXT:C.CONTEXT + C.CORE_FRAMES].copy()).long(),
                  "stream_id": sid, "core_start": input_start + C.CONTEXT,
                  "core_length": int(core_length), "sampling": sampling}
        if ctx_map is not None:
            context = np.zeros((C.INPUT_FRAMES, ctx_map.shape[1]), np.float32)
            context[offset:offset + right - left] = ctx_map[left:right]
            sample["context"] = torch.from_numpy(context.T.copy())
        return sample

    def __getitem__(self, index):
        index = int(index)
        if self.split != "train":
            sid, start, core_length = self.grid[index]
            return self._window(sid, start - C.CONTEXT, core_length, "grid")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        if index % 2 == 0:
            event = self.events[int(rng.integers(len(self.events)))]
            row = self.by_id[event["stream_id"]]
            jitter = rng.uniform(-1.0, 1.0)
            center = int(round((0.5 * (event["t_start"] + event["t_end"]) + jitter) * C.RATE_HZ))
            core_start = int(np.clip(center - C.CORE_FRAMES // 2, 0, int(row["frames"]) - C.CORE_FRAMES))
            return self._window(row["stream_id"], core_start - C.CONTEXT, C.CORE_FRAMES, "event")
        for _ in range(100):
            row_index = int(rng.choice(len(self.rows), p=self.stream_probabilities))
            row = self.rows[row_index]
            start = int(rng.integers(self.start_counts[row_index])) - C.CONTEXT
            sample = self._window(row["stream_id"], start, C.CORE_FRAMES, "uniform")
            if torch.any(sample["y"] >= 0):
                return sample
        raise RuntimeError("no valid window")


@torch.inference_mode()
def predict_val(net, loader, rows, device):
    probs = {r["stream_id"]: np.full(int(r["frames"]), np.nan, np.float32) for r in rows}
    was_training = net.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    net.eval()
    try:
        for batch in loader:
            ctx = batch["context"].to(device, non_blocking=True) if "context" in batch else None
            logits = net(batch["x"].to(device, non_blocking=True), ctx)
            core = logits[:, C.CONTEXT:C.CONTEXT + C.CORE_FRAMES].float().sigmoid().cpu().numpy()
            for i, sid in enumerate(batch["stream_id"]):
                s, length = int(batch["core_start"][i]), int(batch["core_length"][i])
                probs[sid][s:s + length] = core[i, :length]
    finally:
        net.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    for sid, p in probs.items():
        if not np.isfinite(p).all():
            raise ValueError(f"incomplete val prediction {sid}")
    return probs


def metrics(report):
    m = report["by_theta"]["0.3"]
    return {"mean_event_f1": report["ranking_score"]["f1_mean"],
            **{f"f1@{t}": report["by_theta"][t]["f1"] for t in ["0.1", "0.3", "0.5", "0.7"]},
            "tp@0.3": m["tp"], "fp@0.3": m["fp"], "fn@0.3": m["fn"], "fa_per_hour@0.3": m["false_alarms_per_hour"],
            "start_median_abs@0.3": m["start_error_median_abs"], "start_mean_abs@0.3": m["start_error_mean_abs"],
            "end_median_abs@0.3": m["end_error_median_abs"], "end_mean_abs@0.3": m["end_error_mean_abs"]}


def capture_rng():
    s = np.random.get_state()
    return {"python": random.getstate(), "numpy": [s[0], s[1].tolist(), *s[2:]],
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    s = state["numpy"]
    np.random.set_state((s[0], np.asarray(s[1], dtype=np.uint32), *s[2:]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all([v.cpu() for v in state["torch_cuda"]])


def atomic_save(obj, path):
    tmp = Path(str(path) + ".pending")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=sorted(C.ARMS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data-root", type=Path, required=True, help="official package root (evaluator + events)")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=C.FIT_CONFIG["epochs"])
    p.add_argument("--samples-per-epoch", type=int, default=C.FIT_CONFIG["samples_per_epoch"])
    p.add_argument("--train-workers", type=int, default=2)
    p.add_argument("--val-workers", type=int, default=2)
    p.add_argument("--val-batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    spec = C.ARMS[a.arm]
    manifest = json.loads((a.cache / "manifest.json").read_text())
    ev = C.load_evaluator(a.data_root)
    gt = ev.load_ground_truth(a.data_root / "streams_events.csv", ignore_flagged=True)
    val_rows = sorted([r for r in manifest["streams"] if r["split"] == "val"], key=lambda r: r["stream_id"])
    durations = {r["stream_id"]: int(r["frames"]) / C.RATE_HZ for r in val_rows}
    val_gt = [g for g in gt if g["stream_id"] in durations]
    fit = {**C.FIT_CONFIG, "epochs": a.epochs, "samples_per_epoch": a.samples_per_epoch, "seed": a.seed, "arm": a.arm}
    model_cfg = C.model_config_for(a.arm, len(manifest["context_names"]))
    rid = C.run_id(a.arm, a.seed)
    out = a.out / rid
    (out / "probs").mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").is_file():
        print(f"{rid}: already complete"); return

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    net = C.AblationNet(model_cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=fit["learning_rate"], weight_decay=fit["weight_decay"])
    train_gt = [g for g in gt if g["stream_id"].startswith("train_")]
    train_ds = Windows(a.cache, manifest, train_gt, "train", spec["rep"], spec["context"], a.seed, fit["samples_per_epoch"])
    val_ds = Windows(a.cache, manifest, gt, "val", spec["rep"], spec["context"], a.seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=fit["batch_size"], shuffle=False, num_workers=a.train_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=a.val_batch, shuffle=False, num_workers=a.val_workers, pin_memory=pin)

    history, best, start_epoch = [], None, 1
    if (out / "last.pt").is_file():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if ck["fit"] != fit or ck["model_cfg"] != model_cfg:
            raise ValueError("last.pt was made with a different config")
        net.load_state_dict(ck["model_state"]); opt.load_state_dict(ck["optimizer_state"])
        history, best, start_epoch = ck["history"], ck["best"], ck["completed_epoch"] + 1
        restore_rng(ck["rng"])
        print(f"{rid}: resume after epoch {ck['completed_epoch']}", flush=True)
    else:
        (out / "config.json").write_text(json.dumps({"fit": fit, "model_cfg": model_cfg, "arm_spec": spec,
            "parameters": C.n_params(net), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if pin else None, "torch": torch.__version__,
            "val_batch": a.val_batch, "train_workers": a.train_workers, "val_workers": a.val_workers,
            "cache_manifest_common_sha256": manifest["abl_common_sha256"]}, indent=1))
    print(f"{rid}: {C.n_params(net):,} params | device {device}", flush=True)

    for epoch in range(start_epoch, fit["epochs"] + 1):
        t0 = time.perf_counter()
        train_ds.set_epoch(epoch - 1)
        net.train()
        lr = C.fit_learning_rate(epoch, fit)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum, valid = 0.0, 0
        for batch in train_loader:
            x, y = batch["x"].to(device, non_blocking=True), batch["y"].to(device, non_blocking=True)
            ctx = batch["context"].to(device, non_blocking=True) if "context" in batch else None
            opt.zero_grad(set_to_none=True)
            loss = C.masked_core_bce(net(x, ctx), y)
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), fit["gradient_clip_norm"], error_if_nonfinite=True)
            opt.step()
            n_valid = int((y >= 0).sum().item())
            loss_sum += float(loss.item()) * n_valid; valid += n_valid
        t_train = time.perf_counter() - t0
        probs = predict_val(net, val_loader, val_rows, device)
        t_val = time.perf_counter() - t0 - t_train
        preds = [{**e, "t_alarm": None} for sid in sorted(probs)
                 for e in C.decode_probabilities(probs[sid], sid, C.RATE_HZ, C.D08)]
        report = ev.evaluate(val_gt, preds, durations)
        np.savez_compressed(out / "probs" / f"e{epoch:02d}.npz", **{k: v.astype(np.float16) for k, v in probs.items()})
        improved = best is None or C.official_order(report) > tuple(best["order"])
        row = {"epoch": epoch, "train_loss": loss_sum / valid, "lr": lr, **metrics(report),
               "train_s": t_train, "val_s": t_val, "epoch_s": time.perf_counter() - t0, "new_best": improved}
        history.append(row)
        if improved:
            best = {"epoch": epoch, "order": list(C.official_order(report)), "metrics": metrics(report)}
            atomic_save({"model_state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                         "model_cfg": model_cfg, "fit": fit, "epoch": epoch, "report": report,
                         "context_names": manifest["context_names"], "train_rms": manifest["train_rms"]}, out / "best.pt")
            np.savez_compressed(out / "best_val_probabilities.npz", **probs)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        atomic_save({"model_state": net.state_dict(), "optimizer_state": opt.state_dict(), "rng": capture_rng(),
                     "history": history, "best": best, "completed_epoch": epoch, "fit": fit, "model_cfg": model_cfg},
                    out / "last.pt")
        print(f"{rid} | E{epoch:02d} | loss={row['train_loss']:.4f} | F1={row['mean_event_f1']:.4f} | "
              f"TP/FP={row['tp@0.3']}/{row['fp@0.3']} | best={best['metrics']['mean_event_f1']:.4f}@E{best['epoch']} | "
              f"train {t_train:.0f}s val {t_val:.0f}s" + (" *" if improved else ""), flush=True)

    summary = {"run_id": rid, "arm": a.arm, "seed": a.seed, "best": best, "epochs": fit["epochs"],
               "parameters": C.n_params(net), "final_epoch_metrics": history[-1]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "last.pt").unlink(missing_ok=True)       # keep disk small; best.pt + probs remain
    print(f"{rid}: DONE best {best['metrics']['mean_event_f1']:.4f} at epoch {best['epoch']}", flush=True)


if __name__ == "__main__":
    main()
