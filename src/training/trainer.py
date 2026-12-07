"""Epochen-basiertes Training + Evaluation (Foreground-IoU, Dice) mit Zeitmessung und W&B-Logging."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import wandb

from src import paths
from src.config import dataset_tag, load_defaults, resolve_paths
from src.data.crops import format_crop_stats
from src.data.dataset import get_dataloaders
from src.evaluation.metrics import evaluate
from src.models.model import build_model
from src.training.components import BCEDiceLoss, make_scheduler
from src.utils import Timer, seed_everything


def _group_and_tags(cfg: dict) -> tuple[str, list[str]]:
    """W&B-Gruppe/Tags. Resize-Modus (s01, v1.0) bleibt unverändert; Crop-Modi bekommen die Input-Größe dazu."""
    n = cfg["train_size"]
    input_mode = cfg.get("input_mode", "resize")
    if input_mode in ("crop", "crop_reflect"):
        prefix = "reflect" if input_mode == "crop_reflect" else "crop"
        group = f"{prefix}{cfg['img_size']}_train_size_{n}"
        tags = [f"n{n}", cfg["model"], input_mode, f"{cfg['img_size']}px"]
    else:
        group, tags = f"train_size_{n}", [f"n{n}", cfg["model"]]
    if cfg.get("experiment"):
        tags.append(cfg["experiment"])
    return group, tags


def run(overrides: dict | None = None) -> dict:
    t_run0 = time.perf_counter()
    paths.configure_wandb_dir()
    overrides = overrides or {}
    cfg = resolve_paths({**load_defaults(overrides.get("experiment"), overrides.get("backbone")), **overrides})
    group, tags = _group_and_tags(cfg)
    wb = wandb.init(project=cfg["wandb_project"], entity=cfg.get("wandb_entity"), mode=cfg["wandb_mode"],
                    config=cfg, group=group, tags=tags)
    wcfg = dict(wandb.config)  # Sweep-Werte haben Vorrang
    cfg = resolve_paths({**load_defaults(wcfg.get("experiment"), wcfg.get("backbone")), **wcfg})
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg["out_dir"]) / f"{dataset_tag(cfg['datasets'])}_n{cfg['train_size']}_{wb.id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with Timer(device) as t_data:
        loaders, info = get_dataloaders(cfg)
    with open(run_dir / "split.json", "w") as f:
        json.dump(info, f, indent=2)
    with Timer(device) as t_model:
        model = build_model(cfg).to(device)
    n_train_p = sum(p.numel() for p in model.trainable_parameters())
    n_total_p = sum(p.numel() for p in model.parameters())
    wandb.config.update({"trainable_params": n_train_p, "total_params": n_total_p, "n_images": info["n"],
                         "val_files": info["val_files"], "test_files": info["test_files"],
                         "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
                        allow_val_change=True)
    setup_log = {"time/setup_data_s": t_data.elapsed, "time/setup_model_s": t_model.elapsed}
    if "crop_stats" in info:  # nur Crop-Modi: Crop-Kennzahlen pro Split (n_new_empty_crops sollte 0 sein)
        wandb.config.update({"crop_stats": info["crop_stats"]}, allow_val_change=True)
        for split, st in info["crop_stats"].items():
            setup_log.update({f"crop/{split}/{k}": v for k, v in st.items()
                              if isinstance(v, (int, float, bool))})
            print(f"[crop] {split}: {format_crop_stats(st)}")
    if "size_selection" in info:  # nur crop_reflect: Auswahl-/Padding-Details für spätere Vergleiche
        wandb.config.update({"size_selection": info["size_selection"],
                             "size_stats": info["size_stats"]}, allow_val_change=True)
        for split, st in info["size_stats"].items():
            setup_log.update({f"size/{split}/{k}": int(v) if isinstance(v, bool) else v
                              for k, v in st.items() if isinstance(v, (int, float, bool))})
            if st.get("n"):
                print(f"[size] {split}: n={st['n']} groß={st['n_large']} klein={st['n_small']} "
                      f"gepaddet={st['n_padded']} (h={st['n_padded_h']}, w={st['n_padded_w']}) "
                      f"orig_h={st['orig_h_min']}/{st['orig_h_median']:g}/{st['orig_h_max']} "
                      f"orig_w={st['orig_w_min']}/{st['orig_w_median']:g}/{st['orig_w_max']}")
        if info.get("size_meta"):
            columns = ["split", "image", "orig_h", "orig_w", "is_large", "padded", "pad_h", "pad_w",
                       "crop_y", "crop_x", "crop_size", "crop_fg_frac", "crop_fallback"]
            setup_log["data/image_sizes"] = wandb.Table(
                columns=columns, data=[[r.get(c) for c in columns] for r in info["size_meta"]]
            )
    wandb.log(setup_log, step=0)
    print(f"[run] n_train={info['n']['train']} val={info['n']['val']} test={info['n']['test']} "
          f"| trainable {n_train_p/1e6:.2f}M / total {n_total_p/1e6:.1f}M")

    criterion = BCEDiceLoss(cfg["dice_weight"])
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(loaders["train"])
    total_steps = steps_per_epoch * cfg["epochs"]
    sched = make_scheduler(opt, total_steps, int(cfg["warmup_frac"] * total_steps))
    use_amp = bool(cfg["amp"]) and device.type == "cuda"

    best = dict(iou=-1.0, epoch=0)
    best_path = run_dir / "best_head.pt"
    train_time_total = 0.0
    bad_epochs = 0
    epoch = 0
    test = None
    status = "completed"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            loss_sum = torch.zeros((), device=device)
            seen, wait = 0, 0.0
            with Timer(device) as t_ep:
                t_prev = time.perf_counter()
                for b in loaders["train"]:
                    wait += time.perf_counter() - t_prev  # Zeit, die auf den DataLoader gewartet wurde
                    x = b["image"].to(device, non_blocking=True)
                    y = b["mask"].to(device, non_blocking=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        logits = model(x)
                    loss = criterion(logits.float(), y)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if cfg["grad_clip"] > 0:
                        nn.utils.clip_grad_norm_(model.trainable_parameters(), cfg["grad_clip"])
                    opt.step()
                    sched.step()
                    loss_sum += loss.detach() * x.size(0)
                    seen += x.size(0)
                    t_prev = time.perf_counter()
            train_time_total += t_ep.elapsed

            val = evaluate(model, loaders["val"], device, criterion, cfg["threshold"], use_amp)
            improved = val["iou"] > best["iou"]
            if improved:
                best = dict(iou=val["iou"], dice=val["dice"], epoch=epoch)
                torch.save(model.trainable_state_dict(), best_path)
                bad_epochs = 0
            else:
                bad_epochs += 1
            wandb.log({
                "epoch": epoch, "lr": sched.get_last_lr()[0],
                "train/loss": (loss_sum / seen).item(),
                "val/loss": val["loss"], "val/iou": val["iou"], "val/dice": val["dice"],
                "val/iou_img": val["iou_img"], "val/dice_img": val["dice_img"],
                "val/best_iou": best["iou"],  # monoton -> geeignete Sweep-Metrik
                "time/train_epoch_s": t_ep.elapsed, "time/train_dataload_wait_s": wait,
                "time/val_s": val["time_s"], "time/train_total_s": train_time_total,
            }, step=epoch)
            if cfg["patience"] > 0 and bad_epochs >= cfg["patience"]:
                print(f"[run] Early Stopping nach Epoche {epoch} (bester: {best['epoch']})")
                break

        # --- Test mit bestem Checkpoint (Auswahl nur über Val!) ---
        model.head.load_state_dict(torch.load(best_path, map_location=device))
        test = evaluate(model, loaders["test"], device, criterion, cfg["threshold"], use_amp)
    except BaseException:
        status = "interrupted"
        raise
    finally:
        # Test auch nach einem Abbruch mit dem besten Checkpoint nachholen.
        if test is None and best["epoch"] > 0 and best_path.exists():
            try:
                model.head.load_state_dict(torch.load(best_path, map_location=device))
                test = evaluate(model, loaders["test"], device, criterion, cfg["threshold"], use_amp)
            except Exception as e:
                print(f"[run] Test-Evaluation nach Abbruch fehlgeschlagen: {e}")
        peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        total_time = time.perf_counter() - t_run0
        summary = {
            "best_epoch": best["epoch"], "best_val_iou": best["iou"], "epochs_run": epoch,
            "time/train_total_s": train_time_total,
            "time/train_mean_epoch_s": train_time_total / max(epoch, 1),
            "time/run_total_s": total_time, "gpu_peak_mem_gb": peak_mem,
            "status": status,
        }
        if test is not None:
            summary.update({
                "test/iou": test["iou"], "test/dice": test["dice"], "test/iou_img": test["iou_img"],
                "test/dice_img": test["dice_img"], "test/loss": test["loss"],
                "time/test_s": test["time_s"], "time/test_ms_per_image": test["ms_per_image"],
            })
        try:
            if wandb.run is not None:
                for k, v in summary.items():
                    wandb.run.summary[k] = v
        except Exception:
            pass
        with open(run_dir / "results.json", "w") as f:
            json.dump({"config": cfg, "split": info, "best": best, "val_at_best": best,
                       "test": test, "summary": summary}, f, indent=2, default=str)
        if test is not None:
            print(f"[run] val IoU {best['iou']:.4f} (Ep {best['epoch']}) | test IoU {test['iou']:.4f} "
                  f"Dice {test['dice']:.4f} | train {train_time_total:.1f}s test {test['time_s']:.2f}s")
        else:
            print(f"[run] {status}: val IoU {best['iou']:.4f} (Ep {best['epoch']}) nach {epoch} Epochen")
        try:
            wandb.finish()
        except Exception:
            pass
    return summary
