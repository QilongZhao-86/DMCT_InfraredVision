import os
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.cuda.amp as amp
import torch.nn.functional as F

from zoedepth.trainers.loss import SILogLoss, GradL1Loss, get_disparity_smooth_loss
from zoedepth.utils.misc import compute_metrics


class NIRTrainer:
    def __init__(self, config, model, train_loader, val_loader=None, device=None):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)

        self.silog_loss = SILogLoss()
        self.grad_loss = GradL1Loss()
        self.scaler = amp.GradScaler(enabled=self.config.use_amp)

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        self.save_dir = self.config.save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.best_abs_rel = float("inf")
        self.global_step = 0

    def _build_optimizer(self):
        lr = self.config.lr
        wd = self.config.weight_decay

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)

    def _build_scheduler(self):
        if getattr(self.config, "scheduler", "cosine") == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.epochs,
                eta_min=getattr(self.config, "min_lr", 1e-6),
            )
        return None

    def save_checkpoint(self, name, epoch, metrics=None):
        ckpt = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_abs_rel": self.best_abs_rel,
            "config": dict(self.config),
        }
        if self.scheduler is not None:
            ckpt["scheduler"] = self.scheduler.state_dict()
        if metrics is not None:
            ckpt["metrics"] = metrics

        save_path = os.path.join(self.save_dir, name)
        torch.save(ckpt, save_path)
        print(f"[Checkpoint] Saved to: {save_path}")

    def train_on_batch(self, batch):
        self.model.train()

        images = batch["image"].to(self.device, non_blocking=True)
        depths_gt = batch["depth"].to(self.device, non_blocking=True)
        mask = batch["mask"].to(self.device, non_blocking=True).bool()

        self.optimizer.zero_grad(set_to_none=True)

        losses = {}
        with amp.autocast(enabled=self.config.use_amp):
            output = self.model(images)
            pred_depths = output["metric_depth"]

            total_loss = 0.0
            pred_depths_intp = None

            if self.config.w_si > 0:
                l_si, pred_depths_intp = self.silog_loss(
                    pred_depths,
                    depths_gt,
                    mask=mask,
                    interpolate=True,
                    return_interpolated=True,
                    bexlude_top20=True,
                )
                total_loss = total_loss + self.config.w_si * l_si
                losses["silog_loss"] = float(l_si.detach().item())

            if self.config.w_grad > 0:
                if pred_depths_intp is None:
                    pred_depths_intp = F.interpolate(
                        pred_depths,
                        size=depths_gt.shape[-2:],
                        mode="bilinear",
                        align_corners=True,
                    )
                l_grad = self.grad_loss(pred_depths_intp, depths_gt, mask=mask)
                total_loss = total_loss + self.config.w_grad * l_grad
                losses["grad_loss"] = float(l_grad.detach().item())

            if self.config.w_depth_smooth > 0:
                if pred_depths_intp is None:
                    pred_depths_intp = F.interpolate(
                        pred_depths,
                        size=images.shape[-2:],
                        mode="bilinear",
                        align_corners=True,
                    )
                l_smooth = get_disparity_smooth_loss(
                    pred_depths_intp, images, bexlude_top20=True
                )
                total_loss = total_loss + self.config.w_depth_smooth * l_smooth
                losses["smooth_loss"] = float(l_smooth.detach().item())

        self.scaler.scale(total_loss).backward()

        if self.config.clip_grad > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.clip_grad)

        self.scaler.step(self.optimizer)
        self.scaler.update()

        losses["total_loss"] = float(total_loss.detach().item())
        return losses

    @torch.no_grad()
    def validate(self, epoch):
        if self.val_loader is None:
            return None, None

        self.model.eval()

        metric_sums = defaultdict(float)
        loss_sums = defaultdict(float)
        count = 0

        for batch in self.val_loader:
            if "has_valid_depth" in batch and not batch["has_valid_depth"][0]:
                continue

            images = batch["image"].to(self.device, non_blocking=True)
            depths_gt = batch["depth"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True).bool()

            with amp.autocast(enabled=self.config.use_amp):
                output = self.model(images)
                pred_depths = output["metric_depth"]

                l_depth = self.silog_loss(
                    pred_depths,
                    depths_gt,
                    mask=mask,
                    interpolate=True,
                )

            metrics = compute_metrics(depths_gt, pred_depths, **self.config)

            loss_sums["silog_loss"] += float(l_depth.detach().item())
            for k, v in metrics.items():
                metric_sums[k] += float(v)

            count += 1

        if count == 0:
            return None, None

        avg_losses = {k: v / count for k, v in loss_sums.items()}
        avg_metrics = {k: v / count for k, v in metric_sums.items()}

        print(
            f"[Val][Epoch {epoch}] "
            + " ".join([f"{k}: {v:.4f}" for k, v in avg_metrics.items()])
        )

        return avg_metrics, avg_losses

    def train(self):
        epochs = self.config.epochs

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            running = defaultdict(float)
            num_batches = 0

            for batch in self.train_loader:
                self.global_step += 1
                losses = self.train_on_batch(batch)

                for k, v in losses.items():
                    running[k] += v
                num_batches += 1

                if self.global_step % self.config.print_every == 0:
                    msg = f"[Train][Epoch {epoch}][Step {self.global_step}] "
                    msg += " ".join([f"{k}: {v / max(num_batches,1):.4f}" for k, v in running.items()])
                    msg += f" lr: {self.optimizer.param_groups[0]['lr']:.6e}"
                    print(msg)

            epoch_train_losses = {k: v / max(num_batches, 1) for k, v in running.items()}
            print(
                f"[Train][Epoch {epoch}] "
                + " ".join([f"{k}: {v:.4f}" for k, v in epoch_train_losses.items()])
                + f" time: {time.time() - t0:.1f}s"
            )

            val_metrics, val_losses = self.validate(epoch)

            self.save_checkpoint("latest.pt", epoch, metrics=val_metrics)

            if val_metrics is not None and "abs_rel" in val_metrics:
                if val_metrics["abs_rel"] < self.best_abs_rel:
                    self.best_abs_rel = val_metrics["abs_rel"]
                    self.save_checkpoint("best.pt", epoch, metrics=val_metrics)
                    print(f"[Best] Updated best abs_rel: {self.best_abs_rel:.6f}")

            if self.scheduler is not None:
                self.scheduler.step()