import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import wandb
from omegaconf import DictConfig

import robot_learning.utils.general_utils as gutl
from hand_demos.models.vae import VAE
from hand_demos.utils.flow_viz import flow_to_color
from robot_learning.data.dataclasses import Batch
from robot_learning.trainers.offline_trainer import OfflineTrainer


class FlowVAETrainer(OfflineTrainer):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self.loss_fn = nn.MSELoss(reduction="none")

    def setup_model(self):
        model = VAE(cfg=self.cfg.model)
        return model

    def compute_loss(self, batch: Batch, train: bool = True):
        metrics = {}

        flow_recon, z, mean, logvar = self.model(batch.gmflow)

        recon_loss = self.loss_fn(flow_recon, batch.gmflow).mean()

        # compute kl divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp())
        kl_loss = kl_loss.mean()

        loss = recon_loss + self.cfg.model.kl_weight * kl_loss

        metrics["recon_loss"] = recon_loss.item()
        metrics["kl_loss"] = kl_loss.item()
        metrics["loss"] = loss.item()

        self.log_to_wandb(
            {
                "flow_recon_max": flow_recon.max(),
                "flow_recon_min": flow_recon.min(),
                "flow_recon_mean": flow_recon.mean(),
                "log_var_max": logvar.max(),
                "log_var_min": logvar.min(),
                "log_var_mean": logvar.mean(),
            },
            prefix="train/",
        )

        return metrics, loss

    def viz_flow_recon(self, batch: Batch, step: int, num_viz=8):
        rand_inds = np.random.choice(
            np.arange(batch.gmflow.shape[0]), size=num_viz, replace=False
        )
        original = batch.gmflow[rand_inds]

        with torch.no_grad():
            flow_recon, _, _, logvar = self.model(original)

        original, flow_recon = (
            original.detach().cpu().numpy(),
            flow_recon.detach().cpu().numpy(),
        )

        # log max and min of flow_recon
        self.log_to_wandb(
            {
                "flow_recon_max": flow_recon.max(),
                "flow_recon_min": flow_recon.min(),
                "flow_recon_mean": flow_recon.mean(),
                "log_var_max": logvar.max(),
                "log_var_min": logvar.min(),
                "log_var_mean": logvar.mean(),
            },
            prefix="eval/",
        )

        # convert to color
        original = [flow_to_color(flow.transpose(1, 2, 0)) for flow in original]
        flow_recon = [flow_to_color(flow.transpose(1, 2, 0)) for flow in flow_recon]

        # Create subplots
        fig, axes = plt.subplots(num_viz, 2, figsize=(6, 3 * num_viz))

        for i in range(num_viz):
            axes[i, 0].imshow(original[i])
            axes[i, 1].imshow(flow_recon[i])
            for j in range(2):
                axes[i, j].axis("off")

        plt.tight_layout()
        plt.close(fig)  # Prevents double display in some environments

        # Optionally log or return fig
        self.log_to_wandb({"flow_viz": wandb.Image(fig)}, prefix="eval/")

    def eval(self, step: int):
        super().eval(step=step)

        batch = next(self.eval_dataloader.as_numpy_iterator())
        batch = gutl.to_device(batch, self.device)
        batch = Batch.create(**batch)

        self.viz_flow_recon(batch=batch, step=step)
