import torch
from omegaconf import DictConfig

from hand_demos.models.resnet_vae_blocks import ResNet18Dec, ResNet18Enc
from robot_learning.models.base import BaseModel


class VAE(BaseModel):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self.encoder = ResNet18Enc(z_dim=cfg.hidden_dim, nc=cfg.nc)
        self.decoder = ResNet18Dec(z_dim=cfg.hidden_dim, nc=cfg.nc)

        self.log_std_max = self.cfg.log_std_max
        self.log_std_min = self.cfg.log_std_min

    def forward(self, x):
        mean, logvar = self.encoder(x)
        logvar = torch.clamp(logvar, self.log_std_min, self.log_std_max)
        z = self.reparameterize(mean, logvar)
        x = self.decoder(z)
        return x, z, mean, logvar

    @staticmethod
    def reparameterize(mean, logvar):
        std = torch.exp(logvar / 2)  # in log-space, squareroot is divide by two
        epsilon = torch.randn_like(std)
        return epsilon * std + mean
