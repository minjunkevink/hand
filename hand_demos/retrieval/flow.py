import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from gmflow_as_a_package.gmflow.gmflow import GMFlow


def compute_gmflow(model, video, k=1, size=[480, 480], device="cuda"):
    images = video
    next_images = np.concatenate([video[k :], video[-k :]], axis=0)

    images = (
        torch.from_numpy(images.copy()).permute(0, 3, 1, 2).to(device).float()
    )  # (B, C, H, W)
    next_images = (
        torch.from_numpy(next_images.copy()).permute(0, 3, 1, 2).to(device).float()
    )  # (B, C, H, W)

    original_size = images.shape[-2:]

    images = F.interpolate(images, size=size, mode="bilinear", align_corners=True)
    next_images = F.interpolate(
        next_images, size=size, mode="bilinear", align_corners=True
    )


    results_dict = []
    with torch.no_grad():

        quarter = len(images)//4
        half = len(images)//2
        
        results_dict.append(model(
            images[:quarter],
            next_images[:quarter],
            attn_splits_list=[2],
            corr_radius_list=[-1],
            prop_radius_list=[-1],
            pred_bidir_flow=False,
        )["flow_preds"][0])

        results_dict.append(model(
            images[quarter:half],
            next_images[quarter:half],
            attn_splits_list=[2],
            corr_radius_list=[-1],
            prop_radius_list=[-1],
            pred_bidir_flow=False,
        )["flow_preds"][0])

        results_dict.append(model(
            images[half:(half+quarter)],
            next_images[half:(half+quarter)],
            attn_splits_list=[2],
            corr_radius_list=[-1],
            prop_radius_list=[-1],
            pred_bidir_flow=False,
        )["flow_preds"][0])

        results_dict.append(model(
            images[(half+quarter):],
            next_images[(half+quarter):],
            attn_splits_list=[2],
            corr_radius_list=[-1],
            prop_radius_list=[-1],
            pred_bidir_flow=False,
        )["flow_preds"][0])

    results_dict = torch.cat(results_dict, dim=0)

    assert len(results_dict) == len(images)

    flow_pr = results_dict  # [B, 2, H, W]
    flow_pr = F.interpolate(
        flow_pr, size=200, mode="bilinear", align_corners=True
    )
    flow_pr[:, 0] = flow_pr[:, 0] * 200 / size[-1]
    flow_pr[:, 1] = flow_pr[:, 1] * 200 / size[-2]
    
    image_flows = flow_pr.permute(0, 2, 3, 1).cpu().numpy()  # (B, H, W, 2)

    return image_flows


def setup_gmflow_model(cfg: DictConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gm_cfg = vars(cfg.gmflow)
    model = GMFlow(
        **gm_cfg,
    ).to(device)

    checkpoint = torch.load(cfg.gmflow.model_path)
    weights = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(weights)
    model.eval()

    return model
