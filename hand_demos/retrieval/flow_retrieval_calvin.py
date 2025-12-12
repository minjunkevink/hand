import random
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm
import wandb
from omegaconf import DictConfig, OmegaConf

from hand_demos.retrieval.data_utils import (
    format_to_tfds_flow_retrieval,
    get_data_paths,
)
from hand_demos.retrieval.utils import (
    index_map,
)
from hand_demos.trainers import trainer_to_cls
from robot_learning.data.utils import load_data_compressed, save_dataset
from robot_learning.resolvers import *
from robot_learning.utils.general_utils import omegaconf_to_dict, print_dict, to_tensor
from robot_learning.utils.logger import log




def plot_cost_distribution(costs, wandb_run):
    fig = plt.figure()
    plt.hist(costs, bins=50)
    plt.xlabel("Cost")
    plt.title("Cost distribution before normalization")
    plt.axvline(np.mean(costs), color="red", linestyle="--")
    if wandb_run is not None:
        wandb_run.log({"retrieval_stats/costs": [wandb.Image(fig)]})
    plt.close()


def compute_top_norms(query_embs, play_infos, delta):
    """
    Compute norms from query to all play embeddings and return top matches.

    Args:
        query_embs (torch.Tensor): Query embeddings of shape (Nq, D).
        play_infos (List[Tuple]): List of tuples containing play path, state index, and embedding of shape (Np, D).
        delta (float): Percentage of top matches to return.
    Returns:
        List[Dict]: List of dictionaries containing play path, state index, and norm.
    """
    play_embs = torch.stack([emb for (_, _, emb) in play_infos], axis=0)

    norms = torch.cdist(query_embs, play_embs, p=2)  # Nq x Np
    min_norms, _ = torch.min(
        norms, axis=0
    )  # minimum norm of each play state to all query states
    sorted_norms, sorted_inds = torch.sort(min_norms)

    top_k_inds = sorted_inds[: int(len(sorted_inds) * delta)]

    retrieved = []
    for i in range(len(top_k_inds)):
        play_idx = top_k_inds[i]
        path, state_idx, _ = play_infos[play_idx]
        # query_idx = min_query_inds[play_idx]

        retrieved.append(
            {
                "play_path": path,
                "play_state_idx": state_idx,
                "norm": sorted_norms[i].item(),
                # "matched_query_emb": query_embs[query_idx]
            }
        )

    return retrieved


def load_from_ckpt(cfg):
    cfg_file = Path(cfg.ckpt_file) / "config.yaml"
    log(f"Loading config from {cfg_file}", "blue")

    model_cfg = OmegaConf.load(cfg_file)
    model_cfg.load_from_ckpt = True
    model_cfg.ckpt_step = cfg.ckpt_step
    model_cfg.ckpt_file = cfg.ckpt_file

    # TODO: remove these
    model_cfg.finetune = False
    model_cfg.data.apply_image_augmentation = False
    model_cfg.use_wandb = cfg.use_wandb
    model_cfg.mode = "eval"

    trainer = trainer_to_cls[model_cfg.name](model_cfg)
    trainer.model.eval()

    agent = trainer.model

    return agent


def compute_flow_emb(data, agent):
    """Compute the flow embedding for a given data point."""
    gmflow = data[index_map["gmflow"]]
    gmflow = to_tensor(gmflow).permute(0, 3, 1, 2)

    with torch.no_grad():
        _, _, flow_emb, _ = agent(gmflow)

    return flow_emb


def visualize_matches(retrieved, num_viz=100):
    """
    Visualize the top matches for each query state.

    Args:
        retrieved (List[Dict]): List of dictionaries containing play path, state index, and norm.
        num_viz (int): Number of state matches to visualize.
    Returns:
        List[wandb.Image]: List of wandb images for visualization.
    """
    all_images = []

    for info in retrieved[:num_viz]:
        path = info["play_path"]
        state_idx = info["play_state_idx"]
        norm = info["norm"]

        # Load the play data
        play_data = load_data_compressed(path)
        rgb_static = play_data[index_map["rgb_static"]]
        state_rgb_static = rgb_static[state_idx]

        all_images.append(wandb.Image(state_rgb_static, caption=f"norm: {norm:.2f}"))

    return all_images


@hydra.main(version_base=None, config_name="flow_retrieval_calvin", config_path="../cfg")
def main(cfg: DictConfig):
    print_dict(omegaconf_to_dict(cfg))

    # Set some random seeds
    if cfg.seed is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)

    # Initialize wandb if enabled
    if cfg.use_wandb:
        wandb_run = wandb.init(
            entity=cfg.wandb.entity,
            project="hand-demos-retrieval",
            name=cfg.wandb.name,
            config=omegaconf_to_dict(cfg),
        )
    else:
        wandb_run = None

    log("-" * 50, color="cyan")
    log("Flow Retrieval configs:", color="cyan")
    log(f"method: {cfg.query_feature_type}", color="cyan")
    log(f"with_expert: {cfg.with_expert}", color="cyan")
    log(f"save_imgs: {cfg.save_imgs}", color="cyan")
    log(f"save_costs: {cfg.save_costs}", color="cyan")
    log(f"save_dataset: {cfg.save_dataset}", color="cyan")
    log(f"N: {cfg.N}", color="cyan")
    log("-" * 50, color="cyan")

    # Set up data paths for CALVIN

    log("Setting up data paths for retrieval", color="yellow")

    # log retrieval information
    log("-" * 50, color="cyan")
    log(f"query_task: {cfg.query_task}", color="cyan")
    log(f"query_env: {cfg.query_env}", color="cyan")
    log(f"play_envs: {cfg.play_envs}", color="cyan")
    log(f"query_source: {cfg.query_source}", color="cyan")
    log("-" * 50, color="cyan")

    query_paths, play_paths = get_data_paths(cfg=cfg)
    agent = load_from_ckpt(cfg=cfg)

    query_embs = []
    # Compute flow embeddings for each query state + visualize
    for query_path in tqdm.tqdm(
        query_paths,
        total=len(query_paths),
        desc="Computing flow embeddings + visualize",
    ):
        query_data = load_data_compressed(query_path)
        query_emb = compute_flow_emb(query_data, agent)
        query_embs.append(query_emb)

        if wandb_run is not None:
            if cfg.env.env_name == "calvin":
                video = query_data[1]
            elif cfg.env.env_name == "robot":
                video = query_data[2]["external_images"]

            video = video.transpose(0, 3, 1, 2)
            wandb_run.log(
                {
                    "query_video": [
                        wandb.Video(video, caption="Query Video", fps=30, format="mp4")
                    ]
                }
            )

    query_embs = torch.cat(query_embs)

    play_infos = []

    # Compute flow embeddings for each play state
    for i, play_path in tqdm.tqdm(
        enumerate(play_paths),
        total=len(play_paths),
    ):
        if cfg.debug and i > 30:
            break

        play_data = load_data_compressed(play_path)
        play_emb = compute_flow_emb(play_data, agent)

        # compute the embedding for each state in the path
        play_info = [
            (play_path, state_idx, play_emb[state_idx])
            for state_idx in range(len(play_data[0]) - cfg.seq_len)
        ]  # -seq_len to remove the last seq_len states for action chunking
        play_infos.append(play_info)

    play_infos = [info for path in play_infos for info in path]

    # delta is percentage of play paths but gets used for percentage of total states
    delta = (
        cfg.K / len(play_paths) / 3
    )  # divided by scalar to roughly match subtrajectory retrieval

    log(
        f"Using K = {cfg.K}, delta = {delta}, retrieving {len(play_infos) * delta} transitions",
        "yellow",
    )

    retrieved = compute_top_norms(query_embs, play_infos, delta=delta)

    all_images = visualize_matches(retrieved)

    if wandb_run is not None:
        wandb_run.log(
            {
                "retrieved_subtrajs": all_images,
            }
        )

    if cfg.with_expert:
        retrieved.extend(query_paths)

    trajectories = format_to_tfds_flow_retrieval(cfg, retrieved)

    log(f"Number of trajectories: {len(trajectories)}", "yellow")

    # Save dataset
    if cfg.save_dataset:
        task_name = cfg.query_task.replace("_", "-")
        folder_name = "retrieval"

        if cfg.with_expert:
            folder_name += "_with_expert"

        save_file = (
            Path(cfg.paths.data_dir)
            / "tensorflow_datasets"
            / folder_name
            / cfg.dataset_name
            / cfg.query_feature_type
            / f"{task_name}_N-{cfg.N}_K-{cfg.K}"
        )
        save_dataset(trajectories, save_file=save_file)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    main()
