import random
from pathlib import Path

import torch.nn.functional as F
import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm
import wandb
from omegaconf import DictConfig, OmegaConf

from robot_learning.data.utils import raw_data_to_tfds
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
        play_data = load_data_compressed(path / "external_images.dat")
        state_rgb_static = play_data[state_idx]

        all_images.append(wandb.Image(state_rgb_static, caption=f"norm: {norm:.2f}"))

    return all_images


@hydra.main(version_base=None, config_name="flow_retrieval", config_path="../cfg")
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
    log(f"query_source: {cfg.query_source}", color="cyan")
    log("-" * 50, color="cyan")

    if cfg.query_files is not None:
        query_paths = [Path(query_file) for query_file in cfg.query_files]
    else:
        query_dir = (
            Path(cfg.paths.data_dir) / "datasets" / cfg.dataset_name / cfg.query_task
        )
        query_paths = list((query_dir / "subtraj_data").glob("subtraj_*"))
        query_indices = np.random.choice(
            range(len(query_paths)), size=cfg.N, replace=False
        )
        query_paths = [query_paths[i] for i in query_indices]

    play_paths = []
    for other_task in cfg.other_tasks:
        other_dir = (
            Path(cfg.paths.data_dir) / "datasets" / cfg.dataset_name / other_task
        )

        play_paths.extend(list((other_dir / "processed_trajs").glob("traj_*")))

    play_paths = sorted(play_paths)

    agent = load_from_ckpt(cfg=cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    query_embs = []
    # Compute flow embeddings for each query state + visualize
    for query_path in tqdm.tqdm(
        query_paths,
        total=len(query_paths),
        desc="Computing flow embeddings + visualize",
    ):
        gmflow_path = query_path / "gmflow.dat"
        gmflow = load_data_compressed(gmflow_path)
        gmflow = (
            torch.from_numpy(gmflow.copy()).permute(0, 3, 1, 2).to(device).float()
        ) 
        gmflow = F.interpolate(gmflow, size=(200, 200), mode="bilinear", align_corners=False)

        with torch.no_grad():
            _, _, flow_emb, _ = agent(gmflow)
        query_embs.append(flow_emb)

        if wandb_run is not None:
            video_path = query_path / "external_images.dat"
            video = load_data_compressed(video_path)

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
        desc="Computing play embeddings",
    ):
        if cfg.debug and i > 30:
            break

        gmflow_path = play_path / "gmflow.dat"
        gmflow = load_data_compressed(gmflow_path)
        gmflow = (
            torch.from_numpy(gmflow.copy()).permute(0, 3, 1, 2).to(device).float()
        )
        gmflow = F.interpolate(gmflow, size=(200, 200), mode="bilinear", align_corners=False)

        with torch.no_grad():
            _, _, play_emb, _ = agent(gmflow)
        play_info = [
            (play_path, state_idx, play_emb[state_idx])
            for state_idx in range(len(gmflow) - cfg.seq_len)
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

    # # save metadata
    output_dir = Path(cfg.paths.root_dir).parent / "retrieval_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    import pickle as pkl

    with open(
        output_dir / f"{cfg.query_task}_flow_retrieval_metadata.pkl", "wb"
    ) as f:
        pkl.dump(retrieved, f)

    log(
        f"Saved metadata to {output_dir / f'{cfg.query_task}_flow_retrieval_metadata.pkl'}",
        color="yellow",
    )

    log(
        f"Processed {len(retrieved)} retrieved trajectories = K [{cfg.K}], demos: N [{cfg.N}]",
        color="red",
    )

    

    if wandb_run is not None:
        all_images = visualize_matches(retrieved)
        wandb_run.log(
            {
                "retrieved_subtrajs": all_images,
            }
        )

    if cfg.with_expert:
        retrieved.extend(query_paths)

    log(f"Number of retrieved states: {len(retrieved)}", "yellow")

    # Save dataset
    if cfg.save_dataset:
        tag = (
            f"{cfg.query_task}_retrieval_N-{cfg.N}_K-{cfg.K}_f-flow"
        )

        save_file = (
            Path(cfg.paths.data_dir) / "tensorflow_datasets" / cfg.env.env_name / tag
        )

        traj_dirs = []
        segments = []
        for info in retrieved:
            if isinstance(info, dict):
                # For retrieved states
                traj_dirs.append(info["play_path"])
                segments.append([info["play_state_idx"], info["play_state_idx"] + cfg.seq_len])
            else:
                # For expert trajectories
                traj_dirs.append(info)
                segments.append([0, None])  # Take full trajectory

        raw_data_to_tfds(
            traj_dirs,
            save_file,
            embedding_model=cfg.embedding_model,
            resnet_feature_map_layer=cfg.resnet_feature_map_layer,
            segments=segments,
        )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    main()
