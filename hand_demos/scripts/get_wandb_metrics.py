import json
import os
from collections import defaultdict

import numpy as np
import wandb
from tqdm import tqdm

from robot_learning.utils.logger import log

api = wandb.Api(timeout=10000)

METHOD_TO_NAME = {
    "clip": "\clip",
    "flow": "\\flow",
    "strap": "\strap",
    "3d": "\handee",
}


def nested_dict():
    return defaultdict(nested_dict)


def convert_to_dict(d):
    if isinstance(d, defaultdict):
        return {k: convert_to_dict(v) for k, v in d.items()}
    return d


def check_seeds_per_config(all_runs_dict):
    """Display some info about the runs checking if all seeds are present"""
    all_good = True
    for with_expert, methods in all_runs_dict.items():
        for method, Ks in methods.items():
            for K, seeds in Ks.items():
                seed_count = len(seeds)
                if seed_count != 3:
                    print(
                        f"❌ Missing seeds for config ({with_expert}, {method}, {K}): found {seed_count} seed(s): {list(seeds.keys())}"
                    )
                    all_good = False
                else:
                    print(f"✅ OK: ({with_expert}, {method}, {K}) has 3 seeds")
    return all_good


def load_existing_data(file_name="runs_data.json"):
    """Load existing data from file"""
    if not os.path.exists(file_name):
        return {}

    with open(file_name, "r") as f:
        try:
            existing_data = json.load(f)
        except json.JSONDecodeError:
            # If the file exists but is empty or corrupt, return an empty dict
            existing_data = {}

    return existing_data


def save_runs_to_file(data, file_name="runs_data.json"):
    """Save the runs incrementally to avoid memory overload"""
    with open(file_name, "w") as f:
        json.dump(data, f, indent=2)


def retrieve_all_runs(
    wandb_entity_name="",
    wandb_project_name="",
    file_name="runs_data.json",
    env_id="move_slider_left",
):
    """Retrieve all runs in a specified group incrementally"""

    # Fetch all relevant runs
    runs = api.runs(
        f"{wandb_entity_name}/{wandb_project_name}",
        filters={
            "config.env.env_id": env_id,
        },
    )

    all_runs_dict = nested_dict()

    for run in tqdm(runs, desc=f"Processing runs env_id: {env_id}", unit="runs"):
        cfg = run.config
        model_cfg = cfg.get("model", {})
        data_cfg = cfg.get("data", {})

        if cfg.get("retrieval", False):
            # HAND methods
            if cfg.get("method") == "2d":
                two_step = data_cfg.get("two_step", False) or data_cfg.get(
                    "two_step_retrieval", False
                )
                weight = model_cfg.get("weighted_loss", False)
                # HAND
                if two_step and weight:
                    method = "\hand"
                # HAND (no two-step)
                elif weight:
                    method = "\handvf"
                # HAND (no weighted loss)
                elif two_step:
                    method = "\handcw"
                else:
                    method = "\handvfcw"
            # Baseline methods
            else:
                method = METHOD_TO_NAME[cfg.get("method")]

        else:
            # Base
            if "play" in data_cfg["datasets"][0]:
                method = "\pi_{base}"
            # Fine-tune
            elif cfg.get("finetuning") or cfg.get("finetune"):
                method = "\\ft"
            else:
                log(f"Unknown method for run {run.name}", color="red")
                import ipdb

                ipdb.set_trace()

        # Handle with_expert
        with_expert = (
            data_cfg.get("with_expert") if "with_expert" in data_cfg else "false"
        )  # just place the non-retrieval methods in the first column
        with_expert = "false" if with_expert == "Fale" else with_expert  # fix typo
        with_expert = "true" if method == "\\ft" else with_expert

        # K, seed
        K = cfg.get("K") if "K" in cfg else 25
        K = 25 if method == "\\ft" else K
        seed = cfg.get("seed")

        try:
            history = run.history(samples=11, keys=["eval_rollout/success_rate"])
            sr = history["eval_rollout/success_rate"].dropna().tolist()
        except Exception as e:
            log(f"Skipping run {run.name} due to error: {e}", color="red")
            continue

        if not sr:
            log(f"No success rate for run {run.name}", color="red")
            continue

        top3 = sorted(sr)[-3:]
        run_dict = {
            "sr": sr,
            "top3": top3,
            "mean": sum(top3) / len(top3),
            "std": np.std(top3),
        }

        all_runs_dict[method][with_expert][K][seed] = run_dict

    check_seeds_per_config(all_runs_dict)
    save_runs_to_file(convert_to_dict(all_runs_dict), file_name)
    return convert_to_dict(all_runs_dict)


def generate_latex_table(
    data,
    env_id,
    methods_order=[
        "\pi_{base}",
        "\\ft",
        "\clip",
        "\\flow",
        "\strap",
        "\handee",
        "\handvfcw",
        "\handvf",
        "\handcw",
        "\hand",
    ],
    k_list=["25", "50", "100", "250"]
):
    all_tables = ""

    for with_expert in ["true", "false"]:
        filtered_data = {
            method: ks
            for method, expert_dict in data.items()
            if with_expert in expert_dict
            for ks in [expert_dict[with_expert]]
        }

        if not filtered_data:
            print(f"No data for with_expert={with_expert}")
            continue

        # Get all available K values
        k_values = sorted(
            {
                k
                for method in filtered_data
                for k in filtered_data[method].keys()
                if k in k_list
            },
            key=int,
        )

        latex_str = "\\begin{table}[H]\\centering\n"
        latex_str += "\\resizebox{1.0\\textwidth}{!}{%\n"
        latex_str += "\\begin{tabular}{l" + " c" * len(k_values) + "}\\toprule\n"
        latex_str += (
            "Method & " + " & ".join([f"K={k}" for k in k_values]) + " \\\\ \midrule\n"
        )

        for method in methods_order:
            # skip some method/with_expert combinations
            if with_expert == "true" and (
                method == "\clip"
                or method == "\pi_{base}"
                or (
                    "hand" in method
                    and not (
                        method == "\hand"
                        or method == "\handvfcw"
                        or method == "\handee"
                    )
                )
            ):
                continue
            elif with_expert == "false" and method == "\\ft":
                continue

            row = [method]

            if method not in data or with_expert not in data[method]:
                row += ["-"] * len(k_values)
            else:
                for k in k_values:
                    if k in data[method][with_expert]:
                        seeds = data[method][with_expert][k]
                        means = [seeds[seed]["mean"] for seed in seeds]
                        mean_avg = np.mean(means)
                        std_avg = np.std(means)
                        entry = f"{mean_avg:.3f} $\\pm$ {std_avg:.3f}"
                        if len(seeds) < 3:
                            entry = f"\\textcolor{{red}}{{{entry}}}"
                        row.append(entry)
                    else:
                        row.append("-")

            latex_str += " & ".join(row) + " \\\\ \n"

        caption_label = "with expert" if with_expert == "true" else "without expert"
        latex_str += "\\bottomrule\n\\end{tabular}%\n}\n"
        latex_str += f"\\caption{{CALVIN {env_id.replace('_', ' ').title()} ({caption_label})}}\n"
        latex_str += "\\end{table}\n"

        all_tables += latex_str

    return all_tables


def main():
    env_ids = [
        "close_drawer",
        # "move_slider_left",
        # "turn_on_led",
        # "lift_blue_block_table",
    ]
    # env_ids = ["turn_on_led", "lift_blue_block_table"]
    # env_ids = ["lift_blue_block_table"]
    runs_dicts = []

    for env_id in env_ids:
        runs_dict = {}

        if runs_dict == {}:
            runs_dict = retrieve_all_runs(
                wandb_entity_name="clvr",
                wandb_project_name="hand-demos-calvin-finetuning",
                env_id=env_id,
            )

        runs_dict = load_existing_data("runs_data.json")
        runs_dicts.append(runs_dict)

    for env_id, runs_dict in zip(env_ids, runs_dicts):
        latex_table = generate_latex_table(runs_dict, env_id)
        print(latex_table)


if __name__ == "__main__":  #
    main()
