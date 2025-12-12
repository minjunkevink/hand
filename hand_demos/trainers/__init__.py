from robot_learning.trainers.bc_trainer import BCTrainer

from .flow_vae_trainer import FlowVAETrainer

trainer_to_cls = {
    "bc": BCTrainer,
    "bc_act": BCTrainer,
    "bc_ac": BCTrainer,
    "flow_vae": FlowVAETrainer,
}
