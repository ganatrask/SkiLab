"""PPO configuration for RSL-RL."""

from __future__ import annotations

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from skilab.tasks.mdp.symmetry import mirrored


def ppo_cfg(experiment: str = "skilab", seed: int = 0, iterations: int = 1500, symmetry: bool = True):
    """PPO with an MLP actor and critic, observation normalisation and, optionally, mirrored data augmentation."""
    net = {"hidden_dims": [512, 256, 128], "activation": "elu", "obs_normalization": True}
    augmentation = None
    if symmetry:
        augmentation = RslRlSymmetryCfg(
            use_data_augmentation=True, use_mirror_loss=False, mirror_loss_coeff=0.0, data_augmentation_func=mirrored
        )
    return RslRlOnPolicyRunnerCfg(
        seed=seed,
        num_steps_per_env=24,
        max_iterations=iterations,
        save_interval=250,
        experiment_name=experiment,
        obs_groups={"actor": ["policy"], "critic": ["critic"]},
        actor=RslRlMLPModelCfg(
            **net, distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5, std_type="scalar")
        ),
        critic=RslRlMLPModelCfg(**net),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
            symmetry_cfg=augmentation,
        ),
    )
