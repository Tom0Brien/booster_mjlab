"""PPO settings for fine-tuning the NUbots booster_mjlab walk policy into a goalkeeper."""

from mjlab.rl import RslRlModelCfg

from booster_mjlab.rl.config import RslRlPpoAlgorithmCfg, RslRlSymmetryCfg
from booster_mjlab.tasks.goalkeeper.rl import GoalkeeperRunnerCfg


def goalkeeper_runner_cfg(symmetric: bool = True) -> GoalkeeperRunnerCfg:
    return GoalkeeperRunnerCfg(
        # Must match the imported actor: 512-256-128 ELU with input normalisation.
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
                "init_std": 0.2,
                "std_range": (0.05, 1.0),
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            optimizer="adam",
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.002,
            num_learning_epochs=5,
            num_mini_batches=4,
            # Fine-tuning: a tenth of the from-scratch rate, KL-adapted.
            learning_rate=1.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.005,
            max_grad_norm=1.0,
            # The walk was trained with mirror augmentation; keep it unless ablating.
            symmetry_cfg=RslRlSymmetryCfg(
                use_data_augmentation=symmetric,
                use_mirror_loss=False,
                data_augmentation_func=(
                    "booster_mjlab.tasks.goalkeeper.mdp.symmetry:augment_symmetries"
                ),
            ),
        ),
        experiment_name="k1_goalkeeper" + ("_symmetric" if symmetric else ""),
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=6000,
        actor_warmup_iterations=300,
    )
