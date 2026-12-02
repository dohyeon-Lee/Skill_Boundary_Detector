# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import builtins
import datetime as dt
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import draccus
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from lerobot import envs
from lerobot.configs import parser
from lerobot.configs.default import DatasetConfig, EvalConfig, PeftConfig, WandBConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.optim import OptimizerConfig
from lerobot.optim.schedulers import LRSchedulerConfig
from lerobot.utils.hub import HubMixin

TRAIN_CONFIG_NAME = "train_config.json"


@dataclass
class TrainPipelineConfig(HubMixin):
    dataset: DatasetConfig
    env: envs.EnvConfig | None = None
    policy: PreTrainedConfig | None = None
    # Set `dir` to where you would like to save all of the run outputs. If you run another training session
    # with the same value for `dir` its contents will be overwritten unless you set `resume` to true.
    output_dir: Path | None = None
    job_name: str | None = None
    # Set `resume` to true to resume a previous run. In order for this to work, you will need to make sure
    # `dir` is the directory of an existing run with at least one checkpoint in it.
    # Note that when resuming a run, the default behavior is to use the configuration from the checkpoint,
    # regardless of what's provided with the training command at the time of resumption.
    resume: bool = False
    # Frozen DROID-only stage switches; empty preserves every existing workflow.
    droid_idle_filter: dict[str, Any] = field(default_factory=dict)
    # PI05 FT: target-dataset statistics by default, or the warm-start PT statistics.
    normalization_stats: str = "ft"  # ft | pt; resume always keeps saved processor statistics
    # `seed` is used for training (eg: model initialization, dataset shuffling)
    # AND for the evaluation environments.
    seed: int | None = 1000
    # Set to True to use deterministic cuDNN algorithms for reproducibility.
    # This disables cudnn.benchmark and may reduce training speed by ~10-20 percent.
    cudnn_deterministic: bool = False
    # Number of workers for the dataloader.
    num_workers: int = 4
    # Maximum time to wait for a batch from worker processes. A finite timeout
    # prevents a stuck video decoder from holding a GPU allocation forever.
    # Ignored when num_workers=0.
    dataloader_timeout_s: float = 300.0
    # Keep the historical loader defaults unless a workload opts into a more
    # aggressive input pipeline. These are top-level train options so resumed
    # runs can override the values stored in an older checkpoint config.
    dataloader_prefetch_factor: int = 4
    dataloader_pin_memory: bool = False
    dataloader_persistent_workers: bool = False
    # Explicit spawn avoids inheriting decoder/native-thread locks from a
    # model-initialized parent. None preserves each dataset's existing default.
    dataloader_multiprocessing_context: str | None = None
    batch_size: int = 8
    steps: int = 100_000
    eval_freq: int = 20_000
    log_freq: int = 200
    tolerance_s: float = 1e-4
    save_checkpoint: bool = True
    # Checkpoint is saved every `save_freq` training iterations and after the last training step.
    save_freq: int = 20_000
    # Optional exact checkpoint steps. When non-empty, this replaces the periodic
    # `save_freq` schedule. Step 0 saves the initialized/warm-started model.
    save_steps: list[int] = field(default_factory=list)
    # Off by default. Remote offload keeps full resumable saves in Yonsei and
    # only prunes local copies after SHA256 verification (server-sync endpoints).
    checkpoint_archive: str = ""  # "" | scratch | scratch2
    # Opt-in async HF backup: latest N locally, latest N + protected on HF.
    checkpoint_hf_repo: str = ""
    keep_checkpoints: int = -1  # local latest N; -1 keeps all, even when archiving
    # Local VSA saves keep latest N UNION these steps; protected steps are also
    # saved exactly even if they fall between periodic save_freq intervals.
    protect_checkpoints: list[int] = field(default_factory=list)
    use_policy_training_preset: bool = True
    optimizer: OptimizerConfig | None = None
    scheduler: LRSchedulerConfig | None = None
    eval: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandBConfig = field(default_factory=WandBConfig)
    peft: PeftConfig | None = None

    # RA-BC (Reward-Aligned Behavior Cloning) parameters
    use_rabc: bool = False  # Enable reward-weighted training
    rabc_progress_path: str | None = None  # Path to precomputed SARM progress parquet file
    rabc_kappa: float = 0.01  # Hard threshold for high-quality samples
    rabc_epsilon: float = 1e-6  # Small constant for numerical stability
    rabc_head_mode: str | None = "sparse"  # For dual-head models: "sparse" or "dense"

    # ── PT-forgetting probe (FT): fixed batches from the ORIGINAL PT dataset, measured forward-only
    # every probe_every steps with pinned flow-matching noise (same-ruler; ~0.5% overhead) → wandb
    # probe/* (absolute losses) + probe_forget/* (relative regression vs the step-0 baseline — its own
    # panel section; baseline persisted in the output dir so resume keeps the same zero). Empty
    # probe_dataset_root = off.
    probe_dataset_repo_id: str = ""
    probe_dataset_root: str = ""
    probe_every: int = 250
    probe_batches: int = 4       # fixed probe batches (batch_size each), drawn once with probe_seed
    probe_seed: int = 12345      # frame selection + flow-matching noise seed
    # ── Per-component update tracking: drift of each component from its training start state,
    # ‖θ_now − θ_init‖ per group, logged every log_freq → wandb param_drift/* (absolute) +
    # param_drift_rel/* (÷‖θ_init‖, comparable across differently-sized components — overlay to see
    # which part is being intensively trained). Needs the policy's named_component_params(); off = skip.
    track_param_drift: bool = False

    # Rename map for the observation to override the image and state keys
    rename_map: dict[str, str] = field(default_factory=dict)
    checkpoint_path: Path | None = field(init=False, default=None)

    def validate(self) -> None:
        # HACK: We parse again the cli args here to get the pretrained paths if there was some.
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            # Only load the policy config
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = Path(policy_path)
        elif self.resume:
            # The entire train config is already loaded, we just need to get the checkpoint dir
            config_path = parser.parse_arg("config_path")
            if not config_path:
                raise ValueError(
                    f"A config_path is expected when resuming a run. Please specify path to {TRAIN_CONFIG_NAME}"
                )

            if not Path(config_path).resolve().exists():
                raise NotADirectoryError(
                    f"{config_path=} is expected to be a local path. "
                    "Resuming from the hub is not supported for now."
                )

            policy_dir = Path(config_path).parent
            if self.policy is not None:
                self.policy.pretrained_path = policy_dir
            self.checkpoint_path = policy_dir.parent

        if self.policy is None:
            raise ValueError(
                "Policy is not configured. Please specify a pretrained policy with `--policy.path`."
            )

        if not self.job_name:
            if self.env is None:
                self.job_name = f"{self.policy.type}"
            else:
                self.job_name = f"{self.env.type}_{self.policy.type}"

        # FIXME(dohyeon): original check runs on all ranks, causing race condition in multi-GPU:
        # rank 0 creates output_dir via wandb.init() before rank 1 reaches validate(), so rank 1 fails.
        # Guard with LOCAL_RANK so only rank 0 raises the error.
        # if not self.resume and isinstance(self.output_dir, Path) and self.output_dir.is_dir():
        #     raise FileExistsError(
        #         f"Output directory {self.output_dir} already exists and resume is {self.resume}. "
        #         f"Please change your output directory so that {self.output_dir} is not overwritten."
        #     )
        import os
        if int(os.environ.get("LOCAL_RANK", 0)) == 0 and not self.resume and isinstance(self.output_dir, Path) and self.output_dir.is_dir():
            raise FileExistsError(
                f"Output directory {self.output_dir} already exists and resume is {self.resume}. "
                f"Please change your output directory so that {self.output_dir} is not overwritten."
            )
        elif not self.output_dir:
            now = dt.datetime.now()
            train_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
            self.output_dir = Path("outputs/train") / train_dir

        if isinstance(self.dataset.repo_id, list):
            raise NotImplementedError("LeRobotMultiDataset is not currently implemented.")

        if self.normalization_stats not in ("ft", "pt"):
            raise ValueError("normalization_stats must be 'ft' or 'pt'.")
        if self.normalization_stats == "pt" and self.policy.type != "pi05":
            raise ValueError("normalization_stats=pt is supported by the PI05 trainer.")
        if self.dataloader_timeout_s < 0:
            raise ValueError(
                f"dataloader_timeout_s must be non-negative, got {self.dataloader_timeout_s}."
            )
        if self.dataloader_multiprocessing_context not in (None, "spawn", "fork", "forkserver"):
            raise ValueError("dataloader_multiprocessing_context must be spawn|fork|forkserver or None.")
        if self.dataloader_prefetch_factor <= 0:
            raise ValueError(
                "dataloader_prefetch_factor must be positive, got "
                f"{self.dataloader_prefetch_factor}."
            )
        if self.dataloader_persistent_workers and self.num_workers <= 0:
            raise ValueError(
                "dataloader_persistent_workers requires num_workers > 0."
            )
        if self.save_steps != sorted(set(self.save_steps)):
            raise ValueError("save_steps must be sorted and unique.")
        if any(step < 0 or step > self.steps for step in self.save_steps):
            raise ValueError("save_steps must lie within [0, steps].")
        if self.checkpoint_archive not in ("", "scratch", "scratch2"):
            raise ValueError("checkpoint_archive must be empty, scratch, or scratch2.")
        from lerobot.utils.checkpoint_retention import validate_retention_mode
        self.protect_checkpoints = validate_retention_mode(
            self.keep_checkpoints, self.protect_checkpoints, self.checkpoint_archive, self.policy.type,
        )
        if self.checkpoint_hf_repo and (
            self.checkpoint_archive or self.keep_checkpoints < 1
            or self.policy.type not in {"skill_aux", "skill_expert"}
        ):
            raise ValueError("HF checkpoint sync requires SkillVLA local retention and no checkpoint_archive")

        if not self.use_policy_training_preset and (self.optimizer is None or self.scheduler is None):
            raise ValueError("Optimizer and Scheduler must be set when the policy presets are not used.")
        elif self.use_policy_training_preset and not self.resume:
            self.optimizer = self.policy.get_optimizer_preset()
            self.scheduler = self.policy.get_scheduler_preset()

        if self.policy.push_to_hub and not self.policy.repo_id:
            raise ValueError(
                "'policy.repo_id' argument missing. Please specify it to push the model to the hub."
            )

        if self.use_rabc and not self.rabc_progress_path:
            # Auto-detect from dataset path
            repo_id = self.dataset.repo_id
            if self.dataset.root:
                self.rabc_progress_path = str(Path(self.dataset.root) / "sarm_progress.parquet")
            else:
                self.rabc_progress_path = f"hf://datasets/{repo_id}/sarm_progress.parquet"

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """This enables the parser to load config from the policy using `--policy.path=local/dir`"""
        return ["policy"]

    def to_dict(self) -> dict[str, Any]:
        return draccus.encode(self)  # type: ignore[no-any-return]  # because of the third-party library draccus uses Any as the return type

    def _save_pretrained(self, save_directory: Path) -> None:
        with open(save_directory / TRAIN_CONFIG_NAME, "w") as f, draccus.config_type("json"):
            draccus.dump(self, f, indent=4)

    @classmethod
    def from_pretrained(
        cls: builtins.type["TrainPipelineConfig"],
        pretrained_name_or_path: str | Path,
        *,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict[Any, Any] | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        **kwargs: Any,
    ) -> "TrainPipelineConfig":
        model_id = str(pretrained_name_or_path)
        config_file: str | None = None
        if Path(model_id).is_dir():
            if TRAIN_CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, TRAIN_CONFIG_NAME)
            else:
                print(f"{TRAIN_CONFIG_NAME} not found in {Path(model_id).resolve()}")
        elif Path(model_id).is_file():
            config_file = model_id
        else:
            try:
                config_file = hf_hub_download(
                    repo_id=model_id,
                    filename=TRAIN_CONFIG_NAME,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    resume_download=resume_download,
                    token=token,
                    local_files_only=local_files_only,
                )
            except HfHubHTTPError as e:
                raise FileNotFoundError(
                    f"{TRAIN_CONFIG_NAME} not found on the HuggingFace Hub in {model_id}"
                ) from e

        cli_args = kwargs.pop("cli_args", [])
        with draccus.config_type("json"):
            if config_file is not None:
                payload = json.loads(Path(config_file).read_text())
                if "transition_oversampling" in payload:
                    # Retired sampling option: load old checkpoints without
                    # changing their files or re-enabling weighted sampling.
                    payload.pop("transition_oversampling")
                    with tempfile.NamedTemporaryFile(mode="w+", suffix=".json") as migrated:
                        json.dump(payload, migrated)
                        migrated.flush()
                        return draccus.parse(cls, migrated.name, args=cli_args)
            return draccus.parse(cls, config_file, args=cli_args)


@dataclass(kw_only=True)
class TrainRLServerPipelineConfig(TrainPipelineConfig):
    # NOTE: In RL, we don't need an offline dataset
    # TODO: Make `TrainPipelineConfig.dataset` optional
    dataset: DatasetConfig | None = None  # type: ignore[assignment] # because the parent class has made it's type non-optional
