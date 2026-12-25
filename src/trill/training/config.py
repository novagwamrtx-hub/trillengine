"""Validated configuration dataclasses and TPU v6e-1 HBM capacity planner."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal, Optional, Tuple


# TPU v6e-1 (Trillium) hardware constants
TPU_V6E1_HBM_GIB: float = 31.24
TPU_V6E1_USABLE_HBM_GIB: float = 29.5
TPU_V6E1_BF16_TFLOPS: float = 918.0
TPU_V6E1_INT8_TOPS: float = 1836.0
TPU_V6E1_HBM_BW_GBS: float = 1638.0
INT4_ACT_MAX: int = 119  # NEVER 120: (120+8)//16 = +8 wraps int4 to -8!


def align_m_sublane(m: int) -> int:
    """Align batch/token dimension ``M`` to ``max(8, ceil(M/8)*8)`` for TPU v6e-1 MXU."""
    if m <= 0:
        return 8
    return max(8, ((int(m) + 7) // 8) * 8)


def _filter_kwargs(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in valid}


@dataclass
class OptimizerConfig:
    """Optimizer hyperparameters for pure-JAX training optimizers."""

    name: Literal["adamw", "muon", "adafactor", "lion"] = "adamw"
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    grad_accum_steps: int = 1
    master_weights_fp32: bool = True
    state_quant_bits: Literal[32, 16, 8] = 32  # 8 => blockwise INT8 AdamW states (4x smaller)
    state_quant_block_size: int = 128
    # Muon-specific options (automatic AdamW fallback for 1D / embed / norms / head)
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_adamw_lr_scale: float = 1.0
    muon_adjust_lr_fn: Literal["match_rms", "spectral", "none"] = "match_rms"
    # Loss-spike & NaN/Inf safety guard
    skip_nonfinite_grads: bool = True
    loss_spike_factor: float = 10.0
    loss_spike_warmup: int = 20

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.state_quant_bits not in (32, 16, 8):
            raise ValueError(f"state_quant_bits must be 32, 16, or 8, got {self.state_quant_bits}")
        if self.muon_ns_steps < 1:
            raise ValueError(f"muon_ns_steps must be >= 1, got {self.muon_ns_steps}")
        if self.max_grad_norm < 0:
            raise ValueError(f"max_grad_norm must be >= 0, got {self.max_grad_norm}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptimizerConfig":
        return cls(**_filter_kwargs(cls, data))


@dataclass
class SchedulerConfig:
    """Learning rate schedule hyperparameters."""

    name: Literal["cosine", "wsd", "linear", "constant"] = "cosine"
    warmup_steps: int = 10
    total_steps: int = 100
    min_lr_ratio: float = 0.1
    # WSD (Warmup-Stable-Decay) decay fraction at the tail of training
    wsd_decay_ratio: float = 0.2
    wsd_decay_style: Literal["cosine", "linear", "sqrt"] = "cosine"

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if not (0.0 < self.wsd_decay_ratio <= 1.0):
            raise ValueError(f"wsd_decay_ratio must be in (0, 1], got {self.wsd_decay_ratio}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SchedulerConfig":
        return cls(**_filter_kwargs(cls, data))


@dataclass
class LoRAConfig:
    """Adapter configuration supporting LoRA, rsLoRA, DoRA, LoRA+, QLoRA, and MoE-LoRA."""

    variant: Literal["lora", "rslora", "dora", "loraplus", "qlora", "moe_lora"] = "lora"
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    use_rslora: bool = False
    use_dora: bool = False
    loraplus_lr_ratio: float = 1.0  # e.g. 8.0 or 16.0 for LoRA+
    qlora_bits: Literal[4, 16] = 16
    qlora_group_size: int = 128
    qlora_hadamard: bool = True     # Walsh-Hadamard pre-rotation for outlier spreading
    moe_lora: bool = False
    unfreeze_norms: bool = False
    unfreeze_router: bool = False
    target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    modules_to_save: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {self.rank}")
        if self.alpha <= 0:
            raise ValueError(f"LoRA alpha must be > 0, got {self.alpha}")
        if self.loraplus_lr_ratio <= 0:
            raise ValueError(f"loraplus_lr_ratio must be > 0, got {self.loraplus_lr_ratio}")
        # Harmonize variant flags cleanly
        if self.variant == "rslora":
            self.use_rslora = True
        elif self.variant == "dora":
            self.use_dora = True
        elif self.variant == "loraplus" and self.loraplus_lr_ratio == 1.0:
            self.loraplus_lr_ratio = 8.0
        elif self.variant == "qlora":
            self.qlora_bits = 4
        elif self.variant == "moe_lora":
            self.moe_lora = True

    @property
    def scaling(self) -> float:
        if self.use_rslora:
            return float(self.alpha) / math.sqrt(float(self.rank))
        return float(self.alpha) / float(self.rank)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        d["modules_to_save"] = list(self.modules_to_save)
        return d

    def to_peft_dict(self) -> dict[str, Any]:
        """Export PEFT-compatible `adapter_config.json` payload."""
        return {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.rank,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "use_rslora": self.use_rslora,
            "use_dora": self.use_dora,
            "loraplus_lr_ratio": self.loraplus_lr_ratio,
            "qlora_bits": self.qlora_bits,
            "qlora_group_size": self.qlora_group_size,
            "qlora_hadamard": self.qlora_hadamard,
            "moe_lora": self.moe_lora,
            "target_modules": list(self.target_modules),
            "modules_to_save": list(self.modules_to_save),
            "variant": self.variant,
            "trill_format_version": 1,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoRAConfig":
        kw = _filter_kwargs(cls, data)
        if "target_modules" in kw and isinstance(kw["target_modules"], list):
            kw["target_modules"] = tuple(kw["target_modules"])
        if "modules_to_save" in kw and isinstance(kw["modules_to_save"], list):
            kw["modules_to_save"] = tuple(kw["modules_to_save"])
        # Support PEFT JSON keys as well
        if "r" in data and "rank" not in kw:
            kw["rank"] = int(data["r"])
        if "lora_alpha" in data and "alpha" not in kw:
            kw["alpha"] = float(data["lora_alpha"])
        if "lora_dropout" in data and "dropout" not in kw:
            kw["dropout"] = float(data["lora_dropout"])
        return cls(**kw)


@dataclass
class RematConfig:
    """Activation checkpointing (gradient rematerialization) policy."""

    policy: Literal["none", "full", "dots_with_no_batch_dims", "nothing_saveable"] = "full"
    chunked_ce: bool = True
    ce_chunk_size: int = 256

    def __post_init__(self) -> None:
        if self.ce_chunk_size < 1:
            raise ValueError(f"ce_chunk_size must be >= 1, got {self.ce_chunk_size}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RematConfig":
        return cls(**_filter_kwargs(cls, data))


@dataclass
class DataConfig:
    """Dataset, packing, and batching configuration."""

    train_path: Optional[str] = None
    eval_path: Optional[str] = None
    seq_len: int = 2048
    batch_size: int = 4
    pack_sequences: bool = True
    chat_template: Literal["chatml", "mistral", "gemma", "plain"] = "chatml"
    assistant_only_loss: bool = True
    neftune_alpha: float = 0.0
    pad_token_id: int = 0
    eos_token_id: int = 2
    seed: int = 42
    max_samples: Optional[int] = None

    def __post_init__(self) -> None:
        if self.seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {self.seq_len}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataConfig":
        return cls(**_filter_kwargs(cls, data))


@dataclass
class CheckpointConfig:
    """Atomic checkpoint saving, rotation, and resume configuration."""

    output_dir: str = "./checkpoints"
    save_every: int = 50
    keep_last_k: int = 3
    adapter_only: bool = False
    save_optimizer: bool = True
    resume_from: Optional[str] = None
    format: Literal["safetensors", "npz"] = "safetensors"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointConfig":
        return cls(**_filter_kwargs(cls, data))


@dataclass
class PretrainConfig:
    """Full pre-training run configuration."""

    model_cfg: dict[str, Any] = field(default_factory=dict)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    remat: RematConfig = field(default_factory=RematConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    z_loss_coef: float = 1e-4
    label_smoothing: float = 0.0
    mtp_loss_coef: float = 0.1
    moe_aux_loss_coef: float = 0.01
    eval_every: int = 25
    log_every: int = 1
    dtype: Literal["float32", "bfloat16"] = "bfloat16"
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_cfg": dict(self.model_cfg),
            "optimizer": self.optimizer.to_dict(),
            "scheduler": self.scheduler.to_dict(),
            "data": self.data.to_dict(),
            "remat": self.remat.to_dict(),
            "checkpoint": self.checkpoint.to_dict(),
            "z_loss_coef": self.z_loss_coef,
            "label_smoothing": self.label_smoothing,
            "mtp_loss_coef": self.mtp_loss_coef,
            "moe_aux_loss_coef": self.moe_aux_loss_coef,
            "eval_every": self.eval_every,
            "log_every": self.log_every,
            "dtype": self.dtype,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PretrainConfig":
        return cls(
            model_cfg=dict(data.get("model_cfg", {})),
            optimizer=OptimizerConfig.from_dict(data.get("optimizer", {})),
            scheduler=SchedulerConfig.from_dict(data.get("scheduler", {})),
            data=DataConfig.from_dict(data.get("data", {})),
            remat=RematConfig.from_dict(data.get("remat", {})),
            checkpoint=CheckpointConfig.from_dict(data.get("checkpoint", {})),
            z_loss_coef=float(data.get("z_loss_coef", 1e-4)),
            label_smoothing=float(data.get("label_smoothing", 0.0)),
            mtp_loss_coef=float(data.get("mtp_loss_coef", 0.1)),
            moe_aux_loss_coef=float(data.get("moe_aux_loss_coef", 0.01)),
            eval_every=int(data.get("eval_every", 25)),
            log_every=int(data.get("log_every", 1)),
            dtype=data.get("dtype", "bfloat16"),
            seed=int(data.get("seed", 42)),
        )


@dataclass
class FineTuneConfig:
    """SFT / LoRA / rsLoRA / DoRA / LoRA+ / QLoRA / MoE-LoRA fine-tuning configuration."""

    model_cfg: dict[str, Any] = field(default_factory=dict)
    base_model_path: Optional[str] = None
    method: Literal["full", "lora", "rslora", "dora", "loraplus", "qlora", "moe_lora"] = "lora"
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(learning_rate=2e-4))
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    remat: RematConfig = field(default_factory=RematConfig)
    checkpoint: CheckpointConfig = field(default_factory=lambda: CheckpointConfig(adapter_only=True))
    z_loss_coef: float = 0.0
    label_smoothing: float = 0.0
    eval_every: int = 20
    early_stopping_patience: int = 0
    merge_on_finish: bool = False
    log_every: int = 1
    dtype: Literal["float32", "bfloat16"] = "bfloat16"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.method != "full" and self.lora.variant != self.method:
            self.lora = LoRAConfig(
                variant=self.method,
                rank=self.lora.rank,
                alpha=self.lora.alpha,
                dropout=self.lora.dropout,
                use_rslora=(self.method == "rslora") or self.lora.use_rslora,
                use_dora=(self.method == "dora") or self.lora.use_dora,
                loraplus_lr_ratio=self.lora.loraplus_lr_ratio,
                qlora_bits=4 if self.method == "qlora" else self.lora.qlora_bits,
                qlora_group_size=self.lora.qlora_group_size,
                qlora_hadamard=self.lora.qlora_hadamard,
                moe_lora=(self.method == "moe_lora") or self.lora.moe_lora,
                unfreeze_norms=self.lora.unfreeze_norms,
                unfreeze_router=self.lora.unfreeze_router,
                target_modules=self.lora.target_modules,
                modules_to_save=self.lora.modules_to_save,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_cfg": dict(self.model_cfg),
            "base_model_path": self.base_model_path,
            "method": self.method,
            "lora": self.lora.to_dict(),
            "optimizer": self.optimizer.to_dict(),
            "scheduler": self.scheduler.to_dict(),
            "data": self.data.to_dict(),
            "remat": self.remat.to_dict(),
            "checkpoint": self.checkpoint.to_dict(),
            "z_loss_coef": self.z_loss_coef,
            "label_smoothing": self.label_smoothing,
            "eval_every": self.eval_every,
            "early_stopping_patience": self.early_stopping_patience,
            "merge_on_finish": self.merge_on_finish,
            "log_every": self.log_every,
            "dtype": self.dtype,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FineTuneConfig":
        return cls(
            model_cfg=dict(data.get("model_cfg", {})),
            base_model_path=data.get("base_model_path"),
            method=data.get("method", "lora"),
            lora=LoRAConfig.from_dict(data.get("lora", {})),
            optimizer=OptimizerConfig.from_dict(data.get("optimizer", {})),
            scheduler=SchedulerConfig.from_dict(data.get("scheduler", {})),
            data=DataConfig.from_dict(data.get("data", {})),
            remat=RematConfig.from_dict(data.get("remat", {})),
            checkpoint=CheckpointConfig.from_dict(data.get("checkpoint", {})),
            z_loss_coef=float(data.get("z_loss_coef", 0.0)),
            label_smoothing=float(data.get("label_smoothing", 0.0)),
            eval_every=int(data.get("eval_every", 20)),
            early_stopping_patience=int(data.get("early_stopping_patience", 0)),
            merge_on_finish=bool(data.get("merge_on_finish", False)),
            log_every=int(data.get("log_every", 1)),
            dtype=data.get("dtype", "bfloat16"),
            seed=int(data.get("seed", 42)),
        )


@dataclass
class PostTrainConfig:
    """Post-training configuration (DPO, SimPO, ORPO, IPO, KTO, GRPO, RLOO, Distillation)."""

    model_cfg: dict[str, Any] = field(default_factory=dict)
    base_model_path: Optional[str] = None
    method: Literal["dpo", "cdpo", "simpo", "orpo", "ipo", "kto", "grpo", "rloo", "distill"] = "dpo"
    use_lora: bool = False
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(learning_rate=5e-5))
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    remat: RematConfig = field(default_factory=RematConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    # Preference alignment
    beta: float = 0.1
    label_smoothing: float = 0.0  # cDPO smoothing
    simpo_gamma: float = 0.5
    orpo_lambda: float = 0.1
    kto_lambda_d: float = 1.0
    kto_lambda_u: float = 1.0
    precompute_ref_logprobs: bool = True
    # RLVR / GRPO / RLOO
    group_size: int = 4
    max_new_tokens: int = 32
    temperature: float = 1.0
    grpo_eps_low: float = 0.2
    grpo_eps_high: float = 0.2     # Set > eps_low (e.g. 0.28) for DAPO asymmetric clipping
    grpo_beta_kl: float = 0.04
    dr_grpo: bool = False
    verifier_name: str = "exact_match"
    # Distillation
    kd_mode: Literal["forward_kl", "reverse_kl", "jsd"] = "forward_kl"
    kd_temperature: float = 2.0
    kd_alpha: float = 0.5
    log_every: int = 1
    dtype: Literal["float32", "bfloat16"] = "bfloat16"
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_cfg": dict(self.model_cfg),
            "base_model_path": self.base_model_path,
            "method": self.method,
            "use_lora": self.use_lora,
            "lora": self.lora.to_dict(),
            "optimizer": self.optimizer.to_dict(),
            "scheduler": self.scheduler.to_dict(),
            "data": self.data.to_dict(),
            "remat": self.remat.to_dict(),
            "checkpoint": self.checkpoint.to_dict(),
            "beta": self.beta,
            "label_smoothing": self.label_smoothing,
            "simpo_gamma": self.simpo_gamma,
            "orpo_lambda": self.orpo_lambda,
            "kto_lambda_d": self.kto_lambda_d,
            "kto_lambda_u": self.kto_lambda_u,
            "precompute_ref_logprobs": self.precompute_ref_logprobs,
            "group_size": self.group_size,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "grpo_eps_low": self.grpo_eps_low,
            "grpo_eps_high": self.grpo_eps_high,
            "grpo_beta_kl": self.grpo_beta_kl,
            "dr_grpo": self.dr_grpo,
            "verifier_name": self.verifier_name,
            "kd_mode": self.kd_mode,
            "kd_temperature": self.kd_temperature,
            "kd_alpha": self.kd_alpha,
            "log_every": self.log_every,
            "dtype": self.dtype,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PostTrainConfig":
        return cls(
            model_cfg=dict(data.get("model_cfg", {})),
            base_model_path=data.get("base_model_path"),
            method=data.get("method", "dpo"),
            use_lora=bool(data.get("use_lora", False)),
            lora=LoRAConfig.from_dict(data.get("lora", {})),
            optimizer=OptimizerConfig.from_dict(data.get("optimizer", {})),
            scheduler=SchedulerConfig.from_dict(data.get("scheduler", {})),
            data=DataConfig.from_dict(data.get("data", {})),
            remat=RematConfig.from_dict(data.get("remat", {})),
            checkpoint=CheckpointConfig.from_dict(data.get("checkpoint", {})),
            beta=float(data.get("beta", 0.1)),
            label_smoothing=float(data.get("label_smoothing", 0.0)),
            simpo_gamma=float(data.get("simpo_gamma", 0.5)),
            orpo_lambda=float(data.get("orpo_lambda", 0.1)),
            kto_lambda_d=float(data.get("kto_lambda_d", 1.0)),
            kto_lambda_u=float(data.get("kto_lambda_u", 1.0)),
            precompute_ref_logprobs=bool(data.get("precompute_ref_logprobs", True)),
            group_size=int(data.get("group_size", 4)),
            max_new_tokens=int(data.get("max_new_tokens", 32)),
            temperature=float(data.get("temperature", 1.0)),
            grpo_eps_low=float(data.get("grpo_eps_low", 0.2)),
            grpo_eps_high=float(data.get("grpo_eps_high", 0.2)),
            grpo_beta_kl=float(data.get("grpo_beta_kl", 0.04)),
            dr_grpo=bool(data.get("dr_grpo", False)),
            verifier_name=str(data.get("verifier_name", "exact_match")),
            kd_mode=data.get("kd_mode", "forward_kl"),
            kd_temperature=float(data.get("kd_temperature", 2.0)),
            kd_alpha=float(data.get("kd_alpha", 0.5)),
            log_every=int(data.get("log_every", 1)),
            dtype=data.get("dtype", "bfloat16"),
            seed=int(data.get("seed", 42)),
        )


# ---------------------------------------------------------------------------
# TPU v6e-1 HBM Memory Estimator & Auto-Tuning Recommender
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MemoryEstimate:
    """Detailed HBM footprint breakdown in GiB."""

    total_params: int
    trainable_params: int
    weights_gib: float
    master_weights_gib: float
    grads_gib: float
    optimizer_state_gib: float
    activations_gib: float
    logits_gib: float
    reference_model_gib: float
    runtime_overhead_gib: float
    total_gib: float
    hbm_budget_gib: float
    fits: bool
    headroom_gib: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AutoTuneRecommendation:
    """Recommended TPU v6e-1 training configuration that fits inside HBM."""

    method: str
    optimizer: str
    opt_state_bits: int
    remat: str
    chunked_ce: bool
    ce_chunk_size: int
    microbatch_size: int
    grad_accum_steps: int
    lora_rank: int
    estimate: MemoryEstimate
    notes: Tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["estimate"] = self.estimate.to_dict()
        d["notes"] = list(self.notes)
        return d


def _extract_arch_dims(model_cfg: Any) -> dict[str, Any]:
    """Read architecture dims from either a dict or a dataclass/object."""
    if isinstance(model_cfg, dict):
        get = model_cfg.get
    else:
        get = lambda k, default=None: getattr(model_cfg, k, default)  # noqa: E731

    hidden = int(get("hidden_size", 4096))
    layers = int(get("num_hidden_layers", 32))
    vocab = int(get("vocab_size", 128256))
    n_heads = int(get("num_attention_heads", max(1, hidden // 128)))
    n_kv = int(get("num_key_value_heads", n_heads))
    head_dim = int(get("head_dim", hidden // max(1, n_heads)))
    inter = int(get("intermediate_size", int(hidden * 8 / 3)))
    use_moe = bool(get("use_moe", False) or int(get("num_experts", 0) or 0) > 1)
    n_experts = int(get("num_experts", 1 if not use_moe else 8))
    top_k = int(get("num_experts_per_tok", 1 if not use_moe else 2))
    moe_inter = int(get("moe_intermediate_size", inter))
    tie = bool(get("tie_word_embeddings", False))
    return {
        "hidden": hidden,
        "layers": layers,
        "vocab": vocab,
        "n_heads": n_heads,
        "n_kv": n_kv,
        "head_dim": head_dim,
        "inter": inter,
        "use_moe": use_moe,
        "n_experts": max(1, n_experts),
        "top_k": max(1, top_k),
        "moe_inter": moe_inter,
        "tie": tie,
    }


def _estimate_param_counts(
    dims: dict[str, Any],
    *,
    method: str,
    lora_rank: int,
) -> Tuple[int, int]:
    h = dims["hidden"]
    l = dims["layers"]
    v = dims["vocab"]
    nh = dims["n_heads"]
    nkv = dims["n_kv"]
    hd = dims["head_dim"]

    embed = v * h
    lm_head = 0 if dims["tie"] else v * h
    q_p = h * (nh * hd)
    k_p = h * (nkv * hd)
    v_p = h * (nkv * hd)
    o_p = (nh * hd) * h
    attn_p = q_p + k_p + v_p + o_p
    norm_p = 2 * h

    if dims["use_moe"]:
        ffn_p = dims["n_experts"] * 3 * h * dims["moe_inter"] + h * dims["n_experts"]
    else:
        ffn_p = 3 * h * dims["inter"]

    total_params = embed + lm_head + l * (attn_p + ffn_p + norm_p) + h

    if method == "full":
        trainable_params = total_params
    else:
        # LoRA/rsLoRA/DoRA/LoRA+/QLoRA/MoE-LoRA on attention + FFN projections
        r = max(1, int(lora_rank))
        attn_lora = (
            r * (h + nh * hd)
            + r * (h + nkv * hd)
            + r * (h + nkv * hd)
            + r * (nh * hd + h)
        )
        if method == "moe_lora" and dims["use_moe"]:
            ffn_lora = dims["n_experts"] * 3 * r * (h + dims["moe_inter"])
        elif dims["use_moe"]:
            ffn_lora = 3 * r * (h + dims["moe_inter"])
        else:
            ffn_lora = 3 * r * (h + dims["inter"])
        trainable_params = l * (attn_lora + ffn_lora)
        if method == "dora":
            # Per-output-channel magnitude vectors
            out_ch = (nh * hd) + 2 * (nkv * hd) + h + 2 * dims["inter"] + h
            trainable_params += l * out_ch

    return int(total_params), int(trainable_params)


def estimate_training_memory_gb(
    model_cfg: Any,
    *,
    mode: Literal["pretrain", "finetune", "posttrain"] = "finetune",
    method: str = "full",
    batch_size: int = 1,
    seq_len: int = 2048,
    grad_accum: int = 1,  # noqa: ARG001 - kept for API clarity
    optimizer: Literal["adamw", "muon", "adafactor", "lion"] = "adamw",
    opt_state_bits: Literal[32, 16, 8] = 32,
    master_weights_fp32: bool = True,
    lora_rank: int = 16,
    remat: Literal["none", "full", "dots_with_no_batch_dims", "nothing_saveable"] = "full",
    chunked_ce: bool = True,
    ce_chunk_size: int = 256,
    precompute_ref_logprobs: bool = True,
    hbm_budget_gib: float = TPU_V6E1_USABLE_HBM_GIB,
) -> MemoryEstimate:
    """Estimate peak TPU v6e-1 HBM usage (GiB) for pre-training, fine-tuning, or post-training."""
    dims = _extract_arch_dims(model_cfg)
    total_params, trainable_params = _estimate_param_counts(dims, method=method, lora_rank=lora_rank)
    gib = float(1024**3)

    # Base model weights: QLoRA stores 4-bit (~0.55 bytes/param incl. scales/offsets)
    if method == "qlora":
        base_bytes = total_params * 0.5625
        weights_gib = (base_bytes + trainable_params * 2.0) / gib
    else:
        weights_gib = (total_params * 2.0) / gib  # BF16

    master_weights_gib = (trainable_params * 4.0 / gib) if master_weights_fp32 else 0.0
    grads_gib = (trainable_params * 2.0) / gib  # BF16 gradients

    # Optimizer state bytes per trainable parameter
    bytes_per_state = opt_state_bits / 8.0
    if optimizer == "adamw":
        # m + v (+ tiny per-block scale overhead for INT8)
        opt_bpp = 2.0 * bytes_per_state + (0.0625 if opt_state_bits == 8 else 0.0)
    elif optimizer == "muon":
        # 1 momentum buffer + small fallback margin
        opt_bpp = bytes_per_state * 1.1
    elif optimizer == "lion":
        opt_bpp = bytes_per_state
    elif optimizer == "adafactor":
        # Row/col factored second moments << full tensor
        opt_bpp = 0.25 * bytes_per_state + 0.1
    else:
        opt_bpp = 2.0 * bytes_per_state
    optimizer_state_gib = (trainable_params * opt_bpp) / gib

    # Activation memory (BF16 bytes)
    b = max(1, int(batch_size))
    t = max(1, int(seq_len))
    h = dims["hidden"]
    l = dims["layers"]
    inter = dims["moe_inter"] if dims["use_moe"] else dims["inter"]
    nh = dims["n_heads"]

    if remat == "none":
        # Full saved activations: attn qkv + scores/probs + MLP intermediates
        act_per_layer = b * t * (10 * h + 4 * inter + 2 * nh * t) * 2.0
        activations_gib = (l * act_per_layer) / gib
    elif remat == "dots_with_no_batch_dims":
        act_per_layer = b * t * (4 * h + inter) * 2.0
        activations_gib = (l * act_per_layer) / gib
    else:
        # "full" / "nothing_saveable": only layer boundary residual checkpoints + 1 recomputed layer
        boundary = l * b * t * h * 2.0
        one_layer = b * t * (10 * h + 4 * inter) * 2.0
        activations_gib = (boundary + one_layer) / gib

    # Logits HBM: naive [B, T, V] fp32 vs chunked [chunk, V] fp32
    v = dims["vocab"]
    if chunked_ce:
        logits_bytes = min(b * t, max(1, int(ce_chunk_size))) * v * 4.0 * 2.0
    else:
        logits_bytes = b * t * v * 4.0 * 2.0  # fwd + bwd grad copy
    logits_gib = logits_bytes / gib

    # Reference model residency for DPO/IPO/KTO/GRPO/Distill
    needs_ref = mode == "posttrain" and method not in ("simpo", "orpo")
    if needs_ref and not precompute_ref_logprobs:
        reference_model_gib = weights_gib
    else:
        reference_model_gib = 0.0

    # XLA executable / workspace / scratch buffer overhead
    runtime_overhead_gib = 1.25

    total_gib = (
        weights_gib
        + master_weights_gib
        + grads_gib
        + optimizer_state_gib
        + activations_gib
        + logits_gib
        + reference_model_gib
        + runtime_overhead_gib
    )
    headroom_gib = hbm_budget_gib - total_gib
    return MemoryEstimate(
        total_params=total_params,
        trainable_params=trainable_params,
        weights_gib=round(weights_gib, 4),
        master_weights_gib=round(master_weights_gib, 4),
        grads_gib=round(grads_gib, 4),
        optimizer_state_gib=round(optimizer_state_gib, 4),
        activations_gib=round(activations_gib, 4),
        logits_gib=round(logits_gib, 4),
        reference_model_gib=round(reference_model_gib, 4),
        runtime_overhead_gib=round(runtime_overhead_gib, 4),
        total_gib=round(total_gib, 4),
        hbm_budget_gib=round(hbm_budget_gib, 4),
        fits=(total_gib <= hbm_budget_gib),
        headroom_gib=round(headroom_gib, 4),
    )


def recommend_tpu_v6e_config(
    model_cfg: Any,
    *,
    mode: Literal["pretrain", "finetune", "posttrain"] = "finetune",
    method: str = "lora",
    seq_len: int = 2048,
    target_global_batch: int = 32,
    hbm_budget_gib: float = TPU_V6E1_USABLE_HBM_GIB,
) -> AutoTuneRecommendation:
    """Search memory-efficient settings to fit a model comfortably inside TPU v6e-1 HBM."""
    notes: list[str] = []
    candidates = [
        (method, "adamw", 32, "full", 256),
        (method, "adamw", 8, "full", 256),
        (method, "adafactor", 16, "nothing_saveable", 128),
    ]
    if method == "full":
        candidates.extend([
            ("lora", "adamw", 32, "full", 256),
            ("qlora", "adamw", 8, "nothing_saveable", 128),
        ])
    elif method in ("lora", "rslora", "dora", "loraplus", "moe_lora"):
        candidates.append(("qlora", "adamw", 8, "nothing_saveable", 128))

    best: Optional[AutoTuneRecommendation] = None
    for cand_method, opt, bits, remat, ce_chunk in candidates:
        lora_rank = 16 if cand_method != "full" else 0
        for mb in (16, 8, 4, 2, 1):
            est = estimate_training_memory_gb(
                model_cfg,
                mode=mode,
                method=cand_method,
                batch_size=mb,
                seq_len=seq_len,
                optimizer=opt,
                opt_state_bits=bits,
                lora_rank=lora_rank or 16,
                remat=remat,
                chunked_ce=True,
                ce_chunk_size=ce_chunk,
                hbm_budget_gib=hbm_budget_gib,
            )
            if est.fits:
                ga = max(1, math.ceil(target_global_batch / mb))
                if cand_method != method:
                    notes.append(f"Auto-switched method '{method}' -> '{cand_method}' to fit HBM.")
                if bits == 8:
                    notes.append("Enabled INT8 blockwise optimizer states (4x lower state HBM).")
                if remat in ("full", "nothing_saveable"):
                    notes.append(f"Enabled activation checkpointing (remat='{remat}').")
                notes.append(f"Enabled chunked cross-entropy (chunk_size={ce_chunk}) for O(chunk*V) logits.")
                best = AutoTuneRecommendation(
                    method=cand_method,
                    optimizer=opt,
                    opt_state_bits=bits,
                    remat=remat,
                    chunked_ce=True,
                    ce_chunk_size=ce_chunk,
                    microbatch_size=mb,
                    grad_accum_steps=ga,
                    lora_rank=lora_rank,
                    estimate=est,
                    notes=tuple(notes),
                )
                return best

    # Fallback: smallest possible footprint even if oversized
    est = estimate_training_memory_gb(
        model_cfg,
        mode=mode,
        method="qlora",
        batch_size=1,
        seq_len=seq_len,
        optimizer="adafactor",
        opt_state_bits=8,
        lora_rank=8,
        remat="nothing_saveable",
        chunked_ce=True,
        ce_chunk_size=64,
        hbm_budget_gib=hbm_budget_gib,
    )
    notes.append("WARNING: Model exceeds single TPU v6e-1 31.24 GiB HBM even with QLoRA + Adafactor.")
    notes.append("Consider shorter seq_len, lower LoRA rank, or multi-chip sharding.")
    return AutoTuneRecommendation(
        method="qlora",
        optimizer="adafactor",
        opt_state_bits=8,
        remat="nothing_saveable",
        chunked_ce=True,
        ce_chunk_size=64,
        microbatch_size=1,
        grad_accum_steps=max(1, target_global_batch),
        lora_rank=8,
        estimate=est,
        notes=tuple(notes),
    )
