"""
Training PPI models using mask and binary classification losses.
"""
import os
import importlib
import importlib.util
from pathlib import Path
from contextlib import nullcontext
from datasets import Dataset
from torch.utils.data import WeightedRandomSampler,DataLoader,SubsetRandomSampler
from torch.utils.data import RandomSampler
from sentence_transformers import LoggingHandler, util
from sentence_transformers import InputExample
import logging
from datetime import datetime
import numpy as np
import argparse

from torch.distributed import init_process_group, destroy_process_group
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch
import random
import math
import sys
import time
import warnings
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoConfig
from transformers import AutoModel,AutoModelForMaskedLM
from transformers import EsmTokenizer, EsmForMaskedLM
from transformers import DataCollatorForLanguageModeling
from transformers.utils import logging as hf_logging
from sentence_transformers import SentenceTransformer, util

from typing import Dict, Type, Callable, List, NamedTuple, Optional
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
import csv
import torch.nn.functional as F
from tqdm import tqdm
from utils.ddp import ddp_setup
from utils.data_load import load_train_objs, load_val_objs


import warnings
warnings.filterwarnings("ignore", message="Be aware, overflowing tokens are not returned.*")


logger = logging.getLogger(__name__)

_SDPA_PROBE_STATE = {
    "enabled": False,
    "patched": False,
    "calls": 0,
    "max_print": 5,
}


def _is_log_enabled(rank: int, rank0_only_log: bool) -> bool:
    return (rank == 0) or (not rank0_only_log)


def _configure_sdpa_backends(rank: int, rank0_only_log: bool) -> None:
    if not torch.cuda.is_available():
        return
    backends_cuda = getattr(torch.backends, "cuda", None)
    if backends_cuda is None:
        return
    for fn_name in ["enable_flash_sdp", "enable_mem_efficient_sdp", "enable_math_sdp"]:
        fn = getattr(backends_cuda, fn_name, None)
        if callable(fn):
            fn(True)
    if _is_log_enabled(rank, rank0_only_log):
        logger.info("Configured torch SDPA backends: flash/mem_efficient/math all enabled.")


def _force_model_sdpa(model: nn.Module) -> None:
    for obj in [model, getattr(model, "esm", None), getattr(model, "base_model", None)]:
        cfg = getattr(obj, "config", None)
        if cfg is None:
            continue
        try:
            setattr(cfg, "attn_implementation", "sdpa")
        except Exception:
            pass
        try:
            setattr(cfg, "_attn_implementation", "sdpa")
        except Exception:
            pass


def _setup_sdpa_probe(enable: bool, max_print: int, rank: int, rank0_only_log: bool) -> None:
    _SDPA_PROBE_STATE["enabled"] = bool(enable)
    _SDPA_PROBE_STATE["max_print"] = max(0, int(max_print))
    if not _SDPA_PROBE_STATE["enabled"]:
        return

    sdpa_fn = getattr(F, "scaled_dot_product_attention", None)
    if sdpa_fn is None:
        if _is_log_enabled(rank, rank0_only_log):
            logger.warning("SDPA probe enabled but torch.nn.functional.scaled_dot_product_attention is unavailable.")
        return

    if _is_log_enabled(rank, rank0_only_log):
        logger.info("SDPA probe enabled: torch=%s cuda_available=%s", torch.__version__, torch.cuda.is_available())
        if torch.cuda.is_available():
            backends_cuda = getattr(torch.backends, "cuda", None)
            if backends_cuda is not None:
                for fn_name in ["flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "is_flash_attention_available"]:
                    fn = getattr(backends_cuda, fn_name, None)
                    if callable(fn):
                        try:
                            logger.info("SDPA backend: %s=%s", fn_name, fn())
                        except Exception as exc:
                            logger.warning("SDPA backend query failed: %s (%s)", fn_name, exc)
        logger.info("flash_attn installed: %s", importlib.util.find_spec("flash_attn") is not None)

    if _SDPA_PROBE_STATE["patched"]:
        return

    def _wrapped_sdpa(*args, **kwargs):
        _SDPA_PROBE_STATE["calls"] += 1
        call_idx = _SDPA_PROBE_STATE["calls"]
        if _is_log_enabled(rank, rank0_only_log) and call_idx <= _SDPA_PROBE_STATE["max_print"]:
            q = args[0] if len(args) > 0 else None
            k = args[1] if len(args) > 1 else None
            v = args[2] if len(args) > 2 else None
            logger.info(
                "SDPA call=%s q=%s k=%s v=%s dtype=%s device=%s",
                call_idx,
                tuple(q.shape) if isinstance(q, torch.Tensor) else None,
                tuple(k.shape) if isinstance(k, torch.Tensor) else None,
                tuple(v.shape) if isinstance(v, torch.Tensor) else None,
                str(q.dtype) if isinstance(q, torch.Tensor) else None,
                str(q.device) if isinstance(q, torch.Tensor) else None,
            )
        return sdpa_fn(*args, **kwargs)

    F.scaled_dot_product_attention = _wrapped_sdpa
    _SDPA_PROBE_STATE["patched"] = True


def _log_sdpa_probe_summary(rank: int, rank0_only_log: bool) -> None:
    if not _SDPA_PROBE_STATE["enabled"]:
        return
    if _is_log_enabled(rank, rank0_only_log):
        logger.info("SDPA probe summary: calls=%s patched=%s", _SDPA_PROBE_STATE["calls"], _SDPA_PROBE_STATE["patched"])


def _default_saprot_project_root() -> str:
    # train script is in PLMinteract/, SaProt is sibling directory under repo root.
    return str((Path(__file__).resolve().parents[1] / "SaProt").resolve())


def _load_saprot_backbone_from_original_code(
    checkpoint: str,
    saprot_project_root: str,
    extra_config: Optional[Dict] = None,
):
    saprot_root = str(Path(saprot_project_root).resolve())
    base_py = Path(saprot_root) / "model" / "saprot" / "base.py"
    if not base_py.exists():
        raise FileNotFoundError(f"SaProt original base file not found: {base_py}")

    if saprot_root not in sys.path:
        sys.path.insert(0, saprot_root)

    # Resolve namespace collision: this training file already imports PLMinteract/utils as `utils`,
    # while SaProt original code imports `utils.lr_scheduler`.
    saprot_utils_dir = Path(saprot_root) / "utils"
    saprot_lr_scheduler = saprot_utils_dir / "lr_scheduler.py"
    existing_utils_pkg = sys.modules.get("utils")
    if existing_utils_pkg is not None and hasattr(existing_utils_pkg, "__path__"):
        utils_pkg_paths = [str(p) for p in list(existing_utils_pkg.__path__)]
        if str(saprot_utils_dir) not in utils_pkg_paths:
            existing_utils_pkg.__path__ = [str(saprot_utils_dir)] + utils_pkg_paths
    if "utils.lr_scheduler" not in sys.modules and saprot_lr_scheduler.exists():
        lr_spec = importlib.util.spec_from_file_location("utils.lr_scheduler", str(saprot_lr_scheduler))
        if lr_spec is not None and lr_spec.loader is not None:
            lr_module = importlib.util.module_from_spec(lr_spec)
            sys.modules["utils.lr_scheduler"] = lr_module
            lr_spec.loader.exec_module(lr_module)

    try:
        base_module = importlib.import_module("model.saprot.base")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import SaProt original module model.saprot.base from {saprot_root}. "
            f"Please verify dependencies for the SaProt project are installed."
        ) from exc
    SaprotBaseModel = getattr(base_module, "SaprotBaseModel")

    class _SaProtLoader(SaprotBaseModel):
        def __init__(self, config_path: str, local_extra_config: Optional[Dict] = None):
            scheduler_cfg = {
                "init_lr": 0.0,
                "max_lr": 1e-4,
                "final_lr": 1e-5,
                "warmup_steps": 1,
                "start_decay_after_n_steps": 2,
                "end_decay_after_n_steps": 3,
                "on_use": False,
            }
            super().__init__(
                task="lm",
                config_path=config_path,
                extra_config=local_extra_config or {},
                load_pretrained=True,
                freeze_backbone=False,
                lr_scheduler_kwargs=scheduler_cfg,
                optimizer_kwargs={},
                save_path=None,
                save_weights_only=True,
            )

        def initialize_metrics(self, stage: str) -> Dict:
            return {}

        def forward(self, *args, **kwargs):
            raise NotImplementedError("Loader class only initializes SaProt backbone.")

        def loss_func(self, stage: str, outputs, labels) -> torch.Tensor:
            raise NotImplementedError("Loader class only initializes SaProt backbone.")

    requested_attn = (extra_config or {}).get("attn_implementation", "")
    try:
        loader = _SaProtLoader(config_path=checkpoint, local_extra_config=extra_config)
    except Exception as exc:
        msg = str(exc)
        sdpa_unsupported = "does not support an attention implementation through torch.nn.functional.scaled_dot_product_attention" in msg
        if requested_attn == "sdpa" and sdpa_unsupported:
            logger.warning(
                "SaProt backbone (EsmForMaskedLM) does not support attn_implementation=sdpa in current transformers build; fallback to eager."
            )
            retry_extra = dict(extra_config or {})
            retry_extra["attn_implementation"] = "eager"
            loader = _SaProtLoader(config_path=checkpoint, local_extra_config=retry_extra)
        else:
            raise RuntimeError(
                f"Failed to initialize SaProt backbone via original code at {saprot_root} with checkpoint {checkpoint}."
            ) from exc
    return loader.model, loader.tokenizer


_HF_OVERFLOW_WARNING_SUBSTR = "overflowing tokens are not returned for the setting you have chosen"


class _IgnoreOverflowingTokensWarning(logging.Filter):
    """Keep transformers logs except the known longest_first overflow message."""
    def filter(self, record: logging.LogRecord) -> bool:
        return _HF_OVERFLOW_WARNING_SUBSTR not in record.getMessage().lower()


def _install_hf_overflow_warning_filter() -> None:
    filt = _IgnoreOverflowingTokensWarning()
    for logger_name in (
        "transformers",
        "transformers.tokenization_utils_base",
        "transformers.tokenization_utils_fast",
    ):
        target_logger = logging.getLogger(logger_name)
        if not any(isinstance(existing, _IgnoreOverflowingTokensWarning) for existing in target_logger.filters):
            target_logger.addFilter(filt)


def _suppress_hf_overflow_warning() -> None:
    _install_hf_overflow_warning_filter()
    warnings.filterwarnings(
        "ignore",
        message=r".*overflowing tokens are not returned for the setting you have chosen.*",
    )
    try:
        import transformers.tokenization_utils_base as _tub
        for fn_name in ("warning", "warning_advice"):
            fn = getattr(_tub.logger, fn_name, None)
            wrapped_flag = f"_overflow_suppressed_{fn_name}"
            if fn is None or getattr(fn, wrapped_flag, False):
                continue

            def _wrap(orig_fn):
                def _wrapped(msg, *args, **kwargs):
                    text = str(msg).lower()
                    if _HF_OVERFLOW_WARNING_SUBSTR in text:
                        return
                    return orig_fn(msg, *args, **kwargs)

                setattr(_wrapped, wrapped_flag, True)
                return _wrapped

            setattr(_tub.logger, fn_name, _wrap(fn))
    except Exception:
        pass


def _dataloader_worker_init_fn(_worker_id: int) -> None:
    _suppress_hf_overflow_warning()
    try:
        hf_logging.set_verbosity_error()
    except Exception:
        pass


_suppress_hf_overflow_warning()


def _average_precision_binary(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
  y_true = y_true.detach().to(dtype=torch.int64).view(-1)
  y_score = y_score.detach().to(dtype=torch.float32).view(-1)
  n = y_true.numel()
  if n == 0:
    return float("nan")
  total_pos = int(y_true.sum().item())
  if total_pos == 0:
    return float("nan")
  order = torch.argsort(y_score, descending=True)
  y_sorted = y_true[order]
  tp_cum = torch.cumsum(y_sorted, dim=0).to(dtype=torch.float32)
  denom = torch.arange(1, n + 1, device=y_true.device, dtype=torch.float32)
  precision = tp_cum / denom
  ap = float((precision * y_sorted.to(dtype=torch.float32)).sum().item() / total_pos)
  return ap


def _build_lm_examples(features: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
    batch_size = int(features["input_ids"].size(0))
    has_attention_mask = "attention_mask" in features
    has_special_tokens_mask = "special_tokens_mask" in features
    examples: List[Dict[str, torch.Tensor]] = []
    for i in range(batch_size):
        sample = {"input_ids": features["input_ids"][i]}
        if has_attention_mask:
            sample["attention_mask"] = features["attention_mask"][i]
        if has_special_tokens_mask:
            sample["special_tokens_mask"] = features["special_tokens_mask"][i]
        examples.append(sample)
    return examples


class SmartBatchingCollator:
    def __init__(self, tokenizer, max_length: int, num_labels: int, backbone_type: str = "esm2", saprot_seq_mode: str = "aa_hash"):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_labels = num_labels
        self.backbone_type = backbone_type
        self.saprot_seq_mode = saprot_seq_mode

    def __call__(self, batch):
        texts = [[] for _ in range(len(batch[0].texts))]
        labels = []

        for example in batch:
            for idx, text in enumerate(example.texts):
                texts[idx].append(text.strip())
            labels.append(example.label)

        if self.backbone_type == "saprot" and self.saprot_seq_mode == "aa_hash":
            def _to_saprot_seq(seq: str) -> str:
                seq = seq.strip().upper()
                return "".join([f"{aa}#" for aa in seq if aa and aa != " "])
            texts = [[_to_saprot_seq(t) for t in col] for col in texts]

        tokenized = self.tokenizer(
            *texts,
            padding=True,
            truncation='longest_first',
            return_tensors="pt",
            max_length=self.max_length,
            return_special_tokens_mask=True,
            return_overflowing_tokens=False,
            verbose=False,
        )
        labels = torch.tensor(labels, dtype=torch.float if self.num_labels == 1 else torch.long)
        return tokenized, labels


class PLMinteract(nn.Module):
  def __init__(self,checkpoint,num_labels,config,device,embedding_size,weight_loss_class,weight_loss_mlm,backbone_type:str="esm2",class_pos_weight:float=10.0, preloaded_mask_model: Optional[nn.Module] = None, force_sdpa: bool = True):
    super(PLMinteract,self).__init__()
    self.backbone_type = backbone_type
    if preloaded_mask_model is not None:
        self.esm_mask = preloaded_mask_model
    elif backbone_type == "saprot":
        self.esm_mask = EsmForMaskedLM.from_pretrained(checkpoint, config=config)
    else:
        self.esm_mask = AutoModelForMaskedLM.from_pretrained(checkpoint,config=config)
    if force_sdpa and backbone_type == "saprot" and preloaded_mask_model is None:
        _force_model_sdpa(self.esm_mask)
    cfg = getattr(self.esm_mask, "config", None)
    if cfg is not None:
        logger.info(
            "Backbone loaded: type=%s model_type=%s attn_implementation=%s _attn_implementation=%s",
            backbone_type,
            getattr(cfg, "model_type", None),
            getattr(cfg, "attn_implementation", None),
            getattr(cfg, "_attn_implementation", None),
        )
    self.embedding_size=embedding_size
    self.classifier = nn.Linear(embedding_size,1) # embedding_size
    self.num_labels=num_labels
    self.device=device
    self.weight_loss_class=weight_loss_class
    self.weight_loss_mlm=weight_loss_mlm
    self.register_buffer("pos_weight", torch.tensor([float(class_pos_weight)], dtype=torch.float32), persistent=False)
    self._freeze_unused_backbone_params()

  def _freeze_unused_backbone_params(self):
    frozen = 0
    if hasattr(self.esm_mask, "esm") and hasattr(self.esm_mask.esm, "contact_head"):
        for p in self.esm_mask.esm.contact_head.parameters():
            if p.requires_grad:
                p.requires_grad = False
                frozen += 1

    position_embedding_type = getattr(getattr(self.esm_mask, "config", None), "position_embedding_type", None)
    if position_embedding_type == "rotary" and hasattr(self.esm_mask, "esm") and hasattr(self.esm_mask.esm, "embeddings"):
        position_embeddings = getattr(self.esm_mask.esm.embeddings, "position_embeddings", None)
        if position_embeddings is not None:
            for p in position_embeddings.parameters():
                if p.requires_grad:
                    p.requires_grad = False
                    frozen += 1

    if frozen > 0:
        logger.info("froze %d backbone params that are unused in current objective", frozen)

  def forward(self, label, lm_batch):
    if isinstance(lm_batch, dict):
        lm_features = {k: v.to(self.device) for k, v in lm_batch.items()}
    else:
        for idx, lm_features in enumerate(lm_batch):
            lm_features = lm_features.to(self.device)
            break

    if hasattr(self.esm_mask, "esm") and hasattr(self.esm_mask, "lm_head"):
        backbone_inputs = {"input_ids": lm_features["input_ids"]}
        if "attention_mask" in lm_features:
            backbone_inputs["attention_mask"] = lm_features["attention_mask"]
        encoder_outputs = self.esm_mask.esm(**backbone_inputs, return_dict=True)
        sequence_output = encoder_outputs.last_hidden_state
        prediction_scores = self.esm_mask.lm_head(sequence_output)
        mlm_labels = lm_features.get("labels")
        if mlm_labels is not None:
            MLM_loss = F.cross_entropy(
                prediction_scores.view(-1, prediction_scores.size(-1)),
                mlm_labels.view(-1),
                ignore_index=-100,
            )
        else:
            MLM_loss = torch.tensor(0.0, device=self.device, dtype=sequence_output.dtype)
    else:
        outputs = self.esm_mask(**lm_features, return_dict=True, output_hidden_states=True)
        MLM_loss = outputs.loss if getattr(outputs, "loss", None) is not None else torch.tensor(0.0, device=self.device)
        if getattr(outputs, "hidden_states", None) is not None:
            sequence_output = outputs.hidden_states[-1]
        elif getattr(outputs, "last_hidden_state", None) is not None:
            sequence_output = outputs.last_hidden_state
        else:
            raise RuntimeError("Model output does not provide hidden states for classification head.")

    embedding=sequence_output[:,0,:] #cls token
    embedding = F.relu(embedding)
    logits = self.classifier(embedding)
    logits=logits.view(-1)

    labels_flat = label.view(-1).float() if self.num_labels == 1 else label.view(-1)
    if logits.numel() != labels_flat.numel():
        raise ValueError(f"logits/labels size mismatch: logits={tuple(logits.shape)} labels={tuple(labels_flat.shape)}")
    if self.num_labels == 1:
        loss = F.binary_cross_entropy_with_logits(logits, labels_flat, pos_weight=self.pos_weight)
    else:
        loss = F.cross_entropy(logits, labels_flat)
    loss_value= self.weight_loss_class * loss+ self.weight_loss_mlm * MLM_loss

    return loss_value, loss, MLM_loss,logits

''' The trianing code is modified based on the CrossEncoder function from the Sentence-Transformers library:
https://github.com/UKPLab/sentence-transformers/blob/master/sentence_transformers/cross_encoder/CrossEncoder.py
Original license: Apache License 2.0
'''

'''
The gradient_accumulation_steps in this code is inspired by https://github.com/huggingface/transformers/blob/main/examples/pytorch/language-modeling/run_mlm_no_trainer.py
Original license: Apache License 2.0
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#xx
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
'''
class CrossEncoder():
    def __init__(self, model_name:str, num_labels:int = None, max_length:int = None, tokenizer_args:Dict = {}, automodel_args:Dict = {}, default_activation_function = None, embedding_size:int=None,weight_loss_class:int=0,weight_loss_mlm:int=0,checkpoint :str=None, backbone_type:str="esm2", mlm_probability:float=0.22, saprot_seq_mode:str="aa_hash", class_pos_weight:float=10.0, saprot_use_original_code: bool = True, saprot_project_root: str = "", saprot_attn_implementation: str = "", rank0_only_log: bool = True, force_sdpa: bool = True):
        self.config = AutoConfig.from_pretrained(model_name)
        if 'SLURM_PROCID' in os.environ:
            os.environ['RANK'] = os.environ['SLURM_PROCID']
            self.rank  = int(os.environ['RANK'])
            gpus_per_node = int(os.environ['SLURM_GPUS_ON_NODE'])
            local_rank= self.rank - gpus_per_node * (self.rank // gpus_per_node)
            os.environ['LOCAL_RANK'] = str(local_rank)
            self.local_rank = int(os.environ['LOCAL_RANK'])
            self.device = torch.device("cuda", local_rank)
            self.master_process = self.rank == 0  # Main process does logging & checkpoints.
            self.num_processes = torch.distributed.get_world_size()
            self.checkpoint=checkpoint
        else:
            self.local_rank =  int(os.environ['LOCAL_RANK'])
            self.rank = int(os.environ["RANK"])
            self.device = torch.device("cuda", self.local_rank)
            self.master_process = self.rank == 0
            self.num_processes = torch.distributed.get_world_size()
            self.checkpoint=checkpoint

        classifier_trained = True
        if self.config.architectures is not None:
            classifier_trained = any([arch.endswith('ForSequenceClassification') for arch in self.config.architectures])

        if num_labels is None and not classifier_trained:
            num_labels = 1

        if num_labels is not None:
            self.config.num_labels = num_labels

        self.backbone_type = backbone_type
        self.saprot_seq_mode = saprot_seq_mode
        if backbone_type == "saprot" and force_sdpa and not saprot_attn_implementation:
            saprot_attn_implementation = "sdpa"
        preloaded_saprot_model = None
        if backbone_type == "saprot":
            if saprot_use_original_code:
                extra_config = {}
                if saprot_attn_implementation:
                    extra_config["attn_implementation"] = saprot_attn_implementation
                preloaded_saprot_model, self.tokenizer = _load_saprot_backbone_from_original_code(
                    checkpoint=model_name,
                    saprot_project_root=saprot_project_root,
                    extra_config=extra_config,
                )
                if self.master_process or not rank0_only_log:
                    loaded_cfg = getattr(preloaded_saprot_model, "config", None)
                    logger.info(
                        "Loaded SaProt backbone via original code: root=%s requested_attn=%s loaded_attn=%s loaded__attn=%s",
                        saprot_project_root,
                        saprot_attn_implementation if saprot_attn_implementation else "<default>",
                        getattr(loaded_cfg, "attn_implementation", None) if loaded_cfg is not None else None,
                        getattr(loaded_cfg, "_attn_implementation", None) if loaded_cfg is not None else None,
                    )
            else:
                self.tokenizer = EsmTokenizer.from_pretrained(model_name, **tokenizer_args)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_args)
        self.collator_fn = SmartBatchingCollator(
            tokenizer=self.tokenizer,
            max_length=max_length,
            num_labels=self.config.num_labels,
            backbone_type=backbone_type,
            saprot_seq_mode=saprot_seq_mode,
        )

        self.embedding_size = embedding_size
        self.max_length = max_length
        self.weight_loss_class=weight_loss_class
        self.weight_loss_mlm=weight_loss_mlm

        self.model = PLMinteract(
            model_name,
            self.config.num_labels,
            config=self.config,
            device=self.device,
            embedding_size=self.embedding_size,
            weight_loss_class=self.weight_loss_class,
            weight_loss_mlm=self.weight_loss_mlm,
            backbone_type=backbone_type,
            class_pos_weight=class_pos_weight,
            preloaded_mask_model=preloaded_saprot_model,
            force_sdpa=force_sdpa,
        )

        if(checkpoint!=None):
            load_checkpoint= torch.load(self.checkpoint,map_location='cpu')
            self.model.load_state_dict(load_checkpoint['model'])

        self.model = self.model.to(self.device)
        self.model = DDP(self.model, device_ids=[self.local_rank],find_unused_parameters=True)

        # mask language model training setting
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            elif self.tokenizer.cls_token is not None:
                self.tokenizer.pad_token = self.tokenizer.cls_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        self.data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm_probability=mlm_probability)

        if default_activation_function is not None:
            self.default_activation_function = default_activation_function
            try:
                self.config.sbert_ce_default_activation_function = util.fullname(self.default_activation_function)
            except Exception as e:
                logger.warning("Was not able to update config about the default_activation_function: {}".format(str(e)) )
        elif hasattr(self.config, 'sbert_ce_default_activation_function') and self.config.sbert_ce_default_activation_function is not None:
            self.default_activation_function = util.import_from_string(self.config.sbert_ce_default_activation_function)()
        else:
            self.default_activation_function = nn.Sigmoid() if self.config.num_labels == 1 else nn.Identity()

    def smart_batching_collate(self, batch):
        return self.collator_fn(batch)

    def train(self,args,
            train_dataloader: DataLoader,
            batch_size_train: int = 1,
            epochs: int = 1,
            loss_fct = None,
            activation_fct = nn.Identity(),
            scheduler: str = 'WarmupLinear',
            warmup_steps: int = 10000,
            optimizer_class: Type[Optimizer] = torch.optim.AdamW,
            optimizer_params: Dict[str, object] = {'lr': 2e-5},
            weight_decay: float = 0.01,
            output_path: str = None,
            max_grad_norm: float = 1,
            use_amp: bool = False,
            callback: Callable[[float, int, int], None] = None,
            show_progress_bar: bool = True,
            gradient_accumulation_steps: int=1,
            val_dataloader: Optional[DataLoader] = None,
            ):
        amp_autocast = nullcontext
        scaler = None
        if use_amp:
            try:
                from torch import amp as torch_amp
                amp_autocast = lambda: torch_amp.autocast(device_type="cuda")
                scaler = torch_amp.GradScaler("cuda")
            except (ImportError, AttributeError):
                from torch.cuda.amp import autocast as _autocast
                from torch.cuda.amp import GradScaler as _GradScaler
                amp_autocast = lambda: _autocast()
                scaler = _GradScaler()

        self.model = self.model.to(self.device)
        if output_path is not None and self.master_process:
            os.makedirs(output_path, exist_ok=True)

        gradient_accumulation_steps = max(1, int(gradient_accumulation_steps))
        num_update_steps_per_epoch = int(math.ceil(len(train_dataloader) / float(gradient_accumulation_steps)))
        num_train_steps = int(num_update_steps_per_epoch * epochs)

        param_optimizer = list(self.model.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': weight_decay},
            {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
        optimizer = optimizer_class(optimizer_grouped_parameters, **optimizer_params)

        if isinstance(scheduler, str):
            scheduler = SentenceTransformer._get_scheduler(optimizer, scheduler=scheduler, warmup_steps=warmup_steps, t_total=num_train_steps)

        if loss_fct is None:
            pos_weight = torch.tensor([10]).to(self.device)
            loss_fct = nn.BCEWithLogitsLoss(pos_weight= pos_weight) if self.config.num_labels == 1 else nn.CrossEntropyLoss()

       # Train!
        if self.master_process:
            logger.info("***** Running training *****")
            logger.info(f"  Num examples = {len(train_dataloader)}")
            logger.info(f"  Num Epochs = {args.epochs}")
            logger.info(f"  Instantaneous batch size per device = {batch_size_train}")
            logger.info(f"  Gradient Accumulation steps = {gradient_accumulation_steps}")

        completed_steps = 1
        training_steps = 0
        optimizer_steps = 0
        starting_epoch = 0

        train_log_steps = max(1, int(getattr(args, "train_log_steps", getattr(args, "log_steps", 128)) or 128))
        progress_log_steps = max(1, int(getattr(args, "progress_log_steps", train_log_steps) or train_log_steps))
        eval_steps = int(getattr(args, "eval_steps", 0) or 0)
        val_max_batches = int(getattr(args, "val_max_batches", 50) or 0)

        early_stop = bool(getattr(args, "early_stop", False))
        early_stop_metric = getattr(args, "early_stop_metric", None)
        if early_stop_metric is None:
            early_stop_metric = "eval_pr_auc" if (val_dataloader is not None and eval_steps > 0) else "train_class_loss"
        early_stop_mode = str(getattr(args, "early_stop_mode", "auto")).lower()
        if early_stop_mode == "auto":
            early_stop_mode = "max" if str(early_stop_metric).endswith("pr_auc") else "min"
        early_stop_unit = str(getattr(args, "early_stop_unit", "train_step"))
        early_stop_patience_steps = int(getattr(args, "early_stop_patience_steps", 0) or 0)
        early_stop_min_delta = float(getattr(args, "early_stop_min_delta", 0.0) or 0.0)
        early_stop_warmup_steps = int(getattr(args, "early_stop_warmup_steps", 0) or 0)
        early_stop_smoothing = float(getattr(args, "early_stop_smoothing", 0.0) or 0.0)
        early_stop_save_best = bool(getattr(args, "early_stop_save_best", True))
        early_stop_check_steps = int(getattr(args, "early_stop_check_steps", 0) or 0)
        if early_stop_check_steps <= 0:
            early_stop_check_steps = eval_steps if (str(early_stop_metric).startswith("eval_") and eval_steps > 0) else train_log_steps
        if early_stop and str(early_stop_metric).startswith("eval_") and (val_dataloader is None or eval_steps <= 0):
            if self.master_process:
                logger.warning("early_stop uses eval metric but validation is disabled; fallback to train_class_loss.")
            early_stop_metric = "train_class_loss"
            early_stop_mode = "min"

        last_eval_metrics = None
        best_metric = None
        best_metric_step = None
        ema_metric = None
        stop_training = False

        def _step_for_unit() -> int:
            return optimizer_steps if early_stop_unit == "optimizer_step" else training_steps

        def _is_improved(current: float, best: float) -> bool:
            if early_stop_mode == "max":
                return current > (best + early_stop_min_delta)
            return current < (best - early_stop_min_delta)

        def _metric_value(train_loss: float, train_class_loss: float, train_mlm_loss: float):
            if early_stop_metric == "train_loss":
                return float(train_loss)
            if early_stop_metric == "train_class_loss":
                return float(train_class_loss)
            if early_stop_metric == "train_mlm_loss":
                return float(train_mlm_loss)
            if last_eval_metrics is None:
                return None
            if early_stop_metric == "eval_loss":
                return float(last_eval_metrics["loss"])
            if early_stop_metric == "eval_class_loss":
                return float(last_eval_metrics["class_loss"])
            if early_stop_metric == "eval_mlm_loss":
                return float(last_eval_metrics["mlm_loss"])
            if early_stop_metric == "eval_pr_auc":
                return float(last_eval_metrics["pr_auc"])
            return None

        def _broadcast_stop(flag: bool) -> bool:
            if dist.is_available() and dist.is_initialized():
                t = torch.tensor([1 if flag else 0], device=self.device, dtype=torch.int)
                dist.broadcast(t, src=0)
                return bool(t.item())
            return flag

        def _write_eval_csv(epoch_idx: int, step_idx: int, metrics: Dict[str, float]) -> None:
            if not self.master_process:
                return
            csv_path = os.path.join(output_path, "eval_metrics.csv")
            csv_headers = ["epoch", "training_steps", "loss", "class_loss", "mlm_loss", "pr_auc"]
            output_file_exists = os.path.isfile(csv_path)
            with open(csv_path, mode="a" if output_file_exists else "w", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not output_file_exists:
                    writer.writerow(csv_headers)
                writer.writerow([
                    epoch_idx,
                    step_idx,
                    metrics.get("loss"),
                    metrics.get("class_loss"),
                    metrics.get("mlm_loss"),
                    metrics.get("pr_auc"),
                ])

        def _evaluate() -> Dict[str, float]:
            if val_dataloader is None:
                return {"loss": float("nan"), "class_loss": float("nan"), "mlm_loss": float("nan"), "pr_auc": float("nan")}

            self.model.eval()
            loss_sum = torch.tensor(0.0, device=self.device)
            class_sum = torch.tensor(0.0, device=self.device)
            mlm_sum = torch.tensor(0.0, device=self.device)
            count = torch.tensor(0, device=self.device, dtype=torch.long)
            scores_local = []
            labels_local = []

            with torch.no_grad():
                for v_idx, (features, labels) in enumerate(val_dataloader):
                    if val_max_batches > 0 and v_idx >= val_max_batches:
                        break
                    labels = labels.to(self.device, non_blocking=True)
                    lm_examples = _build_lm_examples(features)
                    lm_batch = self.data_collator(lm_examples)
                    lm_batch = {k: v.to(self.device, non_blocking=True) for k, v in lm_batch.items()}
                    raw_model = self.model.module if hasattr(self.model, "module") else self.model
                    loss_value, loss_class, MLM_loss, logits = raw_model.forward(labels, lm_batch)

                    loss_sum += loss_value.detach().float()
                    class_sum += loss_class.detach().float()
                    mlm_sum += MLM_loss.detach().float()
                    count += 1
                    scores_local.append(torch.sigmoid(logits.detach().float().view(-1)))
                    labels_local.append(labels.detach().view(-1))

            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(class_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(mlm_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(count, op=dist.ReduceOp.SUM)

            pr_auc = float("nan")
            if scores_local:
                scores_local_t = torch.cat(scores_local, dim=0)
                labels_local_t = (torch.cat(labels_local, dim=0) > 0.5).to(dtype=torch.int64)
                if dist.is_available() and dist.is_initialized():
                    world_size = dist.get_world_size()
                    local_n = torch.tensor([scores_local_t.numel()], device=self.device, dtype=torch.long)
                    n_list = [torch.zeros_like(local_n) for _ in range(world_size)]
                    dist.all_gather(n_list, local_n)
                    n_list_int = [int(x.item()) for x in n_list]
                    max_n = max(n_list_int) if n_list_int else int(local_n.item())

                    pad_scores = torch.full((max_n,), -1e9, device=self.device, dtype=torch.float32)
                    pad_labels = torch.zeros((max_n,), device=self.device, dtype=torch.int64)
                    pad_scores[: local_n.item()] = scores_local_t
                    pad_labels[: local_n.item()] = labels_local_t

                    gathered_scores = [torch.empty((max_n,), device=self.device, dtype=torch.float32) for _ in range(world_size)]
                    gathered_labels = [torch.empty((max_n,), device=self.device, dtype=torch.int64) for _ in range(world_size)]
                    dist.all_gather(gathered_scores, pad_scores)
                    dist.all_gather(gathered_labels, pad_labels)

                    scores_all = []
                    labels_all = []
                    for i in range(world_size):
                        n_i = n_list_int[i]
                        if n_i <= 0:
                            continue
                        scores_all.append(gathered_scores[i][:n_i])
                        labels_all.append(gathered_labels[i][:n_i])
                    if scores_all:
                        scores_all_t = torch.cat(scores_all, dim=0)
                        labels_all_t = torch.cat(labels_all, dim=0)
                    else:
                        scores_all_t = scores_local_t
                        labels_all_t = labels_local_t

                    if self.master_process:
                        pr_auc = _average_precision_binary(labels_all_t, scores_all_t)
                    pr_auc_t = torch.tensor([0.0 if pr_auc != pr_auc else pr_auc], device=self.device, dtype=torch.float32)
                    dist.broadcast(pr_auc_t, src=0)
                    pr_auc = float(pr_auc_t.item())
                else:
                    pr_auc = _average_precision_binary(labels_local_t, scores_local_t)

            denom = max(1, int(count.item()))
            metrics = {
                "loss": float((loss_sum / denom).item()),
                "class_loss": float((class_sum / denom).item()),
                "mlm_loss": float((mlm_sum / denom).item()),
                "pr_auc": float(pr_auc),
            }
            self.model.train()
            return metrics

        if args.resume_from_checkpoint:
            if args.resume_from_checkpoint is not None or args.resume_from_checkpoint != "":
                checkpoint_path = args.resume_from_checkpoint
                load_checkpoint= torch.load(checkpoint_path,map_location='cpu')
                optimizer.load_state_dict(load_checkpoint["optimizer"])
                scheduler.load_state_dict(load_checkpoint["scheduler"])
                starting_epoch=load_checkpoint["epoch"] + 1
                training_steps = int(load_checkpoint.get("training_steps", training_steps) or training_steps)
                optimizer_steps = int(load_checkpoint.get("optimizer_steps", optimizer_steps) or optimizer_steps)
                if self.master_process:
                    logger.info("resume training from epoch=%s, train_step=%s, opt_step=%s", starting_epoch, training_steps, optimizer_steps)

        train_log_loss_sum = 0.0
        train_log_class_sum = 0.0
        train_log_mlm_sum = 0.0
        train_log_count = 0

        for epoch in range(starting_epoch, args.epochs):
            self.model.zero_grad()
            self.model.train()
            if hasattr(train_dataloader, "sampler") and hasattr(train_dataloader.sampler, "set_epoch"):
                train_dataloader.sampler.set_epoch(epoch)
            epoch_start_time = time.time()
            epoch_desc = f"epoch {epoch + 1}/{args.epochs}"
            force_dynamic_progress = bool(getattr(args, "force_dynamic_progress", False))
            use_tty_progress = self.master_process and show_progress_bar and (
                force_dynamic_progress or bool(getattr(sys.stdout, "isatty", lambda: False)())
            )
            if use_tty_progress:
                epoch_iter = tqdm(
                    enumerate(train_dataloader),
                    total=len(train_dataloader),
                    desc=epoch_desc,
                    unit="step",
                    file=sys.stderr,
                    leave=True,
                    dynamic_ncols=True,
                    mininterval=0.5,
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
                )
            else:
                epoch_iter = enumerate(train_dataloader)
            for batch_idx, (features, labels) in epoch_iter:
                labels = labels.to(self.device, non_blocking=True)
                lm_examples = _build_lm_examples(features)
                lm_batch = self.data_collator(lm_examples)
                lm_batch = {k: v.to(self.device, non_blocking=True) for k, v in lm_batch.items()}
                is_update_step = ((batch_idx + 1) % gradient_accumulation_steps == 0) or ((batch_idx + 1) == len(train_dataloader))
                if use_amp:
                    if not is_update_step:
                        with self.model.no_sync():
                            with amp_autocast():
                                loss_value, loss_class, MLM_loss,logits = self.model.forward(labels, lm_batch)
                                loss_value = loss_value / gradient_accumulation_steps
                                loss_class = loss_class / gradient_accumulation_steps
                                MLM_loss = MLM_loss / gradient_accumulation_steps
                            scaler.scale(loss_value).backward()
                    else:
                        with amp_autocast():
                            loss_value, loss_class, MLM_loss,logits = self.model.forward(labels, lm_batch)
                            loss_value = loss_value / gradient_accumulation_steps
                            loss_class = loss_class / gradient_accumulation_steps
                            MLM_loss = MLM_loss / gradient_accumulation_steps

                        scaler.scale(loss_value).backward()
                        # Gradient clipping.
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                        scale_before_step = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        scale_after_step = scaler.get_scale()
                        skip_scheduler = scale_after_step < scale_before_step
                        optimizer.zero_grad()
                        if not skip_scheduler:
                            scheduler.step()
                        optimizer_steps += 1
                else:
                    if not is_update_step:
                        with self.model.no_sync():
                            loss_value, loss_class, MLM_loss,logits = self.model.forward(labels, lm_batch)
                            loss_value = loss_value / gradient_accumulation_steps
                            loss_class = loss_class / gradient_accumulation_steps
                            MLM_loss = MLM_loss / gradient_accumulation_steps
                            loss_value.backward()
                    else:
                        loss_value, loss_class, MLM_loss,logits = self.model.forward(labels, lm_batch)
                        loss_value = loss_value / gradient_accumulation_steps
                        loss_class = loss_class / gradient_accumulation_steps
                        MLM_loss = MLM_loss / gradient_accumulation_steps
                        loss_value.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad()
                        scheduler.step()
                        optimizer_steps += 1

                training_steps = training_steps + 1
                logged_loss = float(loss_value.detach().float().item()) * gradient_accumulation_steps
                logged_class = float(loss_class.detach().float().item()) * gradient_accumulation_steps
                logged_mlm = float(MLM_loss.detach().float().item()) * gradient_accumulation_steps
                train_log_loss_sum += logged_loss
                train_log_class_sum += logged_class
                train_log_mlm_sum += logged_mlm
                train_log_count += 1
                if use_tty_progress:
                    epoch_iter.set_postfix(
                        lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                        loss=f"{logged_loss:.4f}",
                        class_loss=f"{logged_class:.4f}",
                        mlm_loss=f"{logged_mlm:.4f}",
                    )
                if self.master_process and show_progress_bar and (((batch_idx + 1) % progress_log_steps == 0) or ((batch_idx + 1) == len(train_dataloader))):
                    postfix = (
                        f"class_loss={logged_class:.4f}, "
                        f"loss={logged_loss:.4f}, "
                        f"lr={optimizer.param_groups[0]['lr']:.2e}, "
                        f"mlm_loss={logged_mlm:.4f}"
                    )
                    meter = tqdm.format_meter(
                        batch_idx + 1,
                        len(train_dataloader),
                        time.time() - epoch_start_time,
                        postfix=postfix,
                    )
                    logger.info("%s: %s", epoch_desc, meter)

                if self.master_process and training_steps % train_log_steps == 0:
                            denom = max(1, train_log_count)
                            avg_train_loss = train_log_loss_sum / denom
                            avg_class_loss = train_log_class_sum / denom
                            avg_mlm_loss = train_log_mlm_sum / denom
                            csv_headers = ['epoch','training_steps',"completed_steps","train_loss" ,'class_loss','MLM_loss']
                            csv_path = os.path.join(output_path, 'train_loss_resume.csv')
                            output_file_exists = os.path.isfile(csv_path)
                            with open(csv_path, mode="a" if output_file_exists else 'w', encoding="utf-8") as f:
                                writer = csv.writer(f)
                                if not output_file_exists:
                                    writer.writerow(csv_headers)
                                writer.writerow([epoch,training_steps,completed_steps,avg_train_loss,avg_class_loss,avg_mlm_loss])

                            logger.info(
                                "epoch=%s step=%s opt_step=%s lr=%.6g loss=%.6f class=%.6f mlm=%.6f",
                                epoch,
                                training_steps,
                                optimizer_steps,
                                optimizer.param_groups[0]["lr"],
                                avg_train_loss,
                                avg_class_loss,
                                avg_mlm_loss,
                            )
                            train_log_loss_sum = 0.0
                            train_log_class_sum = 0.0
                            train_log_mlm_sum = 0.0
                            train_log_count = 0

                            completed_steps += 1

                if val_dataloader is not None and eval_steps > 0 and (training_steps % eval_steps == 0):
                    last_eval_metrics = _evaluate()
                    _write_eval_csv(epoch, training_steps, last_eval_metrics)
                    if self.master_process:
                        logger.info(
                            "eval step=%s loss=%.6f class=%.6f mlm=%.6f pr_auc=%.6f",
                            training_steps,
                            last_eval_metrics["loss"],
                            last_eval_metrics["class_loss"],
                            last_eval_metrics["mlm_loss"],
                            last_eval_metrics["pr_auc"],
                        )

                if early_stop and early_stop_patience_steps > 0 and (training_steps % early_stop_check_steps == 0):
                    if val_dataloader is not None and str(early_stop_metric).startswith("eval_") and (last_eval_metrics is None or (eval_steps <= 0 or training_steps % eval_steps != 0)):
                        last_eval_metrics = _evaluate()
                        _write_eval_csv(epoch, training_steps, last_eval_metrics)
                        if self.master_process:
                            logger.info(
                                "eval step=%s loss=%.6f class=%.6f mlm=%.6f pr_auc=%.6f",
                                training_steps,
                                last_eval_metrics["loss"],
                                last_eval_metrics["class_loss"],
                                last_eval_metrics["mlm_loss"],
                                last_eval_metrics["pr_auc"],
                            )

                    candidate = _metric_value(logged_loss, logged_class, logged_mlm)
                    if candidate is not None:
                        if early_stop_smoothing > 0:
                            ema_metric = candidate if ema_metric is None else (early_stop_smoothing * candidate + (1.0 - early_stop_smoothing) * ema_metric)
                            candidate_for_best = float(ema_metric)
                        else:
                            candidate_for_best = float(candidate)

                        cur_step = _step_for_unit()
                        if cur_step >= early_stop_warmup_steps:
                            if best_metric is None or _is_improved(candidate_for_best, best_metric):
                                best_metric = candidate_for_best
                                best_metric_step = cur_step
                                if self.master_process and early_stop_save_best:
                                    raw_model = self.model.module
                                    checkpoint = {
                                        "model": raw_model.state_dict(),
                                        "optimizer": optimizer.state_dict(),
                                        "scheduler": scheduler.state_dict(),
                                        "epoch": epoch,
                                        "training_steps": training_steps,
                                        "optimizer_steps": optimizer_steps,
                                        "metric": best_metric,
                                        "metric_name": early_stop_metric,
                                    }
                                    torch.save(checkpoint, os.path.join(output_path, "best.pt"))
                            elif best_metric_step is not None and (cur_step - best_metric_step) >= early_stop_patience_steps:
                                stop_training = True
                                if self.master_process:
                                    logger.info(
                                        "early_stop triggered: metric=%s best=%.6f current=%.6f at step=%s (best_step=%s)",
                                        early_stop_metric,
                                        best_metric,
                                        candidate_for_best,
                                        cur_step,
                                        best_metric_step,
                                    )

                if dist.is_available() and dist.is_initialized():
                    stop_training = _broadcast_stop(stop_training if self.master_process else False)
                if stop_training:
                    break

            if use_tty_progress:
                epoch_iter.close()

            if self.master_process:
                    raw_model  = self.model.module
                    checkpoint = {
                        'model':raw_model.state_dict(),
                        'optimizer':optimizer.state_dict(),
                        'scheduler':scheduler.state_dict(),
                        'epoch':epoch,
                        'training_steps': training_steps,
                        'optimizer_steps': optimizer_steps,
                        'loss':loss_value.item(),
                    }
                    torch.save(checkpoint, os.path.join(output_path, 'epoch_' + str(epoch)+'.pt'))
            if stop_training:
                if self.master_process:
                    raw_model = self.model.module
                    checkpoint = {
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "epoch": epoch,
                        "training_steps": training_steps,
                        "optimizer_steps": optimizer_steps,
                        "loss": loss_value.item(),
                    }
                    torch.save(checkpoint, os.path.join(output_path, "early_stop.pt"))
                break

        if self.master_process:
            self.tokenizer.save_pretrained(output_path)

class Train_mlm_Arguments(NamedTuple):
        epochs:int
        offline_model_path:str
        resume_from_checkpoint:str
        seed:int
        data:str
        task_name:str
        batch_size_train:int
        train_filepath:str
        output_filepath:str
        model_name:str
        warmup_steps:int
        embedding_size:int
        gradient_accumulation_steps:int
        max_length:int
        weight_loss_mlm:int
        weight_loss_class:int
        func: Callable[["Train_mlm_Arguments"], None]

def add_args_func(parser):
    parser.add_argument('--seed', type=int, default=2, help='Random seed for reproducibility (default: 2).')
    parser.add_argument('--data', type=str, default= "", help='Set the dataset name (e.g., cross_species)(default: "").')
    parser.add_argument('--task_name', type=str, default= "", help='Set the task name (e.g., 1vs10, 1vs1)(default: "").')

    data_parser = parser.add_argument_group("Input data and path of output results")
    plminteract_parser = parser.add_argument_group("PLM-interact setting")
    ESM2_parser = parser.add_argument_group("ESM2 model loading")

    data_parser.add_argument('--train_filepath', required=True,  type=str, help='Path to the training dataset (CSV format).')
    data_parser.add_argument('--val_filepath', default="", type=str, help='Optional path to validation dataset (CSV format).')
    data_parser.add_argument('--output_filepath', required=True, type=str, help='Path to save trained model checkpoints and training results.')

    plminteract_parser.add_argument('--epochs', type=int, default=10, help='Total number of training epochs (default: 10)' )
    plminteract_parser.add_argument("--resume_from_checkpoint",type=str,default=None,help="Path to a checkpoint to resume training from, if continuing a previous run.")
    plminteract_parser.add_argument('--warmup_steps',type=int,  default=2000, help='Number of warmup steps for the learning rate scheduler (default: 2000).')
    plminteract_parser.add_argument('--learning_rate', type=float, default=2e-5, help='Learning rate for AdamW optimizer (default: 2e-5).')
    plminteract_parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay for AdamW (default: 0.01).')
    plminteract_parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Gradient clipping max norm (default: 1.0).')
    plminteract_parser.add_argument('--scheduler', type=str, default='WarmupLinear', help='LR scheduler strategy name (default: WarmupLinear).')
    plminteract_parser.add_argument('--gradient_accumulation_steps', type=int, default=8, help='Number of steps to accumulate gradients before performing an optimizer step (default: 8).')
    plminteract_parser.add_argument('--weight_loss_mlm',  type=int,default=1,help='Weight applied to the masked language modeling (MLM) loss (default: 1).')
    plminteract_parser.add_argument('--weight_loss_class', type=int, default=10, help='Weight applied to the classification loss (default: 10).')
    plminteract_parser.add_argument('--class_pos_weight', type=float, default=10.0, help='Positive class weight in BCEWithLogitsLoss (default: 10.0).')
    plminteract_parser.add_argument('--mlm_probability', type=float, default=0.22, help='Mask probability for MLM collator (default: 0.22).')
    plminteract_parser.add_argument('--max_length', type=int, default=1603, help='Maximum sequence length for tokenizing paired proteins (default: 1603).')
    plminteract_parser.add_argument('--batch_size_train', type=int,default=16,  help='The training batch size on each device (default: 16).')
    plminteract_parser.add_argument('--batch_size_val', type=int, default=16, help='Validation batch size on each device (default: 16).')
    plminteract_parser.add_argument('--num_workers', type=int, default=8, help='DataLoader workers per process (default: 8).')
    plminteract_parser.add_argument('--prefetch_factor', type=int, default=4, help='Number of prefetched batches per worker (default: 4).')
    plminteract_parser.add_argument('--pin_memory', action=argparse.BooleanOptionalAction, default=True, help='Pin CPU memory in DataLoader.')
    plminteract_parser.add_argument('--persistent_workers', action=argparse.BooleanOptionalAction, default=True, help='Keep DataLoader workers alive between epochs.')
    plminteract_parser.add_argument('--train_log_steps', type=int, default=50, help='Write train loss csv and log every N train steps (default: 50).')
    plminteract_parser.add_argument('--progress_log_steps', type=int, default=50, help='When stdout is non-interactive, print tqdm-style progress every N steps (default: 50).')
    plminteract_parser.add_argument('--force_dynamic_progress', action=argparse.BooleanOptionalAction, default=False, help='Force dynamic tqdm progress bar even when stdout is detected as non-interactive.')
    plminteract_parser.add_argument('--eval_steps', type=int, default=0, help='Run validation every N train steps; 0 disables step eval (default: 0).')
    plminteract_parser.add_argument('--val_max_batches', type=int, default=50, help='Max validation batches per eval call; <=0 means full validation set.')
    plminteract_parser.add_argument('--early_stop', action='store_true', help='Enable step-based early stopping.')
    plminteract_parser.add_argument('--early_stop_metric', type=str, default="eval_pr_auc", choices=["train_loss", "train_class_loss", "train_mlm_loss", "eval_loss", "eval_class_loss", "eval_mlm_loss", "eval_pr_auc"], help='Metric for early stop comparison.')
    plminteract_parser.add_argument('--early_stop_mode', type=str, default="auto", choices=["auto", "min", "max"], help='Comparison mode for early stop metric.')
    plminteract_parser.add_argument('--early_stop_unit', type=str, default="train_step", choices=["train_step", "optimizer_step"], help='Step unit for early-stop patience.')
    plminteract_parser.add_argument('--early_stop_patience_steps', type=int, default=0, help='Patience steps before triggering early stop.')
    plminteract_parser.add_argument('--early_stop_min_delta', type=float, default=0.0, help='Required minimum improvement to reset patience.')
    plminteract_parser.add_argument('--early_stop_warmup_steps', type=int, default=0, help='Warmup steps before early stop starts checking.')
    plminteract_parser.add_argument('--early_stop_smoothing', type=float, default=0.0, help='EMA smoothing factor for early-stop metric; 0 disables.')
    plminteract_parser.add_argument('--early_stop_check_steps', type=int, default=0, help='Check early stop every N steps; 0 auto-selects eval_steps or train_log_steps.')
    plminteract_parser.add_argument('--early_stop_save_best', action=argparse.BooleanOptionalAction, default=True, help='Whether to save best checkpoint as best.pt.')
    plminteract_parser.add_argument('--rank0_only_log', action=argparse.BooleanOptionalAction, default=True, help='Only rank0 prints info logs when true.')
    plminteract_parser.add_argument('--use_amp', action=argparse.BooleanOptionalAction, default=True, help='Enable AMP mixed precision training.')
    plminteract_parser.add_argument('--enable_sdpa_probe', action=argparse.BooleanOptionalAction, default=True, help='Patch torch SDPA at runtime and print call statistics.')
    plminteract_parser.add_argument('--sdpa_probe_max_print', type=int, default=5, help='Max SDPA call logs per process.')
    plminteract_parser.add_argument('--force_sdpa', action=argparse.BooleanOptionalAction, default=True, help='Force SaProt backbone to use sdpa attention implementation.')

    ESM2_parser.add_argument('--backbone_type', type=str, default="esm2", choices=["esm2", "saprot"], help='Backbone model type (default: esm2).')
    ESM2_parser.add_argument('--saprot_seq_mode', type=str, default="aa_hash", choices=["aa_hash", "raw"], help='For SaProt backbone: aa_hash converts AA sequence to A#B#... form; raw keeps original sequence.')
    ESM2_parser.add_argument('--backbone_path', type=str, default=None, help='Full path to backbone checkpoint directory. If set, this overrides offline_model_path + model_name.')
    ESM2_parser.add_argument('--offline_model_path', type=str, default="", help='Base directory for model_name (legacy path mode).')
    ESM2_parser.add_argument('--model_name', type=str, required=True, help='Model directory name under offline_model_path, or an absolute/local model path when backbone_path is not set.')
    ESM2_parser.add_argument('--embedding_size', type=int, required=True, help='Set embedding vector size based on the selected ESM-2 model (480 / 1280).')
    ESM2_parser.add_argument('--saprot_use_original_code', action=argparse.BooleanOptionalAction, default=True, help='Load SaProt backbone via original SaProt project code (model/saprot/base.py).')
    ESM2_parser.add_argument('--saprot_project_root', type=str, default=_default_saprot_project_root(), help='Path to SaProt project root that contains model/saprot/base.py.')
    ESM2_parser.add_argument('--saprot_attn_implementation', type=str, default="", help='Optional HF attn_implementation passed through SaProt original loader (e.g., sdpa, flash_attention_2). Empty + --force_sdpa uses sdpa.')
    return parser

def main(args):
    #### Just some code to print debug information to stdout
    seed_offset,ddp_rank,ddp_local_rank,device= ddp_setup()
    init_process_group(backend='nccl')
    torch.cuda.set_device(device)

    if args.seed is not None:
        random.seed(args.seed + ddp_rank)
        np.random.seed(args.seed + ddp_rank)
        torch.manual_seed(args.seed + ddp_rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + ddp_rank)

    log_level = logging.INFO if (ddp_rank == 0 or not args.rank0_only_log) else logging.ERROR
    logging.basicConfig(
        format='%(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        level=log_level,
        handlers=[LoggingHandler()],
    )
    hf_logging.set_verbosity_info() if (ddp_rank == 0 or not args.rank0_only_log) else hf_logging.set_verbosity_error()
    _suppress_hf_overflow_warning()
    if ddp_rank != 0 and args.rank0_only_log:
        warnings.filterwarnings("ignore")
    _setup_sdpa_probe(
        enable=bool(args.enable_sdpa_probe),
        max_print=int(args.sdpa_probe_max_print),
        rank=ddp_rank,
        rank0_only_log=bool(args.rank0_only_log),
    )
    if bool(args.force_sdpa):
        _configure_sdpa_backends(rank=ddp_rank, rank0_only_log=bool(args.rank0_only_log))

    if args.backbone_path:
        model_path = args.backbone_path
    else:
        offline = args.offline_model_path or ""
        model_path = os.path.join(offline, args.model_name) if offline else args.model_name

    output_path=args.output_filepath
    model_tag = os.path.basename(str(model_path).rstrip("/")) if args.backbone_path else args.model_name
    model_save_path = output_path +   args.task_name +  '_' + args.data + '_' + model_tag.replace("/", "-")+'-'+ datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  + '/'

    trainer = CrossEncoder(
        model_path,
        num_labels=1,
        max_length=args.max_length,
        embedding_size=args.embedding_size,
        weight_loss_class=args.weight_loss_class,
        weight_loss_mlm=args.weight_loss_mlm,
        checkpoint=args.resume_from_checkpoint,
        backbone_type=args.backbone_type,
        mlm_probability=args.mlm_probability,
        saprot_seq_mode=args.saprot_seq_mode,
        class_pos_weight=args.class_pos_weight,
        saprot_use_original_code=bool(args.saprot_use_original_code),
        saprot_project_root=args.saprot_project_root,
        saprot_attn_implementation=args.saprot_attn_implementation,
        rank0_only_log=bool(args.rank0_only_log),
        force_sdpa=bool(args.force_sdpa),
    )

    train_samples = load_train_objs(args.train_filepath)
    train_loader_kwargs = {
        "batch_size": args.batch_size_train,
        "shuffle": False,
        "sampler": DistributedSampler(train_samples),
        "collate_fn": trainer.collator_fn,
        "num_workers": max(0, int(args.num_workers)),
        "pin_memory": bool(args.pin_memory),
        "persistent_workers": bool(args.persistent_workers) if int(args.num_workers) > 0 else False,
    }
    if int(args.num_workers) > 0:
        train_loader_kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
        train_loader_kwargs["worker_init_fn"] = _dataloader_worker_init_fn
    train_dataloader = DataLoader(train_samples, **train_loader_kwargs)
    val_dataloader = None
    if args.val_filepath:
        val_samples = load_val_objs(args.val_filepath)
        total_val_samples = len(val_samples)
        requested_val_subset = int(args.val_max_batches) if int(args.val_max_batches) > 0 else 0
        if requested_val_subset > 0 and len(val_samples) > requested_val_subset:
            # Build one fixed random validation subset from the full CSV (same across all ranks).
            subset_rng = random.Random(args.seed if args.seed is not None else 2)
            subset_indices = subset_rng.sample(range(len(val_samples)), requested_val_subset)
            val_samples = [val_samples[idx] for idx in subset_indices]
            # After sub-sampling, evaluate on the whole fixed subset each time.
            args.val_max_batches = 0
            if ddp_rank == 0:
                logger.info(
                    "validation subset fixed: sampled %s examples from %s total",
                    len(val_samples),
                    total_val_samples,
                )
        elif requested_val_subset > 0 and ddp_rank == 0:
            logger.info(
                "validation subset requested=%s but total=%s; use full validation set",
                requested_val_subset,
                len(val_samples),
            )

        val_loader_kwargs = {
            "batch_size": args.batch_size_val,
            "shuffle": False,
            "sampler": DistributedSampler(val_samples, shuffle=False),
            "collate_fn": trainer.collator_fn,
            "num_workers": max(0, int(args.num_workers)),
            "pin_memory": bool(args.pin_memory),
            "persistent_workers": bool(args.persistent_workers) if int(args.num_workers) > 0 else False,
        }
        if int(args.num_workers) > 0:
            val_loader_kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
            val_loader_kwargs["worker_init_fn"] = _dataloader_worker_init_fn
        val_dataloader = DataLoader(val_samples, **val_loader_kwargs)

    trainer.train(args,train_dataloader=train_dataloader,
            epochs = args.epochs,
            scheduler=args.scheduler,
            warmup_steps= args.warmup_steps,
            optimizer_params={"lr": args.learning_rate},
            weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm,
            output_path= model_save_path,
            use_amp=args.use_amp,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            val_dataloader=val_dataloader,
            )
    _log_sdpa_probe_summary(rank=ddp_rank, rank0_only_log=bool(args.rank0_only_log))
    destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args_func(parser)
    args = parser.parse_args()
    main(args)
