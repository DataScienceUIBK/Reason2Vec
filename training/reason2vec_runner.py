"""Reason2Vec runner: ReasonEmbed's runner with the Reason2Vec model, dataset and collator, plus the optional full training
of the top layers.

TOPFULL_N > 0 (Reason2Vec-4B: 8): LoRA (same rank / alpha / targets / dropout) is restricted to the decoder layers below the top
TOPFULL_N; every weight of the top TOPFULL_N layers is W0 + TOPFULL_C * D with D trainable (reason2vec_topfull.py). D is saved
next to every checkpoint and at the end (topfull_deltas.pt), and the merged model (OUTPUT_DIR/merged_model) is
base + LoRA merge + C * D.
TOPFULL_N = 0 (Reason2Vec-8B teacher): plain LoRA on every layer, merged by FlagEmbedding as usual.
"""
import logging
import os
from pathlib import Path
from typing import Tuple

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizer, TrainerCallback
from FlagEmbedding.finetune.embedder.decoder_only.base.load_model import get_model as fe_get_model
from FlagEmbedding.abc.finetune.embedder import AbsEmbedderModel

from runner import DynQRIEmbedderRunner
from reason2vec_model import Reason2VecModel
from reason2vec_data import Reason2VecTrainDataset, Reason2VecCollator
from reason2vec_topfull import DELTA_FILE, TOPFULL_C, TOPFULL_N, apply_topfull, merge_deltas, save_deltas, top_layer_ids

logger = logging.getLogger(__name__)


def get_model_topfull(model_args, output_dir, resize, resize_tokens):
    use_lora = model_args.use_lora
    model_args.use_lora = False                      # FlagEmbedding's loader for the plain model (config, dtype, attention flags)
    try:
        model = fe_get_model(model_args, output_dir, resize, resize_tokens)
    finally:
        model_args.use_lora = use_lora
    assert use_lora and model_args.from_peft is None and model_args.raw_peft is None and not resize
    L = len(model.layers)
    below = [i for i in range(L) if i not in top_layer_ids(L)]
    target = [m for m in model_args.target_modules if m != "embed_tokens"]
    # LoRA restricted to the lower layers with an explicit full-match regex (PEFT's layers_to_transform needs a prefix
    # before "layers.", and the Qwen3Model's keys start with "layers.")
    regex = r"layers\.(" + "|".join(map(str, below)) + r")\.[^.]+\.(" + "|".join(target) + r")"
    cfg = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False, r=model_args.lora_rank, target_modules=regex,
                     modules_to_save=None, lora_alpha=model_args.lora_alpha, lora_dropout=model_args.lora_dropout)
    model = get_peft_model(model, cfg)
    names = apply_topfull(model.get_base_model())
    n_lora_layers = sorted({int(n.split("layers.")[1].split(".")[0]) for n, _ in model.named_parameters() if "lora_" in n})
    n_delta = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".delta") and p.requires_grad)
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and p.requires_grad)
    n_other = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n and not n.endswith(".delta"))
    print(f">>> [reason2vec-topfull] layers {L}: LoRA on {n_lora_layers[0]}..{n_lora_layers[-1]} ({len(n_lora_layers)} layers, "
          f"{n_lora:,} params); full delta on {top_layer_ids(L)} ({len(names)} weights, {n_delta:,} params, c={TOPFULL_C})",
          flush=True)
    assert n_other == 0 and set(n_lora_layers) == set(below)
    return model


class SaveTopFullDeltasCallback(TrainerCallback):
    def __init__(self, model, output_dir):
        self.model = model
        self.output_dir = output_dir

    def _qwen(self):
        m = self.model.model if hasattr(self.model, "model") else self.model
        return m.get_base_model()

    def on_save(self, args, state, control, **kwargs):
        if args.process_index == 0:
            d = os.path.join(self.output_dir, f"checkpoint-{state.global_step}")
            os.makedirs(d, exist_ok=True)
            save_deltas(self._qwen(), os.path.join(d, DELTA_FILE))

    def on_train_end(self, args, state, control, **kwargs):
        if args.process_index == 0:
            save_deltas(self._qwen(), os.path.join(self.output_dir, DELTA_FILE))


class Reason2VecRunner(DynQRIEmbedderRunner):
    def load_tokenizer_and_model(self) -> Tuple[PreTrainedTokenizer, AbsEmbedderModel]:
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_args.tokenizer_name if self.model_args.tokenizer_name else self.model_args.model_name_or_path,
            token=self.model_args.token,
            cache_dir=self.model_args.cache_dir,
            use_fast=self.model_args.use_fast_tokenizer,
            add_eos_token=True,
            trust_remote_code=self.model_args.trust_remote_code,
        )
        if tokenizer.pad_token is None:
            if tokenizer.unk_token is not None:
                tokenizer.pad_token = tokenizer.unk_token
                tokenizer.pad_token_id = tokenizer.unk_token_id
            else:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = 'left'

        resize = False
        if self.model_args.additional_special_tokens is not None:
            special_tokens_dict = {'additional_special_tokens': self.model_args.additional_special_tokens}
            add_num = tokenizer.add_special_tokens(special_tokens_dict)
            if add_num > 0:
                resize = True
        load = get_model_topfull if TOPFULL_N > 0 else fe_get_model
        base_model = load(self.model_args, self.training_args.output_dir, resize, len(tokenizer))

        config = AutoConfig.from_pretrained(
            self.model_args.config_name if self.model_args.config_name else self.model_args.model_name_or_path,
            num_labels=1,
            cache_dir=self.model_args.cache_dir,
            token=self.model_args.token,
            trust_remote_code=self.model_args.trust_remote_code,
        )
        logger.info('Config: %s', config)

        model = Reason2VecModel(
            base_model,
            tokenizer=tokenizer,
            negatives_cross_device=self.training_args.negatives_cross_device,
            temperature=self.training_args.temperature,
            sub_batch_size=self.training_args.sub_batch_size,
            kd_loss_type=self.training_args.kd_loss_type,
            sentence_pooling_method=self.training_args.sentence_pooling_method,
            normalize_embeddings=self.training_args.normalize_embeddings,
            qri_start_step=self.training_args.qri_start_step,
            qri_score_mapping=self.training_args.qri_score_mapping,
            qri_score_clamp_min=self.training_args.qri_score_clamp_min,
            qri_score_clamp_max=self.training_args.qri_score_clamp_max,
            weights_norm=self.training_args.weights_norm,
        )
        logger.info(f"Reason2Vec model: kd_w={model.kd_w} kd_start={model.kd_start} teacher8={model.use_teacher8} topfull_n={TOPFULL_N}")

        if self.training_args.gradient_checkpointing:
            model.enable_input_require_grads()
        if self.training_args.fix_position_embedding:
            for k, v in model.named_parameters():
                if "position_embeddings" in k:
                    v.requires_grad = False
        return tokenizer, model

    def load_train_dataset(self):
        assert self.data_args.same_dataset_within_batch, "Reason2Vec uses same_dataset_within_batch=True (ReasonEmbed's setting)"
        train_dataset = Reason2VecTrainDataset(
            args=self.data_args,
            default_batch_size=self.training_args.per_device_train_batch_size,
            seed=self.training_args.seed,
            tokenizer=self.tokenizer,
            process_index=self.training_args.process_index,
            num_processes=self.training_args.world_size
        )
        self.training_args.per_device_train_batch_size = 1
        self.training_args.dataloader_num_workers = 0
        return train_dataset

    def load_data_collator(self):
        return Reason2VecCollator(
            tokenizer=self.tokenizer,
            query_max_len=self.data_args.query_max_len,
            reasoning_query_max_len=self.data_args.reasoning_query_max_len if self.data_args.reasoning_query_max_len is not None else self.data_args.query_max_len,
            passage_max_len=self.data_args.passage_max_len,
            sub_batch_size=self.training_args.sub_batch_size,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            padding=True,
            return_tensors="pt"
        )

    def load_trainer(self):
        trainer = super().load_trainer()
        if TOPFULL_N > 0:
            trainer.add_callback(SaveTopFullDeltasCallback(self.model, self.training_args.output_dir))
        return trainer

    def run(self):
        if TOPFULL_N <= 0:
            return super().run()
        assert not self.model_args.only_merge_lora_model
        Path(self.training_args.output_dir).mkdir(parents=True, exist_ok=True)
        self.trainer.train(resume_from_checkpoint=self.training_args.resume_from_checkpoint)
        self.trainer.save_model()
        if self.model_args.save_merged_lora_model and self.training_args.process_index == 0:
            out = self.training_args.output_dir
            blob = torch.load(os.path.join(out, DELTA_FILE), map_location="cpu")
            base = AutoModel.from_pretrained(self.model_args.model_name_or_path, trust_remote_code=self.model_args.trust_remote_code)
            merged = PeftModel.from_pretrained(base, out).merge_and_unload()
            k = merge_deltas(merged, blob)
            tok = AutoTokenizer.from_pretrained(out, trust_remote_code=self.model_args.trust_remote_code)
            tok.save_pretrained(os.path.join(out, "merged_model"))
            merged.save_pretrained(os.path.join(out, "merged_model"))
            print(f">>> [reason2vec-topfull] merged model saved to {out}/merged_model: LoRA merged + c * D on {k} weights "
                  f"(c={blob['c']})", flush=True)
