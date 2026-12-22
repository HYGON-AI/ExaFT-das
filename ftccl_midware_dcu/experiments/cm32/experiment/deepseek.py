# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""DeepSeek-LLM-7B architecture from the local Hugging Face config, Bridge pretraining."""
import argparse
import json
import os
from pathlib import Path

from transformers import AutoConfig
from megatron.bridge import AutoBridge
from megatron.bridge.recipes.common import _pretrain_common
from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.utils.omegaconf_utils import process_config_with_overrides


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", required=True)
    args, overrides = parser.parse_known_args()
    hf = AutoConfig.from_pretrained("/opt/deepseek-llm-7b-base", local_files_only=True)
    assert (hf.num_hidden_layers, hf.hidden_size, hf.intermediate_size, hf.num_attention_heads,
            hf.num_key_value_heads, hf.vocab_size, hf.tie_word_embeddings) == (30,4096,11008,32,32,102400,False)
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_config(hf).get_model_config()
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = hf.vocab_size - 1
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = None
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.env_vars = dict(COMMON_RECIPE_ENV_VARS)
    cfg = process_config_with_overrides(cfg, config_filepath=args.config_file, cli_overrides=overrides)
    descriptor = dict(model="deepseek-llm-7b-base", init="seeded_pretrain", layers=cfg.model.num_layers,
                      hidden=cfg.model.hidden_size, ffn=cfg.model.ffn_hidden_size, heads=cfg.model.num_attention_heads,
                      vocab=cfg.model.vocab_size, tp=cfg.model.tensor_model_parallel_size,
                      pp=cfg.model.pipeline_model_parallel_size, sp=cfg.model.sequence_parallel,
                      batch=cfg.train.global_batch_size, seq=cfg.model.seq_length)
    (Path(os.environ["FTCCL_WORKER_DIR"])/"model.json").write_text(json.dumps(descriptor))
    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
