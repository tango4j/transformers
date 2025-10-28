# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import argparse
import gc
import os
import re
import tarfile

import torch
import yaml

from transformers import (
    SortformerTFEncoderConfig,
    SortformerFCEncoderConfig,
    SortformerModulesConfig,
    SortformerOfflineConfig,
    SortformerFeatureExtractor,
    SortformerOffline,
    SortformerProcessor,
)
from transformers.utils.hub import cached_file


NEMO_TO_HF_WEIGHT_MAPPING = {
    # FastConformer Encoder (encoder) mappings
    r"encoder\.pre_encode\.conv\.": r"encoder.subsampling.layers.",
    r"encoder\.pre_encode\.out\.": r"encoder.subsampling.linear.",
    r"encoder\.pos_enc\.": r"encoder.encode_positions.",
    r"encoder\.layers\.(\d+)\.conv\.batch_norm\.": r"encoder.layers.\1.conv.norm.",
    
    # Attention projection mappings (shared between FastConformer encoder)
    r"\.linear_([kv])\.": r".\1_proj.",
    r"\.linear_out\.": r".o_proj.",
    r"\.linear_q\.": r".q_proj.",
    r"\.pos_bias_([uv])": r".bias_\1",
    r"\.linear_pos\.": r".relative_k_proj.",
    
    # Transformer Encoder (transformer_encoder) mappings - NeMo to BERT-style HF
    # Layer normalization: layer_norm_1 (pre-attention) and layer_norm_2 (pre-FFN)
    r"transformer_encoder\.layers\.(\d+)\.layer_norm_1\.": r"transformer.layer.\1.attention.output.LayerNorm.",
    r"transformer_encoder\.layers\.(\d+)\.layer_norm_2\.": r"transformer.layer.\1.output.LayerNorm.",
    
    # Attention sublayer: query_net, key_net, value_net, out_projection
    r"transformer_encoder\.layers\.(\d+)\.first_sub_layer\.query_net\.": r"transformer.layer.\1.attention.self.query.",
    r"transformer_encoder\.layers\.(\d+)\.first_sub_layer\.key_net\.": r"transformer.layer.\1.attention.self.key.",
    r"transformer_encoder\.layers\.(\d+)\.first_sub_layer\.value_net\.": r"transformer.layer.\1.attention.self.value.",
    r"transformer_encoder\.layers\.(\d+)\.first_sub_layer\.out_projection\.": r"transformer.layer.\1.attention.output.dense.",
    
    # FFN sublayer: dense_in (intermediate) and dense_out (output)
    r"transformer_encoder\.layers\.(\d+)\.second_sub_layer\.dense_in\.": r"transformer.layer.\1.intermediate.dense.",
    r"transformer_encoder\.layers\.(\d+)\.second_sub_layer\.dense_out\.": r"transformer.layer.\1.output.dense.",
    
    # Sortformer-specific modules
    r"sortformer_modules\.encoder_proj\.": r"sortformer_modules.encoder_proj.",  # FC encoder to TF encoder projection
    r"sortformer_modules\.hidden_to_spks\.": r"sortformer_modules.hidden_to_spks.",  # Hidden to speaker embedding
    r"sortformer_modules\.first_hidden_to_hidden\.": r"sortformer_modules.first_hidden_to_hidden.",
    r"sortformer_modules\.single_hidden_to_spks\.": r"sortformer_modules.single_hidden_to_spks.",
    
    # Output/diarization head (if exists in future)
    r"diar_head\.": r"diarization_head.",
}

# Keys to skip during conversion (not applicable to Sortformer)
NEMO_KEYS_TO_SKIP = [
    r"decoder\.",  # No decoder in Sortformer
    r"ctc_head\.",  # No CTC head in diarization model
    r"featurizer\.",  # Handled separately in feature extractor
]


def convert_key(key, mapping):
    for pattern, replacement in mapping.items():
        key = re.sub(pattern, replacement, key)
    return key


def extract_nemo_archive(nemo_file_path: str, extract_dir: str) -> dict[str, str]:
    """
    Extract .nemo file (tar archive) and return paths to important files.

    Args:
        nemo_file_path: Path to .nemo file
        extract_dir: Directory to extract to

    Returns:
        Dictionary with paths to model.pt, model_config.yaml, etc.
    """
    print(f"Extracting NeMo archive: {nemo_file_path}")

    with tarfile.open(nemo_file_path, "r", encoding="utf-8") as tar:
        tar.extractall(extract_dir)

    # Log all extracted files for debugging
    all_files = []
    for root, _dirs, files in os.walk(extract_dir):
        for file in files:
            file_path = os.path.join(root, file)
            all_files.append(file_path)

    print(f"All extracted files: {[os.path.basename(f) for f in all_files]}")

    # Find important files with more robust detection
    model_files = {}
    for root, _dirs, files in os.walk(extract_dir):
        for file in files:
            file_path = os.path.join(root, file)
            file_lower = file.lower()

            # Look for model weights with various common names
            if (
                file.endswith(".pt")
                or file.endswith(".pth")
                or file.endswith(".ckpt")
                or file.endswith(".bin")
                or "model" in file_lower
                and ("weight" in file_lower or "state" in file_lower)
                or file_lower == "model.pt"
                or file_lower == "pytorch_model.bin"
                or file_lower == "model_weights.ckpt"
            ):
                model_files["model_weights"] = file_path
                print(f"Found model weights: {file}")

            # Look for config files
            elif (
                file == "model_config.yaml"
                or file == "config.yaml"
                or (file.endswith(".yaml") and "config" in file_lower)
            ):
                if "model_config" not in model_files:  # Prefer model_config.yaml
                    model_files["model_config"] = file_path
                    print(f"Found config file: {file}")
                if file == "model_config.yaml":
                    model_files["model_config"] = file_path  # Override with preferred name



    print(f"Found model files: {list(model_files.keys())}")

    # Validate that we found the required files
    if "model_weights" not in model_files:
        raise FileNotFoundError(
            f"Could not find model weights file in {nemo_file_path}. "
            f"Expected files with extensions: .pt, .pth, .ckpt, .bin. "
            f"Found files: {[os.path.basename(f) for f in all_files]}"
        )

    if "model_config" not in model_files:
        raise FileNotFoundError(
            f"Could not find model config file in {nemo_file_path}. "
            f"Expected: model_config.yaml or config.yaml. "
            f"Found files: {[os.path.basename(f) for f in all_files]}"
        )

    return model_files


def write_processor(nemo_config: dict, output_dir, push_to_repo_id=None):
    """
    Create and save a SortformerProcessor (feature extractor only, no tokenizer for diarization).
    """
    # Some NeMo configs nest everything under the top-level "model" key
    cfg = nemo_config.get("model", nemo_config)
    feature_extractor_keys_to_ignore = ["_target_", "pad_to", "frame_splicing", "dither", "normalize", "window", "log"]
    feature_extractor_config_keys_mapping = {
        "sample_rate": "sampling_rate",
        "window_size": "win_length",
        "window_stride": "hop_length",
        "window": "window",
        "n_fft": "n_fft",
        "log": "log",
        "features": "feature_size",
        "dither": "dither",
        "pad_to": "pad_to",
        "pad_value": "padding_value",
        "frame_splicing": "frame_splicing",
        "preemphasis": "preemphasis",
        "hop_length": "hop_length",
    }
    converted_feature_extractor_config = {}

    for key, value in cfg["preprocessor"].items():
        if key in feature_extractor_keys_to_ignore:
            continue
        if key in feature_extractor_config_keys_mapping:
            if key in ["window_size", "window_stride"]:
                value = int(value * cfg["preprocessor"]["sample_rate"])
            converted_feature_extractor_config[feature_extractor_config_keys_mapping[key]] = value
        else:
            raise ValueError(f"Key {key} not found in feature_extractor_keys_mapping")

    feature_extractor = SortformerFeatureExtractor(**converted_feature_extractor_config)

    # Sortformer processor only needs feature extractor (no tokenizer for diarization)
    processor = SortformerProcessor(feature_extractor=feature_extractor)
    processor.save_pretrained(output_dir)

    if push_to_repo_id:
        processor.push_to_hub(push_to_repo_id)


def write_model(nemo_config, model_files, output_dir, push_to_repo_id=None):
    """
    Convert NeMo Sortformer model to HuggingFace format.
    """
    # Some NeMo configs nest everything under the top-level "model" key
    cfg = nemo_config.get("model", nemo_config)
    # Map FastConformer (encoder), Transformer encoder, and Sortformer modules configs
    encoder_keys_to_ignore = [
        "att_context_size",
        "causal_downsampling",
        "stochastic_depth_start_layer",
        "feat_out",
        "stochastic_depth_drop_prob",
        "_target_",
        "ff_expansion_factor",
        "untie_biases",
        "att_context_style",
        "self_attention_model",
        "conv_norm_type",
        "subsampling",
        "stochastic_depth_mode",
        "conv_context_size",
        "dropout_pre_encoder",
    ]
    # NeMo encoder -> SortformerFCEncoderConfig
    encoder_config_keys_mapping = {
        "d_model": "hidden_size",
        "n_heads": "num_attention_heads",
        "n_layers": "num_hidden_layers",
        "feat_in": "num_mel_bins",
        "conv_kernel_size": "conv_kernel_size",
        "subsampling_factor": "subsampling_factor",
        "subsampling_conv_channels": "subsampling_conv_channels",
        "pos_emb_max_len": "max_position_embeddings",
        "dropout": "dropout",
        # NeMo specific names mapped to closest HF equivalents
        "dropout_emb": "dropout_positions",
        "dropout_att": "attention_dropout",
        "xscaling": "scale_input",
    }
    converted_encoder_config = {}

    for key, value in cfg["encoder"].items():
        if key in encoder_keys_to_ignore:
            continue
        if key in encoder_config_keys_mapping:
            converted_encoder_config[encoder_config_keys_mapping[key]] = value
        else:
            # ignore keys we don't explicitly support in HF FC config
            continue

    # NeMo transformer_encoder -> SortformerTFEncoderConfig
    tf_keys_to_ignore = [
        "bias",  # structural flags not exposed in HF config
        "attn_score_dropout_is_same",
        "ffn_dropout_is_same",
        "attn_layer_dropout_is_same",
        "_target_",
    ]
    tf_config_keys_mapping = {
        # NeMo -> Whisper-style TF encoder config
        "d_model": "d_model",
        "n_heads": "encoder_attention_heads",
        "n_layers": "encoder_layers",
        "inner_size": "encoder_ffn_dim",
        "relu_dropout": "activation_dropout",  # if present
        "ffn_dropout": "activation_dropout",
        "attn_score_dropout": "attention_dropout",
        "attn_layer_dropout": "encoder_layerdrop",
        "dropout": "dropout",
        "layer_norm_eps": "layer_norm_eps",
        "initializer_range": "initializer_range",
        "activation": "activation_function",
    }
    converted_tf_config = {}
    if "transformer_encoder" in cfg:
        for key, value in cfg["transformer_encoder"].items():
            if key in tf_keys_to_ignore:
                continue
            if key in tf_config_keys_mapping:
                converted_tf_config[tf_config_keys_mapping[key]] = value
            else:
                # silently ignore unknowns
                continue
    else:
        # fall back to defaults
        converted_tf_config = SortformerTFEncoderConfig().to_dict()

    # NeMo sortformer_modules -> SortformerModulesConfig
    modules_keys_mapping = {
        "num_spks": "num_speakers",
        "dropout_rate": "dropout_rate",
        "fc_d_model": "fc_d_model",
        "tf_d_model": "tf_d_model",
        "subsampling_factor": "subsampling_factor",
        "spkcache_len": "spkcache_len",
        "fifo_len": "fifo_len",
        "chunk_len": "chunk_len",
        "spkcache_update_period": "spkcache_update_period",
        "chunk_left_context": "chunk_left_context",
        "chunk_right_context": "chunk_right_context",
        "spkcache_sil_frames_per_spk": "spkcache_sil_frames_per_spk",
        "causal_attn_rate": "causal_attn_rate",
        "causal_attn_rc": "causal_attn_rc",
        "scores_add_rnd": "scores_add_rnd",
        "max_index": "max_index",
        "pred_score_threshold": "pred_score_threshold",
        "scores_boost_latest": "scores_boost_latest",
        "sil_threshold": "sil_threshold",
        "strong_boost_rate": "strong_boost_rate",
        "weak_boost_rate": "weak_boost_rate",
        "min_pos_scores_rate": "min_pos_scores_rate",
    }
    converted_modules_config = {}
    if "sortformer_modules" in nemo_config:
        for key, value in nemo_config["sortformer_modules"].items():
            if key in modules_keys_mapping:
                converted_modules_config[modules_keys_mapping[key]] = value
    else:
        converted_modules_config = SortformerModulesConfig(num_speakers=nemo_config.get("max_num_of_spks", 4)).to_dict()

    # Load state dict
    state_dict = torch.load(model_files["model_weights"], map_location="cpu", weights_only=True)
    converted_state_dict = {}
    for key, value in state_dict.items():
        # Skip preprocessing weights (featurizer components)
        if key.endswith("featurizer.window") or key.endswith("featurizer.fb"):
            print(f"Skipping preprocessing weight: {key}")
            continue
        # Skip keys that match any of the explicit skip patterns
        if any(re.search(pattern, key) for pattern in NEMO_KEYS_TO_SKIP):
            print(f"Skipping unsupported weight: {key}")
            continue
        converted_key = convert_key(key, NEMO_TO_HF_WEIGHT_MAPPING)
        converted_state_dict[converted_key] = value

    # Create Sortformer config
    model_config = SortformerOfflineConfig(
        num_speakers=cfg.get("max_num_of_spks", 4),
        pil_weight=cfg.get("pil_weight", 0.5),
        ats_weight=cfg.get("ats_weight", 0.5),
        fc_encoder_config=converted_encoder_config,
        tf_encoder_config=converted_tf_config,
        modules_config=converted_modules_config,
    )
    
    print("Saving the configuration.")
    model_config.save_pretrained(output_dir)
    
    print("Loading the checkpoint in a Offline Sortformer model.")
    with torch.device("meta"):
        model = SortformerOffline(model_config)
    model.load_state_dict(converted_state_dict, strict=True, assign=True)
    print("Checkpoint loaded successfully.")
    del model.config._name_or_path

    print("Saving the model.")
    model.save_pretrained(output_dir)

    if push_to_repo_id:
        model.push_to_hub(push_to_repo_id)

    del converted_state_dict, model

    # Safety check: reload the converted model
    gc.collect()
    print("Reloading the model to check if it's saved correctly.")
    SortformerOffline.from_pretrained(output_dir, dtype=torch.bfloat16, device_map="auto")
    print("Model reloaded successfully.")

    del converted_state_dict


def main(
    hf_repo_id,
    output_dir,
    push_to_repo_id=None,
):
    nemo_filename = f"{hf_repo_id.split('/')[-1]}.nemo"
    filepath = cached_file(hf_repo_id, nemo_filename)

    model_files = extract_nemo_archive(filepath, os.path.dirname(filepath))
    nemo_config = yaml.load(open(model_files["model_config"], "r"), Loader=yaml.FullLoader)

    write_processor(nemo_config, output_dir, push_to_repo_id)
    write_model(nemo_config, model_files, output_dir, push_to_repo_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_repo_id", required=True, help="Model repo on huggingface.co (e.g., nvidia/diar_sortformer_4spk-v1)")
    parser.add_argument("--output_dir", required=True, help="Output directory for HuggingFace model")
    parser.add_argument("--push_to_repo_id", help="Repository ID to push the model to on the Hub")
    args = parser.parse_args()
    main(
        args.hf_repo_id,
        args.output_dir,
        args.push_to_repo_id,
    )
