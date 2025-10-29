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
"""Sortformer model configuration"""

from ...configuration_utils import PreTrainedConfig
from ...utils import logging


logger = logging.get_logger(__name__)

class SortformerFCEncoderConfig(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`SortformerFCEncoder`]. It is used to instantiate a
    `SortformerFCEncoder` model according to the specified arguments, defining the model architecture.

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.

    Args:
        hidden_size (`int`, *optional*, defaults to 1024):
            Dimension of the layers and the hidden states.
        num_hidden_layers (`int`, *optional*, defaults to 24):
            Number of hidden layers in the Transformer encoder.
        num_attention_heads (`int`, *optional*, defaults to 8):
            Number of attention heads for each attention layer in the Transformer encoder.
        intermediate_size (`int`, *optional*, defaults to 4096):
            Dimension of the "intermediate" (often named feed-forward) layer in the Transformer encoder.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function (function or string) in the encoder and pooler.
        attention_bias (`bool`, *optional*, defaults to `True`):
            Whether to use bias in the attention layers.
        conv_kernel_size (`int`, *optional*, defaults to 9):
            The kernel size of the convolution layers in the Conformer block.
        subsampling_factor (`int`, *optional*, defaults to 8):
            The factor by which the input sequence is subsampled.
        subsampling_conv_channels (`int`, *optional*, defaults to 256):
            The number of channels in the subsampling convolution layers.
        num_mel_bins (`int`, *optional*, defaults to 80):
            Number of mel features.
        subsampling_conv_kernel_size (`int`, *optional*, defaults to 3):
            The kernel size of the subsampling convolution layers.
        subsampling_conv_stride (`int`, *optional*, defaults to 2):
            The stride of the subsampling convolution layers.
        dropout (`float`, *optional*, defaults to 0.1):
            The dropout ratio for all fully connected layers in the embeddings, encoder, and pooler.
        dropout_positions (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the positions in the input sequence.
        layerdrop (`float`, *optional*, defaults to 0.1):
            The dropout ratio for the layers in the encoder.
        activation_dropout (`float`, *optional*, defaults to 0.1):
            The dropout ratio for activations inside the fully connected layer.
        attention_dropout (`float`, *optional*, defaults to 0.1):
            The dropout ratio for the attention layers.
        max_position_embeddings (`int`, *optional*, defaults to 5000):
            The maximum sequence length that this model might ever be used with.
        scale_input (`bool`, *optional*, defaults to `True`):
            Whether to scale the input embeddings.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.

    Example:
        ```python
        >>> from transformers import SortformerFCEncoderModel, SortformerFCEncoderConfig

        >>> # Initializing a `SortformerFCEncoder` configuration
        >>> configuration = SortformerFCEncoderConfig()

        >>> # Initializing a model from the configuration
        >>> model = SortformerFCEncoderModel(configuration)

        >>> # Accessing the model configuration
        >>> configuration = model.config
        ```

    This configuration class is based on the SortformerFCEncoder architecture from NVIDIA NeMo. You can find more details
    and pre-trained models at [nvidia/diar_sortformer_4spk-v1](https://huggingface.co/nvidia/diar_sortformer_4spk-v1).
    """

    model_type = "sortformer_fc_encoder"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hidden_size=512,
        num_hidden_layers=18,
        num_attention_heads=8,
        intermediate_size=2048,
        hidden_act="silu",
        attention_bias=True,
        conv_kernel_size=9,
        subsampling_factor=8,
        subsampling_conv_channels=256,
        num_mel_bins=80,
        subsampling_conv_kernel_size=3,
        subsampling_conv_stride=2,
        dropout=0.1,
        dropout_positions=0.0,
        layerdrop=0.1,
        activation_dropout=0.1,
        attention_dropout=0.1,
        max_position_embeddings=5000,
        scale_input=True,
        initializer_range=0.02,
        **kwargs,
    ):
        super().__init__(
            **kwargs,
        )
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads  # LlamaAttention compatibility
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias

        if (conv_kernel_size - 1) % 2 != 0:
            raise ValueError(f"conv_kernel_size must be odd, got {conv_kernel_size}")
        self.conv_kernel_size = conv_kernel_size

        self.subsampling_conv_kernel_size = subsampling_conv_kernel_size
        self.subsampling_conv_stride = subsampling_conv_stride

        self.subsampling_factor = subsampling_factor
        self.subsampling_conv_channels = subsampling_conv_channels
        self.num_mel_bins = num_mel_bins

        self.dropout = dropout
        self.dropout_positions = dropout_positions
        self.layerdrop = layerdrop
        self.activation_dropout = activation_dropout
        self.attention_dropout = attention_dropout
        self.max_position_embeddings = max_position_embeddings
        self.scale_input = scale_input
        self.initializer_range = initializer_range

class SortformerTFEncoderConfig(PreTrainedConfig):
    r"""
    Configuration class for the Sortformer Transformer encoder (Whisper-style).

    We reuse Whisper's encoder layer design for the top Transformer stack, so the configuration mirrors
    Whisper's encoder-related fields. This encoder sits on top of the FastConformer (fc) encoder.

    Args:
        d_model (`int`, *optional*, defaults to 192):
            Dimensionality of the encoder layers (tf_d_model in NeMo).
        encoder_layers (`int`, *optional*, defaults to 18):
            Number of encoder layers.
        encoder_attention_heads (`int`, *optional*, defaults to 8):
            Number of attention heads.
        encoder_ffn_dim (`int`, *optional*, defaults to 768):
            Dimension of the feed-forward layer.
        activation_function (`str`, *optional*, defaults to `"relu"`):
            Activation function to use. One of `gelu`, `relu`, `silu`, `gelu_new`.
        dropout (`float`, *optional*, defaults to 0.5):
            Dropout probability applied in encoder layers.
        attention_dropout (`float`, *optional*, defaults to 0.5):
            Dropout probability on attention weights.
        activation_dropout (`float`, *optional*, defaults to 0.5):
            Dropout probability on the intermediate (FFN) activations.
        encoder_layerdrop (`float`, *optional*, defaults to 0.0):
            LayerDrop probability for encoder layers.
        layer_norm_eps (`float`, *optional*, defaults to 1e-5):
            Epsilon used by layer normalization layers.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Stddev for weight initialization.
        init_std (`float`, *optional*, defaults to 0.02):
            Standard deviation for weight initialization. Alias for initializer_range for Whisper compatibility.
        num_mel_bins (`int`, *optional*, defaults to 80):
            Number of mel features. Not used for Sortformer but kept for compatibility with Whisper encoder.
        scale_embedding (`bool`, *optional*, defaults to `False`):
            Scale embeddings by sqrt(d_model). Not used for Sortformer but kept for compatibility with Whisper encoder.
        pad_token_id (`int`, *optional*, defaults to 0):
            Padding token id. Not used for Sortformer but kept for compatibility with Whisper encoder.
        max_source_positions (`int`, *optional*, defaults to 1500):
            Maximum sequence length. Not used for Sortformer but kept for compatibility with Whisper encoder.

    Note:
        We intentionally do not include Whisper's convolutional mel front-end or positional embeddings here,
        since Sortformer uses the FastConformer encoder output as input to this Transformer stack.
    """

    model_type = "sortformer_tf_encoder"

    def __init__(
        self,
        d_model=192,
        encoder_layers=18,
        encoder_attention_heads=8,
        encoder_ffn_dim=768,
        activation_function="relu",
        dropout=0.5,
        attention_dropout=0.5,
        activation_dropout=0.5,
        encoder_layerdrop=0.0,
        layer_norm_eps=1e-5,
        initializer_range=0.02,
        init_std=0.02,
        num_mel_bins=80,
        scale_embedding=False,
        pad_token_id=0,
        max_source_positions=1500,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.encoder_layers = encoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.activation_function = activation_function
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.encoder_layerdrop = encoder_layerdrop
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        self.init_std = init_std
        self.num_mel_bins = num_mel_bins
        self.scale_embedding = scale_embedding
        self.pad_token_id = pad_token_id
        self.max_source_positions = max_source_positions

class SortformerModulesConfig(PreTrainedConfig):
    r"""
    Configuration class for the Sortformer modules.

    This configuration class contains parameters for the Sortformer-specific modules that handle
    speaker projection, streaming state management, and speaker cache compression. These modules
    sit on top of the FastConformer and Transformer encoders.

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.

    Args:
        num_speakers (`int`, *optional*, defaults to 4):
            Maximum number of speakers the model can handle simultaneously.
        dropout_rate (`float`, *optional*, defaults to 0.5):
            Dropout rate for the sortformer modules.
        fc_d_model (`int`, *optional*, defaults to 512):
            Dimension of the FastConformer encoder output (input to sortformer modules).
        tf_d_model (`int`, *optional*, defaults to 192):
            Dimension of the Transformer encoder (hidden size for sortformer modules).
        subsampling_factor (`int`, *optional*, defaults to 8):
            Subsampling factor from the FastConformer encoder.
        spkcache_len (`int`, *optional*, defaults to 188):
            Length of the speaker cache for streaming inference.
        fifo_len (`int`, *optional*, defaults to 0):
            Length of the FIFO queue for streaming inference. Set to 0 for offline mode.
        chunk_len (`int`, *optional*, defaults to 188):
            Length of each chunk for streaming inference.
        spkcache_update_period (`int`, *optional*, defaults to 188):
            Period for updating the speaker cache during streaming inference.
        chunk_left_context (`int`, *optional*, defaults to 1):
            Left context size for each chunk in streaming mode.
        chunk_right_context (`int`, *optional*, defaults to 1):
            Right context size for each chunk in streaming mode.
        spkcache_sil_frames_per_spk (`int`, *optional*, defaults to 5):
            Number of silence frames to keep per speaker in the speaker cache.
        causal_attn_rate (`float`, *optional*, defaults to 0.5):
            Rate at which to apply causal attention during training.
        causal_attn_rc (`int`, *optional*, defaults to 30):
            Right context size when using causal attention.
        scores_add_rnd (`float`, *optional*, defaults to 2.0):
            Random noise to add to speaker scores during training.
        max_index (`int`, *optional*, defaults to 10000):
            Maximum index value for speaker cache compression.
        pred_score_threshold (`float`, *optional*, defaults to 1e-06):
            Threshold for speaker prediction scores.
        scores_boost_latest (`float`, *optional*, defaults to 0.5):
            Boost factor for latest frames in speaker cache.
        sil_threshold (`float`, *optional*, defaults to 0.1):
            Threshold for silence detection in speaker cache.
        strong_boost_rate (`float`, *optional*, defaults to 0.3):
            Rate of strong boosting for speaker cache compression.
        weak_boost_rate (`float`, *optional*, defaults to 0.7):
            Rate of weak boosting for speaker cache compression.
        min_pos_scores_rate (`float`, *optional*, defaults to 0.5):
            Minimum rate of positive scores required for speaker cache compression.

    Example:
        ```python
        >>> from transformers import SortformerModulesConfig

        >>> # Initializing a Sortformer modules configuration
        >>> modules_config = SortformerModulesConfig()

        >>> # This is typically used as part of the full Sortformer model configuration
        ```

    This configuration is based on the Sortformer modules from NVIDIA NeMo, which handle
    speaker projection, streaming state management, and speaker cache compression for efficient
    streaming speaker diarization.
    """

    model_type = "sortformer_modules"

    def __init__(
        self,
        num_speakers=4,
        dropout_rate=0.5,
        fc_d_model=512,
        tf_d_model=192,
        subsampling_factor=8,
        spkcache_len=188,
        fifo_len=0,
        chunk_len=188,
        spkcache_update_period=188,
        chunk_left_context=1,
        chunk_right_context=1,
        spkcache_sil_frames_per_spk=5,
        causal_attn_rate=0.5,
        causal_attn_rc=30,
        scores_add_rnd=2.0,
        max_index=10000,
        pred_score_threshold=1e-06,
        scores_boost_latest=0.5,
        sil_threshold=0.1,
        strong_boost_rate=0.3,
        weak_boost_rate=0.7,
        min_pos_scores_rate=0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_speakers = num_speakers
        self.dropout_rate = dropout_rate
        self.fc_d_model = fc_d_model
        self.tf_d_model = tf_d_model
        self.subsampling_factor = subsampling_factor

        # Streaming parameters
        self.spkcache_len = spkcache_len
        self.fifo_len = fifo_len
        self.chunk_len = chunk_len
        self.spkcache_update_period = spkcache_update_period
        self.chunk_left_context = chunk_left_context
        self.chunk_right_context = chunk_right_context
        self.spkcache_sil_frames_per_spk = spkcache_sil_frames_per_spk

        # Training and inference parameters
        self.causal_attn_rate = causal_attn_rate
        self.causal_attn_rc = causal_attn_rc
        self.scores_add_rnd = scores_add_rnd
        self.max_index = max_index
        self.pred_score_threshold = pred_score_threshold
        self.scores_boost_latest = scores_boost_latest
        self.sil_threshold = sil_threshold
        self.strong_boost_rate = strong_boost_rate
        self.weak_boost_rate = weak_boost_rate
        self.min_pos_scores_rate = min_pos_scores_rate


class SortformerOfflineConfig(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`SortformerForOfflineDiarization`]. It is used to instantiate a
    Sortformer offline diarization model according to the specified arguments, defining the model architecture.

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.

    Args:
        num_speakers (`int`, *optional*, defaults to 4):
            Maximum number of speakers the model can handle simultaneously.
        pil_weight (`float`, *optional*, defaults to 0.5):
            Weight for Permutation Invariant Loss during training.
        ats_weight (`float`, *optional*, defaults to 0.5):
            Weight for Arrival Time Sort loss during training.
        fc_encoder_config (`Union[dict, SortformerFCEncoderConfig]`, *optional*):
            The config object or dictionary of the FastConformer encoder.
        tf_encoder_config (`Union[dict, SortformerTFEncoderConfig]`, *optional*):
            The config object or dictionary of the Transformer encoder.
        modules_config (`Union[dict, SortformerModulesConfig]`, *optional*):
            The config object or dictionary of the Sortformer modules (speaker projection, streaming params, cache).

    Example:
        ```python
        >>> from transformers import SortformerForOfflineDiarization, SortformerOfflineConfig

        >>> # Initializing a Sortformer offline configuration
        >>> configuration = SortformerOfflineConfig()

        >>> # Initializing a model from the configuration
        >>> model = SortformerForOfflineDiarization(configuration)

        >>> # Accessing the model configuration
        >>> configuration = model.config
        ```

    This configuration class is based on the Sortformer architecture from NVIDIA NeMo. You can find more details
    and pre-trained models at [nvidia/diar_sortformer_4spk-v1](https://huggingface.co/nvidia/diar_sortformer_4spk-v1).
    """

    model_type = "sortformer"
    sub_configs = {
        "fc_encoder_config": SortformerFCEncoderConfig,
        "tf_encoder_config": SortformerTFEncoderConfig,
        "modules_config": SortformerModulesConfig,
    }

    def __init__(
        self,
        num_speakers=4,
        pil_weight=0.5,
        ats_weight=0.5,
        fc_encoder_config=None,
        tf_encoder_config=None,
        modules_config=None,
        **kwargs,
    ):
        self.num_speakers = num_speakers
        self.pil_weight = pil_weight
        self.ats_weight = ats_weight

        # Initialize FastConformer encoder config
        if isinstance(fc_encoder_config, dict):
            self.fc_encoder_config = SortformerFCEncoderConfig(**fc_encoder_config)
        elif fc_encoder_config is None:
            self.fc_encoder_config = SortformerFCEncoderConfig()
        else:
            self.fc_encoder_config = fc_encoder_config

        # Initialize Transformer encoder config
        if isinstance(tf_encoder_config, dict):
            self.tf_encoder_config = SortformerTFEncoderConfig(**tf_encoder_config)
        elif tf_encoder_config is None:
            self.tf_encoder_config = SortformerTFEncoderConfig()
        else:
            self.tf_encoder_config = tf_encoder_config

        # Initialize Sortformer modules config
        if isinstance(modules_config, dict):
            self.modules_config = SortformerModulesConfig(**modules_config)
        elif modules_config is None:
            # default: tie num_speakers to top-level for convenience
            self.modules_config = SortformerModulesConfig(num_speakers=num_speakers)
        else:
            self.modules_config = modules_config

        self.initializer_range = self.fc_encoder_config.initializer_range

        super().__init__(
            **kwargs,
        )

    @classmethod
    def from_encoders_configs(
        cls, 
        fc_encoder_config: SortformerFCEncoderConfig, 
        tf_encoder_config: SortformerTFEncoderConfig, 
        **kwargs
    ):
        r"""
        Instantiate a [`SortformerOfflineConfig`] from FastConformer and Transformer encoder configurations.

        Returns:
            [`SortformerOfflineConfig`]: An instance of a configuration object
        """

        return cls(
            fc_encoder_config=fc_encoder_config.to_dict(),
            tf_encoder_config=tf_encoder_config.to_dict(), 
            **kwargs
        )

__all__ = [
    "SortformerFCEncoderConfig",
    "SortformerTFEncoderConfig",
    "SortformerModulesConfig",
    "SortformerOfflineConfig",
]
