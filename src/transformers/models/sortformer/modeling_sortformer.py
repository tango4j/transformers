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
"""PyTorch Sortformer model for speaker diarization."""

from dataclasses import dataclass
from typing import Optional
import math

import torch
from torch import nn

from ...modeling_outputs import BaseModelOutput
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.generic import check_model_inputs
from ..parakeet.modeling_parakeet import ParakeetEncoder, ParakeetEncoderAttention
from ..whisper.modeling_whisper import WhisperEncoder, WhisperEncoderLayer
from .configuration_sortformer import (
    SortformerFCEncoderConfig,
    SortformerTFEncoderConfig,
    SortformerOfflineConfig,
    SortformerModulesConfig,
)

logger = logging.get_logger(__name__)


@dataclass
@auto_docstring(
    custom_intro="""
    Output type for Sortformer model, containing speaker diarization predictions.
    """
)
class SortformerOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None

class SortformerFCEncoder(ParakeetEncoder):
    """
    FastConformer encoder for Sortformer.
    
    Inherits from ParakeetEncoder since both models are based on Fast-Conformer architecture.
    The only difference is the configuration type - this uses SortformerFCEncoderConfig
    instead of ParakeetEncoderConfig.
    """
    config_class = SortformerFCEncoderConfig
    base_model_prefix = "fc_encoder"
    
    def __init__(self, config: SortformerFCEncoderConfig):
        # ParakeetEncoder.__init__ expects a ParakeetEncoderConfig, but our config
        # has the same structure, so we can pass it directly
        super().__init__(config)


class SortformerTFEncoder(WhisperEncoder):
    """
    Transformer encoder neural modulefor Sortformer.

    Inherits from WhisperEncoder since both models are based on Transformer encoder architecture.
    Both are handling audio related hidden states, but SortformerTFEncoder is not using Convolutional 
    layers and positional embeddings.
    """
    config_class = SortformerTFEncoderConfig
    base_model_prefix = "tf_encoder"

    def __init__(self, config: SortformerTFEncoderConfig):
        # WhisperEncoder.__init__ expects a WhisperEncoderConfig, but our config
        # has the same structure, so we can pass it directly
        super().__init__(config)
        self.dropout = config.dropout
        self.layerdrop = config.encoder_layerdrop

        embed_dim = config.d_model
        # self.num_mel_bins = config.num_mel_bins
        self.padding_idx = config.pad_token_id
        self.max_source_positions = config.max_source_positions
        # self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0

        # self.conv1 = nn.Conv1d(self.num_mel_bins, embed_dim, kernel_size=3, padding=1)
        # self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)

        self.embed_positions = nn.Embedding(self.max_source_positions, embed_dim)
        self.embed_positions.requires_grad_(False)

        # Remove these variables entirely from state_dict
        self.conv1 = None
        self.conv2 = None
        # self.embed_positions = None

        self.layers = nn.ModuleList([WhisperEncoderLayer(config) for _ in range(config.encoder_layers)])
        # self.layer_norm = nn.LayerNorm(config.d_model)
        self.layer_norm = None

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def _freeze_parameters(self):
        for param in self.parameters():
            param.requires_grad = False
        self._requires_grad = False  # noqa: W0201

    # def get_input_embeddings(self) -> nn.Module:
    #     return self.conv1

    # def set_input_embeddings(self, value: nn.Module):
    #     self.conv1 = value

    def forward(
        self,
        input_features,
        attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        r"""
        Args:
            input_features (`torch.FloatTensor` of shape `(batch_size, sequence_length, d_model)`):
                Hidden states from the FastConformer encoder. Unlike Whisper, this encoder does not process
                raw mel features but instead receives already-encoded representations from the FC encoder.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:
                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            output_hidden_states (`bool`, *optional*):
                Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
                for more detail.
            return_dict (`bool`, *optional*):
                Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        """

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Input is already encoded by FastConformer, no conv layers needed
        hidden_states = input_features
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        for encoder_layer in self.layers:
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)

            layer_outputs = encoder_layer(
                hidden_states,
                attention_mask,
                output_attentions=output_attentions,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        # hidden_states = self.layer_norm(hidden_states)
        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)

        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions
        )

@auto_docstring
class SortformerPreTrainedModel(PreTrainedModel):
    config_class = SortformerOfflineConfig
    base_model_prefix = "model"
    main_input_name = "input_features"
    input_modalities = "audio"
    supports_gradient_checkpointing = True
    _no_split_modules = ["ParakeetEncoderBlock", "WhisperEncoderLayer"]
    _supports_flat_attention_mask = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_flash_attn = False  # TODO: add support when flash attention supports custom attention bias

    def _init_weights(self, module):
        super()._init_weights(module)

        # if hasattr(self.config, "initializer_range"):
        #     std = self.config.initializer_range
        # else:
        #     std = 0.02

        # if isinstance(module, nn.Linear):
        #     module.weight.data.normal_(mean=0.0, std=std)
        #     if module.bias is not None:
        #         module.bias.data.zero_()
        # elif isinstance(module, nn.LayerNorm):
        #     module.bias.data.zero_()
        #     module.weight.data.fill_(1.0)

        if hasattr(self.config, "initializer_range"):
            std = self.config.initializer_range
        else:
            # 0.02 is the standard default value across the library
            std = 0.02

        if isinstance(module, ParakeetEncoderAttention):
            # Initialize positional bias parameters
            module.bias_u.data.normal_(mean=0.0, std=std)
            module.bias_v.data.normal_(mean=0.0, std=std)

    def _get_subsampling_output_length(self, input_lengths: torch.Tensor):
        fc_encoder_config = self.config.fc_encoder_config if isinstance(self.config, SortformerOfflineConfig) else self.config

        kernel_size = fc_encoder_config.subsampling_conv_kernel_size
        stride = fc_encoder_config.subsampling_conv_stride
        num_layers = int(math.log2(fc_encoder_config.subsampling_factor))

        all_paddings = (kernel_size - 1) // 2 * 2
        add_pad = all_paddings - kernel_size
        lengths = input_lengths

        for _ in range(num_layers):
            lengths = torch.div(lengths.to(dtype=torch.float) + add_pad, stride) + 1.0
            lengths = torch.floor(lengths)

        return lengths.to(dtype=torch.int)

    def _get_output_attention_mask(self, attention_mask: torch.Tensor, target_length: Optional[int] = None):
        """
        Convert the input attention mask to its subsampled form. `target_length` sets the desired output length, useful
        when the attention mask length differs from `sum(-1).max()` (i.e., when the longest sequence in the batch is padded)
        """
        output_lengths = self._get_subsampling_output_length(attention_mask.sum(-1))
        # Use target_length if provided, otherwise use max length in batch
        max_length = target_length if target_length is not None else output_lengths.max()
        attention_mask = torch.arange(max_length, device=attention_mask.device) < output_lengths[:, None]
        return attention_mask


class SortformerModules(PreTrainedModel):
    """Use SortformerModulesConfig to initialize the module"""
    def __init__(self, config: SortformerModulesConfig):
        super().__init__(config)
        self.subsampling_factor = config.subsampling_factor
        self.fc_d_model = config.fc_d_model
        self.tf_d_model = config.tf_d_model
        self.hidden_size = config.tf_d_model
        self.n_spk: int = config.num_speakers
        self.hidden_to_spks = nn.Linear(2 * self.hidden_size, self.n_spk)
        self.first_hidden_to_hidden = nn.Linear(self.hidden_size, self.hidden_size)
        self.single_hidden_to_spks = nn.Linear(self.hidden_size, self.n_spk)
        self.dropout = config.dropout_rate
        self.single_hidden_to_spks = nn.Linear(config.tf_d_model, config.num_speakers)
        self.dropout_rate = config.dropout_rate
        self.encoder_proj = nn.Linear(self.fc_d_model, self.tf_d_model)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            module.bias.data.fill_(0.01)


    @staticmethod
    def length_to_mask(lengths, max_length: int):
        """
        Convert length values to encoder mask input tensor

        Args:
            lengths (torch.Tensor): Tensor containing lengths of sequences
            max_length (int): maximum sequence length

        Returns:
            mask (torch.Tensor): Tensor of shape (batch_size, max_len) containing 0's
                                 in the padded region and 1's elsewhere
        """
        batch_size = lengths.shape[0]
        arange = torch.arange(max_length, device=lengths.device)
        mask = arange.expand(batch_size, max_length) < lengths.unsqueeze(1)
        return mask

    def forward_speaker_sigmoids(self, hidden_out):
        """
        The final layer that outputs speaker probabilities using the Sigmoid activation function.

        Args:
            hidden_out (torch.Tensor): Tensor containing hidden states from the encoder
                Shape: (batch_size, n_frames, hidden_dim)

        Returns:
            preds (torch.Tensor): Tensor containing speaker probabilities computed using
                the Sigmoid activation function
                Shape: (batch_size, n_frames, n_spk)
        """
        hidden_out = nn.functional.dropout(nn.functional.relu(hidden_out), p=self.dropout_rate, training=self.training)
        hidden_out = self.first_hidden_to_hidden(hidden_out)
        hidden_out = nn.functional.dropout(nn.functional.relu(hidden_out), p=self.dropout_rate, training=self.training)
        spk_preds = self.single_hidden_to_spks(hidden_out)
        preds = nn.functional.sigmoid(spk_preds)
        return preds


@auto_docstring(
    custom_intro="""
    Sortformer model for offline speaker diarization. This model combines a FastConformer encoder
    with a Transformer encoder to predict speaker activities over time.
    """
)
class SortformerOffline(SortformerPreTrainedModel):
    def __init__(self, config: SortformerOfflineConfig):
        super().__init__(config)
        self.config = config
        # FastConformer encoder (bottom layers)
        self.fc_encoder = SortformerFCEncoder(config.fc_encoder_config)
        self.tf_encoder = SortformerTFEncoder(config.tf_encoder_config)
        self.sortformer_modules = SortformerModules(config.modules_config)
        if self.sortformer_modules.fc_d_model == self.sortformer_modules.tf_d_model:
            self.sortformer_modules.encoder_proj = None
        # Initialize weights
        self.post_init()
        
    def org_forward(
        self,
        audio_signal,
        audio_signal_length,
    ):
        """
        Forward pass for training and inference.

        Args:
            audio_signal (torch.Tensor): Tensor containing audio waveform
                Shape: (batch_size, num_samples)
            audio_signal_length (torch.Tensor): Tensor containing lengths of audio waveforms
                Shape: (batch_size,)

        Returns:
            preds (torch.Tensor): Sorted tensor containing predicted speaker labels
                Shape: (batch_size, max. diar frame count, num_speakers)
        """
        processed_signal, processed_signal_length = self.process_signal(
            audio_signal=audio_signal, audio_signal_length=audio_signal_length
        )
        processed_signal = processed_signal[:, :, : processed_signal_length.max()]
        if self.streaming_mode:
            preds = self.forward_streaming(processed_signal, processed_signal_length)
        else:
            emb_seq, emb_seq_length = self.frontend_encoder(
                processed_signal=processed_signal, processed_signal_length=processed_signal_length
            )
            preds = self.forward_infer(emb_seq, emb_seq_length)
        return preds
        
    @auto_docstring
    @check_model_inputs()
    @can_return_tuple
    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        **kwargs: Unpack[TransformersKwargs],
    ) -> SortformerOutput:
        r"""
        labels (`torch.FloatTensor` of shape `(batch_size, sequence_length, num_speakers)`, *optional*):
            Ground truth speaker labels for computing the diarization loss. Each value should be between 0 and 1,
            indicating the presence/absence of each speaker at each frame.

        Example:

        ```python
        >>> from transformers import AutoProcessor, SortformerOffline
        >>> from datasets import load_dataset, Audio

        >>> model_id = "nvidia/diar_sortformer_4spk-v1"
        >>> processor = AutoProcessor.from_pretrained(model_id)
        >>> model = SortformerOffline.from_pretrained(model_id)

        >>> ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
        >>> ds = ds.cast_column("audio", Audio(sampling_rate=processor.feature_extractor.sampling_rate))

        >>> inputs = processor(ds[0]["audio"]["array"])
        >>> outputs = model(**inputs)

        >>> # Get speaker activity predictions
        >>> speaker_logits = outputs.logits
        >>> speaker_probs = torch.sigmoid(speaker_logits)
        >>> print(f"Speaker activity shape: {speaker_probs.shape}")
        ```
        """
        # FastConformer encoding
        fc_output = self.fc_encoder(
            input_features=input_features,
            attention_mask=attention_mask,
            output_attention_mask=True,
            **kwargs,
        )
        emb_seq = fc_output.last_hidden_state

        if self.sortformer_modules.encoder_proj is not None:
            emb_seq = self.sortformer_modules.encoder_proj(emb_seq)
        
        # Update attention mask after subsampling
        if fc_output.attention_mask is not None:
            attention_mask = fc_output.attention_mask
        
        # Create encoder mask from attention mask
        # attention_mask shape: (batch_size, seq_length) with values 0 or 1
        emb_seq_lengths = attention_mask.sum(dim=1) if attention_mask is not None else torch.full(
            (emb_seq.shape[0],), emb_seq.shape[1], dtype=torch.long, device=emb_seq.device
        )
        encoder_mask = self.sortformer_modules.length_to_mask(emb_seq_lengths, emb_seq.shape[1])
        
        # Transformer encoder forward pass
        tf_output = self.tf_encoder(
            input_features=emb_seq,
            attention_mask=encoder_mask,
            **kwargs,
        )
        trans_emb_seq = tf_output.last_hidden_state
        
        # Get speaker predictions
        _preds = self.sortformer_modules.forward_speaker_sigmoids(trans_emb_seq)
        logits = _preds * encoder_mask.unsqueeze(-1)
        ### Write a short code that saves a png file of _preds[0] as a heatmap
        # Boost up the width by 10 times by repeating the columns 10 times
        # Binarize _preds by thresholding at 0.5
        # _preds = (_preds > 0.5).float()
        import matplotlib.pyplot as plt
        import numpy as np
        import os
        _preds = np.repeat(_preds[0].cpu().numpy(), 25, axis=1)
        plt.imshow(_preds, cmap='viridis')
        plt.savefig('heatmap.png')
        plt.close()
        print(f"Full path of the saved heatmap: {os.path.abspath('heatmap.png')}")
        import ipdb; ipdb.set_trace()
        
        # TODO: Add loss computation here
        loss = None
        
        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        
        return SortformerOutput(loss=loss, logits=logits)


__all__ = ["SortformerOfflineConfig", "SortformerOffline", "SortformerPreTrainedModel", "SortformerFCEncoder"]
