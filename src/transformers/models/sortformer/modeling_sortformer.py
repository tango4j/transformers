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
from typing import Optional, Tuple

import torch
from torch import nn

from ...modeling_utils import PreTrainedModel
from ...utils import ModelOutput, logging
from .configuration_sortformer import (
    SortformerOfflineConfig,
    SortformerFCEncoderConfig,
)
from ..parakeet.modeling_parakeet import ParakeetEncoder


logger = logging.get_logger(__name__)


@dataclass
class SortformerOutput(ModelOutput):
    """
    Output type for Sortformer model.
    
    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Diarization loss (combination of permutation-invariant loss and sort loss).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, num_speakers)`):
            Diarization logits (speaker activity predictions per frame).
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings + one for each layer).
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True`):
            Attention weights.
    """
    
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None


class SortformerPreTrainedModel(PreTrainedModel):
    """
    An abstract class to handle weights initialization and a simple interface for downloading and loading pretrained
    models.
    """
    
    config_class = SortformerOfflineConfig
    base_model_prefix = "sortformer"
    main_input_name = "input_features"
    supports_gradient_checkpointing = True

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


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


class SortformerOffline(SortformerPreTrainedModel):
    """
    The Sortformer model for offline speaker diarization.
    
    This model combines:
    1. FastConformer encoder (borrowed from Parakeet)
    2. Transformer encoder on top
    3. Speaker projection and diarization head
    
    It outputs speaker embeddings and diarization logits.
    """
    
    def __init__(self, config: SortformerOfflineConfig):
        super().__init__(config)
        self.config = config
        
        # FastConformer encoder (bottom layers)
        self.fc_encoder = SortformerFCEncoder(config.fc_encoder_config)
        
        # TODO: Add Transformer encoder (top layers) using config.tf_encoder_config
        # TODO: Add sortformer modules using config.modules_config
        
        # Placeholder: Output projection to speaker logits
        # This should be part of the sortformer modules
        self.classifier = nn.Linear(
            config.tf_encoder_config.d_model,
            config.num_speakers
        )
        
        # Initialize weights
        self.post_init()
        
    def forward(
        self,
        input_features: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> SortformerOutput:
        """
        Args:
            input_features (`torch.FloatTensor` of shape `(batch_size, sequence_length, num_mel_bins)`):
                Mel-filterbank features extracted from audio.
            attention_mask (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices.
            labels (`torch.FloatTensor` of shape `(batch_size, sequence_length, num_speakers)`, *optional*):
                Ground truth speaker labels for computing the diarization loss.
            output_attentions (`bool`, *optional*):
                Whether to return attention weights.
            output_hidden_states (`bool`, *optional*):
                Whether to return hidden states.
            return_dict (`bool`, *optional*):
                Whether to return a ModelOutput instead of a plain tuple.
                
        Returns:
            `SortformerOutput` or tuple with logits and optional loss.
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # FastConformer encoding
        fc_output = self.fc_encoder(
            input_features=input_features,
            attention_mask=attention_mask,
            output_attention_mask=True,
        )
        hidden_states = fc_output.last_hidden_state
        
        # Update attention mask after subsampling
        if fc_output.attention_mask is not None:
            attention_mask = fc_output.attention_mask
        
        # TODO: Add Transformer encoder forward pass here
        # TODO: Add sortformer modules forward pass here
        
        # Project to speaker logits
        logits = self.classifier(hidden_states)
        
        # Compute loss if labels are provided
        loss = None
        if labels is not None:
            # Placeholder: simple BCE loss
            # TODO: Implement permutation-invariant loss and sort loss
            loss_fct = nn.BCEWithLogitsLoss()
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits = logits.view(-1, self.config.num_speakers)[active_loss]
                active_labels = labels.view(-1, self.config.num_speakers)[active_loss]
                loss = loss_fct(active_logits, active_labels)
            else:
                loss = loss_fct(logits.view(-1, self.config.num_speakers), labels.view(-1, self.config.num_speakers))
        
        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        
        return SortformerOutput(
            loss=loss,
            logits=logits,
            hidden_states=None,  # TODO: implement if output_hidden_states
            attentions=None,  # TODO: implement if output_attentions
        )


__all__ = ["SortformerOfflineConfig", "SortformerOffline", "SortformerPreTrainedModel", "SortformerFCEncoder"]
