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
"""Processor for Sortformer diarization model."""

from typing import Optional

from ...audio_utils import AudioInput, make_list_of_audio
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from ...utils import logging


logger = logging.get_logger(__name__)


class SortformerProcessorKwargs(ProcessingKwargs, total=False):
    _defaults = {
        "audio_kwargs": {
            "sampling_rate": 16000,
            "padding": "longest",
        },
        "common_kwargs": {"return_tensors": "pt"},
    }


class SortformerProcessor(ProcessorMixin):
    """
    Processor for Sortformer that wraps a feature extractor.
    
    Since Sortformer is a diarization model, it does not require a tokenizer.
    """
    
    attributes = ["feature_extractor"]
    feature_extractor_class = "SortformerFeatureExtractor"

    def __call__(
        self,
        audio: AudioInput,
        sampling_rate: Optional[int] = None,
        **kwargs: Unpack[SortformerProcessorKwargs],
    ):
        """
        Process audio input for the Sortformer model.
        
        Args:
            audio: Audio input (numpy array, list of arrays, etc.)
            sampling_rate: Sampling rate of the audio
            **kwargs: Additional arguments passed to the feature extractor
            
        Returns:
            BatchFeature with input_features and attention_mask
        """
        audio = make_list_of_audio(audio)

        output_kwargs = self._merge_kwargs(
            SortformerProcessorKwargs,
            **kwargs,
        )

        if sampling_rate is None:
            logger.warning_once(
                f"You've provided audio without specifying the sampling rate. It will be assumed to be {output_kwargs['audio_kwargs']['sampling_rate']}, which can result in silent errors."
            )
        elif sampling_rate != output_kwargs["audio_kwargs"]["sampling_rate"]:
            raise ValueError(
                f"The sampling rate of the audio ({sampling_rate}) does not match the sampling rate of the processor ({output_kwargs['audio_kwargs']['sampling_rate']}). Please resample the audio to the expected sampling rate."
            )

        inputs = self.feature_extractor(audio, **output_kwargs["audio_kwargs"])
        return inputs

    @property
    def model_input_names(self):
        return self.feature_extractor.model_input_names


__all__ = ["SortformerProcessor"]
