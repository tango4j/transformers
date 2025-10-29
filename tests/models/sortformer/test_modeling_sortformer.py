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
"""Testing suite for the Sortformer model."""

import unittest

import numpy as np

from transformers import SortformerConfig, SortformerFeatureExtractor, SortformerModel, SortformerProcessor
from transformers.testing_utils import require_torch, slow, torch_device

from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor


if torch_device != "meta":
    import torch


class SortformerModelTester:
    def __init__(
        self,
        parent,
        batch_size=2,
        seq_length=1024,
        num_mel_bins=80,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=512,
        num_speakers=4,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.num_mel_bins = num_mel_bins
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.num_speakers = num_speakers

    def prepare_config_and_inputs(self):
        input_features = ids_tensor([self.batch_size, self.seq_length, self.num_mel_bins], vocab_size=1000).float()
        attention_mask = torch.ones([self.batch_size, self.seq_length], dtype=torch.long, device=torch_device)

        config = self.get_config()

        return config, input_features, attention_mask

    def get_config(self):
        return SortformerConfig(
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            num_mel_bins=self.num_mel_bins,
            num_speakers=self.num_speakers,
        )

    def create_and_check_model(self, config, input_features, attention_mask):
        model = SortformerModel(config=config)
        model.to(torch_device)
        model.eval()
        result = model(input_features=input_features, attention_mask=attention_mask)
        
        self.parent.assertEqual(
            result.logits.shape,
            (self.batch_size, self.seq_length, self.num_speakers),
        )

    def prepare_config_and_inputs_for_common(self):
        config, input_features, attention_mask = self.prepare_config_and_inputs()
        inputs_dict = {"input_features": input_features, "attention_mask": attention_mask}
        return config, inputs_dict


@require_torch
class SortformerModelTest(ModelTesterMixin, unittest.TestCase):
    all_model_classes = (SortformerModel,) if torch_device != "meta" else ()
    test_torchscript = False
    test_pruning = False
    test_resize_embeddings = False
    test_head_masking = False
    
    def setUp(self):
        self.model_tester = SortformerModelTester(self)
        self.config_tester = ConfigTester(self, config_class=SortformerConfig, hidden_size=37)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model(*config_and_inputs)


@require_torch
class SortformerFeatureExtractionTest(unittest.TestCase):
    def setUp(self):
        self.feature_extractor = SortformerFeatureExtractor(
            feature_size=80,
            sampling_rate=16000,
            hop_length=160,
            n_fft=512,
            win_length=400,
        )

    def test_feature_extractor_properties(self):
        self.assertEqual(self.feature_extractor.feature_size, 80)
        self.assertEqual(self.feature_extractor.sampling_rate, 16000)
        self.assertEqual(self.feature_extractor.hop_length, 160)

    def test_call_with_numpy_array(self):
        # Create random audio (1 second at 16kHz)
        raw_speech = np.random.randn(16000).astype(np.float32)
        
        inputs = self.feature_extractor(
            raw_speech, 
            sampling_rate=16000,
            return_tensors="pt"
        )
        
        self.assertIn("input_features", inputs)
        self.assertIn("attention_mask", inputs)
        self.assertEqual(len(inputs["input_features"].shape), 3)  # (batch, time, features)

    def test_call_with_list(self):
        # Create batch of random audio
        raw_speech = [np.random.randn(16000).astype(np.float32) for _ in range(2)]
        
        inputs = self.feature_extractor(
            raw_speech,
            sampling_rate=16000,
            return_tensors="pt"
        )
        
        self.assertEqual(inputs["input_features"].shape[0], 2)  # batch size


@require_torch
class SortformerProcessorTest(unittest.TestCase):
    def setUp(self):
        self.feature_extractor = SortformerFeatureExtractor()
        self.processor = SortformerProcessor(feature_extractor=self.feature_extractor)

    def test_processor_call(self):
        raw_speech = np.random.randn(16000).astype(np.float32)
        
        inputs = self.processor(raw_speech, sampling_rate=16000, return_tensors="pt")
        
        self.assertIn("input_features", inputs)
        self.assertIn("attention_mask", inputs)


@require_torch
class SortformerModelIntegrationTest(unittest.TestCase):
    @slow
    def test_inference_base_model(self):
        # This is a placeholder for integration testing with actual checkpoints
        # In practice, you would load a real checkpoint from the hub
        config = SortformerConfig(
            hidden_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_speakers=4,
        )
        model = SortformerModel(config)
        model.eval()
        
        # Create synthetic audio features
        batch_size, seq_length, num_mel_bins = 1, 100, 80
        input_features = torch.randn(batch_size, seq_length, num_mel_bins)
        attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long)
        
        with torch.no_grad():
            outputs = model(input_features=input_features, attention_mask=attention_mask)
        
        # Check output shape
        expected_shape = (batch_size, seq_length, config.num_speakers)
        self.assertEqual(outputs.logits.shape, expected_shape)
        
        # Check that logits are finite
        self.assertTrue(torch.isfinite(outputs.logits).all())
