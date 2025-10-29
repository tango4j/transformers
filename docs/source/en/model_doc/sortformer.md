<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

<div class="flex flex-wrap space-x-1">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DE3412?style=flat&logo=pytorch&logoColor=white">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
</div>

# Sortformer

## Overview

Sortformer is an end-to-end neural speaker diarization model from NVIDIA NeMo that predicts "who spoke when" in multi-speaker audio recordings. The model combines a [Fast Conformer](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html#fast-conformer) encoder with a Transformer encoder to output frame-level speaker activity predictions.

**Model Architecture**

- **Fast Conformer Encoder**: A linearly scalable Conformer architecture that processes mel-spectrogram features and reduces sequence length through subsampling. This is the same encoder used in [Parakeet](./parakeet.md) models (see [`SortformerFCEncoder`] for the encoder implementation).
- **Transformer Encoder**: Additional transformer layers stacked on top of the Fast Conformer encoder to model speaker interactions and temporal patterns.
- **Speaker Projection Head**: Projects the encoded representations to per-speaker activity predictions.

**Key Features**

- **Permutation-Invariant Training**: Uses permutation-invariant loss (PIT loss) and Sort loss to handle the label permutation problem in speaker diarization.
- **Multi-Speaker Support**: Designed to handle up to 4 speakers simultaneously (configurable).
- **No Tokenizer Required**: Unlike ASR models, Sortformer directly outputs speaker activities without text generation, so no tokenizer is needed.

The original implementation can be found in [NVIDIA NeMo](https://github.com/NVIDIA/NeMo).
Model checkpoints are available under [the NVIDIA organization](https://huggingface.co/nvidia/models?search=sortformer).

This model was contributed by [Taejin Park](https://huggingface.co/taejinp) and the NVIDIA NeMo team.

## Usage

### Basic usage

```py
from transformers import AutoProcessor, AutoModel
from datasets import load_dataset, Audio
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoProcessor.from_pretrained("nvidia/diar_sortformer_4spk-v1")
model = AutoModel.from_pretrained("nvidia/diar_sortformer_4spk-v1", device_map=device)

# Load audio sample
ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
ds = ds.cast_column("audio", Audio(sampling_rate=processor.feature_extractor.sampling_rate))
audio_sample = ds[0]["audio"]["array"]

# Process audio
inputs = processor(audio_sample, sampling_rate=processor.feature_extractor.sampling_rate, return_tensors="pt")
inputs = inputs.to(device)

# Get speaker diarization predictions
with torch.no_grad():
    outputs = model(**inputs)

# outputs.logits contains frame-level speaker activity logits
# Shape: (batch_size, num_frames, num_speakers)
speaker_logits = outputs.logits
speaker_probs = torch.sigmoid(speaker_logits)

print(f"Speaker activity shape: {speaker_probs.shape}")
print(f"Speaker 1 activity (first 10 frames): {speaker_probs[0, :10, 0]}")
```

### Post-processing speaker predictions

```py
import torch

def get_speaker_segments(speaker_probs, threshold=0.5, frame_duration=0.01):
    """
    Convert frame-level speaker probabilities to speaker segments.
    
    Args:
        speaker_probs: Tensor of shape (num_frames, num_speakers) with speaker probabilities
        threshold: Probability threshold for speaker activity
        frame_duration: Duration of each frame in seconds (default: 10ms)
    
    Returns:
        List of tuples (speaker_id, start_time, end_time)
    """
    num_frames, num_speakers = speaker_probs.shape
    segments = []
    
    for spk in range(num_speakers):
        active = (speaker_probs[:, spk] > threshold).cpu().numpy()
        
        # Find continuous segments
        start = None
        for i, is_active in enumerate(active):
            if is_active and start is None:
                start = i
            elif not is_active and start is not None:
                segments.append((spk, start * frame_duration, i * frame_duration))
                start = None
        
        # Close any open segment
        if start is not None:
            segments.append((spk, start * frame_duration, num_frames * frame_duration))
    
    return sorted(segments, key=lambda x: x[1])  # Sort by start time

# Example usage
speaker_probs_single = speaker_probs[0]  # Remove batch dimension
segments = get_speaker_segments(speaker_probs_single, threshold=0.5)

for speaker_id, start, end in segments[:10]:  # Show first 10 segments
    print(f"Speaker {speaker_id}: {start:.2f}s - {end:.2f}s")
```

### Batch processing

```py
from transformers import AutoProcessor, AutoModel
from datasets import load_dataset, Audio
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoProcessor.from_pretrained("nvidia/diar_sortformer_4spk-v1")
model = AutoModel.from_pretrained("nvidia/diar_sortformer_4spk-v1", device_map=device)

ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
ds = ds.cast_column("audio", Audio(sampling_rate=processor.feature_extractor.sampling_rate))
audio_samples = [el['array'] for el in ds["audio"][:5]]

# Process batch
inputs = processor(audio_samples, sampling_rate=processor.feature_extractor.sampling_rate, return_tensors="pt", padding=True)
inputs = inputs.to(device)

with torch.no_grad():
    outputs = model(**inputs)

print(f"Batch speaker predictions shape: {outputs.logits.shape}")
```

## Model Details

### Architecture Components

1. **Audio Feature Extraction**: Converts raw audio to mel-filterbank features (80 mel bins by default)
2. **Fast Conformer Encoder**: Processes acoustic features with conformer blocks and reduces temporal resolution through subsampling (8x by default)
3. **Transformer Encoder**: Further processes the encoded features to model speaker interactions
4. **Speaker Projection**: Projects hidden states to per-speaker activity predictions

### Training

Sortformer is trained using:
- **Permutation-Invariant Loss (PIT Loss)**: Addresses the label permutation problem by finding the optimal assignment between predicted and ground-truth speakers
- **Sort Loss**: Encourages the model to output speakers in a consistent order based on their arrival times

### Limitations

- The model is trained for a specific maximum number of speakers (typically 4)
- Performance may degrade with:
  - More speakers than the model was trained for
  - Highly overlapping speech
  - Very short speaker turns
  - Noisy or reverberant audio
- Requires relatively clean audio for best performance

## Resources

- [Model card on Hugging Face Hub](https://huggingface.co/nvidia/diar_sortformer_4spk-v1)
- [NeMo Sortformer documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/speaker_diarization/intro.html)
- Original NeMo PRs:
  - [PR #11282: Sortformer Diarizer 4spk v1 model Part 1: Model implementation](https://github.com/NVIDIA-NeMo/NeMo/pull/11282)
  - [PR #11336: Sortformer Diarizer 4spk v1 model Part 2: Unit-tests](https://github.com/NVIDIA-NeMo/NeMo/pull/11336)
  - [PR #11511: Sortformer Diarizer 4spk v1 model Part 3: Checkpoint and config](https://github.com/NVIDIA-NeMo/NeMo/pull/11511)

## SortformerFeatureExtractor

[[autodoc]] SortformerFeatureExtractor
    - __call__

## SortformerProcessor

[[autodoc]] SortformerProcessor
    - __call__

## SortformerFCEncoderConfig

[[autodoc]] SortformerFCEncoderConfig

## SortformerTFEncoderConfig

[[autodoc]] SortformerTFEncoderConfig

## SortformerModulesConfig

[[autodoc]] SortformerModulesConfig

## SortformerOfflineConfig

[[autodoc]] SortformerOfflineConfig

## SortformerFCEncoder

[[autodoc]] SortformerFCEncoder
    - forward

## SortformerOffline

[[autodoc]] SortformerOffline
    - forward
