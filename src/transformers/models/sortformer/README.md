# Sortformer

This directory contains the Sortformer model implementation for HuggingFace Transformers.

## Overview

Sortformer is a speaker diarization model from NVIDIA NeMo that combines:
- FastConformer encoder blocks for acoustic feature processing
- Transformer encoder layers for speaker separation
- Permutation-invariant loss and Sort loss for training

## Files

- `configuration_sortformer.py`: Model configuration class
- `modeling_sortformer.py`: PyTorch model implementation
- `feature_extraction_sortformer.py`: Feature extractor for audio preprocessing
- `processing_sortformer.py`: Processor that combines feature extraction
- `convert_nemo_to_hf.py`: Script to convert NeMo checkpoints to HuggingFace format
- `__init__.py`: Module initialization with lazy loading

## Usage

```python
from transformers import SortformerModel, SortformerProcessor
import torch

# Load model and processor
model = SortformerModel.from_pretrained("nvidia/diar_sortformer_4spk-v1")
processor = SortformerProcessor.from_pretrained("nvidia/diar_sortformer_4spk-v1")

# Prepare audio input
audio = torch.randn(1, 16000 * 10)  # 10 seconds at 16kHz
inputs = processor(audio, sampling_rate=16000, return_tensors="pt")

# Forward pass
outputs = model(**inputs)
speaker_logits = outputs.logits  # Shape: (batch, frames, num_speakers)
```

## Converting NeMo Checkpoints

To convert a NeMo Sortformer checkpoint to HuggingFace format:

```bash
python convert_nemo_to_hf.py \
    --hf_repo_id nvidia/diar_sortformer_4spk-v1 \
    --output_dir ./sortformer-hf
```

## Model Architecture

1. **Feature Extraction**: Mel-filterbank features from raw audio
2. **Subsampling**: Convolutional layers for temporal reduction
3. **FastConformer Encoder**: Conformer blocks with relative positional encoding
4. **Transformer Encoder**: Additional transformer layers for speaker modeling
5. **Classification Head**: Linear projection to speaker activity logits

## Implementation Status

This is an initial scaffold implementation. Key items still needed:

- [ ] Full FastConformer encoder implementation (currently using simplified version)
- [ ] Permutation-invariant loss implementation
- [ ] Sort loss implementation
- [ ] Weight mapping verification from NeMo checkpoints
- [ ] Integration tests with real NeMo checkpoints
- [ ] Benchmarking against NeMo implementation

## References

- [NeMo Sortformer PR #11282](https://github.com/NVIDIA-NeMo/NeMo/pull/11282)
- [NeMo Sortformer PR #11336](https://github.com/NVIDIA-NeMo/NeMo/pull/11336)
- [NeMo Sortformer PR #11511](https://github.com/NVIDIA-NeMo/NeMo/pull/11511)
- [nvidia/diar_sortformer_4spk-v1 Model Card](https://huggingface.co/nvidia/diar_sortformer_4spk-v1)
