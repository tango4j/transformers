"""
Example usage of Sortformer for speaker diarization.

This script demonstrates how to use the Sortformer model for speaker diarization tasks.
"""

import torch
import numpy as np
from transformers import SortformerModel, SortformerProcessor

def main():
    # Initialize model and processor
    print("Loading Sortformer model and processor...")
    
    # For this example, we'll create a model with default config
    # In practice, you would load from a pretrained checkpoint:
    # model = SortformerModel.from_pretrained("nvidia/diar_sortformer_4spk-v1")
    # processor = SortformerProcessor.from_pretrained("nvidia/diar_sortformer_4spk-v1")
    
    from transformers import SortformerConfig, SortformerFeatureExtractor
    
    config = SortformerConfig(
        hidden_size=512,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_speakers=4,
    )
    model = SortformerModel(config)
    model.eval()
    
    feature_extractor = SortformerFeatureExtractor()
    processor = SortformerProcessor(feature_extractor=feature_extractor)
    
    print("Model loaded successfully!")
    
    # Create synthetic audio (in practice, load real audio file)
    # Audio should be mono, 16kHz
    sample_rate = 16000
    duration_seconds = 10
    audio_samples = int(sample_rate * duration_seconds)
    
    # Generate random audio for demonstration
    audio = np.random.randn(audio_samples).astype(np.float32)
    
    print(f"\nProcessing {duration_seconds} seconds of audio...")
    
    # Process audio
    inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
    
    print(f"Input features shape: {inputs['input_features'].shape}")
    print(f"Attention mask shape: {inputs['attention_mask'].shape}")
    
    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get speaker activity predictions
    speaker_logits = outputs.logits
    speaker_probabilities = torch.sigmoid(speaker_logits)
    
    print(f"\nOutput shape: {speaker_logits.shape}")
    print(f"  Batch size: {speaker_logits.shape[0]}")
    print(f"  Number of frames: {speaker_logits.shape[1]}")
    print(f"  Number of speakers: {speaker_logits.shape[2]}")
    
    # Example: Determine active speakers per frame (threshold at 0.5)
    active_speakers = (speaker_probabilities > 0.5).squeeze(0)  # Remove batch dimension
    
    print(f"\nSpeaker activity analysis:")
    for speaker_idx in range(config.num_speakers):
        active_frames = active_speakers[:, speaker_idx].sum().item()
        percentage = (active_frames / active_speakers.shape[0]) * 100
        print(f"  Speaker {speaker_idx + 1}: active in {active_frames} frames ({percentage:.1f}%)")
    
    # Example: Get frame-level predictions
    print(f"\nFirst 5 frames speaker probabilities:")
    for frame_idx in range(min(5, speaker_probabilities.shape[1])):
        probs = speaker_probabilities[0, frame_idx].numpy()
        print(f"  Frame {frame_idx}: {probs}")
    
    print("\n✓ Example completed successfully!")


if __name__ == "__main__":
    main()
