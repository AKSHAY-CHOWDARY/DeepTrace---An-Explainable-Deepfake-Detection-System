# Model Card

## Model Summary

This project uses a binary video classifier for deepfake detection. It combines a ResNet50 spatial backbone with attention layers and a bidirectional LSTM for temporal modeling across sampled frames.

## Intended Use

The model is intended for educational and research-oriented media forensics workflows. It can help inspect whether a video may contain manipulation and show visual evidence through Grad-CAM heatmaps.

It should not be used as the only basis for high-stakes decisions about a person, identity, legal matter, financial event, or news verification.

## Inputs and Outputs

Input:

- A video file containing a visible face.

Output:

- Prediction: `REAL` or `FAKE`.
- Confidence score between `0` and `1`.
- Grad-CAM frames showing regions used by the detector.
- Optional natural-language explanation.

## Architecture

- ResNet50 feature extractor pretrained on ImageNet.
- Temporal attention over sampled frames.
- Channel attention over extracted features.
- Bidirectional LSTM for temporal dependencies.
- Attention pooling and binary classification head.

## Training Configuration

The main configuration is in `config.py`.

Key defaults:

- `NUM_FRAMES = 8`
- `IMAGE_SIZE = (224, 224)`
- `BATCH_SIZE = 4`
- `EPOCHS = 30`
- staged fine-tuning with frozen backbone, partial layer4 unfreeze, then full unfreeze

## Evaluation

The evaluation script reports accuracy, F1 score, ROC-AUC, confusion matrix, sensitivity, and specificity.

Add your final verified metrics here before publishing the repository:

| Dataset | Split | Accuracy | F1 | ROC-AUC | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| TBD | TBD | TBD | TBD | TBD | Add final evaluation run |

## Limitations

- Performance can drop on unseen manipulation methods, heavy compression, low-resolution videos, occlusions, or videos without clear faces.
- Grad-CAM highlights correlated evidence, not guaranteed causal proof.
- Confidence is model confidence, not a calibrated probability of truth.
- The explanation layer depends on an external multimodal LLM when enabled.

## Responsible Use

Present outputs as decision support, not final truth. Pair predictions with human review, source checks, metadata analysis, and other forensic methods when accuracy matters.
