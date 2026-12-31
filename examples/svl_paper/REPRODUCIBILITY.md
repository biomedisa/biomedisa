# Reproducing the SVL experiments

The experiments in the paper use the same Self-Validated Learning (SVL) implementation in [Biomedisa](https://github.com/biomedisa/biomedisa). The accompanying minimal shell example demonstrates the common workflow: initial segmentation, cross-scan matching, training-data generation, model training and iterative refinement. This document describes the experiment-specific configurations rather than repeating the workflow for each dataset.

## Data and configuration

Use the corresponding pair of reshuffled scans for each dataset. Image volumes, foreground masks, initial segmentations and model weights must correspond to the same dataset and resolution.

| Dataset | Foreground mask | Minimum particle size (voxels) |
| --- | --- | ---: |
| Quartz, large (>1 mm) | Provided mask | 1000 |
| Quartz, medium (250–1000 µm) | Provided mask | 1000 |
| Quartz, small (63–250 µm) | Provided mask | 1000 |
| Iron ore, large | Intensity threshold: 13205 | 1000 |
| Iron ore, medium | Intensity threshold: 13694 | 1000 |
| Synthetic iron ore | Intensity threshold: 70 | 480 |

Thresholds refer to the intensity scale of the original experimental input files. The main experiments use a Zernike order of 6 and a RotDice acceptance threshold of 0.9. The minimum particle size threshold is not applied when evaluating matching directly on the synthetic ground-truth segmentations.

To generate a foreground mask instead of supplying an existing mask, use:

```bash
python3 -m biomedisa.matching -pr="$PROJECT" \
    -d "${DATASETS[@]}" -cm="$MASK_THRESHOLD"
```

For synthetic data, add `-mps=480` to particle segmentation and other processing stages requiring the minimum particle size setting.

## Model training and initialization

| Model | Source of initial training labels | Initial model weights |
| --- | --- | --- |
| SVL(Quartz)@1 | Cross-scan-validated SAM ViT-L segmentations of all three quartz datasets | New model |
| SVL(Quartz)@2 | Validated quartz particles after applying SVL(Quartz)@1 | SVL(Quartz)@1 |
| SVL(Iron Ore)@1 | Cross-scan-validated predictions of SVL(Quartz)@2 on both experimental iron ore datasets | SVL(Quartz)@2 |
| SVL(Synthetic)@1 | Cross-scan-validated SAM ViT-L segmentations of synthetic iron ore | New model |

For quartz, combine the six image volumes and their corresponding validated labels when generating training data. For experimental iron ore, combine the four volumes and corresponding labels. Synthetic iron ore uses two volumes. The order of the image and label arrays must agree.

The main models are trained for 48 h per iteration on four NVIDIA V100 GPUs, using the training configuration described in the Methods. Subsequent SVL iterations retain previously validated particles and add newly validated instances.

The project output directories use the following iteration convention:

- `step=0/match*.nrrd`: validated particles from the initial segmentation.
- `step=1/match*.nrrd`: validated particles after the first SVL iteration.
- `step=2/match*.nrrd`: validated particles after the second SVL iteration.

To initialize training from an existing model, add `-pm="$PRE_TRAINED_MODEL"` to the training command in the example.

## Segmentation experiments

- **SAM baseline:** use the SAM ViT-L checkpoint `sam_vit_l_0b3195.pth` for initial segmentation and apply cross-scan matching.
- **Advanced watershed baseline:** initialize from the corresponding existing watershed segmentations using `-ld "${LABELED_DATASETS[@]}" -l` instead of model-based segmentation, then apply the same matching workflow.
- **Cross-material transfer:** apply the trained source model to the target dataset without retraining. Use the target dataset's foreground mask and minimum particle size. Use a separate project for each independent transfer experiment to avoid retaining validated particles from another model.
- **Full-resolution quartz inference (SVL(Quartz)@2.5):** use the weights of SVL(Quartz)@2 with the full-resolution inputs and corresponding masks. No additional model training is required.

## Additional experiments

The following experiments use the same implementation with modifications to the configuration or evaluation protocol described in the Methods:

- **Implicit versus explicit boundary detection:** select explicit boundary detection with `--model=explicit` during training-data generation and use the corresponding explicit model configuration for training and inference. Supply the corresponding foreground masks when generating explicit training labels.
- **Zernike order sensitivity:** repeat candidate selection and matching for the investigated descriptor orders while keeping the other settings unchanged.
- **Matching validation:** use the eight synthetic scans with known particle identities. Evaluate all 28 scan pairs, including the experiments with known correspondences and deliberately removed counterparts. Distinguish volume-filter rejections from evaluated RotDice scores.
- **Pseudo-label filtering:** use the shared supervised initialization and fixed supervised training and validation sets described in the Methods. Compare conventional self-training, augmentation consistency, ensemble agreement and SVL over two iterations, with 24 h of training per model per iteration. Exclude the supervised particles from the reported evaluation.

## Computational settings

The segmentation commands use `-bs=512`. MPI process counts can be adjusted to the available hardware. Individual scans can be processed using `--sample`, and the relevant iteration can be selected using `--step`. When reproducing computation times, use the hardware and parallelization settings reported in the paper.

Use separate project directories for independent experiments and retain the same project directory across successive iterations of a given SVL experiment.
