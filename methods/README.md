# Analysis notes

## Reconstruction

[Plane selection and interpolation](reconstruction.py) use zero-based indices. Each retained set spans the full stack, including both endpoints. Retained images are copied unchanged.

| Method | Input at a missing depth |
| --- | --- |
| Linear interpolation | The two bracketing planes, weighted by distance. |
| Natural cubic spline | All retained intensities at each pixel and color channel. |
| 2.5D U-Net | Four neighboring planes stacked as channels, depth information and a linear estimate. |
| 3D U-Net | The same information arranged along a depth axis with the estimate in the center. |
| Window transformer | The 2.5D input with local attention over 8 × 8 feature windows. |
| [ZAugNet+](https://github.com/VirtualEmbryo/ZAugNet) | The bracketing planes and fractional target depth, using pretrained embryo microscopy weights. |

At 13 retained planes, the spline implementation for image similarity and detection used all 12 centered modes, which is algebraically equivalent to direct interpolation. The 26- and 51-plane analyses and all spline classification and timing analyses used direct interpolation.

## Training and evaluation

Each slide served once in a test fold. Among the remaining slides, the slide with the fewest clusters from each source supplied validation data. Each fold used one [ResNet-18 classifier](sampling_and_classification.py) initialized from ImageNet. Training sampled eight acquired planes per cluster. Testing averaged features across all available planes before the linear layer and sigmoid.

The three [locally trained networks](networks.py) each used one model per fold across all densities. They refined a linear estimate using the two bracketing planes and one additional plane on either side, repeating the endpoint when necessary. The loss combined pixel, gradient and frozen classifier feature errors with weights of 1, 0.4 and 0.02.

| Model | Adam learning rate | Updates | Batch | Validation criterion |
| --- | ---: | ---: | --- | --- |
| Classifier | 0.0001 | 3,000 | 4 clusters | Binary cross-entropy |
| Reconstruction networks | 0.0002 | 20,000 | 8 patches of 128 × 128 pixels | Mean absolute pixel error across densities |

## Evaluation

[Evaluation](evaluation.py) covers foreground structural similarity (SSIM), focus sampling and instance matching. The foreground mask was derived from the 51 retained planes and used only for scoring. We compared all sampling densities at depths withheld from every retained set.

For detection, we sampled three depths per sharpness quartile in each cluster. We compared [Cellpose-SAM](https://github.com/MouseLand/cellpose) (cpsam_v2) and [InstanSeg](https://github.com/instanseg/instanseg/releases/tag/instanseg_models_v0.1.1) (brightfield nuclei v0.1.1) with their own detections on the acquired image at the same depth.

We matched objects one to one at an intersection over union of at least 0.50, with a stricter analysis at 0.75. F1 equals twice the number of matches divided by the total number of objects in the two images. For each detector, we averaged F1 over planes with at least one detection on the acquired image. We separately measured how often a reconstruction produced a detection when the acquired image had none.

Clusters inherited the tumor or normal label of the source slide. Cross-validation kept each slide together. Slides from the same patient could appear in different partitions. We averaged the area under the receiver operating characteristic curve (AUROC) across the three test folds.

[Paired statistics](paired_statistics.py) average SSIM and F1 over eligible planes within clusters, clusters within slides, then slides equally. Percentile intervals use 10,000 paired slide resamples within source for SSIM and F1 and within fold and source for AUROC. Predictions remain fixed.
