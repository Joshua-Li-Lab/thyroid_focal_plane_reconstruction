# Focal plane reconstruction in thyroid fine-needle aspirates

Does the method that best reproduces a withheld image also preserve the objects detected on it?

This repository contains selected Python code for comparing six reconstruction methods in thyroid cytology. We retained 13, 26 or 51 planes from each 255-plane stack and compared reconstructed images with the acquired images at the same depths.

## Methods

The [analysis notes](methods/README.md) describe the reconstruction inputs, training settings and evaluation protocol.

- [Plane selection and interpolation](methods/reconstruction.py)
- [Network architectures and training loss](methods/networks.py)
- [Sampling and slide-source classification](methods/sampling_and_classification.py)
- [Image similarity and detection agreement](methods/evaluation.py)
- [Paired comparisons and confidence intervals](methods/paired_statistics.py)

The code is provided for inspection. This release excludes study results, images, individual records, trained weights and the end-to-end training pipeline.
