# ECLARE: Efficient cross-planar learning for anisotropic resolution enhancement | [Paper](https://doi.org/10.1117/1.JMI.13.2.024001)
ECLARE is a self super-resolution method; no outside training data is required.
The only required input is the image itself and the output directory.

The journal manuscript is currently in preparation; the link will be provided soon!

NOTE: ECLARE was developed on top of refactors and improvements to [SMORE](https://gitlab.com/iacl/smore.git) and as such the SASHIMI 2023 paper points to that URL. However the code and developers are the same.

## Quick start (fork)

From the checkout on Linux x86-64, install the fork into its own `.venv` with
[uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
uv run --locked eclare-sr --help
uv run --locked eclare-sr -i T2w.nii.gz -o new-t2w --dry-run
```

The lock uses PyTorch 2.14.1 (CUDA 13.2 build), NumPy 2.5.3 and SciPy 1.18.1.
The same `eclare-sr` Typer command is installed when this fork is added to a
shared environment. Remove `--dry-run` to use CUDA. Output directories must be
new. ECLARE needs no external weights. Use `--output-mask` for a native-grid
mask applied after reconstruction. The original `run-eclare` interface below
remains available for advanced backend options.

Training reuses radifox sampling grids across matching patches and reads the
loss scalar when the progress bar refreshes. The default training budget is
still one million patches at batch size 128. To run the synthetic regression
tests on CPU:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 uv run --locked python -m unittest discover -s tests
```

To super-resolve an input, run:

```sh
uv run --locked run-eclare --in-fpath "${INPUT_FPATH}" --out-dir "${OUTPUT_DIR}" --gpu-id "${GPU_ID}"
```

This will produce a file ending in `{YOUR_INPUT_FILENAME}_eclare.nii.gz` in `OUTPUT_DIR` and will use the GPU you specify.

We also support additional arguments:

```run-eclare --in-fpath ${INPUT_FPATH} --out-dir ${OUTPUT_DIR} [--relative-slice-thickness ${SLICE_THICKNESS}] [--relative-slice-profile-fpath ${BLUR_KERNEL_FILE}] [--gpu-id ${GPU_ID}] [--suffix ${SUFFIX}]```

where each argument in `[]` is optional and may be omitted.
- If you have a good guess of your data's slice thickness, you can specify `--relative-slice-thickness` and provide a number relative to the in-plane. So if in-plane is, say, 0.125mm and you think through-plane is 0.25mm, then you would give `--relative-slice-thickness 2`. This models the relative slice profile as a Gaussian kernel, but slice separation is still read from the header. Therefore, setting this parameter indirectly specifies slice gap as well. 
- Pass `--gpu-id 0` to use the first visible CUDA device.
- You can change the suffix to be `-SR` to produce `[...]-SR.nii.gz`, etc., based on your needs. You specify the delimiter.
- If you know the form of your slice selection profile as a `.npy` array, you can also specify it with `--relative-slice-profile-fpath`. 

## Citations
If this work is useful to you or your project, please consider citing us!


```
@article{remedios2026eclare,
author = {Samuel W. Remedios and Shuwen Wei and Shuo Han and Jinwei Zhang and Aaron Carass and Kurt  G. Schilling and Dzung L. Pham and Jerry L. Prince and Blake E. Dewey},
title = {{ECLARE: efficient cross-planar learning for anisotropic resolution enhancement}},
volume = {13},
journal = {Journal of Medical Imaging},
number = {2},
publisher = {SPIE},
pages = {024001},
year = {2026},
doi = {10.1117/1.JMI.13.2.024001},
}
```

```
Remedios, S.W., Han, S., Zuo, L., Carass, A., Pham, D.L., 
Prince, J.L. and Dewey, B.E., 2023, October. Self-supervised 
super-resolution for anisotropic MR images with and without 
slice gap. In International Workshop on Simulation and 
Synthesis in Medical Imaging (pp. 118-128). Cham: Springer 
Nature Switzerland.
```

```
@inproceedings{remedios2023self,
  title={Self-supervised super-resolution for anisotropic {MR} images with and without slice gap},
  author={Remedios, Samuel W and Han, Shuo and Zuo, Lianrui and Carass, Aaron and Pham, Dzung L and Prince, Jerry L and Dewey, Blake E},
  booktitle={International Workshop on Simulation and Synthesis in Medical Imaging},
  pages={118--128},
  year={2023},
  organization={Springer}
}
```
