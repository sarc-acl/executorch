# Conv2d on the Radeon 780M: results

Measured on 24 December 2026. GPU: Radeon 780M (RDNA3, integrated). Driver: RADV of Mesa 26.1.1. FP16. Averages of ratios are geometric means. In a ratio of times, smaller is better. Ratios come from the unrounded times, so the last digit can differ from what the rounded times give.

Names: **stock** is what ExecuTorch runs without cooperative matrices. The **new kernels** load the weights straight from the buffer into matrix registers (names with `_wr`). What they are and how to switch them on: `sarc/conv2d-wmma/NEW-KERNELS.md` on `refs/sync/dev`. All other cooperative-matrix kernels are called **older**.

## Five whole networks

Whole inference in ms, also in `tables/networks.csv`.

| Network | Stock | Pull request #26341 | With the new kernels | Times as fast as stock |
|---|---|---|---|---|
| mobilenet_v2 | 0.98 | 0.65 | 0.60 | 1.63 |
| resnet18 | 3.88 | 0.97 | 0.79 | 4.93 |
| resnet50 | 6.55 | 2.66 | 2.03 | 3.23 |
| inception_v4 | 19.84 | 7.71 | 6.61 | 3.00 |
| densenet161 | 18.18 | 11.10 | 9.89 | 1.84 |
| **Mean speed over stock** | 1 | 2.29 | **2.70** | |

- "With the new kernels" means: a new kernel wherever one can run and the layer has at least 32 output channels, an older kernel or stock elsewhere. **This was a list of kernels made for the test, not the table.** None of the 605 rows of the 780M's table names a new kernel yet, so `refs/sync/dev` with `ETVK_CONV2D_COOPMAT=1` does not reach these times on the 780M.
- The step from 2.29 to 2.70 has two causes of about the same size: a better choice among the older kernels, layer by layer, and the new kernels. The new kernels alone bring the whole inference to 0.93 of its time (calculated from two sessions).
- Stock and the pull request were timed in the morning, the new kernels at noon of the same day.
- Four more networks, with the first version of the new kernels: dla60 3.11, cspdarknet53 2.68, yolo11s 1.48 and poolformer_s12 1.17 times as fast as stock. Both sides had the fully connected layer from before 4 December (`../../linear/780m-one-row.md`), so these four do not compare with the table above.

## The new kernels, layer by layer

| New kernel against the kernel before | Time | |
|---|---|---|
| fastest older kernel, ten layers from a list fixed before the kernel was written, channel counts that fit (input a multiple of 32, output of 64) | 0.897 | faster on 10 of 10 |
| fastest older kernel, ten layers drawn at random, other channel counts | 0.947 | faster on 7 of 10 |
| fastest older masked kernel, eight 1x1 layers whose input channels are no multiple of 32 | 0.921 | never slower |
| the older kernel that we had chosen for the layer (not the table's and not the pull request's), inside nine networks, all 256 different layers that can take a new one | 0.870 | 203 more than 3 % faster, 19 more than 3 % slower |

The first two lines are in `tables/weights-direct-layers.csv`; all twenty layers come from public networks. (Corrected on 24 December: we had called the first ten "drawn at random" too. They were chosen, so they show less about layers in general than the second ten.)

**Where they lose:**

- fewer than 32 output channels: 5 of 5 layers, 12 to 66 % slower. Most columns of the tile are empty, and stock is better
- 1x1 on large pictures (73x73 and more) with 64 output and at most 160 input channels: 5 layers, 3 to 16 % slower than the kernel used before. Stock is better there too
- 1x1 with 1,872 to 2,160 input channels on 7x7: 4 layers, 6 to 9 % slower. Older kernels that split the input channels over several groups (`_sk`) are better
- few channels in general: among the twenty single layers, 1x1 64-32 at 56x56 is fastest with stock (10.6 us against 11.6)

So where stock is the best choice today, time both.

## 28 example layers

`tables/layers-28.csv` lists 28 layers of public networks with the kernel that the 780M's table uses for them: dilated 3x3 layers, first layers with large pictures, strided 1x1 layers, and 1x1 layers on a 1x1 picture. All kernels but one gather straight from the image (`_dg`). Stock's own unfolding route (im2col) does not take dilated layers; the cooperative-matrix im2col kernels (`_i2c`) do.

The speed in the last column is a cautious one, as everywhere in the table: the fastest run of stock over the slowest run of the kernel.

## Outputs

- The five new kernels pass 231 of 231 checks against the reference of the benchmark program (tolerance 0.001): kernels of 1x1, 3x3, 5x5, 1x7 and 7x1, stride 1 and 2, dilation 2, with and without bias, with a fused activation.
- Whole networks against a 32-bit CPU run, largest error relative to the largest output, stock and new: mobilenet_v2 1.60 % and 0.30 %, inception_v4 0.63 % and 0.20 %, densenet161 0.16 % and 0.06 %.
