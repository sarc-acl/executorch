# The fully connected layer with one input row, Radeon 780M

24 December 2026, Radeon 780M, RADV of Mesa 26.1.1, FP16. This is the last layer of an image classifier (`aten.linear`, one input row).

**Upstream replaced its shader for this case on 4 December 2026** (`linear_vec_gemv`, commit 4c31acaf17). The new one takes 0.34 of the time of the one before.

We tried a shader that splits the input channels over up to 64 threads of a group (no matrix instructions). It takes 0.755 of the time of upstream's present shader:

| Layer | Before 4 December, us | Upstream now, us | Our test shader, us | Ours over upstream |
|---|---|---|---|---|
| 512 to 1000 (resnet18) | 52.1 | 20.2 | 14.3 | 0.711 |
| 1280 to 1000 (mobilenet_v2) | 127.5 | 43.9 | 32.2 | 0.733 |
| 1536 to 1000 (inception_v4) | 152.3 | 52.8 | 38.2 | 0.724 |
| 2048 to 1000 (resnet50) | 202.4 | 71.3 | 50.5 | 0.707 |
| 2208 to 1000 (densenet161) | 218.0 | 59.1 | 54.3 | 0.919 |

**It is not worth much:** the layer is a small part of these networks. We ran the five networks in pairs in which only this shader differs, with the new conv2d kernels on both sides. The whole inference takes 0.992 of the time. The best case is mobilenet_v2 with 1.3 % less (0.603 to 0.595 ms; the single-layer times above would promise 1.9 %), and in inception_v4 the difference is within the noise. So the shader is not in any branch.

Two weak points of upstream's shader explain the difference. They may matter more on another GPU or in another network:

1. **Its weight blocks take 16 x K bytes, K being the number of inputs.** When K is a multiple of 64, every block starts at a multiple of 1 KiB. The threads walk through their blocks side by side, so at any time they all read from the same one of the four memory channels (`../conv2d/780m/lessons.md`, 11). We predicted this before the test: with 1288 inputs the blocks start at different places, and the layer takes 21 % less time than with 1280.
2. **It always cuts K into 4 parts.** With few outputs too few threads read at the same time. The 780M needs about 1,000 (32 bytes each). A layer of 2048 to 128 takes 55.1 us; with more parts it takes 9.6.
