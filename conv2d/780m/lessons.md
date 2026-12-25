# Conv2d on the Radeon 780M: what we learned

23 and 24 December 2026, Radeon 780M (RDNA3), RADV of Mesa 26.1.1, FP16. The experience should carry over to other GPUs, the numbers will not.

## A. Writing a faster kernel

1. **Ask first what limits the number of waves: shared memory or registers.** Both can be calculated before anything is written: shared memory of a compute unit divided by the bytes per group, register file divided by the registers per wave. The older 32x64 kernel uses 15,360 bytes per group. That allows 4 waves per SIMD, although its 160 registers would allow 6. The new one uses 5,120 bytes and 144 registers and runs 7. If registers are the limit already, this gain is not there.
2. **Put into shared memory only what more than one subgroup reads.** In this tile the two subgroups share the input, but each one multiplies its own half of the output channels. So the weights went through shared memory for nothing, and they took 10,240 of the 15,360 bytes.
3. **More waves and less moving are two gains of about the same size.** With the shared memory padded back to 15,360 bytes and the same machine code, seven 1x1 layers gave 0.829 for the waves alone and 0.852 for moving less, together 0.706.
4. **More waves help only if there is enough work.** On three of ten layers all groups fit on the GPU at once with 4 waves already. The additional waves gave nothing there.
5. **Pack the weights in the order in which the matrix wants them.** Then nothing has to be rearranged while the kernel runs. The packing is paid once, when the network is prepared.
6. **Load one step ahead, and issue all loads of a step at once.** Counters show that kernels which wait after every load spend 46 % of a wave's time waiting for data; with all loads issued together it is 6 %. (Counted at 938 MHz. At the full clock waiting for memory takes a larger share.) The 19 older versions that wait before the matrix step were never the fastest on any of 120 layers.
7. **Pad before you write another kernel.** For output channels that are no multiple of 64 only the weight buffer gets a tail, and the kernel stays the same. By the share of empty columns, new against older kernel: up to a quarter 0.933, about a third 0.789, half or more 1.152. So keep the older kernel where half of the tile would be empty.
8. **A missing kernel costs more than a wrong choice.** 51 layers whose input channels are no multiple of 32 took 0.46 of the time once masked kernels existed for them, against the kernels that we had chosen for them before.
9. **Not every version earns its place.** 72 of 143 older versions were never within 5 % of the fastest on any of 120 layers. Which ones can go depends on the GPU.

## B. Images and memory

10. **All tensor images are linear on this GPU.** ExecuTorch asks for linear tiling of 3D images wherever the device supports it. Rows are padded to 256 bytes, and the slices lie one behind the other.
11. **The step between two slices decides which memory channels are used.** Address bits 8 and 9 choose one of four channels (measured here). Step = bytes of a padded row x rows. At a multiple of 1,024 the same place in every slice lies on one channel (20 GB/s), at an odd multiple of 512 on two (40 GB/s), at an odd multiple of 256 on all four (80 GB/s).
    - The pass that unfolds the picture (im2col) takes about 15 us per MiB at a good step and 30 to 117 at a bad one. Making the number of rows odd (one more row in the allocated image) brought it to 0.668 of its time on the ten layers whose step this changed (0.23 to 1.23 on single layers). No whole layer got slower than 1.009.
    - One more row cannot help when a padded row is itself a multiple of 1,024 bytes (97 to 128 texels of 8 bytes, for example). There the row has to become 256 bytes longer. And the step is not everything: one layer stayed slow at a good step.
    - Kernels that gather straight from the image read many slices at the same place. In a test with eight pairs of layers, one row less made the three 3x3 pairs 8 to 16 % faster, after dividing by the smaller work. Most 1x1 layers and the stock kernel gain nothing.
    - An unused extra row in these images could be the cure for both. It is not built yet, in no branch.
12. **Stock reads a large picture many times.** Groups that run at the same time need more of the picture than the L2 holds, so it comes from memory again and again: 12 to 20 times on two layers that we counted. Do not trust a formula there; time the layer.

## C. Measuring

13. **The full clock needs steady work.** Idle is 0.8 GHz, full is 2.8 GHz. With pauses between the submissions, the clock follows the share of time that the GPU works: 0.9 GHz at 37 %, 1.3 at 43 %, 1.8 at 47 %, full from 53 % on. Read the clock during every timing. Small networks fall below half easily.
14. **Barriers empty the L2.** On RADV a buffer or global barrier from compute shader write to compute shader read does, an image barrier does not. Reading 1 MiB that was just written takes 24.9 us after the first and 1.3 us after the second (Mesa 26.1.1 and 26.3.3).
15. **A time per shader changes what it measures.** With ExecuTorch's time per shader switched on, every dispatch gets a global barrier. One run of mobilenet_v2 empties the L2 116 times with it and once without (counted on a simulated 780M).
16. **Rank kernels by the time of the whole layer in an ordinary run** (`gpu_timestamp_operator_us` of the operator benchmark), not by the sum of the passes, because the time per pass comes with the barriers of 15. We have one test of this inside a real network, and it is too weak to prove it: one changed kernel made 3.3 us per call with a standard error of 2.0; the time of the whole layer had said 2.8, the sum of the passes 5.8.
17. **Do not take the full barrier out of the benchmark to make it "more like a network".** Without it the same comparison said -19.9 instead of 3.3 us, because the layer found its input and weights in the cache.
18. **Compare the convolutions, not only the whole inference.** The same kernels measured twice differed by 3 % in the inference time of inception_v4 and by 0.1 % in its convolutions.
19. **Check that the rivals were really timed.** On two of ten layers the best older kernels had never been measured. The mean of the ten looked like 0.83; it is 0.95.
20. **Measure two changes apart.** Two improvements that arrive together get credited to the wrong one.
21. **Look at the machine code of the control version too.** We wanted to change only the number of waves, but the compiler also changed the registers.
22. **Counters explain a cause; only a timing decides.** Check every counter first with a small program whose answer is known. A few overflowed silently, a few always read 0.
23. **Write down the rule and the expectation before the run.** Several of our guesses were refuted that way.
24. **Check outputs against a 32-bit CPU run, not only against stock.** In inception_v4 stock has the first two places the wrong way round (0.3 % apart); the new kernels agree with the CPU.
25. **Look at today's upstream before you improve an operator.** We once made a shader four times as fast that upstream had replaced three weeks earlier (`linear/780m-one-row.md`).

## D. Habits of RADV's compiler

- **16-bit values that live across the back edge of a loop cost register copies.** 51 copies per step; carried as 32-bit words, 20. The kernel became about 5 % faster (`w0_to_words`, `w0_from_words` in the shader). It works without them, so on another compiler try both.
- **Loads from a buffer that the shader never writes can move up across the work-group barrier.** It did no harm here.
- **The matrix is held twice.** RADV reports 16 elements per invocation for a 16x16 matrix at subgroup size 32, not 8. The shader asks with `.length()` and has room for 16.
- **Fewer waves can be better on small layers.** Each wave then gets more registers, and the compiler makes 8 instead of 20 copies per step. On two small layers that gave 0.914 and 0.935. Not used yet.
