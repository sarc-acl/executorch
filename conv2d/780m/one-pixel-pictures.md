# 1x1 layers on a 1x1 picture: `_dg`, `_dg_ti` or `_dg_tu`?

Radeon 780M, RADV of Mesa 26.1.1, FP16. Worked out on 24 December 2026 from timings that already existed; nothing was measured for it. Such layers sit in the squeeze-and-excite blocks of MobileNet-v3, for example.

**The rows of the 780M's table were measured per shape. No rule stands behind them.** What the timings say afterwards:

- The three forms read the same texels. They differ in how often the position in the picture is computed: `_dg` for every texel, `_ti` once per 8 input channels, `_tu` once per step along the input channels.
- `_ti` needs input channels that are a multiple of 8. `_tu` needs a multiple of the kernel's step (`WG_TILE_K` in `conv2d_pw_coopmat.yaml`): 32 for the `amd_` kernels, 16 for the `xe2_` kernels.

| Choice | Time over the best form that was timed, mean | Worst case | Within 3 % of the best |
|---|---|---|---|
| always `_dg` | 1.084 | 1.34 | 46 of 91 |
| `_tu` where it can run, else `_ti`, else `_dg` | **1.022** | 1.27 | 74 of 91 |

91 comparisons on 6 layers. One comparison is one kernel with at least two of its three forms, timed in the same session; in 51 of the 91 all three were there. (Corrected on 24 December: we had written that all three were always there.)

| Input channels | Best form | Its time over `_dg` | Seen on |
|---|---|---|---|
| 512 and more | `_tu` | 0.891 (0.79 to 1.02) | 18 pairs, **1 layer** |
| 128 to 511 | `_ti` | 0.933 (0.75 to 1.17) | 51 pairs, 3 layers |
| below 128 | no clear winner | layers of about 4 us, differences go both ways | 2 layers |

**The tile matters more than the form.** Between the best kernel of the fastest tile and the best one of the slowest tile lies a factor of 1.65 on average. The smallest tile, 16x32, was the fastest in 10 of 15 cases (a case is one layer in one session with at least 12 kernels timed).

Limits: one GPU, few layers, all of them short (4 to 30 us). In 11 of the 15 cases the fastest kernel of all was a plain `_dg`: in 6 the other two forms cannot run on that channel count, in 5 nobody had timed them. So take the tables as a hint which form to time first, not as a rule.

## Does a layer that wins alone also win inside a network?

Open on the 780M. In runs of MobileNet-v3 and DeepLab-v3 of 3 December, the seven layers of this kind that ran one of our kernels were all faster than stock. But the GPU did not run at its full clock in the MobileNet runs, so the size of the gain says nothing (`lessons.md`, 13). The eight layers with the fewest channels had no kernel in the table and ran stock.
