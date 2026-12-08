# Proposal

## Why

The ten-model M51 survey (RESULTS §7.2/§8.3) put the WMMA-candidate ceiling at 89.7% of the
summed GPU shader time of the measured corpus, but the current 235-row routing table routes
54.8%. The gap is not diffuse — it is concentrated in five named places, each with campaign
evidence already on file. The owner reviewed the accounting on 2026-12-08 and ordered the
improvement opportunities documented as OpenSpec changes **now, implemented later** — this
proposal is the umbrella change that records them so the follow-on work has a frozen,
reviewed basis of record.

The five places (shares = FP16 convolution time of the ten-model workload unless stated):

1. **Dilated 3×3 (DeepLabV3): 7.4% of convolution time, 51% of dl3's shader time.** The
   im2col GEMM machinery mechanically covers them; the im2col *routing* rejects
   `dilation != 1` (RESULTS §8.3 item 3). A routing change, not a kernel change. Expected
   effect: dl3's e2e speedup (already the study's measured value, on file in RESULTS
   §23) moves materially (dilated layers dominate it).
2. **1D pointwise (Wav2Letter) and 1×3/3×1 (several networks): 5.1% + 5.7%.** w2l's
   candidate share is 96.9% yet it holds zero rows — its convolutions run the `conv1d_pw`
   route, outside the im2col path (§7.3). The same im2col machinery serves both once the
   routing accepts them.
3. **Direct k×k for the small-Cin large-plane class (EDSR): the largest single
   configurations on the device** (edsr's 3×3 64→64 and 64→256 at 224×224 output, M=50176,
   74.3% of edsr's shader time). The im2col gather dominates at K=576 — the coopmat-im2col
   route's §9.2 measurements on this class are negative (it loses to stock by a wide
   margin), so the im2col route correctly refuses
   the class. A **direct** cooperative-matrix k×k path (no im2col, fp32 accumulation) is
   RESULTS §8.3's named "highest-value open family"; it would also fix the stock `direct`
   route's fp16-accumulation accuracy failures recorded in §9.2 on two of these shapes
   (its recorded max-abs errors exceed the gate's tolerance several-fold). This is the
   only item requiring a new shader
   family. The same geometry recurs in super-resolution models beyond the CI set (gmvsr,
   rfdn), so the kernel's reach exceeds edsr.
4. **Depthwise b1x1 rows (MobileNetV2/V3, EfficientNet-B0): measured, landed, then parked
   by owner decision 2026-12-07** (RESULTS §22) — the manager wants only
   matrix-instruction-bearing changes in the current PR, and b1x1 contains none. Ten rows,
   every row a clear conservative win over stock (RESULTS §22's table), measured e2e
   effect on the three depthwise-heavy networks only, no other network touched (the
   section's ratios stand as the record). Re-enabling is a one-commit
   re-apply of the reverted rows; the section's measurements stand as the record.
5. **Squeeze-excitation M=1 convolutions (MobileNetV3): recorded as structurally
   out of reach** — a dense 1×1 with M=1 degenerates to a dot product; a cooperative-matrix
   M-tile wastes 15/16 of its work. No improvement is proposed; the spec exists to close
   the accounting honestly so mv3's 24.1% candidate share is not re-litigated.

## What Changes

- Five new capability specs under this change, one per family, each carrying: the measured
  evidence basis (RESULTS section pointers), the adoption criteria (the campaign's row rule,
  gate and A/A discipline apply unchanged), the routing/kernel surface to be touched, and
  the out-of-scope boundaries.
- No code is written under this change. It is the umbrella basis-of-record; implementation
  happens in follow-on changes opened against these specs, one family at a time, in the
  owner's chosen order (the coordinator's recommended order is recorded in tasks.md:
  dilated → dw-revival → 1D → direct-kxk; SE-M1 is closed by its spec, not scheduled).

## Impact

- `backends/vulkan/runtime/graph/ops/` — im2col routing conditions (dilated, 1D,
  1×3/3×1), a new direct-kxk coopmat GLSL family, and the parked b1x1 rows' re-application
  point — all deferred to follow-on changes.
- `sarc/conv2d-wmma/` — the campaign record grows sections per implemented family.
- Extend-aarch/CI surfaces unchanged until a follow-on change lands code.
