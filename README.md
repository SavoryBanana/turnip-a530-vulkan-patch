# Turnip A5xx (Adreno 530 / MSM8996 Pro) Vulkan Prototype

Patch bundle against Mesa `25.2` (base commit in `BASE_COMMIT.txt`) enabling Vulkan rendering (`skiavk` on Android 17 QPR3 Beta 5) on Qualcomm Adreno 530 (`a5xx`, Pixel 1 / `sailfish`, Linux `6.18.66`).

## Contents

| File | Scope | Upstream status |
| :--- | :--- | :--- |
| `0001-ir3-a5xx-fix-double-threadsize-regfile.patch` | Account for half-regs in `ir3_collect_info` on `gen >= 5` and require `regs_count * 2 < reg_size_vec4` for `FOUR_QUADS` on `gen < 6` (fixes Adreno 530 hangs) | **Ready for standalone Mesa MR** |
| `0002-fd5-disable-msaa-sub4b-rt.patch` | Disable 4x MSAA on sub-4-byte render targets in `fd5_screen_is_format_supported` (fixes Adreno 530 GMEM RB hang) | **Ready for standalone Mesa MR** |
| `0003-turnip-a5xx-device-wiring.patch` | Adds `tu_a5xx.cc` to `src/freedreno/vulkan/meson.build` and hooks A5xx dispatch override in `tu_device.cc` | RFC / prototype |
| `tu_a5xx.cc` | Standalone A5xx Turnip Vulkan backend (`GMEM + FastClear`, `BYPASS` + `DEPTH5_32` separate stencil, `SS4_INDIRECT` shader loads, `BLAKE3` shader cache, lock-free cmd state cache, precomputed pipeline linkage, compute clears/copies) | RFC / prototype |
| `tu5_*_spv.h` & `shaders/*.comp` | Precompiled SPIR-V compute shaders (`clear`, `copy2d`, byte-exact `copy2d_bytes`) and their GLSL sources | RFC / prototype |
| `0004-android-stub-and-gralloc.patch` | Android stub / `u_gralloc` fallback adjustments used for Android GSI builds | Android-specific |

## Verified Live Results (Pixel 1 `sailfish`, Android 17 `skiavk`)

- **Apps verified clean:** Settings, Chrome + PopupWindow menu, Launcher3, SystemUI (clock + battery percentage cutout).
- **Launcher3 (app drawer swipe up/down, `cpuopt2` vs baseline):**
  - Total frames: `15 → 194` (12.9×)
  - Frame `p50 / p90`: `46 / 150 ms → 18 / 85 ms`
  - Janky (legacy): `100.00% → 42.78%`
  - GPU `p50`: `4 ms`, **0 GPU faults**
- **Settings (scroll, `GMEM + FastClear + stride64` vs `skiagl`):**
  - Total frames: `131 → 218` (+66%)
  - Janky: `62.60% → 51.38%` (`legacy`: `99.24% → 63.76%`)
  - Frame `p50 / p90 / p95 / p99`: `42 / 97 / 133 / 250 ms → 29 / 69 / 77 / 101 ms`

## Applying to a Mesa `25.2` Checkout

```bash
git apply 0001-ir3-a5xx-fix-double-threadsize-regfile.patch
git apply 0002-fd5-disable-msaa-sub4b-rt.patch
git apply 0003-turnip-a5xx-device-wiring.patch
git apply 0004-android-stub-and-gralloc.patch   # optional: Android builds only
cp tu_a5xx.cc tu5_clear_spv.h tu5_copy2d_spv.h tu5_copy2d_bytes_spv.h src/freedreno/vulkan/
```

To regenerate the `tu5_*_spv.h` headers from `shaders/*.comp`:

```bash
glslangValidator -V shaders/tu5_copy2d_bytes.comp -o /tmp/tu5_copy2d_bytes.spv --vn tu5_copy2d_bytes_cs_spv
```

## Known Gaps Before Upstream Turnip Merge

- Rebase onto Mesa `main` and integrate with shared Turnip code instead of a dispatch-override file.
- Replace global static BO/state tables with proper Vulkan object lifetime management.
- Enable A530 HW binning (`BINNING` IB2 currently stalls; `GMEM + FastClear` without binning is active).
- Use `a5xx.xml` register helpers everywhere and remove Android-only `dlopen("liblog.so")` logging.
- Run and report `dEQP-VK` conformance results.
