/*
 * Copyright © 2026 Sailfish Mainline Bring-up
 * SPDX-License-Identifier: MIT
 *
 * Adreno 5xx (A530) bring-up backend for Turnip.
 * Phase 2a: CP_MEM_WRITE (vkCmdFillBuffer), CP_MEM_TO_MEM (vkCmdCopyBuffer),
 *           CP_WAIT_FOR_IDLE.
 * Phase 2b: Real ir3-compiled SPIR-V compute shader dispatch via
 *           CP_LOAD_STATE4 + SB4_CS_SSBO + CP_EXEC_CS (matching fd5_compute.c).
 */

#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
tu5_log(const char *fmt, ...)
{
   static int (*pfn_log)(int, const char *, const char *, ...) = NULL;
   static bool looked = false;
   if (!looked) {
      looked = true;
      pfn_log = (int (*)(int, const char *, const char *, ...))
         dlsym(RTLD_DEFAULT, "__android_log_print");
      if (!pfn_log) {
         void *h = dlopen("liblog.so", RTLD_LAZY);
         if (h)
            pfn_log = (int (*)(int, const char *, const char *, ...))
               dlsym(h, "__android_log_print");
      }
   }
   if (!pfn_log)
      return;
   char buf[256];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(buf, sizeof(buf), fmt, ap);
   va_end(ap);
   pfn_log(4 /* ANDROID_LOG_INFO */, "TU5", "%s", buf);
}

#include "tu_common.h"
#include "util/u_math.h"
#include "adreno_common.xml.h"
#include "adreno_pm4.xml.h"
#if DETECT_OS_ANDROID
#include <vndk/hardware_buffer.h>
#endif

extern "C" {
#include "common/disasm.h"
}

/* Exact A5XX compute register offsets & bitfields from a5xx.xml.h
 * (kept local to avoid enum collisions with Turnip's a6xx_perfcntrs.xml.h). */
#define REG_A5XX_VSC_BIN_SIZE                  0x00000bc2
#define REG_A5XX_UNKNOWN_0BC5                  0x00000bc5
#define REG_A5XX_VSC_PIPE_CONFIG_REG(i)        (0x00000bd0 + (i))
#define REG_A5XX_VSC_PIPE_DATA_ADDRESS_LO(i)   (0x00000be0 + (i) * 2)
#define REG_A5XX_VSC_PIPE_DATA_LENGTH_REG(i)   (0x00000c00 + (i))
#define REG_A5XX_RB_DBG_ECO_CNTL               0x00000cc4
#define REG_A5XX_RB_MODE_CNTL                  0x00000cc6
#define REG_A5XX_RB_CCU_CNTL                   0x00000cc7
#define REG_A5XX_PC_MODE_CNTL                  0x00000d02
#define REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0      0x00000e00
#define REG_A5XX_HLSQ_MODE_CNTL                0x00000e06
#define REG_A5XX_VFD_MODE_CNTL                 0x00000e42
#define REG_A5XX_VPC_MODE_CNTL                 0x00000e62
#define REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO  0x00000e91
#define REG_A5XX_SP_DBG_ECO_CNTL               0x00000ec0
#define REG_A5XX_SP_MODE_CNTL                  0x00000ec2
#define REG_A5XX_TPL1_MODE_CNTL                0x00000f02
#define REG_A5XX_GRAS_CL_CNTL                  0x0000e000
#define REG_A5XX_GRAS_VS_CL_CNTL               0x0000e001
#define REG_A5XX_GRAS_CNTL                     0x0000e005
#define REG_A5XX_GRAS_CL_GUARDBAND_CLIP_ADJ    0x0000e006
#define REG_A5XX_GRAS_CL_VPORT_XOFFSET_0       0x0000e010
#define REG_A5XX_GRAS_SU_CNTL                  0x0000e090
#define REG_A5XX_RB_BLEND_RED_F32              0x0000e1a1
#define REG_A5XX_RB_STENCIL_CONTROL            0x0000e1c0
#define REG_A5XX_RB_STENCIL_INFO               0x0000e1c1
#define REG_A5XX_RB_STENCIL_BASE_LO            0x0000e1c2
#define REG_A5XX_RB_STENCIL_PITCH              0x0000e1c4
#define REG_A5XX_RB_STENCIL_ARRAY_PITCH        0x0000e1c5
#define REG_A5XX_RB_STENCILREFMASK             0x0000e1c6
#define REG_A5XX_RB_STENCILREFMASK_BF          0x0000e1c7
#define REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL      0x0000e094
#define REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO     0x0000e098
#define REG_A5XX_GRAS_SC_CNTL                  0x0000e0a0
#define REG_A5XX_GRAS_SC_BIN_CNTL              0x0000e0a1
#define REG_A5XX_GRAS_SC_RAS_MSAA_CNTL         0x0000e0a2
#define REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL   0x0000e0a4
#define REG_A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0   0x0000e0aa
#define REG_A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0 0x0000e0ca
#define REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL     0x0000e0ea
#define REG_A5XX_GRAS_LRZ_CNTL                 0x0000e100
#define REG_A5XX_GRAS_LRZ_BUFFER_BASE_LO       0x0000e101
#define REG_A5XX_GRAS_LRZ_BUFFER_PITCH         0x0000e103
#define REG_A5XX_GRAS_LRZ_FAST_CLEAR_BASE_LO   0x0000e104
#define A5XX_GRAS_LRZ_CNTL_ENABLE              0x00000001u
#define A5XX_GRAS_LRZ_CNTL_LRZ_WRITE           0x00000002u
#define A5XX_GRAS_LRZ_CNTL_GREATER             0x00000004u
#define REG_A5XX_RB_CNTL                       0x0000e140
#define REG_A5XX_RB_RENDER_CNTL                0x0000e141
#define REG_A5XX_RB_RAS_MSAA_CNTL              0x0000e142
#define REG_A5XX_RB_DEST_MSAA_CNTL             0x0000e143
#define REG_A5XX_RB_RENDER_CONTROL0            0x0000e144
#define REG_A5XX_RB_RENDER_CONTROL1            0x0000e145
#define REG_A5XX_RB_FS_OUTPUT_CNTL             0x0000e146
#define REG_A5XX_RB_RENDER_COMPONENTS          0x0000e147
#define REG_A5XX_RB_MRT_CONTROL(i)             (0x0000e150 + (i) * 7)
#define REG_A5XX_RB_MRT_BUF_INFO(i)            (0x0000e152 + (i) * 7)
#define REG_A5XX_RB_ALPHA_CONTROL              0x0000e1a8
#define REG_A5XX_RB_BLEND_CNTL                 0x0000e1a9
#define REG_A5XX_RB_DEPTH_PLANE_CNTL           0x0000e1b0
#define REG_A5XX_RB_DEPTH_CNTL                 0x0000e1b1
#define REG_A5XX_RB_DEPTH_BUFFER_INFO          0x0000e1b2
#define REG_A5XX_RB_STENCIL_CONTROL            0x0000e1c0
#define REG_A5XX_RB_WINDOW_OFFSET              0x0000e1d0
#define REG_A5XX_RB_SAMPLE_COUNT_CONTROL       0x0000e1d1
#define REG_A5XX_RB_BLIT_CNTL                  0x0000e210
#define REG_A5XX_RB_RESOLVE_CNTL_1             0x0000e211
#define REG_A5XX_RB_RESOLVE_CNTL_3             0x0000e213
#define REG_A5XX_RB_CLEAR_COLOR_DW0            0x0000e218
#define REG_A5XX_RB_CLEAR_CNTL                 0x0000e21c
#define REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE_LO  0x0000e240
#define REG_A5XX_RB_BLIT_FLAG_DST_LO           0x0000e263
#define A5XX_RB_CNTL_BIN_DIM(w, h)             ((((w) >> 5) & 0xffu) | ((((h) >> 5) & 0xffu) << 9))
#define A5XX_RB_MRT_TILE5_2                    (2u << 8)
#define REG_A5XX_RB_SAMPLE_COUNT_ADDR_LO       0x0000e267
#define REG_A5XX_RB_MRT_FLAG_BUFFER(i)         (0x0000e243 + (i) * 4)
#define REG_A5XX_VPC_CNTL_0                    0x0000e280
#define REG_A5XX_VPC_VARYING_INTERP_MODE(i)    (0x0000e282 + (i))
#define REG_A5XX_VPC_VARYING_PS_REPL_MODE(i)   (0x0000e28a + (i))
#define REG_A5XX_VPC_VAR_DISABLE(i)            (0x0000e294 + (i))
#define REG_A5XX_VPC_GS_SIV_CNTL               0x0000e298
#define REG_A5XX_VPC_CLIP_CNTL                 0x0000e29a
#define REG_A5XX_VPC_PACK                      0x0000e29d
#define REG_A5XX_VPC_FS_PRIMITIVEID_CNTL       0x0000e2a0
#define REG_A5XX_VPC_SO_OVERRIDE               0x0000e2a2
#define REG_A5XX_PC_PRIMITIVE_CNTL             0x0000e384
#define REG_A5XX_PC_PRIM_VTX_CNTL              0x0000e385
#define REG_A5XX_PC_RASTER_CNTL                0x0000e388
#define REG_A5XX_PC_CLIP_CNTL                  0x0000e389
#define REG_A5XX_PC_RESTART_INDEX              0x0000e38c
#define REG_A5XX_PC_POWER_CNTL                 0x0000e3b0
#define REG_A5XX_VFD_CONTROL_0                 0x0000e400
#define REG_A5XX_VFD_CONTROL_1                 0x0000e401
#define REG_A5XX_VFD_INDEX_OFFSET              0x0000e408
#define REG_A5XX_VFD_INSTANCE_START_OFFSET     0x0000e409
#define REG_A5XX_VFD_FETCH(i)                  (0x0000e40a + (i) * 4)
#define REG_A5XX_VFD_DECODE(i)                 (0x0000e48a + (i) * 2)
#define REG_A5XX_VFD_DEST_CNTL(i)              (0x0000e4ca + (i))
#define REG_A5XX_VFD_POWER_CNTL                0x0000e4f0
#define REG_A5XX_SP_SP_CNTL                    0x0000e580
#define REG_A5XX_SP_VS_CONFIG                  0x0000e584
#define REG_A5XX_SP_FS_CONFIG                  0x0000e585
#define REG_A5XX_SP_CS_CONFIG                  0x0000e589
#define REG_A5XX_SP_VS_CONFIG_MAX_CONST        0x0000e58a
#define REG_A5XX_SP_FS_CONFIG_MAX_CONST        0x0000e58b
#define REG_A5XX_SP_VS_CTRL_REG0               0x0000e590
#define REG_A5XX_SP_PRIMITIVE_CNTL             0x0000e592
#define REG_A5XX_SP_VS_OUT_REG(i)              (0x0000e593 + (i))
#define REG_A5XX_SP_VS_VPC_DST_REG(i)          (0x0000e5a3 + (i))
#define REG_A5XX_SP_VS_OBJ_START_LO            0x0000e5ac
#define REG_A5XX_SP_FS_CTRL_REG0               0x0000e5c0
#define REG_A5XX_SP_FS_OBJ_START_LO            0x0000e5c3
#define REG_A5XX_SP_BLEND_CNTL                 0x0000e5c9
#define REG_A5XX_SP_FS_OUTPUT_CNTL             0x0000e5ca
#define REG_A5XX_SP_FS_OUTPUT_REG(i)           (0x0000e5cb + (i))
#define REG_A5XX_SP_FS_MRT_REG(i)              (0x0000e5d3 + (i))
#define REG_A5XX_SP_CS_CTRL_REG0               0x0000e5f0
#define REG_A5XX_SP_CS_OBJ_START_LO            0x0000e5f3
#define REG_A5XX_TPL1_VS_TEX_COUNT             0x0000e700
#define REG_A5XX_TPL1_TP_RAS_MSAA_CNTL         0x0000e704
#define REG_A5XX_TPL1_FS_TEX_COUNT             0x0000e750
#define REG_A5XX_TPL1_CS_TEX_COUNT             0x0000e751
#define REG_A5XX_HLSQ_CONTROL_0_REG            0x0000e784
#define REG_A5XX_HLSQ_UPDATE_CNTL              0x0000e78a
#define REG_A5XX_HLSQ_VS_CONFIG                0x0000e78b
#define REG_A5XX_HLSQ_FS_CONFIG                0x0000e78c
#define REG_A5XX_HLSQ_CS_CONFIG                0x0000e790
#define REG_A5XX_HLSQ_VS_CNTL                  0x0000e791
#define REG_A5XX_HLSQ_FS_CNTL                  0x0000e792
#define REG_A5XX_HLSQ_CS_CNTL                  0x0000e796
#define REG_A5XX_HLSQ_CS_NDRANGE_0             0x0000e7b0
#define REG_A5XX_HLSQ_CS_CNTL_0                0x0000e7b7
#define REG_A5XX_HLSQ_CS_KERNEL_GROUP_X        0x0000e7b9
#define REG_A5XX_HLSQ_VS_CONSTLEN              0x0000e7c3
#define REG_A5XX_HLSQ_FS_CONSTLEN              0x0000e7d7
#define REG_A5XX_HLSQ_CS_CONSTLEN              0x0000e7dc

#define A5XX_RB_CNTL_BYPASS                    (1u << 17)
#define A5XX_RB5_R8G8B8A8_UNORM                0x30u
#define A5XX_RB5_NONE                          0xffu
#define A5XX_DEPTH5_16                         1u
#define A5XX_DEPTH5_32                         4u
#define A5XX_TFMT5_8_8_8_8_UNORM               0x30u
#define A5XX_VFMT5_32_32_FLOAT                 0x67u
#define A5XX_VFMT5_32_32_32_FLOAT              0x74u
#define A5XX_VFMT5_8_8_8_8_UNORM               0x30u
#define A5XX_PC_CCU_INVALIDATE_DEPTH           24u
#define A5XX_PC_CCU_INVALIDATE_COLOR           25u
#define A5XX_PC_CCU_FLUSH_DEPTH_TS             28u
#define A5XX_PC_CCU_FLUSH_COLOR_TS             29u
#define A5XX_LRZ_FLUSH                         38u
#define A5XX_XY(x, y)                          (((uint32_t)(x) & 0x3fff) | (((uint32_t)(y) & 0x3fff) << 16))
#define A5XX_HALF_REG_ID                       0x100u

#define A5XX_SP_CS_CONFIG_ENABLED              0x00000001
#define A5XX_SP_CS_CONFIG_CONSTOBJECTOFFSET(v) (((v) << 1) & 0xfe)
#define A5XX_SP_CS_CONFIG_SHADEROBJOFFSET(v)   (((v) << 8) & 0x7f00)
#define A5XX_SP_CS_CTRL_REG0_BUFFER            0x00000004
#define A5XX_SP_CS_CTRL_REG0_THREADSIZE(v)     (((uint32_t)(v) << 3) & 0x8)
#define A5XX_SP_CS_CTRL_REG0_HALFREGFOOTPRINT(v) (((v) << 4) & 0x3f0)
#define A5XX_SP_CS_CTRL_REG0_FULLREGFOOTPRINT(v) (((v) << 10) & 0xfc00)
#define A5XX_SP_CS_CTRL_REG0_BRANCHSTACK(v)    (((v) << 25) & 0xfe000000)

#define A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(v) ((uint32_t)(v) & 0x1)
#define A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(v) (((uint32_t)(v) << 2) & 0x4)
#define A5XX_HLSQ_CS_CONFIG_ENABLED            0x00000001
#define A5XX_HLSQ_CS_CONFIG_CONSTOBJECTOFFSET(v) (((v) << 1) & 0xfe)
#define A5XX_HLSQ_CS_CONFIG_SHADEROBJOFFSET(v) (((v) << 8) & 0x7f00)
#define A5XX_HLSQ_CS_CNTL_SSBO_ENABLE          0x00000001
#define A5XX_HLSQ_CS_CNTL_INSTRLEN(v)          (((v) << 1) & 0xfffffffe)
#define A5XX_HLSQ_CS_CNTL_0_WGIDCONSTID(v)     ((v) & 0xff)
#define A5XX_HLSQ_CS_CNTL_0_UNK0(v)            (((v) << 8) & 0xff00)
#define A5XX_HLSQ_CS_CNTL_0_UNK1(v)            (((v) << 16) & 0xff0000)
#define A5XX_HLSQ_CS_CNTL_0_LOCALIDREGID(v)    (((v) << 24) & 0xff000000)
#define A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(v)    ((v) & 0x3)
#define A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(v)   (((v) << 2) & 0xffc)
#define A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(v)   (((v) << 12) & 0x3ff000)
#define A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(v)   (((v) << 22) & 0xffc00000)
#define A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(v) (v)
#define A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(v) (v)
#define A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(v) (v)
#define A5XX_SSBO_1_0_WIDTH(v)                 (((v) << 16) & 0xffff0000u)
#define A5XX_SSBO_1_1_HEIGHT(v)                ((v) & 0xffff)

#include "ir3/ir3_shader.h"
#include "ir3/ir3_nir.h"
#include "ir3/ir3_compiler.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "vk_pipeline.h"
#include "vk_shader_module.h"
#include "vk_object.h"

#include "tu_buffer.h"
#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_device.h"
#include "tu5_clear_spv.h"
#include "tu5_copy2d_spv.h"
#include "tu5_copy2d_bytes_spv.h"
#include "tu5_nv12_to_rgba_spv.h"

void tu_a5xx_override_entrypoints(struct vk_device_dispatch_table *table);

#define TU5_MAX_SSBOS 16

struct tu5_ssbo_binding {
   uint64_t iova;
   uint32_t size;
   bool dynamic;
   bool valid;
};

struct tu5_tex_binding {
   uint64_t iova;
   VkFormat format;
   uint32_t width;
   uint32_t height;
   uint32_t samples;
   uint32_t pitch;
   uint32_t pitchalign_val; /* fdl_cpp_shift (0=64B, 1=128B, 2=256B, 3=512B) */
   uint32_t layer_size;
   uint32_t mip_levels;
   VkFilter mag_filter;
   VkFilter min_filter;
   VkSamplerMipmapMode mipmap_mode;
   float min_lod;
   float max_lod;
   uint32_t wrap_s;
   uint32_t wrap_t;
   uint32_t wrap_r;
   bool unnorm_coords;
   VkComponentMapping components;
   struct tu5_image *nv12_img;
   bool valid;
};

static inline uint32_t
tu5_wrap_mode(VkSamplerAddressMode m)
{
   switch (m) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return 0; /* A5XX_TEX_REPEAT */
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return 2; /* A5XX_TEX_MIRROR_REPEAT */
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return 3; /* A5XX_TEX_CLAMP_TO_BORDER */
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      return 4; /* A5XX_TEX_MIRROR_CLAMP */
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
   default:
      return 1; /* A5XX_TEX_CLAMP_TO_EDGE */
   }
}

struct tu5_desc_set {
   struct vk_object_base base;
   struct tu5_ssbo_binding ssbos[TU5_MAX_SSBOS];
   struct tu5_ssbo_binding ubos[TU5_MAX_SSBOS];
   struct tu5_tex_binding tex[TU5_MAX_SSBOS];
};

struct tu5_desc_set_layout {
   struct vk_object_base base;
   uint32_t binding_count;
};

struct tu5_desc_pool {
   struct vk_object_base base;
};

struct tu5_compute_pipeline {
   struct vk_object_base base;
   bool is_graphics;
   struct tu_device *device;
   struct ir3_shader *shader;
   struct ir3_shader_variant *variant;
   struct tu_bo *shader_bo;
   uint32_t local_size[3];
};

struct tu5_image {
   struct vk_object_base base;
   VkFormat format;
   uint32_t bpp;
   uint32_t width;
   uint32_t height;
   uint32_t samples;
   uint32_t pitch;
   uint32_t pitchalign_val; /* fdl5: cpp_shift (pitchalign - 6) */
   uint32_t size;
   uint32_t mip_levels;
   uint32_t array_layers;
   uint32_t mip_off[16];
   uint32_t mip_pitch[16];
   uint32_t layer_size;
   struct tu_bo *nv12_rgba_bo;
   uint32_t nv12_rgba_pitch;
   struct tu_bo *lrz_bo;
   uint32_t lrz_pitch;
   uint32_t lrz_height;
   bool lrz_valid;
   uint32_t lrz_dir; /* 0 = unset, 1 = LESS/LEQUAL, 2 = GREATER/GEQUAL */
   uint64_t iova;
   struct tu_bo *bo;
};

static inline bool
tu5_vkfmt_is_yuv(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
   case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
      return true;
   default:
      return false;
   }
}

static inline bool
tu5_vkfmt_block_info(VkFormat fmt, uint32_t *bw, uint32_t *bh, uint32_t *bbytes)
{
   switch (fmt) {
   case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
   case VK_FORMAT_EAC_R11_UNORM_BLOCK:
   case VK_FORMAT_EAC_R11_SNORM_BLOCK:
      *bw = 4; *bh = 4; *bbytes = 8; return true;
   case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
   case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
      *bw = 4; *bh = 4; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
   case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
      *bw = 4; *bh = 4; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
   case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
      *bw = 5; *bh = 4; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
      *bw = 5; *bh = 5; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
      *bw = 6; *bh = 5; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
      *bw = 6; *bh = 6; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
      *bw = 8; *bh = 5; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
      *bw = 8; *bh = 6; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
      *bw = 8; *bh = 8; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
      *bw = 10; *bh = 5; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
      *bw = 10; *bh = 6; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
      *bw = 10; *bh = 8; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
      *bw = 10; *bh = 10; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
   case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
      *bw = 12; *bh = 10; *bbytes = 16; return true;
   case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
   case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
      *bw = 12; *bh = 12; *bbytes = 16; return true;
   default:
      return false;
   }
}

static inline uint32_t
tu5_vkfmt_bpp(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_S8_UINT:
   case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
   case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
      return 1;
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_D16_UNORM:
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
   case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
   case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
   case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
   case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16_SFLOAT:
      return 2;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return 8;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
   default:
      return 4;
   }
}

static inline uint32_t
tu5_vkfmt_to_tfmt(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
   case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
   case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
      return 3; /* TFMT5_8_UNORM */
   case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
      return 0x08; /* TFMT5_4_4_4_4_UNORM */
   case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
   case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
   case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
      return 0x0a; /* TFMT5_5_5_5_1_UNORM */
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
      return 0x0e; /* TFMT5_5_6_5_UNORM */
   case VK_FORMAT_R8G8_UNORM:
      return 15; /* TFMT5_8_8_UNORM */
   case VK_FORMAT_R16_UNORM:
      return 0x15; /* TFMT5_16_UNORM */
   case VK_FORMAT_R16_SFLOAT:
      return 0x17; /* TFMT5_16_FLOAT */
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
      return 0x36; /* TFMT5_10_10_10_2_UNORM */
   case VK_FORMAT_R16G16_UNORM:
      return 0x43; /* TFMT5_16_16_UNORM */
   case VK_FORMAT_R32_SFLOAT:
      return 0x4a; /* TFMT5_32_FLOAT */
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return 98; /* TFMT5_16_16_16_16_FLOAT */
   case VK_FORMAT_D24_UNORM_S8_UINT:
      return 0xa0; /* TFMT5_X8Z24_UNORM */
   case VK_FORMAT_EAC_R11G11_UNORM_BLOCK: return 0xab;
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK: return 0xac;
   case VK_FORMAT_EAC_R11_UNORM_BLOCK:    return 0xad;
   case VK_FORMAT_EAC_R11_SNORM_BLOCK:    return 0xae;
   case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK: return 0xb0;
   case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK: return 0xb1;
   case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK: return 0xb2;
   case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
   case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:    return 0xc1;
   case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
   case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:    return 0xc2;
   case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:    return 0xc3;
   case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:    return 0xc4;
   case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:    return 0xc5;
   case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:    return 0xc6;
   case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:    return 0xc7;
   case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:    return 0xc8;
   case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:   return 0xc9;
   case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:   return 0xca;
   case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:   return 0xcb;
   case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:  return 0xcc;
   case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
   case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:  return 0xcd;
   case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
   case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:  return 0xce;
   default:
      return A5XX_TFMT5_8_8_8_8_UNORM;
   }
}

static inline uint32_t
tu5_vkfmt_to_rb_info(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_R8_UNORM:
      return 3u; /* RB5_R8_UNORM */
   case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
      return 0x08u | (1u << 13); /* RB5_R4G4B4A4_UNORM, WXYZ swap */
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
      return 0x08u;
   case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
      return 0x0au | (1u << 13); /* RB5_R5G5B5A1_UNORM, WXYZ swap */
   case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
      return 0x0au;
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
      return 0x0eu | (1u << 13); /* RB5_R5G6B5_UNORM, WXYZ swap (same as fd5 B5G6R5) */
   case VK_FORMAT_R8G8_UNORM:
      return 15u; /* RB5_R8G8_UNORM */
   case VK_FORMAT_R16_SFLOAT:
      return 0x17u; /* RB5_R16_FLOAT */
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return 0x37u; /* RB5_R10G10B10A2_UNORM */
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
      return 0x37u | (1u << 13); /* RB5_R10G10B10A2_UNORM, WXYZ swap */
   case VK_FORMAT_R32_SFLOAT:
      return 0x4au; /* RB5_R32_FLOAT */
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return 98u; /* RB5_R16G16B16A16_FLOAT */
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      return A5XX_RB5_R8G8B8A8_UNORM | (1u << 13); /* WXYZ swap for BGRA */
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_R8G8B8A8_UNORM:
   default:
      return A5XX_RB5_R8G8B8A8_UNORM;
   }
}

static inline uint32_t
tu5_vkfmt_to_sp_mrt(VkFormat fmt)
{
   uint32_t rb = tu5_vkfmt_to_rb_info(fmt) & 0xffu;
   if (fmt == VK_FORMAT_R8G8B8A8_SRGB || fmt == VK_FORMAT_B8G8R8A8_SRGB)
      rb |= (1u << 10); /* COLOR_SRGB */
   return rb;
}

struct tu5_image_view {
   struct vk_object_base base;
   struct tu5_image *image;
   VkComponentMapping components;
   uint32_t base_mip;
   uint32_t level_count;
   uint32_t base_layer;
   uint32_t layer_count;
};

#define TU5_MAX_MRTS 8

static bool
tu5_vkfmt_is_depth_stencil(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_D16_UNORM:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_S8_UINT:
   case VK_FORMAT_D16_UNORM_S8_UINT:
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return true;
   default:
      return false;
   }
}

struct tu5_render_pass {
   struct vk_object_base base;
   VkAttachmentLoadOp load_op;
   uint32_t color_count;
   VkAttachmentLoadOp color_load_op[TU5_MAX_MRTS];
   uint32_t color_att_idx[TU5_MAX_MRTS];
   uint32_t samples;
   bool has_resolve;
   uint32_t resolve_att_idx;
   bool has_depth;
   uint32_t depth_att_idx;
   VkFormat depth_format;
   VkAttachmentLoadOp depth_load_op;
   VkAttachmentLoadOp stencil_load_op;
};

struct tu5_framebuffer {
   struct vk_object_base base;
   struct tu5_image *color;
   uint32_t color_count;
   struct tu5_image *colors[TU5_MAX_MRTS];
   struct tu5_image *resolve;
   struct tu5_image *depth;
   uint32_t samples;
   uint32_t width;
   uint32_t height;
};

#define TU5_MAX_VTX_ATTRS 16
#define TU5_MAX_VTX_BUFS  8

struct tu5_vb_binding {
   uint64_t iova;
   uint32_t size;
};

struct tu5_sampler {
   struct vk_object_base base;
   VkFilter mag_filter;
   VkFilter min_filter;
   VkSamplerMipmapMode mipmap_mode;
   float min_lod;
   float max_lod;
   uint32_t wrap_s;
   uint32_t wrap_t;
   uint32_t wrap_r;
   bool unnorm_coords;
};

struct tu5_gfx_pipeline {
   struct vk_object_base base;
   bool is_graphics;
   struct tu_device *device;
   struct ir3_shader *vs;
   struct ir3_shader *fs;
   struct ir3_shader_variant *vs_v;
   struct ir3_shader_variant *fs_v;
   struct tu_bo *vs_bo;
   struct tu_bo *vs_bin_bo;
   struct tu_bo *fs_bo;
   bool vs_cached;
   bool fs_cached;
   VkViewport viewport;
   VkRect2D scissor;
   bool dyn_viewport;
   bool dyn_scissor;
   uint32_t gras_su_cntl;
   uint32_t color_write_mask;
   uint32_t vb_binding_count;
   VkVertexInputBindingDescription vb_bindings[TU5_MAX_VTX_BUFS];
   uint32_t vtx_attr_count;
   VkVertexInputAttributeDescription vtx_attrs[TU5_MAX_VTX_ATTRS];
   uint32_t mrt_count;
   uint32_t color_regid[TU5_MAX_MRTS];
   uint32_t mrt_write_mask[TU5_MAX_MRTS];
   bool mrt_blend_enable[TU5_MAX_MRTS];
   VkPipelineColorBlendAttachmentState mrt_blend_att[TU5_MAX_MRTS];
   bool blend_enable;
   VkPipelineColorBlendAttachmentState blend_att;
   float blend_constants[4];
   bool depth_test_enable;
   bool depth_write_enable;
   VkCompareOp depth_compare_op;
   bool stencil_test_enable;
   VkStencilOpState stencil_front;
   VkStencilOpState stencil_back;
   VkPrimitiveTopology topology;
   uint32_t push_const_size;

   /* Precomputed non-binning shader reflection & VPC linkage (avoids re-linking per draw) */
   bool link_valid;
   uint32_t vtx_regid;
   uint32_t inst_regid;
   uint32_t vs_instrlen;
   uint32_t fs_instrlen;
   uint32_t vs_constlen;
   uint32_t fs_constlen;
   uint32_t fs_instroff;
   uint32_t fs_constoff;
   uint32_t fssz;
   uint32_t vs_branchstack;
   uint32_t fs_branchstack;
   uint32_t color0_regid;
   uint32_t ctrl2;
   uint32_t ctrl3;
   uint32_t ctrl4;
   uint32_t ij_mask;
   uint32_t rb_rc1;
   uint32_t stride_in_vpc;
   uint32_t vinterp[8];
   struct ir3_shader_linkage linkage;
};

static inline enum pc_di_primtype
tu5_prim_type(VkPrimitiveTopology topo)
{
   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return DI_PT_POINTLIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return DI_PT_LINELIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return DI_PT_LINESTRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      return DI_PT_TRISTRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return DI_PT_TRIFAN;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   default:
      return DI_PT_TRILIST;
   }
}

static inline uint32_t
tu5_vtx_fmt(VkFormat fmt, bool *out_is_int)
{
   bool is_int = false;
   uint32_t vfmt = A5XX_VFMT5_32_32_FLOAT;
   switch (fmt) {
   case VK_FORMAT_R32_SFLOAT:             vfmt = 74; break; /* VFMT5_32_FLOAT */
   case VK_FORMAT_R32_UINT:               vfmt = 75; is_int = true; break;
   case VK_FORMAT_R32_SINT:               vfmt = 76; is_int = true; break;
   case VK_FORMAT_R32G32_SFLOAT:          vfmt = A5XX_VFMT5_32_32_FLOAT; break;
   case VK_FORMAT_R32G32B32_SFLOAT:       vfmt = A5XX_VFMT5_32_32_32_FLOAT; break;
   case VK_FORMAT_R32G32B32A32_SFLOAT:    vfmt = 130; break; /* VFMT5_32_32_32_32_FLOAT */
   case VK_FORMAT_R16G16_UNORM:           vfmt = 67; break;
   case VK_FORMAT_R16G16_SNORM:           vfmt = 68; break;
   case VK_FORMAT_R16G16_SFLOAT:          vfmt = 69; break;
   case VK_FORMAT_R16G16_USCALED:         vfmt = 70; break;
   case VK_FORMAT_R16G16_SSCALED:         vfmt = 71; break;
   case VK_FORMAT_R16G16_UINT:            vfmt = 70; is_int = true; break;
   case VK_FORMAT_R16G16_SINT:            vfmt = 71; is_int = true; break;
   case VK_FORMAT_R16G16B16A16_UNORM:     vfmt = 96; break;
   case VK_FORMAT_R16G16B16A16_SNORM:     vfmt = 97; break;
   case VK_FORMAT_R16G16B16A16_SFLOAT:    vfmt = 98; break;
   case VK_FORMAT_R16G16B16A16_UINT:      vfmt = 99; is_int = true; break;
   case VK_FORMAT_R16G16B16A16_SINT:      vfmt = 100; is_int = true; break;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_UNORM:         vfmt = A5XX_VFMT5_8_8_8_8_UNORM; break;
   case VK_FORMAT_R8G8B8A8_SNORM:         vfmt = 50; break;
   case VK_FORMAT_R8G8B8A8_UINT:          vfmt = 51; is_int = true; break;
   case VK_FORMAT_R8G8B8A8_SINT:          vfmt = 52; is_int = true; break;
   case VK_FORMAT_R8_UNORM:               vfmt = 3; break;
   case VK_FORMAT_R8G8_UNORM:             vfmt = 15; break;
   default: {
      static uint32_t g_unk_vfmt = 0;
      if (g_unk_vfmt < 8) {
         g_unk_vfmt++;
         tu5_log("UNK VTX FMT=%d", (int)fmt);
      }
      break;
   }
   }
   if (out_is_int)
      *out_is_int = is_int;
   return vfmt;
}

/* Per-command-buffer bound state (thread-safe slot table, zero changes to tu_cmd_buffer.h) */
#define TU5_MAX_CMD_STATES 256

struct tu5_cmd_state {
   struct tu_cmd_buffer *owner;
   struct tu5_compute_pipeline *bound_cs;
   struct tu5_gfx_pipeline *bound_gfx;
   struct tu5_gfx_pipeline *last_emitted_gfx;
   struct tu5_gfx_pipeline *last_emitted_bin_gfx;
   struct tu5_desc_set *bound_ds;
   struct tu5_desc_set *bound_gfx_ds[4];
   uint32_t bound_gfx_ubo_dyn_off[4][TU5_MAX_SSBOS];
   struct tu5_framebuffer *bound_fb;
   struct tu5_render_pass *bound_rp;
   struct tu5_framebuffer dyn_fb;
   struct tu5_render_pass dyn_rp;
   struct tu5_vb_binding bound_vb[TU5_MAX_VTX_BUFS];
   uint64_t bound_ib_iova;
   uint32_t bound_ib_size;
   VkIndexType bound_ib_type;
   uint8_t push_consts[256];
   VkViewport dyn_viewport;
   bool dyn_viewport_set;
   VkRect2D dyn_scissor;
   bool dyn_scissor_set;
   float blend_constants[4];
   bool blend_constants_set;
   uint32_t stencil_ref[2];
   bool stencil_ref_set[2];
   VkCullModeFlags dyn_cull_mode;
   bool dyn_cull_mode_set;
   VkFrontFace dyn_front_face;
   bool dyn_front_face_set;
   bool dyn_depth_test_enable;
   bool dyn_depth_test_set;
   bool dyn_depth_write_enable;
   bool dyn_depth_write_set;
   bool gmem_active;
   bool gmem_binning;
   bool gmem_has_clear;
   bool gmem_force_load;
   uint32_t gmem_clear_rgba;
   uint32_t gmem_bin_w;
   uint32_t gmem_bin_h;
   uint32_t gmem_draw_start_entry;
   uint32_t gmem_bin_start_entry;
   uint32_t gmem_draw_count;
   struct tu5_image *gmem_nv12_imgs[8];
   uint32_t gmem_nv12_count;
};

static pthread_mutex_t g_tu5_state_lock = PTHREAD_MUTEX_INITIALIZER;
static struct tu5_cmd_state g_tu5_cmd_states[TU5_MAX_CMD_STATES];
static __thread struct tu5_cmd_state *tl_tu5_last_state = NULL;

/* Thread-safe per-device internal resource cache (fixes RenderThread vs UploadThread races) */
#define TU5_MAX_DEV_RES 64
struct tu5_dev_res {
   struct tu_device *dev;
   pthread_mutex_t lock;
   struct tu_bo *flush_bo;
   struct tu_bo *blit_ts_bo;
   struct tu_bo *dz_bo;
   struct tu_bo *vsc_size_bo[4];
   struct tu_bo *vsc_pipe_bo[4];
   uint32_t vsc_slot;
   struct tu5_compute_pipeline *clr_pipe;
   struct tu_bo *clr_param;
   uint32_t clr_slot;
   struct tu5_compute_pipeline *cp_pipe;
   struct tu_bo *cp_param;
   uint32_t cp_slot;
   struct tu5_compute_pipeline *cpb_pipe;
   struct tu_bo *cpb_param;
   uint32_t cpb_slot;
   struct tu5_compute_pipeline *nv12_pipe;
   struct tu_bo *nv12_param;
   uint32_t nv12_slot;
};

static pthread_mutex_t g_tu5_dev_res_lock = PTHREAD_MUTEX_INITIALIZER;
static struct tu5_dev_res g_tu5_dev_res[TU5_MAX_DEV_RES];
static uint32_t g_tu5_dev_res_cnt = 0;
static uint64_t g_tu5_dev_res_gen = 1;
static __thread struct tu5_dev_res *tl_tu5_last_dev_res = NULL;
static __thread uint64_t tl_tu5_last_dev_res_gen = 0;

static struct tu5_dev_res *
tu5_get_dev_res(struct tu_device *dev)
{
   uint64_t gen = __atomic_load_n(&g_tu5_dev_res_gen, __ATOMIC_ACQUIRE);
   struct tu5_dev_res *cached = tl_tu5_last_dev_res;
   if (cached && tl_tu5_last_dev_res_gen == gen && cached->dev == dev)
      return cached;
   pthread_mutex_lock(&g_tu5_dev_res_lock);
   gen = __atomic_load_n(&g_tu5_dev_res_gen, __ATOMIC_ACQUIRE);
   uint32_t free_idx = TU5_MAX_DEV_RES;
   for (uint32_t i = 0; i < g_tu5_dev_res_cnt; i++) {
      if (g_tu5_dev_res[i].dev == dev) {
         struct tu5_dev_res *r = &g_tu5_dev_res[i];
         pthread_mutex_unlock(&g_tu5_dev_res_lock);
         tl_tu5_last_dev_res = r;
         tl_tu5_last_dev_res_gen = gen;
         return r;
      }
      if (!g_tu5_dev_res[i].dev && free_idx == TU5_MAX_DEV_RES)
         free_idx = i;
   }
   uint32_t idx;
   if (free_idx < TU5_MAX_DEV_RES) {
      idx = free_idx;
   } else if (g_tu5_dev_res_cnt < TU5_MAX_DEV_RES) {
      idx = g_tu5_dev_res_cnt++;
   } else {
      idx = TU5_MAX_DEV_RES - 1;
   }
   struct tu5_dev_res *r = &g_tu5_dev_res[idx];
   memset(r, 0, sizeof(*r));
   r->dev = dev;
   pthread_mutex_init(&r->lock, NULL);
   pthread_mutex_unlock(&g_tu5_dev_res_lock);
   tl_tu5_last_dev_res = r;
   tl_tu5_last_dev_res_gen = gen;
   return r;
}

static struct tu5_cmd_state *
tu5_get_cmd_state(struct tu_cmd_buffer *cmd, bool reset)
{
   struct tu5_cmd_state *tl = tl_tu5_last_state;
   if (__builtin_expect(tl && tl->owner == cmd && !reset, 1))
      return tl;

   pthread_mutex_lock(&g_tu5_state_lock);
   struct tu5_cmd_state *slot = NULL;
   struct tu5_cmd_state *free_slot = NULL;
   for (uint32_t i = 0; i < TU5_MAX_CMD_STATES; i++) {
      if (g_tu5_cmd_states[i].owner == cmd) {
         slot = &g_tu5_cmd_states[i];
         break;
      }
      if (!free_slot && !g_tu5_cmd_states[i].owner)
         free_slot = &g_tu5_cmd_states[i];
   }
   if (!slot) {
      slot = free_slot ? free_slot : &g_tu5_cmd_states[0];
      memset(slot, 0, sizeof(*slot));
      slot->owner = cmd;
      slot->bound_ib_type = VK_INDEX_TYPE_UINT16;
   } else if (reset) {
      memset(slot, 0, sizeof(*slot));
      slot->owner = cmd;
      slot->bound_ib_type = VK_INDEX_TYPE_UINT16;
   }
   pthread_mutex_unlock(&g_tu5_state_lock);
   tl_tu5_last_state = slot;
   return slot;
}

static void
tu5_scrub_ptr(const void *cs_pipe, const void *gfx_pipe, const void *ds)
{
   pthread_mutex_lock(&g_tu5_state_lock);
   for (uint32_t i = 0; i < TU5_MAX_CMD_STATES; i++) {
      if (cs_pipe && g_tu5_cmd_states[i].bound_cs == cs_pipe)
         g_tu5_cmd_states[i].bound_cs = NULL;
      if (gfx_pipe && g_tu5_cmd_states[i].bound_gfx == gfx_pipe)
         g_tu5_cmd_states[i].bound_gfx = NULL;
      if (ds && g_tu5_cmd_states[i].bound_ds == ds)
         g_tu5_cmd_states[i].bound_ds = NULL;
      for (uint32_t s = 0; s < 4; s++) {
         if (ds && g_tu5_cmd_states[i].bound_gfx_ds[s] == ds)
            g_tu5_cmd_states[i].bound_gfx_ds[s] = NULL;
      }
   }
   pthread_mutex_unlock(&g_tu5_state_lock);
}

static inline uint32_t
tu5_instrlen_blocks(const struct ir3_shader_variant *v)
{
   /* A5XX instruction length is in 16-instruction (128-byte) units */
   uint32_t bytes = v->info.sizedwords * 4;
   return (bytes + 127) / 128;
}

static void
tu5_release_cmd_state(struct tu_cmd_buffer *cmd)
{
   if (!cmd)
      return;
   pthread_mutex_lock(&g_tu5_state_lock);
   for (uint32_t i = 0; i < TU5_MAX_CMD_STATES; i++) {
      if (g_tu5_cmd_states[i].owner == cmd) {
         memset(&g_tu5_cmd_states[i], 0, sizeof(g_tu5_cmd_states[i]));
         if (tl_tu5_last_state == &g_tu5_cmd_states[i])
            tl_tu5_last_state = NULL;
         break;
      }
   }
   pthread_mutex_unlock(&g_tu5_state_lock);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_ResetCommandBuffer(VkCommandBuffer commandBuffer,
                       VkCommandBufferResetFlags flags)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   tu5_release_cmd_state(cmd_buffer);
   return vk_common_ResetCommandBuffer(commandBuffer, flags);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_FreeCommandBuffers(VkDevice device,
                       VkCommandPool commandPool,
                       uint32_t commandBufferCount,
                       const VkCommandBuffer *pCommandBuffers)
{
   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, pCommandBuffers[i]);
      tu5_release_cmd_state(cmd_buffer);
   }
   vk_common_FreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdExecuteCommands(VkCommandBuffer commandBuffer,
                       uint32_t commandBufferCount,
                       const VkCommandBuffer *pCommandBuffers)
{
   tu_CmdExecuteCommands(commandBuffer, commandBufferCount, pCommandBuffers);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                       const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   tu5_get_cmd_state(cmd_buffer, true);
   return tu_cmd_buffer_begin(cmd_buffer, pBeginInfo);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);

   tu_cs_emit_wfi(&cmd_buffer->cs);

   tu_cs_end(&cmd_buffer->cs);
   tu_cs_end(&cmd_buffer->draw_cs);
   tu_cs_end(&cmd_buffer->draw_epilogue_cs);

   return vk_command_buffer_end(&cmd_buffer->vk);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdFillBuffer(VkCommandBuffer commandBuffer,
                  VkBuffer dstBuffer,
                  VkDeviceSize dstOffset,
                  VkDeviceSize fillSize,
                  uint32_t data)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, dstBuffer);

   uint64_t size = vk_buffer_range(&dst->vk, dstOffset, fillSize);
   uint64_t iova = dst->vk.device_address + dstOffset;
   uint64_t remaining = size / 4;

   while (remaining > 0) {
      uint32_t chunk = (remaining > 64) ? 64 : (uint32_t)remaining;
      tu_cs_reserve_space(&cmd->cs, chunk + 3);
      tu_cs_emit_pkt7(&cmd->cs, CP_MEM_WRITE, chunk + 2);
      tu_cs_emit_qw(&cmd->cs, iova);
      for (uint32_t i = 0; i < chunk; i++)
         tu_cs_emit(&cmd->cs, data);
      iova += (uint64_t)chunk * 4;
      remaining -= chunk;
   }

   tu_cs_emit_wfi(&cmd->cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyBuffer(VkCommandBuffer commandBuffer,
                  VkBuffer srcBuffer,
                  VkBuffer dstBuffer,
                  uint32_t regionCount,
                  const VkBufferCopy *pRegions)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, src, srcBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, dstBuffer);

   for (uint32_t r = 0; r < regionCount; r++) {
      uint64_t src_iova = src->vk.device_address + pRegions[r].srcOffset;
      uint64_t dst_iova = dst->vk.device_address + pRegions[r].dstOffset;
      if (src_iova >= 0x100000000ULL || dst_iova >= 0x100000000ULL) {
         tu5_log("BAD_CBUF s=0x%llx d=0x%llx sz=%llu",
                 (unsigned long long)src_iova, (unsigned long long)dst_iova,
                 (unsigned long long)pRegions[r].size);
         continue;
      }
      uint64_t dwords = pRegions[r].size / 4;

      for (uint64_t i = 0; i < dwords; i++) {
         tu_cs_reserve_space(&cmd->cs, 6);
         tu_cs_emit_pkt7(&cmd->cs, CP_MEM_TO_MEM, 5);
         tu_cs_emit(&cmd->cs, 0x00000000);
         tu_cs_emit_qw(&cmd->cs, dst_iova + i * 4);
         tu_cs_emit_qw(&cmd->cs, src_iova + i * 4);
      }
   }

   tu_cs_emit_wfi(&cmd->cs);
}

/* === Minimal A5XX descriptor sets === */

struct tu5_pipeline_layout {
   struct vk_object_base base;
};

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreatePipelineLayout(VkDevice device,
                         const VkPipelineLayoutCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkPipelineLayout *pPipelineLayout)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_pipeline_layout *pl = (struct tu5_pipeline_layout *)
      calloc(1, sizeof(*pl));
   if (!pl)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &pl->base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   *pPipelineLayout = (VkPipelineLayout)(uintptr_t)pl;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyPipelineLayout(VkDevice device,
                          VkPipelineLayout pipelineLayout,
                          const VkAllocationCallbacks *pAllocator)
{
   struct tu5_pipeline_layout *pl =
      (struct tu5_pipeline_layout *)(uintptr_t)pipelineLayout;
   if (!pl)
      return;
   vk_object_base_finish(&pl->base);
   free(pl);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateDescriptorSetLayout(VkDevice device,
                              const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_desc_set_layout *layout = (struct tu5_desc_set_layout *)
      calloc(1, sizeof(*layout));
   if (!layout)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &layout->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   layout->binding_count = pCreateInfo->bindingCount;
   *pSetLayout = (VkDescriptorSetLayout)(uintptr_t)layout;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyDescriptorSetLayout(VkDevice device,
                               VkDescriptorSetLayout descriptorSetLayout,
                               const VkAllocationCallbacks *pAllocator)
{
   struct tu5_desc_set_layout *layout =
      (struct tu5_desc_set_layout *)(uintptr_t)descriptorSetLayout;
   if (!layout)
      return;
   vk_object_base_finish(&layout->base);
   free(layout);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateDescriptorPool(VkDevice device,
                         const VkDescriptorPoolCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_desc_pool *pool = (struct tu5_desc_pool *)
      calloc(1, sizeof(*pool));
   if (!pool)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &pool->base, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   *pDescriptorPool = (VkDescriptorPool)(uintptr_t)pool;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyDescriptorPool(VkDevice device,
                          VkDescriptorPool descriptorPool,
                          const VkAllocationCallbacks *pAllocator)
{
   struct tu5_desc_pool *pool = (struct tu5_desc_pool *)(uintptr_t)descriptorPool;
   if (!pool)
      return;
   vk_object_base_finish(&pool->base);
   free(pool);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_AllocateDescriptorSets(VkDevice device,
                           const VkDescriptorSetAllocateInfo *pAllocateInfo,
                           VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      struct tu5_desc_set *ds = (struct tu5_desc_set *)calloc(1, sizeof(*ds));
      if (!ds)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      vk_object_base_init(&dev->vk, &ds->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
      pDescriptorSets[i] = (VkDescriptorSet)(uintptr_t)ds;
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_FreeDescriptorSets(VkDevice device,
                       VkDescriptorPool descriptorPool,
                       uint32_t descriptorSetCount,
                       const VkDescriptorSet *pDescriptorSets)
{
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      struct tu5_desc_set *ds = (struct tu5_desc_set *)(uintptr_t)pDescriptorSets[i];
      if (!ds)
         continue;
      tu5_scrub_ptr(NULL, NULL, ds);
      vk_object_base_finish(&ds->base);
      free(ds);
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_UpdateDescriptorSets(VkDevice device,
                         uint32_t descriptorWriteCount,
                         const VkWriteDescriptorSet *pDescriptorWrites,
                         uint32_t descriptorCopyCount,
                         const VkCopyDescriptorSet *pDescriptorCopies)
{
   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
      struct tu5_desc_set *ds = (struct tu5_desc_set *)(uintptr_t)w->dstSet;
      if (!ds)
         continue;
      if ((w->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
           w->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) &&
          w->pBufferInfo) {
         for (uint32_t j = 0; j < w->descriptorCount; j++) {
            uint32_t slot = w->dstBinding + w->dstArrayElement + j;
            if (slot >= TU5_MAX_SSBOS)
               continue;
            VK_FROM_HANDLE(tu_buffer, buf, w->pBufferInfo[j].buffer);
            VkDeviceSize range = vk_buffer_range(&buf->vk,
                                                 w->pBufferInfo[j].offset,
                                                 w->pBufferInfo[j].range);
            ds->ssbos[slot].iova = buf->vk.device_address + w->pBufferInfo[j].offset;
            ds->ssbos[slot].size = (uint32_t)range;
            ds->ssbos[slot].valid = true;
         }
      } else if ((w->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                  w->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) &&
                 w->pBufferInfo) {
         for (uint32_t j = 0; j < w->descriptorCount; j++) {
            uint32_t slot = w->dstBinding + w->dstArrayElement + j;
            if (slot >= TU5_MAX_SSBOS)
               continue;
            VK_FROM_HANDLE(tu_buffer, buf, w->pBufferInfo[j].buffer);
            VkDeviceSize range = vk_buffer_range(&buf->vk,
                                                 w->pBufferInfo[j].offset,
                                                 w->pBufferInfo[j].range);
            ds->ubos[slot].iova = buf->vk.device_address + w->pBufferInfo[j].offset;
            ds->ubos[slot].size = (uint32_t)range;
            ds->ubos[slot].dynamic = (w->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
            ds->ubos[slot].valid = true;
         }
      } else if ((w->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                  w->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) &&
                 w->pImageInfo) {
         for (uint32_t j = 0; j < w->descriptorCount; j++) {
            uint32_t slot = w->dstBinding + w->dstArrayElement + j;
            if (slot >= TU5_MAX_SSBOS)
               continue;
            struct tu5_image_view *iv =
               (struct tu5_image_view *)(uintptr_t)w->pImageInfo[j].imageView;
            if (!iv || !iv->image)
               continue;
            struct tu5_image *timg = iv->image;
            uint32_t base_mip = (iv->base_mip < timg->mip_levels) ? iv->base_mip : 0;
            uint32_t base_layer = (iv->base_layer < timg->array_layers) ? iv->base_layer : 0;
            uint32_t lw = MAX2(1u, timg->width >> base_mip);
            uint32_t lh = MAX2(1u, timg->height >> base_mip);
            uint32_t m_off = (timg->mip_levels > 1u) ? timg->mip_off[base_mip] : 0u;
            uint32_t m_pitch = (timg->mip_levels > 1u && timg->mip_pitch[base_mip]) ? timg->mip_pitch[base_mip] : timg->pitch;
            uint32_t l_sz = timg->layer_size ? timg->layer_size : timg->size;
            if ((timg->format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
                 timg->format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM) &&
                timg->nv12_rgba_bo) {
               ds->tex[slot].iova = timg->nv12_rgba_bo->iova;
               ds->tex[slot].format = VK_FORMAT_R8G8B8A8_UNORM;
               ds->tex[slot].width = timg->width;
               ds->tex[slot].height = timg->height;
               ds->tex[slot].pitch = timg->nv12_rgba_pitch;
               ds->tex[slot].pitchalign_val = 2u; /* 256B align for RGBA8 */
               ds->tex[slot].layer_size = timg->nv12_rgba_bo->size;
               ds->tex[slot].mip_levels = 1u;
               ds->tex[slot].nv12_img = timg;
            } else {
               ds->tex[slot].iova = timg->iova + (uint64_t)m_off + (uint64_t)base_layer * l_sz;
               ds->tex[slot].format = timg->format;
               ds->tex[slot].width = lw;
               ds->tex[slot].height = lh;
               ds->tex[slot].pitch = m_pitch;
               ds->tex[slot].pitchalign_val = timg->pitchalign_val;
               ds->tex[slot].layer_size = l_sz;
               ds->tex[slot].mip_levels = iv->level_count ? iv->level_count : 1u;
               ds->tex[slot].nv12_img = NULL;
            }
            struct tu5_sampler *smp =
               (struct tu5_sampler *)(uintptr_t)w->pImageInfo[j].sampler;
            ds->tex[slot].mag_filter = smp ? smp->mag_filter : VK_FILTER_NEAREST;
            ds->tex[slot].min_filter = smp ? smp->min_filter : VK_FILTER_NEAREST;
            ds->tex[slot].mipmap_mode = smp ? smp->mipmap_mode : VK_SAMPLER_MIPMAP_MODE_NEAREST;
            ds->tex[slot].min_lod = smp ? smp->min_lod : 0.0f;
            ds->tex[slot].max_lod = smp ? smp->max_lod : 0.0f;
            ds->tex[slot].wrap_s = smp ? smp->wrap_s : 1;
            ds->tex[slot].wrap_t = smp ? smp->wrap_t : 1;
            ds->tex[slot].wrap_r = smp ? smp->wrap_r : 1;
            ds->tex[slot].unnorm_coords = smp ? smp->unnorm_coords : false;
            ds->tex[slot].components = iv->components;
            ds->tex[slot].valid = true;
         }
      }
   }
}

/* === Minimal A5XX compute pipeline (SPIR-V -> NIR -> ir3 A5XX) === */

static bool
tu5_lower_resource_index_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
      b->cursor = nir_before_instr(&intr->instr);
      uint32_t binding = nir_intrinsic_binding(intr);
      nir_def *idx = nir_imm_ivec2(b, binding, 0);
      nir_def_rewrite_uses(&intr->def, idx);
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor) {
      nir_def_rewrite_uses(&intr->def, intr->src[0].ssa);
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_base_workgroup_id ||
       intr->intrinsic == nir_intrinsic_load_base_global_invocation_id) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *z = nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
      nir_def_rewrite_uses(&intr->def, z);
      nir_instr_remove(&intr->instr);
      return true;
   }
   return false;
}

static bool
tu5_lower_resource_index(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, tu5_lower_resource_index_cb,
                                     nir_metadata_control_flow, NULL);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateComputePipelines(VkDevice device,
                           VkPipelineCache pipelineCache,
                           uint32_t createInfoCount,
                           const VkComputePipelineCreateInfo *pCreateInfos,
                           const VkAllocationCallbacks *pAllocator,
                           VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(tu_device, dev, device);

   for (uint32_t idx = 0; idx < createInfoCount; idx++) {
      const VkComputePipelineCreateInfo *ci = &pCreateInfos[idx];
      const VkPipelineShaderStageCreateInfo *stage = &ci->stage;

      const struct spirv_to_nir_options spirv_options = {
         .ubo_addr_format = nir_address_format_32bit_index_offset,
         .ssbo_addr_format = nir_address_format_32bit_index_offset,
         .shared_addr_format = nir_address_format_32bit_offset,
         .global_addr_format = nir_address_format_64bit_global,
      };
      const nir_shader_compiler_options *nir_options =
         ir3_get_compiler_options(dev->compiler);

      nir_shader *nir = NULL;
      VkResult res = vk_pipeline_shader_stage_to_nir(
         &dev->vk, 0, stage, &spirv_options, nir_options, NULL, &nir);
      if (res != VK_SUCCESS || !nir) {
         fprintf(stderr, "tu5: vk_pipeline_shader_stage_to_nir failed: %d\n", res);
         return VK_ERROR_INITIALIZATION_FAILED;
      }

      /* Map each SSBO binding to direct bindful index (0, 1, ...) */
      nir_foreach_variable_with_modes(var, nir, nir_var_mem_ssbo) {
         var->data.driver_location = var->data.binding;
      }
      nir->info.num_ssbos = MAX2(nir->info.num_ssbos, 1);

      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
      NIR_PASS(_, nir, nir_lower_explicit_io,
               nir_var_mem_ssbo, nir_address_format_32bit_index_offset);
      NIR_PASS(_, nir, nir_lower_explicit_io,
               nir_var_mem_ubo, nir_address_format_32bit_index_offset);
      NIR_PASS(_, nir, nir_lower_explicit_io,
               nir_var_mem_shared, nir_address_format_32bit_offset);
      NIR_PASS(_, nir, tu5_lower_resource_index);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_shared, NULL);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

      struct ir3_shader_nir_options ir3_nir_opts = {};
      ir3_finalize_nir(dev->compiler, &ir3_nir_opts, nir);

      struct ir3_const_allocations const_allocs = {};
      struct ir3_shader_options ir3_opts = {
         .const_allocs = const_allocs,
         .nir_options = ir3_nir_opts,
      };
      struct ir3_shader *shader =
         ir3_shader_from_nir(dev->compiler, nir, &ir3_opts, NULL);
      if (!shader) {
         fprintf(stderr, "tu5: ir3_shader_from_nir failed\n");
         return VK_ERROR_INITIALIZATION_FAILED;
      }

      struct ir3_shader_key key = {};
      struct ir3_shader_variant *v =
         ir3_shader_create_variant(shader, &key, false);
      if (!v || !v->bin) {
         fprintf(stderr, "tu5: ir3_shader_get_variant failed\n");
         ir3_shader_destroy(shader);
         return VK_ERROR_INITIALIZATION_FAILED;
      }

      uint32_t code_bytes = v->info.sizedwords * 4;
      struct tu_bo *shader_bo = NULL;
      res = tu_bo_init_new(dev, NULL, &shader_bo, ALIGN(code_bytes, 4096),
                           (enum tu_bo_alloc_flags)(TU_BO_ALLOC_GPU_READ_ONLY |
                                                    TU_BO_ALLOC_INTERNAL_RESOURCE),
                           "tu5_cs");
      if (res != VK_SUCCESS) {
         ir3_shader_destroy(shader);
         return res;
      }
      res = tu_bo_map(dev, shader_bo, NULL);
      if (res != VK_SUCCESS) {
         tu_bo_finish(dev, shader_bo);
         ir3_shader_destroy(shader);
         return res;
      }
      memcpy(shader_bo->map, v->bin, code_bytes);

      struct tu5_compute_pipeline *pipe =
         (struct tu5_compute_pipeline *)calloc(1, sizeof(*pipe));
      if (!pipe) {
         tu_bo_finish(dev, shader_bo);
         ir3_shader_destroy(shader);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      vk_object_base_init(&dev->vk, &pipe->base, VK_OBJECT_TYPE_PIPELINE);
      pipe->device = dev;
      pipe->shader = shader;
      pipe->variant = v;
      pipe->shader_bo = shader_bo;
      pipe->local_size[0] = v->local_size[0] ? v->local_size[0] : 1;
      pipe->local_size[1] = v->local_size[1] ? v->local_size[1] : 1;
      pipe->local_size[2] = v->local_size[2] ? v->local_size[2] : 1;

      pPipelines[idx] = (VkPipeline)(uintptr_t)pipe;
   }

   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyPipeline(VkDevice device,
                    VkPipeline pipeline,
                    const VkAllocationCallbacks *pAllocator)
{
   struct tu5_compute_pipeline *base =
      (struct tu5_compute_pipeline *)(uintptr_t)pipeline;
   if (!base)
      return;
   if (base->is_graphics) {
      struct tu5_gfx_pipeline *gp = (struct tu5_gfx_pipeline *)base;
      tu5_scrub_ptr(NULL, gp, NULL);
      if (gp->vs_bo && !gp->vs_cached)
         tu_bo_finish(gp->device, gp->vs_bo);
      if (gp->vs_bin_bo && !gp->vs_cached)
         tu_bo_finish(gp->device, gp->vs_bin_bo);
      if (gp->fs_bo && !gp->fs_cached)
         tu_bo_finish(gp->device, gp->fs_bo);
      if (gp->vs && !gp->vs_cached)
         ir3_shader_destroy(gp->vs);
      if (gp->fs && !gp->fs_cached)
         ir3_shader_destroy(gp->fs);
      vk_object_base_finish(&gp->base);
      free(gp);
      return;
   }
   tu5_scrub_ptr(base, NULL, NULL);
   if (base->shader_bo)
      tu_bo_finish(base->device, base->shader_bo);
   if (base->shader)
      ir3_shader_destroy(base->shader);
   vk_object_base_finish(&base->base);
   free(base);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBindPipeline(VkCommandBuffer commandBuffer,
                    VkPipelineBindPoint pipelineBindPoint,
                    VkPipeline pipeline)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
      st->bound_cs = (struct tu5_compute_pipeline *)(uintptr_t)pipeline;
   else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
      st->bound_gfx = (struct tu5_gfx_pipeline *)(uintptr_t)pipeline;
}

static bool
tu5_gpu_nv12_to_rgba(struct tu_cmd_buffer *cmd,
                     uint64_t src_iova, uint32_t y_pitch_bytes,
                     uint32_t uv_off_bytes, uint64_t dst_iova,
                     uint32_t dst_pitch_bytes, uint32_t width, uint32_t height,
                     uint32_t mode);

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                          VkPipelineBindPoint pipelineBindPoint,
                          VkPipelineLayout layout,
                          uint32_t firstSet,
                          uint32_t descriptorSetCount,
                          const VkDescriptorSet *pDescriptorSets,
                          uint32_t dynamicOffsetCount,
                          const uint32_t *pDynamicOffsets)
{
   if (descriptorSetCount > 0) {
      VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
      struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
      uint32_t dyn_idx = 0;
      for (uint32_t i = 0; i < descriptorSetCount; i++) {
         struct tu5_desc_set *ds = (struct tu5_desc_set *)(uintptr_t)pDescriptorSets[i];
         if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
            if (firstSet + i == 0)
               st->bound_ds = ds;
         } else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
            uint32_t set = firstSet + i;
            if (set < 4) {
               st->bound_gfx_ds[set] = ds;
               for (uint32_t slot = 0; slot < TU5_MAX_SSBOS; slot++) {
                  if (ds && ds->ubos[slot].valid && ds->ubos[slot].dynamic &&
                      dyn_idx < dynamicOffsetCount && pDynamicOffsets) {
                     st->bound_gfx_ubo_dyn_off[set][slot] = pDynamicOffsets[dyn_idx++];
                  } else {
                     st->bound_gfx_ubo_dyn_off[set][slot] = 0;
                  }
               }
               if (ds) {
                  for (uint32_t slot = 0; slot < TU5_MAX_SSBOS; slot++) {
                     struct tu5_image *ni = ds->tex[slot].nv12_img;
                     if (!ni || !ni->iova || !ni->nv12_rgba_bo)
                        continue;
                     if (st->gmem_active) {
                        bool seen = false;
                        for (uint32_t k = 0; k < st->gmem_nv12_count; k++) {
                           if (st->gmem_nv12_imgs[k] == ni) { seen = true; break; }
                        }
                        if (!seen && st->gmem_nv12_count < 8)
                           st->gmem_nv12_imgs[st->gmem_nv12_count++] = ni;
                     } else if (!st->bound_fb) {
                        if (tu5_gpu_nv12_to_rgba(cmd, ni->iova, ni->pitch,
                                                 ni->pitch * ni->height,
                                                 ni->nv12_rgba_bo->iova,
                                                 ni->nv12_rgba_pitch,
                                                 ni->width, ni->height,
                                                 (ni->format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM) ? 1u : 0u)) {
                           struct tu_cs *cs = &cmd->cs;
                           tu_cs_reserve_space(cs, 24);
                           tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
                           tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
                           tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
                           tu_cs_emit(cs, 0);
                           tu_cs_emit(cs, 0);
                           tu_cs_emit(cs, 0);
                           tu_cs_emit(cs, 0);
                           tu_cs_emit(cs, 0x00000012);
                           tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONFIG, 1);
                           tu_cs_emit(cs, 0);
                           tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_CONFIG, 1);
                           tu_cs_emit(cs, 0);
                           tu_cs_emit_wfi(cs);
                        }
                     }
                  }
               }
            }
         }
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBindIndexBuffer(VkCommandBuffer commandBuffer,
                       VkBuffer buffer,
                       VkDeviceSize offset,
                       VkIndexType indexType)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, buffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   st->bound_ib_iova = buf->vk.device_address + offset;
   st->bound_ib_size = (uint32_t)(buf->vk.size - offset);
   st->bound_ib_type = indexType;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdPushConstants(VkCommandBuffer commandBuffer,
                     VkPipelineLayout layout,
                     VkShaderStageFlags stageFlags,
                     uint32_t offset,
                     uint32_t size,
                     const void *pValues)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   if (offset + size <= sizeof(st->push_consts)) {
      memcpy(st->push_consts + offset, pValues, size);
   } else {
      static uint32_t g_pc_big = 0;
      if (g_pc_big < 4) { g_pc_big++; tu5_log("PC TOO BIG off=%u sz=%u", offset, size); }
   }
   static uint32_t g_pc_log = 0;
   if (stageFlags == VK_SHADER_STAGE_FRAGMENT_BIT && g_pc_log < 4) {
      g_pc_log++;
      tu5_log("FS PC off=%u sz=%u stage=0x%x", offset, size, (unsigned)stageFlags);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBindVertexBuffers(VkCommandBuffer commandBuffer,
                         uint32_t firstBinding,
                         uint32_t bindingCount,
                         const VkBuffer *pBuffers,
                         const VkDeviceSize *pOffsets)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   for (uint32_t i = 0; i < bindingCount; i++) {
      uint32_t slot = firstBinding + i;
      if (slot >= TU5_MAX_VTX_BUFS)
         continue;
      VK_FROM_HANDLE(tu_buffer, buf, pBuffers[i]);
      uint64_t off = pOffsets ? pOffsets[i] : 0;
      st->bound_vb[slot].iova = buf->vk.device_address + off;
      st->bound_vb[slot].size = (uint32_t)(buf->vk.size - off);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetViewport(VkCommandBuffer commandBuffer,
                   uint32_t firstViewport,
                   uint32_t viewportCount,
                   const VkViewport *pViewports)
{
   if (viewportCount > 0 && pViewports && firstViewport == 0) {
      VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
      struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
      st->dyn_viewport = pViewports[0];
      st->dyn_viewport_set = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetScissor(VkCommandBuffer commandBuffer,
                  uint32_t firstScissor,
                  uint32_t scissorCount,
                  const VkRect2D *pScissors)
{
   if (scissorCount > 0 && pScissors && firstScissor == 0) {
      VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
      struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
      st->dyn_scissor = pScissors[0];
      st->dyn_scissor_set = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetBlendConstants(VkCommandBuffer commandBuffer,
                         const float blendConstants[4])
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   if (blendConstants) {
      memcpy(st->blend_constants, blendConstants, sizeof(st->blend_constants));
      st->blend_constants_set = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetStencilReference(VkCommandBuffer commandBuffer,
                           VkStencilFaceFlags faceMask,
                           uint32_t reference)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   if (faceMask & VK_STENCIL_FACE_FRONT_BIT) {
      st->stencil_ref[0] = reference & 0xffu;
      st->stencil_ref_set[0] = true;
   }
   if (faceMask & VK_STENCIL_FACE_BACK_BIT) {
      st->stencil_ref[1] = reference & 0xffu;
      st->stencil_ref_set[1] = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetCullMode(VkCommandBuffer commandBuffer, VkCullModeFlags cullMode)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   st->dyn_cull_mode = cullMode;
   st->dyn_cull_mode_set = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetFrontFace(VkCommandBuffer commandBuffer, VkFrontFace frontFace)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   st->dyn_front_face = frontFace;
   st->dyn_front_face_set = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetDepthTestEnable(VkCommandBuffer commandBuffer, VkBool32 depthTestEnable)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   st->dyn_depth_test_enable = depthTestEnable != VK_FALSE;
   st->dyn_depth_test_set = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdSetDepthWriteEnable(VkCommandBuffer commandBuffer, VkBool32 depthWriteEnable)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   st->dyn_depth_write_enable = depthWriteEnable != VK_FALSE;
   st->dyn_depth_write_set = true;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateSampler(VkDevice device,
                  const VkSamplerCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkSampler *pSampler)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_sampler *s = (struct tu5_sampler *)calloc(1, sizeof(*s));
   if (!s)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &s->base, VK_OBJECT_TYPE_SAMPLER);
   if (pCreateInfo) {
      s->mag_filter = pCreateInfo->magFilter;
      s->min_filter = pCreateInfo->minFilter;
      s->mipmap_mode = pCreateInfo->mipmapMode;
      s->min_lod = pCreateInfo->minLod;
      s->max_lod = pCreateInfo->maxLod;
      s->wrap_s = tu5_wrap_mode(pCreateInfo->addressModeU);
      s->wrap_t = tu5_wrap_mode(pCreateInfo->addressModeV);
      s->wrap_r = tu5_wrap_mode(pCreateInfo->addressModeW);
      s->unnorm_coords = pCreateInfo->unnormalizedCoordinates == VK_TRUE;
   }
   *pSampler = (VkSampler)(uintptr_t)s;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroySampler(VkDevice device,
                   VkSampler sampler,
                   const VkAllocationCallbacks *pAllocator)
{
   struct tu5_sampler *s = (struct tu5_sampler *)(uintptr_t)sampler;
   if (!s)
      return;
   vk_object_base_finish(&s->base);
   free(s);
}

static void
tu5_emit_cs_program(struct tu_cs *cs, struct tu5_compute_pipeline *pipe)
{
   const struct ir3_shader_variant *v = pipe->variant;
   const struct ir3_info *i = &v->info;
   enum a3xx_threadsize thrsz = i->double_threadsize ? FOUR_QUADS : TWO_QUADS;
   uint32_t instrlen = tu5_instrlen_blocks(v);
   if (instrlen > 32)
      instrlen = 0;

   /* Drain any pending 3D pipeline work before switching to BYPASS/CS */
   tu_cs_reserve_space(cs, 4);
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
   tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
   tu_cs_emit_wfi(cs);

   /* Set A5XX render mode to BYPASS before compute dispatch (from fd5_emit_restore) */
   tu_cs_emit_pkt7(cs, CP_SET_RENDER_MODE, 5);
   tu_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(BYPASS));
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, 0x00000000);

   /* Invalidate UCHE (from fd5_cache_flush) */
   tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, 0x00000012);
   tu_cs_emit_wfi(cs);

   /* Minimal A5XX restore state for compute (from fd5_emit_restore) */
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_UPDATE_CNTL, 1);
   tu_cs_emit(cs, 0xfffff);

   tu_cs_emit_pkt4(cs, REG_A5XX_SP_VS_CONFIG_MAX_CONST, 2);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, REG_A5XX_PC_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x0000001f);

   tu_cs_emit_pkt4(cs, REG_A5XX_SP_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x0000001e);

   tu_cs_emit_pkt4(cs, REG_A5XX_SP_DBG_ECO_CNTL, 1);
   tu_cs_emit(cs, 0x40000800);

   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x00000544);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, 2);
   tu_cs_emit(cs, 0x00000080);
   tu_cs_emit(cs, 0x00000000);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x00000001);

   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                  CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                  CP_SET_DRAW_STATE__0_GROUP_ID(0));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, REG_A5XX_PC_POWER_CNTL, 1);
   tu_cs_emit(cs, 3);

   tu_cs_emit_pkt4(cs, REG_A5XX_VFD_POWER_CNTL, 1);
   tu_cs_emit(cs, 3);

   tu_cs_emit_pkt4(cs, REG_A5XX_SP_SP_CNTL, 1);
   tu_cs_emit(cs, 0x00000000);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CONTROL_0_REG, 1);
   tu_cs_emit(cs, A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(TWO_QUADS) |
                  A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(thrsz) |
                  0x00000880);

   tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_CTRL_REG0, 1);
   tu_cs_emit(cs, A5XX_SP_CS_CTRL_REG0_THREADSIZE(thrsz) |
                  A5XX_SP_CS_CTRL_REG0_HALFREGFOOTPRINT(i->max_half_reg + 1) |
                  A5XX_SP_CS_CTRL_REG0_FULLREGFOOTPRINT(i->max_reg + 1) |
                  A5XX_SP_CS_CTRL_REG0_BRANCHSTACK(ir3_shader_branchstack_hw(v)) |
                  (instrlen ? A5XX_SP_CS_CTRL_REG0_BUFFER : 0) |
                  0x2);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONFIG, 1);
   tu_cs_emit(cs, A5XX_HLSQ_CS_CONFIG_CONSTOBJECTOFFSET(0) |
                  A5XX_HLSQ_CS_CONFIG_SHADEROBJOFFSET(0) |
                  A5XX_HLSQ_CS_CONFIG_ENABLED);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CNTL, 1);
   tu_cs_emit(cs, A5XX_HLSQ_CS_CNTL_INSTRLEN(instrlen) |
                  (v->has_ssbo ? A5XX_HLSQ_CS_CNTL_SSBO_ENABLE : 0));

   tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_CONFIG, 1);
   tu_cs_emit(cs, A5XX_SP_CS_CONFIG_CONSTOBJECTOFFSET(0) |
                  A5XX_SP_CS_CONFIG_SHADEROBJOFFSET(0) |
                  A5XX_SP_CS_CONFIG_ENABLED);

   uint32_t constlen = ALIGN(v->constlen, 4) / 4;
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONSTLEN, 2);
   tu_cs_emit(cs, constlen);
   tu_cs_emit(cs, instrlen);

   /* SP_CS_OBJ_START_LO/HI + PVT_MEM_PARAM + PVT_MEM_ADDR_LO/HI + PVT_MEM_SIZE */
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_OBJ_START_LO, 6);
   tu_cs_emit_qw(cs, pipe->shader_bo->iova);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_UPDATE_CNTL, 1);
   tu_cs_emit(cs, 0x1f00000);

   uint32_t local_id = ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   uint32_t wgid = ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CNTL_0, 2);
   tu_cs_emit(cs, A5XX_HLSQ_CS_CNTL_0_WGIDCONSTID(wgid) |
                  A5XX_HLSQ_CS_CNTL_0_UNK0(regid(63, 0)) |
                  A5XX_HLSQ_CS_CNTL_0_UNK1(regid(63, 0)) |
                  A5XX_HLSQ_CS_CNTL_0_LOCALIDREGID(local_id));
   tu_cs_emit(cs, 0x1);

   if (instrlen > 0) {
      tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3);
      tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(0) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                     CP_LOAD_STATE4_0_NUM_UNIT(instrlen));
      tu_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER) |
                     (uint32_t)(pipe->shader_bo->iova & 0xfffffffcULL));
      tu_cs_emit(cs, (uint32_t)(pipe->shader_bo->iova >> 32));
   }

   /* Upload ir3 lowered immediates into CS const registers (c0...) */
   if (v->imm_state.count > 0 && v->imm_state.values) {
      uint32_t nvec4 = (v->imm_state.count + 3) / 4;
      uint32_t ndwords = nvec4 * 4;
      tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + ndwords);
      tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(0) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
                     CP_LOAD_STATE4_0_NUM_UNIT(nvec4));
      tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
      tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t k = 0; k < ndwords; k++) {
         tu_cs_emit(cs, (k < v->imm_state.count) ? v->imm_state.values[k] : 0);
      }
   }
}

static void
tu5_emit_ssbos(struct tu_cs *cs, struct tu5_desc_set *ds)
{
   if (!ds)
      return;

   uint32_t count = 0;
   for (uint32_t i = 0; i < TU5_MAX_SSBOS; i++) {
      if (ds->ssbos[i].valid)
         count = i + 1;
   }
   if (count == 0)
      return;

   /* SSBO sizes (in bytes on A5XX) */
   tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + 2 * count);
   tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(0) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SSBO) |
                  CP_LOAD_STATE4_0_NUM_UNIT(count));
   tu_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
                  CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < count; i++) {
      uint32_t sz = ds->ssbos[i].valid ? ds->ssbos[i].size : 0;
      tu_cs_emit(cs, A5XX_SSBO_1_0_WIDTH(sz & 0xffff));
      tu_cs_emit(cs, A5XX_SSBO_1_1_HEIGHT(sz >> 16));
   }

   /* SSBO 64-bit GPU IOVAs */
   tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + 2 * count);
   tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(0) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SSBO) |
                  CP_LOAD_STATE4_0_NUM_UNIT(count));
   tu_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_UBO) |
                  CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < count; i++) {
      uint64_t iova = ds->ssbos[i].valid ? ds->ssbos[i].iova : 0;
      if (iova >= 0x100000000ULL) {
         tu5_log("BAD_SSBO[%u] iova=0x%llx sz=%u", i, (unsigned long long)iova, ds->ssbos[i].size);
         iova = 0;
      }
      tu_cs_emit_qw(cs, iova);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDispatch(VkCommandBuffer commandBuffer,
                uint32_t groupCountX,
                uint32_t groupCountY,
                uint32_t groupCountZ)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   st->last_emitted_gfx = NULL;
   if (!st->bound_cs)
      return;

   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve_space(cs, 512);

   tu5_emit_cs_program(cs, st->bound_cs);
   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_CS_TEX_COUNT, 1);
   tu_cs_emit(cs, 0);
   tu5_emit_ssbos(cs, st->bound_ds);

   const uint32_t *ls = st->bound_cs->local_size;
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_NDRANGE_0, 7);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(3) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(ls[0] - 1) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(ls[1] - 1) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(ls[2] - 1));
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(ls[0] * groupCountX));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(ls[1] * groupCountY));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(ls[2] * groupCountZ));
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_KERNEL_GROUP_X, 3);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);

   tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(groupCountX));
   tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(groupCountY));
   tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(groupCountZ));

   tu_cs_emit_wfi(cs);
   /* Flush UCHE via CACHE_FLUSH (1 dword) + WFI */
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
   tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
   tu_cs_emit_wfi(cs);
}

/* === Minimal A5XX graphics pipeline (Phase 3: BYPASS sysmem RGBA8) === */

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateImage(VkDevice device,
                const VkImageCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator,
                VkImage *pImage)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_image *img = (struct tu5_image *)calloc(1, sizeof(*img));
   if (!img)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &img->base, VK_OBJECT_TYPE_IMAGE);
   img->format = pCreateInfo->format;
   img->bpp = tu5_vkfmt_bpp(pCreateInfo->format);
   img->width = pCreateInfo->extent.width;
   img->height = pCreateInfo->extent.height;
   /* Per fd5_screen.c: keep sub-4-byte formats at 1x MSAA */
   uint32_t req_samples = (uint32_t)pCreateInfo->samples;
   if (img->bpp >= 4u && req_samples >= 4u)
      img->samples = 4u;
   else if (img->bpp >= 4u && req_samples >= 2u)
      img->samples = 2u;
   else
      img->samples = 1u;

   uint32_t bw = 1, bh = 1, bbytes = img->bpp;
   bool is_compressed = tu5_vkfmt_block_info(pCreateInfo->format, &bw, &bh, &bbytes);
   bool is_yuv = tu5_vkfmt_is_yuv(pCreateInfo->format);

   const VkExternalFormatANDROID *ext_fmt =
      vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_FORMAT_ANDROID);
   if (pCreateInfo->format == VK_FORMAT_UNDEFINED && ext_fmt && ext_fmt->externalFormat != 0) {
      is_yuv = true;
      img->bpp = 1;
      if (ext_fmt->externalFormat == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
          ext_fmt->externalFormat == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM)
         img->format = (VkFormat)ext_fmt->externalFormat;
   }

   if (is_compressed) {
      uint32_t bx0 = (img->width + bw - 1u) / bw;
      uint32_t by0 = (img->height + bh - 1u) / bh;
      img->mip_levels = 1;
      img->array_layers = 1;
      img->mip_off[0] = 0;
      img->pitch = ALIGN(bx0 * bbytes, 64);
      img->mip_pitch[0] = img->pitch;
      img->pitchalign_val = 0;
      img->layer_size = ALIGN(img->pitch * by0, 4096);
      img->size = img->layer_size;
   } else if (is_yuv) {
      uint32_t y_h = img->height + ((img->height + 1u) / 2u);
      img->mip_levels = 1;
      img->array_layers = 1;
      img->mip_off[0] = 0;
      img->pitch = ALIGN(img->width, 64);
      img->mip_pitch[0] = img->pitch;
      img->pitchalign_val = 0;
      img->layer_size = ALIGN(img->pitch * y_h, 4096);
      img->size = img->layer_size;
   } else {
      /* Exact fdl5_layout_image() linear layout:
       *   pitchalign = cpp_shift + 6   (64 * cpp byte pitch alignment)
       *   pitch(l)   = align(u_minify(pitch0, l), 64 * cpp)
       *   last level height padded to 32 for over-fetch safety
       */
      uint32_t cpp = img->bpp ? img->bpp : 4u;
      uint32_t cpp_shift = (cpp >= 8u) ? 3u : (cpp >= 4u) ? 2u : (cpp >= 2u) ? 1u : 0u;
      uint32_t palign_bytes = 64u << cpp_shift;
      uint32_t pitch0 = ALIGN(img->width * cpp, palign_bytes);
      uint32_t mips = MIN2(MAX2(pCreateInfo->mipLevels, 1u), 16u);
      uint32_t layers = MAX2(pCreateInfo->arrayLayers, 1u);
      uint32_t off = 0;
      for (uint32_t l = 0; l < mips; l++) {
         uint32_t lh = MAX2(1u, img->height >> l);
         uint32_t mp = ALIGN(MAX2(1u, pitch0 >> l), palign_bytes);
         if (l == mips - 1u)
            lh = ALIGN(lh, 32u);
         img->mip_off[l] = off;
         img->mip_pitch[l] = mp;
         off += mp * lh;
      }
      img->mip_levels = mips;
      img->array_layers = layers;
      img->pitch = img->mip_pitch[0];
      img->pitchalign_val = cpp_shift;
      img->layer_size = ALIGN(off * img->samples, 4096u);
      img->size = img->layer_size * layers;
   }

   const VkNativeBufferANDROID *anb =
      vk_find_struct_const(pCreateInfo->pNext, NATIVE_BUFFER_ANDROID);
   if (anb && anb->handle && anb->handle->numFds > 0) {
      uint32_t stride_px = anb->stride ? (uint32_t)anb->stride : ALIGN(img->width, 64);
      img->mip_levels = 1;
      img->array_layers = 1;
      img->mip_off[0] = 0;
      if (is_yuv || pCreateInfo->format == VK_FORMAT_UNDEFINED) {
         img->pitch = ALIGN(stride_px, 64);
         img->pitchalign_val = 0;
         uint32_t y_h = img->height + ((img->height + 1u) / 2u);
         img->size = ALIGN(img->pitch * y_h, 4096);
      } else {
         img->pitch = ALIGN(stride_px * img->bpp, 64);
         img->pitchalign_val = 0;
         img->size = ALIGN(img->pitch * img->height, 4096);
      }
      img->mip_pitch[0] = img->pitch;
      img->layer_size = img->size;
      VkResult res = tu_bo_init_dmabuf(dev, &img->bo, img->size, anb->handle->data[0]);
      if (res != VK_SUCCESS) {
         vk_object_base_finish(&img->base);
         free(img);
         return res;
      }
      img->iova = img->bo->iova;
   }

   if ((img->format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
        img->format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM) &&
       img->width > 0 && img->height > 0 && img->width <= 4096 && img->height <= 4096) {
      uint32_t rp = ALIGN(img->width * 4u, 256u);
      uint32_t rsz = ALIGN(rp * img->height, 4096u);
      if (tu_bo_init_new(dev, NULL, &img->nv12_rgba_bo, rsz,
                         TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_nv12rgba") == VK_SUCCESS) {
         img->nv12_rgba_pitch = rp;
      } else {
         img->nv12_rgba_bo = NULL;
      }
   }

   /* Exact fdl5_lrz_layout_init() for depth images (excluding stencil-only S8_UINT) */
   if (tu5_vkfmt_is_depth_stencil(img->format) && img->format != VK_FORMAT_S8_UINT &&
       img->width > 0 && img->height > 0 && img->width <= 4096 && img->height <= 4096) {
      uint32_t lp = ALIGN(DIV_ROUND_UP(img->width, 8u), 64u);
      uint32_t lh = DIV_ROUND_UP(img->height, 8u);
      if (img->samples >= 4u) {
         lp *= 2u;
         lh *= 2u;
      } else if (img->samples >= 2u) {
         lh *= 2u;
      }
      uint32_t lsz = ALIGN(lp * lh * 2u + 0x1000u, 4096u);
      if (tu_bo_init_new(dev, NULL, &img->lrz_bo, lsz,
                         TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_lrz") == VK_SUCCESS) {
         img->lrz_pitch = lp;
         img->lrz_height = lh;
         img->lrz_valid = false;
         img->lrz_dir = 0;
      }
   }

   *pImage = (VkImage)(uintptr_t)img;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyImage(VkDevice device,
                 VkImage image,
                 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_image *img = (struct tu5_image *)(uintptr_t)image;
   if (!img)
      return;
   if (img->nv12_rgba_bo)
      tu_bo_finish(dev, img->nv12_rgba_bo);
   if (img->lrz_bo)
      tu_bo_finish(dev, img->lrz_bo);
   if (img->bo)
      tu_bo_finish(dev, img->bo);
   vk_object_base_finish(&img->base);
   free(img);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_GetSwapchainGrallocUsageANDROID(VkDevice device,
                                    VkFormat format,
                                    VkImageUsageFlags imageUsage,
                                    int *grallocUsage)
{
   *grallocUsage = 0x3 | 0x100 | 0x200; /* SW_READ_RARELY | SW_WRITE_OFTEN | HW_TEXTURE/RENDER */
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_GetSwapchainGrallocUsage2ANDROID(VkDevice device,
                                     VkFormat format,
                                     VkImageUsageFlags imageUsage,
                                     VkSwapchainImageUsageFlagsANDROID swapchainImageUsage,
                                     uint64_t *grallocConsumerUsage,
                                     uint64_t *grallocProducerUsage)
{
   *grallocConsumerUsage = 0x100; /* AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE */
   *grallocProducerUsage = 0x200; /* AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER */
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_GetImageMemoryRequirements(VkDevice device,
                               VkImage image,
                               VkMemoryRequirements *pMemoryRequirements)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_image *img = (struct tu5_image *)(uintptr_t)image;
   pMemoryRequirements->size = img->size ? img->size : 4096;
   pMemoryRequirements->alignment = 4096;
   pMemoryRequirements->memoryTypeBits =
      (1u << dev->physical_device->memory.type_count) - 1u;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_GetImageMemoryRequirements2(VkDevice device,
                                const VkImageMemoryRequirementsInfo2 *pInfo,
                                VkMemoryRequirements2 *pMemoryRequirements)
{
   tu5_GetImageMemoryRequirements(device, pInfo->image,
                                  &pMemoryRequirements->memoryRequirements);
   vk_foreach_struct(ext, pMemoryRequirements->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *req = (VkMemoryDedicatedRequirements *)ext;
         struct tu5_image *img = (struct tu5_image *)(uintptr_t)pInfo->image;
         req->prefersDedicatedAllocation = img && img->bo != NULL;
         req->requiresDedicatedAllocation = img && img->bo != NULL;
      }
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_BindImageMemory(VkDevice device,
                    VkImage image,
                    VkDeviceMemory memory,
                    VkDeviceSize memoryOffset)
{
   struct tu5_image *img = (struct tu5_image *)(uintptr_t)image;
   VK_FROM_HANDLE(tu_device_memory, mem, memory);
   if (img && mem && mem->bo) {
      img->iova = mem->bo->iova + memoryOffset;
#if DETECT_OS_ANDROID
      if (mem->vk.ahardware_buffer &&
          (img->format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
           img->format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM)) {
         AHardwareBuffer_Desc desc = {};
         AHardwareBuffer_describe(mem->vk.ahardware_buffer, &desc);
         if (desc.stride >= img->width) {
            img->pitch = desc.stride;
            img->mip_pitch[0] = desc.stride;
         }
      }
#endif
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_BindImageMemory2(VkDevice device,
                     uint32_t bindInfoCount,
                     const VkBindImageMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VkResult res = tu5_BindImageMemory(device, pBindInfos[i].image,
                                         pBindInfos[i].memory,
                                         pBindInfos[i].memoryOffset);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateImageView(VkDevice device,
                    const VkImageViewCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkImageView *pView)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_image_view *iv = (struct tu5_image_view *)calloc(1, sizeof(*iv));
   if (!iv)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &iv->base, VK_OBJECT_TYPE_IMAGE_VIEW);
   iv->image = (struct tu5_image *)(uintptr_t)pCreateInfo->image;
   iv->components = pCreateInfo->components;
   if (iv->image) {
      uint32_t max_mips = iv->image->mip_levels ? iv->image->mip_levels : 1u;
      uint32_t max_layers = iv->image->array_layers ? iv->image->array_layers : 1u;
      uint32_t bm = pCreateInfo->subresourceRange.baseMipLevel;
      if (bm >= max_mips) bm = 0;
      uint32_t lc = pCreateInfo->subresourceRange.levelCount;
      if (lc == VK_REMAINING_MIP_LEVELS || bm + lc > max_mips)
         lc = max_mips - bm;
      uint32_t bl = pCreateInfo->subresourceRange.baseArrayLayer;
      if (bl >= max_layers) bl = 0;
      uint32_t lyc = pCreateInfo->subresourceRange.layerCount;
      if (lyc == VK_REMAINING_ARRAY_LAYERS || bl + lyc > max_layers)
         lyc = max_layers - bl;
      iv->base_mip = bm;
      iv->level_count = lc ? lc : 1u;
      iv->base_layer = bl;
      iv->layer_count = lyc ? lyc : 1u;
   }
   *pView = (VkImageView)(uintptr_t)iv;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyImageView(VkDevice device,
                     VkImageView imageView,
                     const VkAllocationCallbacks *pAllocator)
{
   struct tu5_image_view *iv = (struct tu5_image_view *)(uintptr_t)imageView;
   if (!iv)
      return;
   vk_object_base_finish(&iv->base);
   free(iv);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateRenderPass(VkDevice device,
                     const VkRenderPassCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkRenderPass *pRenderPass)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_render_pass *rp = (struct tu5_render_pass *)calloc(1, sizeof(*rp));
   if (!rp)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &rp->base, VK_OBJECT_TYPE_RENDER_PASS);
   for (uint32_t a = 0; a < pCreateInfo->attachmentCount && pCreateInfo->pAttachments; a++) {
      const VkAttachmentDescription *att = &pCreateInfo->pAttachments[a];
      if (tu5_vkfmt_is_depth_stencil(att->format)) {
         if (!rp->has_depth) {
            rp->has_depth = true;
            rp->depth_att_idx = a;
            rp->depth_format = att->format;
            rp->depth_load_op = att->loadOp;
            rp->stencil_load_op = att->stencilLoadOp;
         }
      } else if (rp->color_count < TU5_MAX_MRTS) {
         rp->color_att_idx[rp->color_count] = a;
         rp->color_load_op[rp->color_count] = att->loadOp;
         rp->color_count++;
      }
   }
   if (rp->color_count > 0)
      rp->load_op = rp->color_load_op[0];
   *pRenderPass = (VkRenderPass)(uintptr_t)rp;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateRenderPass2(VkDevice device,
                      const VkRenderPassCreateInfo2 *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkRenderPass *pRenderPass)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_render_pass *rp = (struct tu5_render_pass *)calloc(1, sizeof(*rp));
   if (!rp)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &rp->base, VK_OBJECT_TYPE_RENDER_PASS);
   for (uint32_t a = 0; a < pCreateInfo->attachmentCount && pCreateInfo->pAttachments; a++) {
      const VkAttachmentDescription2 *att = &pCreateInfo->pAttachments[a];
      if (tu5_vkfmt_is_depth_stencil(att->format)) {
         if (!rp->has_depth) {
            rp->has_depth = true;
            rp->depth_att_idx = a;
            rp->depth_format = att->format;
            rp->depth_load_op = att->loadOp;
            rp->stencil_load_op = att->stencilLoadOp;
         }
      } else if (rp->color_count < TU5_MAX_MRTS) {
         rp->color_att_idx[rp->color_count] = a;
         rp->color_load_op[rp->color_count] = att->loadOp;
         rp->color_count++;
      }
   }
   if (rp->color_count > 0)
      rp->load_op = rp->color_load_op[0];
   *pRenderPass = (VkRenderPass)(uintptr_t)rp;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBeginRenderPass(VkCommandBuffer commandBuffer,
                       const VkRenderPassBeginInfo *pRenderPassBegin,
                       VkSubpassContents contents);
static VKAPI_ATTR void VKAPI_CALL
tu5_CmdEndRenderPass(VkCommandBuffer commandBuffer);

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBeginRenderPass2(VkCommandBuffer commandBuffer,
                        const VkRenderPassBeginInfo *pRenderPassBegin,
                        const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   tu5_CmdBeginRenderPass(commandBuffer, pRenderPassBegin,
                          pSubpassBeginInfo ? pSubpassBeginInfo->contents : VK_SUBPASS_CONTENTS_INLINE);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdEndRenderPass2(VkCommandBuffer commandBuffer,
                      const VkSubpassEndInfo *pSubpassEndInfo)
{
   tu5_CmdEndRenderPass(commandBuffer);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBeginRendering(VkCommandBuffer commandBuffer,
                      const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   if (!pRenderingInfo)
      return;

   memset(&st->dyn_rp, 0, sizeof(st->dyn_rp));
   memset(&st->dyn_fb, 0, sizeof(st->dyn_fb));

   VkClearValue clear_vals[TU5_MAX_MRTS + 1];
   memset(clear_vals, 0, sizeof(clear_vals));

   uint32_t ca_count = MIN2(pRenderingInfo->colorAttachmentCount, TU5_MAX_MRTS);
   for (uint32_t i = 0; i < ca_count && pRenderingInfo->pColorAttachments; i++) {
      const VkRenderingAttachmentInfo *ca = &pRenderingInfo->pColorAttachments[i];
      struct tu5_image_view *civ = (struct tu5_image_view *)(uintptr_t)ca->imageView;
      if (civ && civ->image) {
         uint32_t idx = st->dyn_fb.color_count++;
         st->dyn_fb.colors[idx] = civ->image;
         if (!st->dyn_fb.color)
            st->dyn_fb.color = civ->image;
         st->dyn_rp.color_att_idx[idx] = idx;
         st->dyn_rp.color_load_op[idx] = ca->loadOp;
         st->dyn_rp.color_count = st->dyn_fb.color_count;
         clear_vals[idx] = ca->clearValue;
         if (!st->dyn_fb.width) {
            st->dyn_fb.width = pRenderingInfo->renderArea.offset.x + pRenderingInfo->renderArea.extent.width;
            if (st->dyn_fb.width == 0 || st->dyn_fb.width > civ->image->width)
               st->dyn_fb.width = civ->image->width;
         }
         if (!st->dyn_fb.height) {
            st->dyn_fb.height = pRenderingInfo->renderArea.offset.y + pRenderingInfo->renderArea.extent.height;
            if (st->dyn_fb.height == 0 || st->dyn_fb.height > civ->image->height)
               st->dyn_fb.height = civ->image->height;
         }
         if (civ->image->samples > st->dyn_fb.samples)
            st->dyn_fb.samples = civ->image->samples;
         if (i == 0 && ca->resolveMode != VK_RESOLVE_MODE_NONE && ca->resolveImageView != VK_NULL_HANDLE) {
            struct tu5_image_view *riv = (struct tu5_image_view *)(uintptr_t)ca->resolveImageView;
            if (riv && riv->image) {
               st->dyn_fb.resolve = riv->image;
               st->dyn_rp.has_resolve = true;
            }
         }
      }
   }
   if (st->dyn_rp.color_count > 0) {
      st->dyn_rp.load_op = st->dyn_rp.color_load_op[0];
      st->dyn_rp.samples = MAX2(1u, st->dyn_fb.samples);
   }

   const VkRenderingAttachmentInfo *da = pRenderingInfo->pDepthAttachment;
   const VkRenderingAttachmentInfo *sa = pRenderingInfo->pStencilAttachment;
   const VkRenderingAttachmentInfo *dsa = (da && da->imageView != VK_NULL_HANDLE) ? da :
                                          ((sa && sa->imageView != VK_NULL_HANDLE) ? sa : NULL);
   if (dsa) {
      struct tu5_image_view *div = (struct tu5_image_view *)(uintptr_t)dsa->imageView;
      if (div && div->image) {
         st->dyn_fb.depth = div->image;
         st->dyn_rp.has_depth = true;
         st->dyn_rp.depth_att_idx = st->dyn_fb.color_count;
         st->dyn_rp.depth_format = div->image->format;
         st->dyn_rp.depth_load_op = da ? da->loadOp : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         st->dyn_rp.stencil_load_op = sa ? sa->loadOp : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         clear_vals[st->dyn_rp.depth_att_idx] = dsa->clearValue;
         if (!st->dyn_fb.width)
            st->dyn_fb.width = div->image->width;
         if (!st->dyn_fb.height)
            st->dyn_fb.height = div->image->height;
      }
   }

   if (!st->dyn_fb.color && !st->dyn_fb.depth)
      return;

   uint32_t clear_cnt = st->dyn_fb.color_count + (st->dyn_rp.has_depth ? 1u : 0u);
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = (VkRenderPass)(uintptr_t)&st->dyn_rp,
      .framebuffer = (VkFramebuffer)(uintptr_t)&st->dyn_fb,
      .renderArea = pRenderingInfo->renderArea,
      .clearValueCount = clear_cnt,
      .pClearValues = clear_vals,
   };
   tu5_CmdBeginRenderPass(commandBuffer, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   tu5_CmdEndRenderPass(commandBuffer);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyRenderPass(VkDevice device,
                      VkRenderPass renderPass,
                      const VkAllocationCallbacks *pAllocator)
{
   struct tu5_render_pass *rp = (struct tu5_render_pass *)(uintptr_t)renderPass;
   if (!rp)
      return;
   vk_object_base_finish(&rp->base);
   free(rp);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateFramebuffer(VkDevice device,
                      const VkFramebufferCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkFramebuffer *pFramebuffer)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   struct tu5_framebuffer *fb = (struct tu5_framebuffer *)calloc(1, sizeof(*fb));
   if (!fb)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   vk_object_base_init(&dev->vk, &fb->base, VK_OBJECT_TYPE_FRAMEBUFFER);
   for (uint32_t a = 0; a < pCreateInfo->attachmentCount && pCreateInfo->pAttachments; a++) {
      struct tu5_image_view *iv =
         (struct tu5_image_view *)(uintptr_t)pCreateInfo->pAttachments[a];
      struct tu5_image *im = iv ? iv->image : NULL;
      if (im && tu5_vkfmt_is_depth_stencil(im->format)) {
         if (!fb->depth)
            fb->depth = im;
      } else if (im && fb->color_count == 0 && im->samples > 1u) {
         fb->colors[fb->color_count++] = im;
         fb->samples = im->samples;
      } else if (fb->samples > 1u && !fb->resolve && im && im->samples <= 1u) {
         fb->resolve = im;
      } else if (fb->color_count < TU5_MAX_MRTS) {
         fb->colors[fb->color_count++] = im;
         if (im && im->samples > fb->samples)
            fb->samples = im->samples;
      }
   }
   if (fb->samples == 0)
      fb->samples = 1u;
   if (fb->color_count > 0)
      fb->color = fb->colors[0];
   fb->width = pCreateInfo->width;
   fb->height = pCreateInfo->height;
   *pFramebuffer = (VkFramebuffer)(uintptr_t)fb;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_DestroyFramebuffer(VkDevice device,
                       VkFramebuffer framebuffer,
                       const VkAllocationCallbacks *pAllocator)
{
   struct tu5_framebuffer *fb = (struct tu5_framebuffer *)(uintptr_t)framebuffer;
   if (!fb)
      return;
   vk_object_base_finish(&fb->base);
   free(fb);
}

static struct tu_bo *
tu5_upload_shader(struct tu_device *dev, const struct ir3_shader_variant *v,
                  const char *name)
{
   uint32_t code_bytes = v->info.sizedwords * 4;
   struct tu_bo *bo = NULL;
   if (tu_bo_init_new(dev, NULL, &bo, ALIGN(code_bytes, 4096),
                      (enum tu_bo_alloc_flags)(TU_BO_ALLOC_GPU_READ_ONLY |
                                               TU_BO_ALLOC_INTERNAL_RESOURCE),
                      name) != VK_SUCCESS)
      return NULL;
   if (tu_bo_map(dev, bo, NULL) != VK_SUCCESS) {
      tu_bo_finish(dev, bo);
      return NULL;
   }
   memcpy(bo->map, v->bin, code_bytes);
   return bo;
}

static bool
tu5_lower_push_const_cb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;
   bool *has_pc = (bool *)data;
   *has_pc = true;
   b->cursor = nir_before_instr(&intr->instr);
   unsigned base_dw = nir_intrinsic_base(intr) / 4;
   nir_def *off_dw = nir_ushr_imm(b, intr->src[0].ssa, 2);
   nir_def *val = nir_load_const_ir3(b, intr->def.num_components, intr->def.bit_size,
                                     off_dw,
                                     .base = 4 + base_dw); /* c1.x = dword 4 */
   nir_def_rewrite_uses(&intr->def, val);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
tu5_lower_tex_cb(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   bool progress = false;
   int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (tex_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_idx].src);
      nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : NULL;
      tex->texture_index = var ? var->data.binding : 0;
      BITSET_SET(b->shader->info.textures_used, tex->texture_index);
      nir_tex_instr_remove_src(tex, tex_idx);
      progress = true;
   }
   int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (samp_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[samp_idx].src);
      nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : NULL;
      tex->sampler_index = var ? var->data.binding : 0;
      nir_tex_instr_remove_src(tex, samp_idx);
      progress = true;
   }
   return progress;
}

static bool
tu5_lower_tex(nir_shader *nir)
{
   return nir_shader_instructions_pass(nir, tu5_lower_tex_cb,
                                       nir_metadata_control_flow, NULL);
}

#define TU5_SHADER_CACHE_MAX 1024

struct tu5_sh_cache_entry {
   struct tu_device *dev;
   VkShaderStageFlagBits stage;
   uint8_t hash[BLAKE3_OUT_LEN];
   char name[64];
   struct ir3_shader *shader;
   struct ir3_shader_variant *variant;
   struct tu_bo *bo;
   struct tu_bo *bin_bo;
};

static pthread_mutex_t g_tu5_sh_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static struct tu5_sh_cache_entry g_tu5_sh_cache[TU5_SHADER_CACHE_MAX];
static uint32_t g_tu5_sh_cache_cnt = 0;

static VkResult
tu5_compile_gfx_stage(struct tu_device *dev,
                      const VkPipelineShaderStageCreateInfo *stage,
                      struct ir3_shader **out_shader,
                      struct ir3_shader_variant **out_variant,
                      struct tu_bo **out_bo,
                      struct tu_bo **out_bin_bo,
                      bool *out_cached,
                      const char *name)
{
   *out_cached = false;
   if (out_bin_bo)
      *out_bin_bo = NULL;
   const struct vk_shader_module *mod = NULL;
   bool cacheable = (stage->module != VK_NULL_HANDLE && !stage->pSpecializationInfo);
   if (cacheable) {
      mod = (const struct vk_shader_module *)vk_object_base_from_u64_handle(
         (uint64_t)(uintptr_t)stage->module, VK_OBJECT_TYPE_SHADER_MODULE);
      if (mod && stage->pName) {
         pthread_mutex_lock(&g_tu5_sh_cache_lock);
         for (uint32_t i = 0; i < g_tu5_sh_cache_cnt; i++) {
            struct tu5_sh_cache_entry *e = &g_tu5_sh_cache[i];
            if (e->dev == dev && e->stage == stage->stage &&
                memcmp(e->hash, mod->hash, sizeof(e->hash)) == 0 &&
                strcmp(e->name, stage->pName) == 0) {
               *out_shader = e->shader;
               *out_variant = e->variant;
               *out_bo = e->bo;
               if (out_bin_bo)
                  *out_bin_bo = e->bin_bo;
               *out_cached = true;
               pthread_mutex_unlock(&g_tu5_sh_cache_lock);
               return VK_SUCCESS;
            }
         }
         pthread_mutex_unlock(&g_tu5_sh_cache_lock);
      } else {
         cacheable = false;
      }
   }

   const struct spirv_to_nir_options spirv_options = {
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .global_addr_format = nir_address_format_64bit_global,
   };
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);

   nir_shader *nir = NULL;
   VkResult res = vk_pipeline_shader_stage_to_nir(
      &dev->vk, 0, stage, &spirv_options, nir_options, NULL, &nir);
   if (res != VK_SUCCESS || !nir) {
      tu5_log("compile_gfx(%s) spirv_to_nir failed: %d", name, res);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_push_const, nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_ubo, nir_address_format_32bit_index_offset);
   bool has_pc = false;
   nir_shader_intrinsics_pass(nir, tu5_lower_push_const_cb,
                              nir_metadata_control_flow, &has_pc);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, tu5_lower_resource_index);
   NIR_PASS(_, nir, tu5_lower_tex);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_shared |
            nir_var_uniform | nir_var_mem_push_const, NULL);
   ir3_nir_lower_io_vars_to_temporaries(nir);
   nir_assign_io_var_locations(nir, nir_var_shader_in, &nir->num_inputs,
                               nir->info.stage);
   nir_assign_io_var_locations(nir, nir_var_shader_out, &nir->num_outputs,
                               nir->info.stage);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct ir3_shader_nir_options ir3_nir_opts = {};
   ir3_finalize_nir(dev->compiler, &ir3_nir_opts, nir);

   struct ir3_const_allocations const_allocs = {};
   uint32_t next_const_vec4 = 1;
   if (has_pc) {
      const_allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4 = next_const_vec4;
      const_allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS].size_vec4 = 16;
      next_const_vec4 += 16;
   }
   if (nir->info.num_ubos > 0) {
      uint32_t ubo_vec4 = (nir->info.num_ubos * 2u + 3u) / 4u;
      if (ubo_vec4 < 1) ubo_vec4 = 1;
      const_allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].offset_vec4 = next_const_vec4;
      const_allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].size_vec4 = ubo_vec4;
      next_const_vec4 += ubo_vec4;
   }
   if (next_const_vec4 > 1)
      const_allocs.max_const_offset_vec4 = next_const_vec4;
   struct ir3_shader_options ir3_opts = {
      .push_consts_type = has_pc ? IR3_PUSH_CONSTS_PER_STAGE : IR3_PUSH_CONSTS_NONE,
      .push_consts_base = has_pc ? 4u : 0u,
      .push_consts_dwords = has_pc ? 64u : 0u,
      .const_allocs = const_allocs,
      .nir_options = ir3_nir_opts,
   };
   struct ir3_shader *shader =
      ir3_shader_from_nir(dev->compiler, nir, &ir3_opts, NULL);
   if (!shader) {
      tu5_log("compile_gfx(%s) ir3_shader_from_nir failed", name);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   struct ir3_shader_key key = {};
   struct ir3_shader_variant *v =
      ir3_shader_create_variant(shader, &key, false);
   if (!v || !v->bin) {
      tu5_log("compile_gfx(%s) create_variant failed", name);
      ir3_shader_destroy(shader);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   struct tu_bo *bo = tu5_upload_shader(dev, v, name);
   if (!bo) {
      ir3_shader_destroy(shader);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   struct tu_bo *bin_bo = NULL;
   if (out_bin_bo && stage->stage == VK_SHADER_STAGE_VERTEX_BIT &&
       v->binning && v->binning->bin) {
      bin_bo = tu5_upload_shader(dev, v->binning, "tu5_vs_bin");
   }

   *out_shader = shader;
   *out_variant = v;
   *out_bo = bo;
   if (out_bin_bo)
      *out_bin_bo = bin_bo;
   if (cacheable && mod && stage->pName) {
      pthread_mutex_lock(&g_tu5_sh_cache_lock);
      if (g_tu5_sh_cache_cnt < TU5_SHADER_CACHE_MAX) {
         struct tu5_sh_cache_entry *e = &g_tu5_sh_cache[g_tu5_sh_cache_cnt++];
         e->dev = dev;
         e->stage = stage->stage;
         memcpy(e->hash, mod->hash, sizeof(e->hash));
         snprintf(e->name, sizeof(e->name), "%s", stage->pName);
         e->shader = shader;
         e->variant = v;
         e->bo = bo;
         e->bin_bo = bin_bo;
         *out_cached = true;
      }
      pthread_mutex_unlock(&g_tu5_sh_cache_lock);
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu5_CreateGraphicsPipelines(VkDevice device,
                            VkPipelineCache pipelineCache,
                            uint32_t createInfoCount,
                            const VkGraphicsPipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(tu_device, dev, device);

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkGraphicsPipelineCreateInfo *ci = &pCreateInfos[i];
      const VkPipelineShaderStageCreateInfo *vs_stage = NULL, *fs_stage = NULL;
      for (uint32_t s = 0; s < ci->stageCount; s++) {
         if (ci->pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT)
            vs_stage = &ci->pStages[s];
         else if (ci->pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            fs_stage = &ci->pStages[s];
      }
      if (!vs_stage || !fs_stage)
         return VK_ERROR_INITIALIZATION_FAILED;

      struct tu5_gfx_pipeline *gp =
         (struct tu5_gfx_pipeline *)calloc(1, sizeof(*gp));
      if (!gp)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      vk_object_base_init(&dev->vk, &gp->base, VK_OBJECT_TYPE_PIPELINE);
      gp->is_graphics = true;
      gp->device = dev;

      VkResult res = tu5_compile_gfx_stage(dev, vs_stage, &gp->vs, &gp->vs_v,
                                           &gp->vs_bo, &gp->vs_bin_bo, &gp->vs_cached, "tu5_vs");
      if (res != VK_SUCCESS) {
         tu5_log("CreateGfxPipe VS FAIL res=%d", res);
         free(gp);
         return res;
      }
      res = tu5_compile_gfx_stage(dev, fs_stage, &gp->fs, &gp->fs_v,
                                  &gp->fs_bo, NULL, &gp->fs_cached, "tu5_fs");
      if (res != VK_SUCCESS) {
         tu5_log("CreateGfxPipe FS FAIL res=%d", res);
         if (!gp->vs_cached) {
            if (gp->vs_bin_bo)
               tu_bo_finish(dev, gp->vs_bin_bo);
            tu_bo_finish(dev, gp->vs_bo);
            ir3_shader_destroy(gp->vs);
         }
         free(gp);
         return res;
      }

      if (ci->pViewportState && ci->pViewportState->pViewports)
         gp->viewport = ci->pViewportState->pViewports[0];
      if (ci->pViewportState && ci->pViewportState->pScissors)
         gp->scissor = ci->pViewportState->pScissors[0];
      if (ci->pDynamicState && ci->pDynamicState->pDynamicStates) {
         for (uint32_t d = 0; d < ci->pDynamicState->dynamicStateCount; d++) {
            if (ci->pDynamicState->pDynamicStates[d] == VK_DYNAMIC_STATE_VIEWPORT)
               gp->dyn_viewport = true;
            else if (ci->pDynamicState->pDynamicStates[d] == VK_DYNAMIC_STATE_SCISSOR)
               gp->dyn_scissor = true;
         }
      }
      gp->topology = ci->pInputAssemblyState
         ? ci->pInputAssemblyState->topology
         : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      gp->gras_su_cntl = 0;
      if (ci->pRasterizationState) {
         if (ci->pRasterizationState->cullMode & VK_CULL_MODE_FRONT_BIT)
            gp->gras_su_cntl |= 0x1u; /* CULL_FRONT */
         if (ci->pRasterizationState->cullMode & VK_CULL_MODE_BACK_BIT)
            gp->gras_su_cntl |= 0x2u; /* CULL_BACK */
         if (ci->pRasterizationState->frontFace == VK_FRONT_FACE_CLOCKWISE)
            gp->gras_su_cntl |= 0x4u; /* FRONT_CW */
      }
      gp->color_write_mask = 0xf;
      for (uint32_t m = 0; m < TU5_MAX_MRTS; m++)
         gp->mrt_write_mask[m] = 0xf;
      if (ci->pColorBlendState && ci->pColorBlendState->pAttachments) {
         uint32_t bc = MIN2(ci->pColorBlendState->attachmentCount, TU5_MAX_MRTS);
         for (uint32_t m = 0; m < bc; m++) {
            gp->mrt_blend_att[m] = ci->pColorBlendState->pAttachments[m];
            gp->mrt_blend_enable[m] = gp->mrt_blend_att[m].blendEnable != VK_FALSE;
            gp->mrt_write_mask[m] = gp->mrt_blend_att[m].colorWriteMask & 0xfu;
         }
         if (bc > 0) {
            gp->blend_att = gp->mrt_blend_att[0];
            gp->blend_enable = gp->mrt_blend_enable[0];
            gp->color_write_mask = gp->mrt_write_mask[0];
         }
         memcpy(gp->blend_constants, ci->pColorBlendState->blendConstants, sizeof(gp->blend_constants));
      }
      if (ci->pDepthStencilState) {
         gp->depth_test_enable = ci->pDepthStencilState->depthTestEnable != VK_FALSE;
         gp->depth_write_enable = ci->pDepthStencilState->depthWriteEnable != VK_FALSE;
         gp->depth_compare_op = ci->pDepthStencilState->depthCompareOp;
         gp->stencil_test_enable = ci->pDepthStencilState->stencilTestEnable != VK_FALSE;
         gp->stencil_front = ci->pDepthStencilState->front;
         gp->stencil_back = ci->pDepthStencilState->back;
      }
      if (ci->pVertexInputState) {
         gp->vb_binding_count = MIN2(ci->pVertexInputState->vertexBindingDescriptionCount,
                                     TU5_MAX_VTX_BUFS);
         for (uint32_t b = 0; b < gp->vb_binding_count; b++)
            gp->vb_bindings[b] = ci->pVertexInputState->pVertexBindingDescriptions[b];
         gp->vtx_attr_count = MIN2(ci->pVertexInputState->vertexAttributeDescriptionCount,
                                   TU5_MAX_VTX_ATTRS);
         for (uint32_t a = 0; a < gp->vtx_attr_count; a++)
            gp->vtx_attrs[a] = ci->pVertexInputState->pVertexAttributeDescriptions[a];
      }

      /* Precompute VS/FS reflection and VPC linkage once at pipeline creation */
      {
         const struct ir3_shader_variant *vs = gp->vs_v;
         const struct ir3_shader_variant *fs = gp->fs_v;
         uint32_t vtx_regid = ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
         if (!VALIDREG(vtx_regid))
            vtx_regid = ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
         gp->vtx_regid = vtx_regid;
         gp->inst_regid = ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);

         uint32_t vs_instrlen = tu5_instrlen_blocks(vs);
         uint32_t fs_instrlen = tu5_instrlen_blocks(fs);
         if (vs_instrlen + fs_instrlen > 64) {
            vs_instrlen = 0;
            fs_instrlen = 0;
         }
         gp->vs_instrlen = vs_instrlen;
         gp->fs_instrlen = fs_instrlen;
         gp->vs_constlen = ALIGN(vs->constlen, 4) / 4;
         gp->fs_constlen = ALIGN(fs->constlen, 4) / 4;
         gp->fs_instroff = fs_instrlen ? (64 - fs_instrlen) : 0;
         gp->fs_constoff = gp->vs_constlen;
         gp->fssz = fs->info.double_threadsize ? FOUR_QUADS : TWO_QUADS;
         gp->vs_branchstack = MAX2(ir3_shader_branchstack_hw(vs), 4u);
         gp->fs_branchstack = MAX2(ir3_shader_branchstack_hw(fs), 4u);

         uint32_t pos_regid = ir3_find_output_regid(vs, VARYING_SLOT_POS);
         uint32_t mrt_cnt = 0;
         for (uint32_t m = 0; m < TU5_MAX_MRTS; m++) {
            uint32_t rid = ir3_find_output_regid(fs, (gl_frag_result)(FRAG_RESULT_DATA0 + m));
            if (m == 0 && !VALIDREG(rid))
               rid = ir3_find_output_regid(fs, FRAG_RESULT_COLOR);
            gp->color_regid[m] = rid;
            if (VALIDREG(rid))
               mrt_cnt = m + 1u;
         }
         gp->mrt_count = mrt_cnt ? mrt_cnt : 1u;
         gp->color0_regid = gp->color_regid[0];

         uint32_t ij_persp = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
         uint32_t ij_linear = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
         uint32_t ij_persp_c = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
         uint32_t ij_linear_c = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
         uint32_t ij_persp_s = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
         uint32_t ij_linear_s = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
         uint32_t ij_rhw = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTER_RHW);
         uint32_t face_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
         uint32_t coord_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
         uint32_t zwcoord_regid = VALIDREG(coord_regid) ? (coord_regid + 2) : 0xfcu;
         uint32_t samp_id_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
         uint32_t samp_mask_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);

         gp->ctrl2 = ((face_regid & 0xff) << 0) |
                     ((samp_id_regid & 0xff) << 8) |
                     ((samp_mask_regid & 0xff) << 16) |
                     ((ij_rhw & 0xff) << 24);
         gp->ctrl3 = ((ij_persp & 0xff) << 0) |
                     ((ij_linear & 0xff) << 8) |
                     ((ij_persp_c & 0xff) << 16) |
                     ((ij_linear_c & 0xff) << 24);
         gp->ctrl4 = ((ij_persp_s & 0xff) << 0) |
                     ((ij_linear_s & 0xff) << 8) |
                     ((coord_regid & 0xff) << 16) |
                     ((zwcoord_regid & 0xff) << 24);

         uint32_t ij_mask = (VALIDREG(ij_persp) ? (1u << 0) : 0u) |
                            (VALIDREG(ij_persp_c) ? (1u << 1) : 0u) |
                            (VALIDREG(ij_persp_s) ? (1u << 2) : 0u) |
                            (VALIDREG(ij_linear) ? (1u << 3) : 0u) |
                            (VALIDREG(ij_linear_c) ? (1u << 4) : 0u) |
                            (VALIDREG(ij_linear_s) ? (1u << 5) : 0u);
         if (fs->fragcoord_compmask != 0)
            ij_mask |= ((fs->fragcoord_compmask & 0xfu) << 6) | (1u << 3);
         if (fs->frag_face)
            ij_mask |= (1u << 3);
         gp->ij_mask = ij_mask;
         gp->rb_rc1 = (VALIDREG(samp_mask_regid) ? (1u << 0) : 0u) |
                      (fs->frag_face ? (1u << 1) : 0u) |
                      (VALIDREG(samp_id_regid) ? (1u << 2) : 0u);

         memset(&gp->linkage, 0, sizeof(gp->linkage));
         ir3_link_shaders(&gp->linkage, vs, fs, true);
         if (VALIDREG(pos_regid))
            ir3_link_add(&gp->linkage, VARYING_SLOT_POS, pos_regid, 0xf, gp->linkage.max_loc);
         gp->stride_in_vpc = gp->linkage.max_loc ? gp->linkage.max_loc : 4;

         memset(gp->vinterp, 0, sizeof(gp->vinterp));
         for (int j = -1; (j = ir3_next_varying(fs, j)) < (int)fs->inputs_count;) {
            if (fs->inputs[j].flat) {
               uint32_t loc = fs->inputs[j].inloc;
               unsigned compmask = fs->inputs[j].compmask;
               for (int c = 0; c < 4; c++) {
                  if (compmask & (1u << c)) {
                     if (loc / 16 < 8)
                        gp->vinterp[loc / 16] |= 1u << ((loc % 16) * 2);
                     loc++;
                  }
               }
            }
         }
         gp->link_valid = true;
      }

      pPipelines[i] = (VkPipeline)(uintptr_t)gp;
   }
   return VK_SUCCESS;
}

static inline uint64_t
tu5_find_ubo_iova(const struct tu5_cmd_state *st, uint32_t slot, bool *found)
{
   for (uint32_t i = 0; i < 4; i++) {
      if (st->bound_gfx_ds[i] && slot < TU5_MAX_SSBOS && st->bound_gfx_ds[i]->ubos[slot].valid) {
         if (found) *found = true;
         return st->bound_gfx_ds[i]->ubos[slot].iova + st->bound_gfx_ubo_dyn_off[i][slot];
      }
   }
   if (found) *found = false;
   return 0;
}

static inline const struct tu5_tex_binding *
tu5_find_tex(const struct tu5_cmd_state *st, uint32_t slot)
{
   /* Prefer set 1+ (SkiaVK textures) then set 0 */
   for (int i = 3; i >= 0; i--) {
      if (st->bound_gfx_ds[i] && slot < TU5_MAX_SSBOS && st->bound_gfx_ds[i]->tex[slot].valid)
         return &st->bound_gfx_ds[i]->tex[slot];
   }
   return NULL;
}

static void
tu5_emit_gfx_imms(struct tu_cs *cs, const struct ir3_shader_variant *v,
                  const struct tu5_cmd_state *st,
                  enum a4xx_state_block sb, uint32_t first_vertex)
{
   if (v->constlen == 0 && v->imm_state.count == 0)
      return;

   if (sb == SB4_VS_SHADER) {
      /* Upload VS driver params (c0 fallback AND IR3_CONST_ALLOC_DRIVER_PARAMS, e.g. c12.y = firstVertex) */
      tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + 4);
      tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(0) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                     CP_LOAD_STATE4_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
      tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, first_vertex);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);

      if (v->const_state &&
          v->const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4 > 0) {
         uint32_t dp_off =
            v->const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
         uint32_t dp_vec4 =
            v->const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4;
         tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + dp_vec4 * 4);
         tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(dp_off) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                        CP_LOAD_STATE4_0_NUM_UNIT(dp_vec4));
         tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                        CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
         tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
         for (uint32_t k = 0; k < dp_vec4 * 4; k++)
            tu_cs_emit(cs, (k == 1) ? first_vertex : 0);
      }
   }

   /* Upload push constants at c1..c16 if shader uses push constants */
   if (v->const_state && v->const_state->push_consts_type != IR3_PUSH_CONSTS_NONE &&
       v->constlen >= 2) {
      uint32_t pc_vec4 = MIN2(16u, v->constlen - 1);
      const uint32_t *pc_words = (const uint32_t *)st->push_consts;
      tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + pc_vec4 * 4);
      tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(1) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                     CP_LOAD_STATE4_0_NUM_UNIT(pc_vec4));
      tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
      tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t k = 0; k < pc_vec4 * 4; k++)
         tu_cs_emit(cs, (k < 64) ? pc_words[k] : 0);
   }

   /* Upload pushed UBO ranges (ir3 promotes small/constant UBO loads to c[N]) */
   if (v->const_state && v->const_state->ubo_state.num_enabled > 0) {
      const struct ir3_ubo_analysis_state *us = &v->const_state->ubo_state;
      for (uint32_t i = 0; i < us->num_enabled; i++) {
         const struct ir3_ubo_range *r = &us->range[i];
         bool found = false;
         uint64_t ubo_iova = tu5_find_ubo_iova(st, r->ubo.block, &found);
         if (!found || !ubo_iova)
            continue;
         uint32_t size = r->end - r->start;
         if (size == 0)
            continue;
         uint32_t dst_vec4 = r->offset / 16;
         uint32_t nvec4 = (size + 15) / 16;
         uint64_t src_iova = ubo_iova + r->start;
         if (src_iova >= 0x100000000ULL) {
            tu5_log("BAD_UBO_IND sb=%d blk=%u iova=0x%llx", (int)sb, r->ubo.block, (unsigned long long)src_iova);
            continue;
         }
         tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3);
         tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(dst_vec4) |
                        CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                        CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                        CP_LOAD_STATE4_0_NUM_UNIT(nvec4));
         tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR((uint32_t)(src_iova & 0xfffffff0u)) |
                        CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
         tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI((uint32_t)(src_iova >> 32)));
      }
   }

   /* Upload 64-bit UBO base pointers if shader uses UBOs */
   if (v->const_state &&
       v->const_state->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].size_vec4 > 0) {
      uint32_t ubo_off = v->const_state->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].offset_vec4;
      uint32_t ubo_vec4 = v->const_state->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].size_vec4;
      uint32_t ubo_dwords = ubo_vec4 * 4;
      tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + ubo_dwords);
      tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(ubo_off) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                     CP_LOAD_STATE4_0_NUM_UNIT(ubo_vec4));
      tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
      tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t u = 0; u < ubo_vec4 * 2; u++) {
         uint64_t iova = tu5_find_ubo_iova(st, u, NULL);
         if (iova >= 0x100000000ULL) {
            tu5_log("BAD_UBO_PTR sb=%d u=%u iova=0x%llx", (int)sb, u, (unsigned long long)iova);
            iova = 0;
         }
         tu_cs_emit(cs, (uint32_t)(iova & 0xffffffffu));
         tu_cs_emit(cs, (uint32_t)(iova >> 32));
      }
   }

   if (v->imm_state.count == 0 || !v->imm_state.values)
      return;
   uint32_t dst_off = v->const_state ? v->const_state->allocs.max_const_offset_vec4 : 0;
   uint32_t nvec4 = (v->imm_state.count + 3) / 4;
   uint32_t ndwords = nvec4 * 4;
   tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + ndwords);
   tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(dst_off) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                  CP_LOAD_STATE4_0_NUM_UNIT(nvec4));
   tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                  CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t k = 0; k < ndwords; k++)
      tu_cs_emit(cs, (k < v->imm_state.count) ? v->imm_state.values[k] : 0);
}

static void
tu5_emit_gfx_shader_obj(struct tu_cs *cs, uint32_t reg, uint64_t iova)
{
   tu_cs_emit_pkt4(cs, reg, 6);
   tu_cs_emit_qw(cs, iova);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
}

static void
tu5_emit_gfx_shader_load(struct tu_cs *cs, enum a4xx_state_block sb,
                         uint64_t iova, uint32_t instrlen)
{
   if (instrlen == 0 || !iova)
      return;
   tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3);
   tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(0) |
                  CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
                  CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
                  CP_LOAD_STATE4_0_NUM_UNIT(instrlen));
   tu_cs_emit(cs, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER) |
                  (uint32_t)(iova & 0xfffffffcULL));
   tu_cs_emit(cs, (uint32_t)(iova >> 32));
}

static inline uint32_t
tu5_pack_unorm8(float f)
{
   if (f <= 0.0f) return 0;
   if (f >= 1.0f) return 255;
   return (uint32_t)(f * 255.0f + 0.5f);
}

static bool
tu5_gpu_clear_u32(struct tu_cmd_buffer *cmd, uint64_t dst_iova,
                  uint32_t dwords, uint32_t value)
{
   if (!dst_iova || dwords < 1024 || (dwords & 3u) != 0 || (dst_iova & 15u) != 0)
      return false;

   struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
   pthread_mutex_lock(&dr->lock);
   if (!dr->clr_pipe || !dr->clr_param) {
      struct vk_shader_module *mod = (struct vk_shader_module *)
         calloc(1, sizeof(*mod) + sizeof(tu5_clear_cs_spv));
      if (!mod) {
         pthread_mutex_unlock(&dr->lock);
         return false;
      }
      vk_object_base_init(&cmd->device->vk, &mod->base, VK_OBJECT_TYPE_SHADER_MODULE);
      mod->size = sizeof(tu5_clear_cs_spv);
      memcpy(mod->data, tu5_clear_cs_spv, sizeof(tu5_clear_cs_spv));

      VkPipelineShaderStageCreateInfo stg = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = vk_shader_module_to_handle(mod),
         .pName = "main",
      };
      VkComputePipelineCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = stg,
      };
      VkPipeline pipe_h = VK_NULL_HANDLE;
      VkResult res = tu5_CreateComputePipelines(tu_device_to_handle(cmd->device),
                                                VK_NULL_HANDLE, 1, &cpci, NULL, &pipe_h);
      vk_object_base_finish(&mod->base);
      free(mod);
      if (res == VK_SUCCESS && pipe_h) {
         dr->clr_pipe = (struct tu5_compute_pipeline *)(uintptr_t)pipe_h;
         if (tu_bo_init_new(cmd->device, NULL, &dr->clr_param, 4096,
                            TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_clrparam") != VK_SUCCESS) {
            dr->clr_param = NULL;
         }
      }
   }
   struct tu5_compute_pipeline *pipe = dr->clr_pipe;
   struct tu_bo *param_bo = dr->clr_param;
   uint32_t slot = dr->clr_slot++ & 127u;
   pthread_mutex_unlock(&dr->lock);

   if (!pipe || !param_bo)
      return false;

   uint64_t param_iova = param_bo->iova + (uint64_t)slot * 16u;
   uint64_t ts_iova = param_bo->iova + 4080u;
   uint32_t count_vec4 = dwords / 4u;
   uint32_t groups_x = (count_vec4 + 63u) / 64u;

   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve_space(cs, 512);
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 4);
   tu_cs_emit_qw(cs, param_iova);
   tu_cs_emit(cs, value);
   tu_cs_emit(cs, count_vec4);
   tu_cs_emit_wfi(cs);

   tu5_emit_cs_program(cs, pipe);
   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_CS_TEX_COUNT, 1);
   tu_cs_emit(cs, 0);

   struct tu5_desc_set ds = {};
   ds.ssbos[0].iova = dst_iova;
   ds.ssbos[0].size = dwords * 4u;
   ds.ssbos[0].valid = true;
   ds.ssbos[1].iova = param_iova;
   ds.ssbos[1].size = 8u;
   ds.ssbos[1].valid = true;
   tu5_emit_ssbos(cs, &ds);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_NDRANGE_0, 7);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(3) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(63) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(0) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(0));
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(groups_x * 64u));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(1));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(1));
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_KERNEL_GROUP_X, 3);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);

   tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(groups_x));
   tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(1));
   tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(1));

   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
   tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH_TS));
   tu_cs_emit_qw(cs, ts_iova);
   tu_cs_emit(cs, 0x00000001u);
   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0x00000012);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONFIG, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_CONFIG, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_wfi(cs);
   tu5_get_cmd_state(cmd, false)->last_emitted_gfx = NULL;
   return true;
}

static void
tu5_emit_msaa(struct tu_cs *cs, uint32_t nr_samples)
{
   enum a3xx_msaa_samples s = (nr_samples >= 4u) ? MSAA_FOUR :
                              (nr_samples >= 2u) ? MSAA_TWO : MSAA_ONE;
   uint32_t dest = (uint32_t)s | ((s == MSAA_ONE) ? (1u << 2) : 0u);
   tu_cs_emit_pkt4(cs, 0x0000e704 /* TPL1_TP_RAS_MSAA_CNTL */, 2);
   tu_cs_emit(cs, (uint32_t)s);
   tu_cs_emit(cs, dest);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_RAS_MSAA_CNTL, 2);
   tu_cs_emit(cs, (uint32_t)s);
   tu_cs_emit(cs, dest);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_RAS_MSAA_CNTL, 2);
   tu_cs_emit(cs, (uint32_t)s);
   tu_cs_emit(cs, dest);
}

static bool
tu5_rp_can_gmem(const struct tu5_cmd_state *st)
{
   if (!st->bound_fb || !st->bound_fb->color || st->bound_fb->depth ||
       st->bound_fb->color_count > 1)
      return false;
   const struct tu5_image *img = st->bound_fb->color;
   uint32_t samples = MAX2(1u, st->bound_fb->samples);
   if (img->bpp != 4 || (img->pitch & 63u) != 0)
      return false;
   if (samples > 1u && st->bound_rp && st->bound_rp->load_op == VK_ATTACHMENT_LOAD_OP_LOAD)
      return false;
   if (img->format != VK_FORMAT_R8G8B8A8_UNORM &&
       img->format != VK_FORMAT_R8G8B8A8_SRGB &&
       img->format != VK_FORMAT_B8G8R8A8_UNORM &&
       img->format != VK_FORMAT_B8G8R8A8_SRGB)
      return false;
   if (img->width < 128 || img->height < 128)
      return false;
   if (st->bound_rp && st->bound_rp->load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
       img->width >= 1024 && img->height >= 1024)
      return false;
   return true;
}

static void
tu5_calc_gmem_bins(uint32_t w, uint32_t h, uint32_t bpp,
                   uint32_t *out_bw, uint32_t *out_bh)
{
   const uint32_t gmem_bytes = 1024u * 1024u; /* Adreno 530 on-chip GMEM */
   /* A530/A540 require tile_align_w = 64, tile_align_h = 32 (freedreno_devices.py) */
   uint32_t max_w = MIN2(ALIGN(w, 64u), 1024u);
   uint32_t best_bw = 64u, best_bh = 32u;
   uint32_t best_nbins = UINT32_MAX;

   for (uint32_t bw = 128u; bw <= max_w; bw += 64u) {
      uint32_t bh = ((gmem_bytes / (bw * bpp)) & ~31u);
      if (bh < 32u)
         continue;
      if (bh > ALIGN(h, 32u))
         bh = ALIGN(h, 32u);
      if (bh > 1024u)
         bh = 1024u;
      uint32_t nbx = (w + bw - 1u) / bw;
      uint32_t nby = (h + bh - 1u) / bh;
      uint32_t nbins = nbx * nby;
      if (nbins < best_nbins || (nbins == best_nbins && bw > best_bw)) {
         best_nbins = nbins;
         best_bw = bw;
         best_bh = bh;
      }
   }
   *out_bw = best_bw;
   *out_bh = best_bh;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBeginRenderPass(VkCommandBuffer commandBuffer,
                       const VkRenderPassBeginInfo *pRenderPassBegin,
                       VkSubpassContents contents)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   st->last_emitted_gfx = NULL;
   st->last_emitted_bin_gfx = NULL;
   st->gmem_active = false;
   st->gmem_binning = false;
   st->gmem_has_clear = false;
   st->gmem_force_load = false;
   st->gmem_clear_rgba = 0;
   st->gmem_draw_count = 0;
   st->bound_rp = (struct tu5_render_pass *)(uintptr_t)pRenderPassBegin->renderPass;
   st->bound_fb = (struct tu5_framebuffer *)(uintptr_t)pRenderPassBegin->framebuffer;
   if (!st->bound_fb || !st->bound_fb->color || !st->bound_fb->color->iova)
      return;

   struct tu5_image *img = st->bound_fb->color;
   struct tu_cs *cs = &cmd->cs;

   /* Enable A530 GMEM (tiled) path for eligible single-color passes (1x/2x/4x MSAA) */
   if (tu5_rp_can_gmem(st)) {
      uint32_t nr_samples = MAX2(1u, st->bound_fb->samples);
      tu5_calc_gmem_bins(img->width, img->height, img->bpp * nr_samples,
                         &st->gmem_bin_w, &st->gmem_bin_h);
      uint32_t nbx = (img->width + st->gmem_bin_w - 1u) / st->gmem_bin_w;
      uint32_t nby = (img->height + st->gmem_bin_h - 1u) / st->gmem_bin_h;
      uint32_t nbins = nbx * nby;
      /* Runtime toggle for A530 HW binning (default off: setprop debug.tu5.binning 1) */
      static int (*pfn_prop_get)(const char *, char *) = NULL;
      static bool prop_looked = false;
      if (!prop_looked) {
         prop_looked = true;
         pfn_prop_get = (int (*)(const char *, char *))
            dlsym(RTLD_DEFAULT, "__system_property_get");
      }
      bool want_binning = false;
      if (pfn_prop_get) {
         char bval[92];
         bval[0] = '\0';
         if (pfn_prop_get("debug.tu5.binning", bval) > 0 && bval[0] == '1')
            want_binning = true;
      }
      st->gmem_binning = (want_binning && nbins > 1u && nbins <= 16u);
      if (st->bound_rp && st->bound_rp->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          pRenderPassBegin->clearValueCount > 0 && pRenderPassBegin->pClearValues) {
         const float *c = pRenderPassBegin->pClearValues[0].color.float32;
         bool is_bgra = (img->format == VK_FORMAT_B8G8R8A8_UNORM ||
                         img->format == VK_FORMAT_B8G8R8A8_SRGB);
         uint32_t c0 = tu5_pack_unorm8(is_bgra ? c[2] : c[0]);
         uint32_t c1 = tu5_pack_unorm8(c[1]);
         uint32_t c2 = tu5_pack_unorm8(is_bgra ? c[0] : c[2]);
         uint32_t c3 = tu5_pack_unorm8(c[3]);
         st->gmem_clear_rgba = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
         st->gmem_has_clear = true;
      }
      tu_cs_end(&cmd->draw_cs);
      st->gmem_draw_start_entry = cmd->draw_cs.entry_count;
      if (st->gmem_binning) {
         tu_cs_end(&cmd->draw_epilogue_cs);
         st->gmem_bin_start_entry = cmd->draw_epilogue_cs.entry_count;
      }
      st->gmem_draw_count = 0;
      st->gmem_active = true;
      return;
   }

   /* Optional LOAD_OP_CLEAR directly into linear color buffer(s) */
   if (st->bound_rp && pRenderPassBegin->clearValueCount > 0 && pRenderPassBegin->pClearValues) {
      uint32_t cc = MAX2(1u, st->bound_fb->color_count);
      for (uint32_t m = 0; m < cc; m++) {
         struct tu5_image *cimg = st->bound_fb->colors[m] ? st->bound_fb->colors[m] : (m == 0 ? img : NULL);
         if (!cimg || !cimg->iova)
            continue;
         uint32_t att_idx = (st->bound_rp->color_count > m) ? st->bound_rp->color_att_idx[m] : m;
         VkAttachmentLoadOp lop = (st->bound_rp->color_count > m) ? st->bound_rp->color_load_op[m] : st->bound_rp->load_op;
         if (lop != VK_ATTACHMENT_LOAD_OP_CLEAR || att_idx >= pRenderPassBegin->clearValueCount)
            continue;
         const float *c = pRenderPassBegin->pClearValues[att_idx].color.float32;
         bool is_bgra = (cimg->format == VK_FORMAT_B8G8R8A8_UNORM ||
                         cimg->format == VK_FORMAT_B8G8R8A8_SRGB);
         uint32_t rgba = tu5_pack_unorm8(is_bgra ? c[2] : c[0]) |
                         (tu5_pack_unorm8(c[1]) << 8) |
                         (tu5_pack_unorm8(is_bgra ? c[0] : c[2]) << 16) |
                         (tu5_pack_unorm8(c[3]) << 24);
         uint64_t iova = cimg->iova;
         uint32_t remaining = (cimg->pitch * cimg->height) / 4;
         if (!tu5_gpu_clear_u32(cmd, iova, remaining, rgba)) {
            while (remaining > 0) {
               uint32_t chunk = (remaining > 4096) ? 4096 : remaining;
               tu_cs_reserve_space(cs, chunk + 3);
               tu_cs_emit_pkt7(cs, CP_MEM_WRITE, chunk + 2);
               tu_cs_emit_qw(cs, iova);
               for (uint32_t i = 0; i < chunk; i++)
                  tu_cs_emit(cs, rgba);
               iova += (uint64_t)chunk * 4;
               remaining -= chunk;
            }
            tu_cs_emit_wfi(cs);
         }
      }
   }

   /* Optional depth/stencil clear */
   if (st->bound_rp && st->bound_rp->has_depth && st->bound_fb->depth &&
       st->bound_rp->depth_att_idx < pRenderPassBegin->clearValueCount &&
       pRenderPassBegin->pClearValues) {
      struct tu5_image *dimg = st->bound_fb->depth;
      bool is_s8 = (dimg->format == VK_FORMAT_S8_UINT);
      bool is_d24s8 = (dimg->format == VK_FORMAT_D24_UNORM_S8_UINT ||
                       dimg->format == VK_FORMAT_X8_D24_UNORM_PACK32);
      uint32_t drem = (dimg->pitch * dimg->height) / 4;
      if (is_s8 && st->bound_rp->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         uint8_t sref = (uint8_t)(pRenderPassBegin->pClearValues[st->bound_rp->depth_att_idx].depthStencil.stencil & 0xffu);
         uint32_t sval = (uint32_t)sref * 0x01010101u;
         if (!tu5_gpu_clear_u32(cmd, dimg->iova, drem, sval)) {
            uint64_t diova = dimg->iova;
            while (drem > 0) {
               uint32_t chunk = (drem > 64) ? 64 : drem;
               tu_cs_reserve_space(cs, chunk + 3);
               tu_cs_emit_pkt7(cs, CP_MEM_WRITE, chunk + 2);
               tu_cs_emit_qw(cs, diova);
               for (uint32_t i = 0; i < chunk; i++)
                  tu_cs_emit(cs, sval);
               diova += (uint64_t)chunk * 4;
               drem -= chunk;
            }
            tu_cs_emit_wfi(cs);
         }
      } else if (!is_s8 && (st->bound_rp->depth_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
                            st->bound_rp->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)) {
         uint32_t dval = is_d24s8
            ? (((uint32_t)(CLAMP(pRenderPassBegin->pClearValues[st->bound_rp->depth_att_idx].depthStencil.depth, 0.0f, 1.0f) * 16777215.0f + 0.5f) << 8) |
               (pRenderPassBegin->pClearValues[st->bound_rp->depth_att_idx].depthStencil.stencil & 0xffu))
            : fui(pRenderPassBegin->pClearValues[st->bound_rp->depth_att_idx].depthStencil.depth);
         if (!tu5_gpu_clear_u32(cmd, dimg->iova, drem, dval)) {
            uint64_t diova = dimg->iova;
            while (drem > 0) {
               uint32_t chunk = (drem > 64) ? 64 : drem;
               tu_cs_reserve_space(cs, chunk + 3);
               tu_cs_emit_pkt7(cs, CP_MEM_WRITE, chunk + 2);
               tu_cs_emit_qw(cs, diova);
               for (uint32_t i = 0; i < chunk; i++)
                  tu_cs_emit(cs, dval);
               diova += (uint64_t)chunk * 4;
               drem -= chunk;
            }
            tu_cs_emit_wfi(cs);
         }
         /* Initialize LRZ fast-clear header (0) and LRZ buffer (packed Z16_UNORM) */
         if (dimg->lrz_bo && st->bound_rp->depth_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            uint16_t z16 = (uint16_t)(CLAMP(pRenderPassBegin->pClearValues[st->bound_rp->depth_att_idx].depthStencil.depth, 0.0f, 1.0f) * 65535.0f + 0.5f);
            uint32_t lrz_fill = (uint32_t)z16 | ((uint32_t)z16 << 16);
            uint32_t lrz_data_dw = (uint32_t)((dimg->lrz_bo->size - 0x1000u) / 4u);
            tu5_gpu_clear_u32(cmd, dimg->lrz_bo->iova, 0x1000u / 4u, 0u);
            tu5_gpu_clear_u32(cmd, dimg->lrz_bo->iova + 0x1000u, lrz_data_dw, lrz_fill);
            dimg->lrz_valid = true;
            dimg->lrz_dir = 0;
         }
      }
   }

   tu_cs_reserve_space(cs, 160);

   /* fd5_emit_sysmem_prep (BYPASS mode directly to linear RGBA8) */
   tu_cs_emit_pkt7(cs, CP_SET_RENDER_MODE, 5);
   tu_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(BYPASS));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0x00000012);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_UPDATE_CNTL, 1);
   tu_cs_emit(cs, 0xfffff);
   tu_cs_emit_pkt4(cs, REG_A5XX_PC_RESTART_INDEX, 1);
   tu_cs_emit(cs, 0xffffffff);
   tu_cs_emit_pkt4(cs, REG_A5XX_PC_RASTER_CNTL, 1);
   tu_cs_emit(cs, 0x00000012);
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_VS_CONFIG_MAX_CONST, 2);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x00000044);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DBG_ECO_CNTL, 1);
   tu_cs_emit(cs, 0x00100000);
   tu_cs_emit_pkt4(cs, REG_A5XX_VFD_MODE_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_PC_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x0000001f);
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x0000001e);
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_DBG_ECO_CNTL, 1);
   tu_cs_emit(cs, 0x40000800);
   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x00000544);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, 2);
   tu_cs_emit(cs, 0x00000080);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, 0x00000e60 /* VPC_DBG_ECO_CNTL */, 1);
   tu_cs_emit(cs, 0x00000400);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_MODE_CNTL, 1);
   tu_cs_emit(cs, 1);
   tu_cs_emit_pkt4(cs, REG_A5XX_VPC_MODE_CNTL, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                  CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                  CP_SET_DRAW_STATE__0_GROUP_ID(0));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, 0x0000e099 /* GRAS_SU_CONSERVATIVE_RAS_CNTL */, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_BIN_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, 0x0000e292 /* UNKNOWN_E292 */, 2);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, 0x0000e2a0 /* VPC_FS_PRIMITIVEID_CNTL */, 1);
   tu_cs_emit(cs, 0x000000ff);

   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
   tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT((enum vgt_event_type)A5XX_PC_CCU_INVALIDATE_COLOR));
   if (st->bound_fb->depth) {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT((enum vgt_event_type)A5XX_PC_CCU_INVALIDATE_DEPTH));
   }

   tu_cs_emit_pkt4(cs, REG_A5XX_PC_POWER_CNTL, 1);
   tu_cs_emit(cs, 3);
   tu_cs_emit_pkt4(cs, REG_A5XX_VFD_POWER_CNTL, 1);
   tu_cs_emit(cs, 3);

   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_CCU_CNTL, 1);
   tu_cs_emit(cs, 0x10000000); /* BYPASS */

   tu_cs_emit_pkt4(cs, REG_A5XX_RB_CNTL, 1);
   tu_cs_emit(cs, A5XX_RB_CNTL_BYPASS);

   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_CL_CNTL, 1);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_CL_GUARDBAND_CLIP_ADJ, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_ALPHA_CONTROL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_PLANE_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_CLEAR_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_SAMPLE_COUNT_CONTROL, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
   tu_cs_emit(cs, A5XX_XY(0, 0));
   tu_cs_emit(cs, A5XX_XY(st->bound_fb->width - 1, st->bound_fb->height - 1));

   tu_cs_emit_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   tu_cs_emit(cs, A5XX_XY(0, 0));
   tu_cs_emit(cs, A5XX_XY(st->bound_fb->width - 1, st->bound_fb->height - 1));

   tu_cs_emit_pkt4(cs, REG_A5XX_RB_WINDOW_OFFSET, 1);
   tu_cs_emit(cs, A5XX_XY(0, 0));

   tu_cs_emit_pkt4(cs, REG_A5XX_VPC_SO_OVERRIDE, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, 1);

   /* Depth/stencil buffer (D32_SFLOAT, D24_UNORM_S8_UINT, or separate S8_UINT) */
   if (st->bound_fb->depth) {
      struct tu5_image *dimg = st->bound_fb->depth;
      if (dimg->format == VK_FORMAT_S8_UINT) {
         /* A530 gates RB_STENCIL_INFO_SEPARATE_STENCIL on a valid non-NONE
          * RB_DEPTH_BUFFER_INFO (matching fd5_gmem.c for Z32_FLOAT_S8X24_UINT).
          */
         uint32_t zpitch = dimg->pitch * 4u;
         uint32_t zsize = ALIGN(zpitch * dimg->height, 4096u);
         struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
         uint64_t ziova = dimg->iova;
         pthread_mutex_lock(&dr->lock);
         if (!dr->dz_bo || dr->dz_bo->size < zsize) {
            uint32_t alloc_sz = MAX2(zsize, 256u * 1024u);
            struct tu_bo *new_dz = NULL;
            if (tu_bo_init_new(cmd->device, NULL, &new_dz, alloc_sz,
                               TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_dummyz") == VK_SUCCESS)
               dr->dz_bo = new_dz;
         }
         if (dr->dz_bo && dr->dz_bo->size >= zsize)
            ziova = dr->dz_bo->iova;
         else
            zpitch = dimg->pitch;
         pthread_mutex_unlock(&dr->lock);

         tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
         tu_cs_emit(cs, A5XX_DEPTH5_32);
         tu_cs_emit_qw(cs, ziova);
         tu_cs_emit(cs, zpitch >> 6);
         tu_cs_emit(cs, (zpitch * dimg->height) >> 6);
         tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO, 1);
         tu_cs_emit(cs, A5XX_DEPTH5_32);
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_STENCIL_INFO, 5);
         tu_cs_emit(cs, 1u); /* SEPARATE_STENCIL */
         tu_cs_emit_qw(cs, dimg->iova);
         tu_cs_emit(cs, dimg->pitch >> 6);
         tu_cs_emit(cs, (dimg->pitch * dimg->height) >> 6);
      } else {
         uint32_t dfmt = (dimg->format == VK_FORMAT_D24_UNORM_S8_UINT ||
                          dimg->format == VK_FORMAT_X8_D24_UNORM_PACK32)
            ? 2u /* DEPTH5_24_8 */
            : (dimg->format == VK_FORMAT_D16_UNORM ? A5XX_DEPTH5_16 : A5XX_DEPTH5_32);
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
         tu_cs_emit(cs, dfmt);
         tu_cs_emit_qw(cs, dimg->iova);
         tu_cs_emit(cs, dimg->pitch >> 6);
         tu_cs_emit(cs, (dimg->pitch * dimg->height) >> 6);
         tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO, 1);
         tu_cs_emit(cs, dfmt);
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_STENCIL_INFO, 1);
         tu_cs_emit(cs, 0);
      }
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE_LO, 3);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      if (dimg->lrz_bo) {
         tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_BUFFER_BASE_LO, 3);
         tu_cs_emit_qw(cs, dimg->lrz_bo->iova + 0x1000u);
         tu_cs_emit(cs, dimg->lrz_pitch >> 5);
         tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_FAST_CLEAR_BASE_LO, 2);
         tu_cs_emit_qw(cs, dimg->lrz_bo->iova);
      } else {
         tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_BUFFER_BASE_LO, 3);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_FAST_CLEAR_BASE_LO, 2);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
      }
   } else {
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_STENCIL_INFO, 1);
      tu_cs_emit(cs, 0);
   }
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_STENCIL_CONTROL, 1);
   tu_cs_emit(cs, 0);

   /* MRT0..7: linear color formats; PITCH/ARRAY_PITCH are >> 6 */
   uint32_t fb_mrts = MAX2(1u, MIN2(st->bound_fb->color_count, TU5_MAX_MRTS));
   for (uint32_t m = 0; m < TU5_MAX_MRTS; m++) {
      struct tu5_image *cimg = (m < fb_mrts) ? (st->bound_fb->colors[m] ? st->bound_fb->colors[m] : (m == 0 ? img : NULL)) : NULL;
      if (cimg && cimg->iova) {
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_BUF_INFO(m), 5);
         tu_cs_emit(cs, tu5_vkfmt_to_rb_info(cimg->format));
         tu_cs_emit(cs, cimg->pitch >> 6);
         tu_cs_emit(cs, (cimg->pitch * cimg->height) >> 6);
         tu_cs_emit_qw(cs, cimg->iova);

         tu_cs_emit_pkt4(cs, REG_A5XX_SP_FS_MRT_REG(m), 1);
         tu_cs_emit(cs, tu5_vkfmt_to_sp_mrt(cimg->format));

         tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_FLAG_BUFFER(m), 4);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
      } else {
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_BUF_INFO(m), 1);
         tu_cs_emit(cs, A5XX_RB5_NONE);
         tu_cs_emit_pkt4(cs, REG_A5XX_SP_FS_MRT_REG(m), 1);
         tu_cs_emit(cs, A5XX_RB5_NONE);
      }
   }

   /* MSAA (TPL1 + RB + GRAS per fd5 emit_msaa) */
   tu5_emit_msaa(cs, MAX2(1u, st->bound_fb->samples));
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_RAS_MSAA_CNTL, 2);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0x4); /* MSAA_DISABLE */
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_BIN_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_VPC_FS_PRIMITIVEID_CNTL, 1);
   tu_cs_emit(cs, 0xff);
}

static uint32_t
tu5_blend_factor(VkBlendFactor f)
{
   switch (f) {
   case VK_BLEND_FACTOR_ZERO:                return 0;
   case VK_BLEND_FACTOR_ONE:                 return 1;
   case VK_BLEND_FACTOR_SRC_COLOR:           return 4;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return 5;
   case VK_BLEND_FACTOR_SRC_ALPHA:           return 6;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA:       return 7;
   case VK_BLEND_FACTOR_DST_COLOR:                 return 8;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:       return 9;
   case VK_BLEND_FACTOR_DST_ALPHA:                 return 10;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:       return 11;
   case VK_BLEND_FACTOR_CONSTANT_COLOR:            return 12;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR:  return 13;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA:            return 14;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA:  return 15;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:        return 16;
   case VK_BLEND_FACTOR_SRC1_COLOR:                return 20;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR:      return 21;
   case VK_BLEND_FACTOR_SRC1_ALPHA:                return 22;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA:      return 23;
   default:                                        return 1;
   }
}

static uint32_t
tu5_blend_op(VkBlendOp op)
{
   switch (op) {
   case VK_BLEND_OP_ADD:              return 0;
   case VK_BLEND_OP_SUBTRACT:         return 1;
   case VK_BLEND_OP_REVERSE_SUBTRACT: return 2;
   case VK_BLEND_OP_MIN:              return 3;
   case VK_BLEND_OP_MAX:              return 4;
   default:                           return 0;
   }
}

static uint32_t
tu5_stencil_op(VkStencilOp op)
{
   switch (op) {
   case VK_STENCIL_OP_KEEP:                return 0;
   case VK_STENCIL_OP_ZERO:                return 1;
   case VK_STENCIL_OP_REPLACE:             return 2;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP: return 3;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP: return 4;
   case VK_STENCIL_OP_INVERT:              return 5;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP:  return 6;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP:  return 7;
   default:                                return 0;
   }
}

static uint32_t
tu5_compare_func(VkCompareOp op)
{
   switch (op) {
   case VK_COMPARE_OP_NEVER:            return 0;
   case VK_COMPARE_OP_LESS:             return 1;
   case VK_COMPARE_OP_EQUAL:            return 2;
   case VK_COMPARE_OP_LESS_OR_EQUAL:    return 3;
   case VK_COMPARE_OP_GREATER:          return 4;
   case VK_COMPARE_OP_NOT_EQUAL:        return 5;
   case VK_COMPARE_OP_GREATER_OR_EQUAL: return 6;
   case VK_COMPARE_OP_ALWAYS:           return 7;
   default:                             return 7;
   }
}

static void
tu5_emit_draw_to_cs(VkCommandBuffer commandBuffer,
                    struct tu_cs *cs,
                    bool is_binning,
                    bool use_vis,
                    bool indexed,
                    uint32_t count,
                    uint32_t instanceCount,
                    uint32_t firstIndex,
                    uint32_t firstVertex,
                    uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   if (!st->bound_gfx || !st->bound_fb || !st->bound_fb->color || !st->bound_fb->color->iova)
      return;

   struct tu5_gfx_pipeline *gp = st->bound_gfx;
   bool use_bin_vs = (is_binning && gp->vs_v->binning && gp->vs_bin_bo && gp->vs_bin_bo->iova);
   const struct ir3_shader_variant *vs = use_bin_vs ? gp->vs_v->binning : gp->vs_v;
   const struct ir3_shader_variant *fs = gp->fs_v;
   struct tu5_gfx_pipeline **last_gfx = is_binning ? &st->last_emitted_bin_gfx : &st->last_emitted_gfx;
   bool pipe_dirty = (*last_gfx != gp);
   tu_cs_reserve_space(cs, pipe_dirty ? 640 : 512);

   /* Render / raster state moved right before CP_DRAW_INDX_OFFSET (matching fd5_draw.c:47) */
   uint32_t su_cntl = gp->gras_su_cntl;
   if (st->dyn_cull_mode_set) {
      su_cntl &= ~0x3u;
      if (st->dyn_cull_mode & VK_CULL_MODE_FRONT_BIT)
         su_cntl |= 0x1u;
      if (st->dyn_cull_mode & VK_CULL_MODE_BACK_BIT)
         su_cntl |= 0x2u;
   }
   if (st->dyn_front_face_set) {
      su_cntl &= ~0x4u;
      if (st->dyn_front_face == VK_FRONT_FACE_CLOCKWISE)
         su_cntl |= 0x4u;
   }
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SU_CNTL, 1);
   tu_cs_emit(cs, su_cntl);

   const float *bc = st->blend_constants_set ? st->blend_constants : gp->blend_constants;
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_BLEND_RED_F32, 4);
   tu_cs_emit(cs, fui(bc[0]));
   tu_cs_emit(cs, fui(bc[1]));
   tu_cs_emit(cs, fui(bc[2]));
   tu_cs_emit(cs, fui(bc[3]));

   /* Viewport */
   const VkViewport *vp = (gp->dyn_viewport && st->dyn_viewport_set) ? &st->dyn_viewport : &gp->viewport;
   const VkRect2D *sc = (gp->dyn_scissor && st->dyn_scissor_set) ? &st->dyn_scissor : &gp->scissor;
   float x = vp->x, y = vp->y;
   float w = vp->width, h = vp->height;
   float zmin = vp->minDepth, zmax = vp->maxDepth;
   if (is_binning)
      tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_CL_VPORT_XOFFSET_0, 6);
   tu_cs_emit(cs, fui(x + w * 0.5f));
   tu_cs_emit(cs, fui(w * 0.5f));
   tu_cs_emit(cs, fui(y + h * 0.5f));
   tu_cs_emit(cs, fui(h * 0.5f));
   tu_cs_emit(cs, fui(zmin));
   tu_cs_emit(cs, fui(zmax - zmin));

   int32_t fb_w = (int32_t)st->bound_fb->width;
   int32_t fb_h = (int32_t)st->bound_fb->height;
   int32_t sx1 = sc->offset.x;
   int32_t sy1 = sc->offset.y;
   int32_t sx2 = sx1 + (int32_t)sc->extent.width - 1;
   int32_t sy2 = sy1 + (int32_t)sc->extent.height - 1;
   if (sc->extent.width == 0 || sc->extent.height == 0 ||
       sx2 < 0 || sy2 < 0 || sx1 >= fb_w || sy1 >= fb_h)
      return;
   if (sx1 < 0) sx1 = 0;
   if (sy1 < 0) sy1 = 0;
   if (sx2 >= fb_w) sx2 = fb_w - 1;
   if (sy2 >= fb_h) sy2 = fb_h - 1;
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0, 2);
   tu_cs_emit(cs, A5XX_XY(sx1, sy1));
   tu_cs_emit(cs, A5XX_XY(sx2, sy2));
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0, 2);
   tu_cs_emit(cs, A5XX_XY(sx1, sy1));
   tu_cs_emit(cs, A5XX_XY(sx2, sy2));

   /* Depth test state */
   uint32_t depth_cntl = 0;
   bool dtest = st->dyn_depth_test_set ? st->dyn_depth_test_enable : gp->depth_test_enable;
   bool dwrite = st->dyn_depth_write_set ? st->dyn_depth_write_enable : gp->depth_write_enable;
   if (dtest && st->bound_fb->depth) {
      uint32_t zf = tu5_compare_func(gp->depth_compare_op);
      depth_cntl |= (1u << 0) | (zf << 2);
      if (zf != 0 && zf != 7)
         depth_cntl |= (1u << 6); /* Z_READ_ENABLE */
   }
   if (dwrite && st->bound_fb->depth)
      depth_cntl |= (1u << 1); /* Z_WRITE_ENABLE */
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_CNTL, 1);
   tu_cs_emit(cs, depth_cntl);

   /* Disable early-Z/early-stencil when FS can discard or write depth (fd5_emit.c:573-587). */
   bool fragz = fs->no_earlyz || fs->has_kill || fs->writes_pos;
   uint32_t dp_cntl = (fragz ? 1u : 0u) | ((fragz && fs->fragcoord_compmask != 0) ? 2u : 0u);
   uint32_t lrz_cntl = 0;
   struct tu5_image *dimg = st->bound_fb->depth;
   if (!is_binning && dimg && dimg->lrz_bo && dimg->lrz_valid && dtest && !fragz) {
      uint32_t dir = 0;
      if (gp->depth_compare_op == VK_COMPARE_OP_LESS ||
          gp->depth_compare_op == VK_COMPARE_OP_LESS_OR_EQUAL)
         dir = 1u;
      else if (gp->depth_compare_op == VK_COMPARE_OP_GREATER ||
               gp->depth_compare_op == VK_COMPARE_OP_GREATER_OR_EQUAL)
         dir = 2u;
      if (dir != 0u) {
         if (dimg->lrz_dir == 0u || dimg->lrz_dir == dir) {
            dimg->lrz_dir = dir;
            lrz_cntl = A5XX_GRAS_LRZ_CNTL_ENABLE |
                       ((dir == 2u) ? A5XX_GRAS_LRZ_CNTL_GREATER : 0u) |
                       (dwrite ? A5XX_GRAS_LRZ_CNTL_LRZ_WRITE : 0u);
         } else {
            /* Depth compare direction flipped: invalidate LRZ until next clear */
            dimg->lrz_valid = false;
            dimg->lrz_dir = 0u;
         }
      }
   }
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
   tu_cs_emit(cs, lrz_cntl);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_PLANE_CNTL, 1);
   tu_cs_emit(cs, dp_cntl);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL, 1);
   tu_cs_emit(cs, dp_cntl);

   /* Stencil test state */
   uint32_t stencil_cntl = 0;
   uint32_t refmask_f = 0, refmask_b = 0;
   if (gp->stencil_test_enable && st->bound_fb->depth) {
      const VkStencilOpState *sf = &gp->stencil_front;
      const VkStencilOpState *sb = &gp->stencil_back;
      stencil_cntl = (1u << 0) | /* STENCIL_ENABLE */
                     (1u << 1) | /* STENCIL_ENABLE_BF */
                     (1u << 2) | /* STENCIL_READ */
                     (tu5_compare_func(sf->compareOp) << 8) |
                     (tu5_stencil_op(sf->failOp) << 11) |
                     (tu5_stencil_op(sf->passOp) << 14) |
                     (tu5_stencil_op(sf->depthFailOp) << 17) |
                     (tu5_compare_func(sb->compareOp) << 20) |
                     (tu5_stencil_op(sb->failOp) << 23) |
                     (tu5_stencil_op(sb->passOp) << 26) |
                     (tu5_stencil_op(sb->depthFailOp) << 29);
      uint32_t ref_f = st->stencil_ref_set[0] ? st->stencil_ref[0] : (sf->reference & 0xffu);
      uint32_t ref_b = st->stencil_ref_set[1] ? st->stencil_ref[1] : (sb->reference & 0xffu);
      refmask_f = (ref_f & 0xffu) | ((sf->compareMask & 0xffu) << 8) | ((sf->writeMask & 0xffu) << 16);
      refmask_b = (ref_b & 0xffu) | ((sb->compareMask & 0xffu) << 8) | ((sb->writeMask & 0xffu) << 16);
   }
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_STENCIL_CONTROL, 1);
   tu_cs_emit(cs, stencil_cntl);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_STENCILREFMASK, 2);
   tu_cs_emit(cs, refmask_f);
   tu_cs_emit(cs, refmask_b);

   bool use_gp_vs = gp->link_valid && !use_bin_vs;
   uint32_t vtx_regid = use_gp_vs ? gp->vtx_regid : ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   if (!use_gp_vs && !VALIDREG(vtx_regid))
      vtx_regid = ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
   uint32_t inst_regid = use_gp_vs ? gp->inst_regid : ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);

   if (pipe_dirty) {
      uint32_t vs_instrlen = use_gp_vs ? gp->vs_instrlen : tu5_instrlen_blocks(vs);
      uint32_t fs_instrlen = gp->link_valid ? gp->fs_instrlen : tu5_instrlen_blocks(fs);
      if (is_binning && vs_instrlen > 64) {
         vs_instrlen = 0;
      } else if (!gp->link_valid && vs_instrlen + fs_instrlen > 64) {
         vs_instrlen = 0;
         fs_instrlen = 0;
      }

      uint32_t vs_constlen = use_gp_vs ? gp->vs_constlen : (ALIGN(vs->constlen, 4) / 4);
      uint32_t fs_constlen = gp->link_valid ? gp->fs_constlen : (ALIGN(fs->constlen, 4) / 4);
      uint32_t fs_instroff = gp->link_valid ? gp->fs_instroff : (fs_instrlen ? (64 - fs_instrlen) : 0);
      uint32_t fs_constoff = gp->link_valid ? gp->fs_constoff : vs_constlen;
      uint32_t fssz = gp->link_valid ? gp->fssz : (fs->info.double_threadsize ? FOUR_QUADS : TWO_QUADS);
      uint32_t vs_bs = use_gp_vs ? gp->vs_branchstack : MAX2(ir3_shader_branchstack_hw(vs), 4u);
      uint32_t fs_bs = gp->link_valid ? gp->fs_branchstack : MAX2(ir3_shader_branchstack_hw(fs), 4u);

      uint32_t color0_regid = gp->color0_regid;
      struct ir3_shader_linkage l_bin = {};
      const struct ir3_shader_linkage *lp = &gp->linkage;
      uint32_t stride_in_vpc = gp->stride_in_vpc;
      if (is_binning) {
         uint32_t pos_regid = ir3_find_output_regid(vs, VARYING_SLOT_POS);
         if (VALIDREG(pos_regid))
            ir3_link_add(&l_bin, VARYING_SLOT_POS, pos_regid, 0xf, 0);
         lp = &l_bin;
         stride_in_vpc = l_bin.max_loc ? l_bin.max_loc : 4;
      }
      const struct ir3_shader_linkage &l = *lp;

      /* Per-MRT blend / write mask (ROP_COPY=12, COMPONENT_ENABLE=mask) */
      uint32_t fb_mrts = MAX2(1u, MIN2(st->bound_fb->color_count, TU5_MAX_MRTS));
      uint32_t draw_mrts = is_binning ? 0u : MIN2(fb_mrts, MAX2(1u, gp->mrt_count));
      uint32_t render_components = 0;
      bool any_blend = false;
      for (uint32_t m = 0; m < draw_mrts; m++) {
         uint32_t mask = gp->mrt_write_mask[m] & 0xfu;
         uint32_t mrt_ctrl = (12u << 3) | (mask << 7);
         uint32_t blend_ctrl = 0;
         if (gp->mrt_blend_enable[m]) {
            any_blend = true;
            mrt_ctrl |= (1u << 0) | (1u << 1); /* BLEND | BLEND2 */
            const VkPipelineColorBlendAttachmentState *ba = &gp->mrt_blend_att[m];
            blend_ctrl = tu5_blend_factor(ba->srcColorBlendFactor) |
                         (tu5_blend_op(ba->colorBlendOp) << 5) |
                         (tu5_blend_factor(ba->dstColorBlendFactor) << 8) |
                         (tu5_blend_factor(ba->srcAlphaBlendFactor) << 16) |
                         (tu5_blend_op(ba->alphaBlendOp) << 21) |
                         (tu5_blend_factor(ba->dstAlphaBlendFactor) << 24);
         }
         render_components |= (mask << (m * 4u));
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_CONTROL(m), 2);
         tu_cs_emit(cs, mrt_ctrl);
         tu_cs_emit(cs, blend_ctrl);
      }
      if (is_binning) {
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_CONTROL(0), 2);
         tu_cs_emit(cs, 0u);
         tu_cs_emit(cs, 0u);
      }
      uint32_t sp_blend = (1u << 8) | (any_blend ? 1u : 0u); /* SP_BLEND_CNTL_UNK8 */
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_RENDER_COMPONENTS, 1);
      tu_cs_emit(cs, render_components);
      tu_cs_emit_pkt4(cs, REG_A5XX_SP_BLEND_CNTL, 1);
      tu_cs_emit(cs, sp_blend);
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_BLEND_CNTL, 1);
      tu_cs_emit(cs, (any_blend ? 1u : 0u) | 0xffff0000u);

      /* Shader configs */
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_VS_CONFIG, 5);
      tu_cs_emit(cs, 1u);
      tu_cs_emit(cs, is_binning ? 0u : (1u | (fs_constoff << 1) | (fs_instroff << 8)));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONFIG, 1);
      tu_cs_emit(cs, 0);

      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_VS_CNTL, 5);
      tu_cs_emit(cs, vs_instrlen << 1);
      tu_cs_emit(cs, is_binning ? 0u : (fs_instrlen << 1));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);

      tu_cs_emit_pkt4(cs, REG_A5XX_SP_VS_CONFIG, 5);
      tu_cs_emit(cs, 1u);
      tu_cs_emit(cs, is_binning ? 0u : (1u | (fs_constoff << 1) | (fs_instroff << 8)));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_CONFIG, 1);
      tu_cs_emit(cs, 0);

      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_VS_CONSTLEN, 2);
      tu_cs_emit(cs, vs_constlen);
      tu_cs_emit(cs, vs_instrlen);
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_FS_CONSTLEN, 2);
      tu_cs_emit(cs, is_binning ? 0u : fs_constlen);
      tu_cs_emit(cs, is_binning ? 0u : fs_instrlen);
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONSTLEN, 2);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CNTL, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, 0x0000e600 /* SP_HS_CTRL_REG0 */, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, 0x0000e640 /* SP_GS_CTRL_REG0 */, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, 0x0000e700 /* TPL1_VS_TEX_COUNT */, 4);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);

      tu_cs_emit_pkt4(cs, REG_A5XX_SP_VS_CTRL_REG0, 1);
      tu_cs_emit(cs, A5XX_SP_CS_CTRL_REG0_HALFREGFOOTPRINT(vs->info.max_half_reg + 1) |
                     A5XX_SP_CS_CTRL_REG0_FULLREGFOOTPRINT(vs->info.max_reg + 1) |
                     A5XX_SP_CS_CTRL_REG0_BRANCHSTACK(vs_bs) |
                     (vs_instrlen ? A5XX_SP_CS_CTRL_REG0_BUFFER : 0) | 0x2);

      /* Link VS outputs -> VPC -> FS inputs */
      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_VAR_DISABLE(0), 4);
      tu_cs_emit(cs, is_binning ? 0xffffffffu : ~l.varmask[0]);
      tu_cs_emit(cs, is_binning ? 0xffffffffu : ~l.varmask[1]);
      tu_cs_emit(cs, is_binning ? 0xffffffffu : ~l.varmask[2]);
      tu_cs_emit(cs, is_binning ? 0xffffffffu : ~l.varmask[3]);

      for (uint32_t i = 0, j = 0; i < 16 && j < l.cnt; i++) {
         uint32_t reg = (l.var[j].regid & 0xff) | ((l.var[j].compmask & 0xf) << 8);
         j++;
         if (j < l.cnt) {
            reg |= ((l.var[j].regid & 0xff) << 16) | ((l.var[j].compmask & 0xf) << 24);
            j++;
         } else {
            reg |= (0xfcu << 16);
         }
         tu_cs_emit_pkt4(cs, REG_A5XX_SP_VS_OUT_REG(i), 1);
         tu_cs_emit(cs, reg);
      }
      for (uint32_t i = 0, j = 0; i < 8 && j < l.cnt; i++) {
         uint32_t reg = 0;
         for (uint32_t c = 0; c < 4 && j < l.cnt; c++, j++)
            reg |= (l.var[j].loc & 0xff) << (c * 8);
         tu_cs_emit_pkt4(cs, REG_A5XX_SP_VS_VPC_DST_REG(i), 1);
         tu_cs_emit(cs, reg);
      }

      uint64_t vs_iova = use_bin_vs ? gp->vs_bin_bo->iova : gp->vs_bo->iova;
      tu5_emit_gfx_shader_obj(cs, REG_A5XX_SP_VS_OBJ_START_LO, vs_iova);
      tu5_emit_gfx_shader_load(cs, SB4_VS_SHADER, vs_iova, vs_instrlen);

      tu_cs_emit_pkt4(cs, REG_A5XX_PC_PRIMITIVE_CNTL, 1);
      tu_cs_emit(cs, stride_in_vpc);
      tu_cs_emit_pkt4(cs, REG_A5XX_PC_PRIM_VTX_CNTL, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_SP_PRIMITIVE_CNTL, 1);
      tu_cs_emit(cs, l.cnt ? l.cnt : 1);
      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_CNTL_0, 1);
      tu_cs_emit(cs, stride_in_vpc | ((!is_binning && fs->total_in > 0) ? (1u << 11) : 0u) | 0x10000);

      if (is_binning) {
         tu_cs_emit_pkt4(cs, REG_A5XX_SP_FS_OBJ_START_LO, 2);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
      } else {
         tu5_emit_gfx_shader_obj(cs, REG_A5XX_SP_FS_OBJ_START_LO, gp->fs_bo->iova);
      }

      uint32_t ctrl2 = gp->ctrl2;
      uint32_t ctrl3 = gp->ctrl3;
      uint32_t ctrl4 = gp->ctrl4;
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CONTROL_0_REG, 5);
      tu_cs_emit(cs, A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(is_binning ? TWO_QUADS : fssz) |
                     A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(TWO_QUADS) | 0x880);
      tu_cs_emit(cs, 63); /* PRIMALLOCTHRESHOLD */
      tu_cs_emit(cs, is_binning ? 0xfcfcfcfcu : ctrl2);
      tu_cs_emit(cs, is_binning ? 0xfcfcfcfcu : ctrl3);
      tu_cs_emit(cs, is_binning ? 0xfcfcfcfcu : ctrl4);

      tu_cs_emit_pkt4(cs, REG_A5XX_SP_FS_CTRL_REG0, 1);
      tu_cs_emit(cs, is_binning ? 0x40002u :
                     (0x40002 |
                     (fs->total_in > 0 ? (1u << 16) : 0u) |
                     (fs->need_pixlod ? (1u << 20) : 0u) |
                     (fs_instrlen ? A5XX_SP_CS_CTRL_REG0_BUFFER : 0) |
                     A5XX_SP_CS_CTRL_REG0_THREADSIZE(fssz) |
                     A5XX_SP_CS_CTRL_REG0_HALFREGFOOTPRINT(fs->info.max_half_reg + 1) |
                     A5XX_SP_CS_CTRL_REG0_FULLREGFOOTPRINT(fs->info.max_reg + 1) |
                     A5XX_SP_CS_CTRL_REG0_BRANCHSTACK(fs_bs)));

      uint32_t ij_mask = gp->ij_mask;
      uint32_t rb_rc1 = gp->rb_rc1;
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_UPDATE_CNTL, 1);
      tu_cs_emit(cs, 0x020fffff);
      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_GS_SIV_CNTL, 1);
      tu_cs_emit(cs, 0x0000ffff);
      tu_cs_emit_pkt4(cs, REG_A5XX_SP_SP_CNTL, 1);
      tu_cs_emit(cs, 0x00000010);
      tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_CNTL, 1);
      tu_cs_emit(cs, is_binning ? 0u : ij_mask);
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_RENDER_CONTROL0, 2);
      tu_cs_emit(cs, is_binning ? 0u : ij_mask);
      tu_cs_emit(cs, is_binning ? 0u : rb_rc1);

      uint32_t nr_mrt = is_binning ? 0u : MIN2(MAX2(1u, st->bound_fb->color_count), MAX2(1u, gp->mrt_count));
      tu_cs_emit_pkt4(cs, REG_A5XX_SP_FS_OUTPUT_CNTL, 1);
      tu_cs_emit(cs, nr_mrt | (0xfcu << 5) | (0xfcu << 13));
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_FS_OUTPUT_CNTL, 1);
      tu_cs_emit(cs, nr_mrt); /* MRT(nr_mrt) */
      tu_cs_emit_pkt4(cs, REG_A5XX_SP_FS_OUTPUT_REG(0), 8);
      for (uint32_t m = 0; m < TU5_MAX_MRTS; m++) {
         uint32_t rid = (m < nr_mrt) ? gp->color_regid[m] : INVALID_REG;
         uint32_t out_reg = (!is_binning && VALIDREG(rid)) ?
                            ((rid & 0xffu) | ((rid & A5XX_HALF_REG_ID) ? (1u << 8) : 0u)) : 0u;
         tu_cs_emit(cs, out_reg);
      }

      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_PACK, 1);
      tu_cs_emit(cs, (is_binning ? 0u : (fs->total_in & 0xff)) | (0xffu << 8)); /* NUMNONPOSVAR | PSIZELOC(0xff) */
      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_VARYING_INTERP_MODE(0), 8);
      for (int m = 0; m < 8; m++) tu_cs_emit(cs, is_binning ? 0u : gp->vinterp[m]);
      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_VARYING_PS_REPL_MODE(0), 8);
      for (int m = 0; m < 8; m++) tu_cs_emit(cs, 0);

      tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_VS_CL_CNTL, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_CLIP_CNTL, 1);
      tu_cs_emit(cs, 0xffff00);
      tu_cs_emit_pkt4(cs, REG_A5XX_PC_CLIP_CNTL, 1);
      tu_cs_emit(cs, 0);

      if (!is_binning)
         tu5_emit_gfx_shader_load(cs, SB4_FS_SHADER, gp->fs_bo->iova, fs_instrlen);
      *last_gfx = gp;
   }

   /* Upload VS/FS consts and FS textures AFTER HLSQ_UPDATE_CNTL (matching fd5_emit.c) */
   tu5_emit_gfx_imms(cs, vs, st, SB4_VS_SHADER, firstVertex);
   if (!is_binning)
      tu5_emit_gfx_imms(cs, fs, st, SB4_FS_SHADER, 0);

   /* Upload FS textures AFTER HLSQ_UPDATE_CNTL */
   uint32_t fs_tex_count = 0;
   const struct tu5_tex_binding *tex_cache[TU5_MAX_SSBOS];
   if (!is_binning && fs->num_samp > 0) {
      for (uint32_t s = 0; s < TU5_MAX_SSBOS; s++) {
         const struct tu5_tex_binding *tb = tu5_find_tex(st, s);
         tex_cache[s] = tb;
         if (tb)
            fs_tex_count = s + 1;
      }
   }
   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_FS_TEX_COUNT, 2);
   tu_cs_emit(cs, fs_tex_count);
   tu_cs_emit(cs, 0);
   for (uint32_t s = 0; s < fs_tex_count; s++) {
      const struct tu5_tex_binding *tb = tex_cache[s];
      if (!tb || !tb->iova)
         continue;
      if (tb->iova >= 0x100000000ULL) {
         tu5_log("BAD_TEX s=%u iova=0x%llx %ux%u", s, (unsigned long long)tb->iova, tb->width, tb->height);
         continue;
      }
      tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + 4);
      tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(s) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_FS_TEX) |
                     CP_LOAD_STATE4_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER));
      tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      uint32_t magf = (tb->mag_filter == VK_FILTER_LINEAR) ? 1u : 0u;
      uint32_t minf = (tb->min_filter == VK_FILTER_LINEAR) ? 1u : 0u;
      uint32_t miplin = (tb->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR && tb->mip_levels > 1u) ? 1u : 0u;
      uint32_t ts1 = 0x00000000;
      if (tb->mip_levels > 1u) {
         float min_l = tb->min_lod < 0.0f ? 0.0f : (tb->min_lod > 15.99f ? 15.99f : tb->min_lod);
         float max_l = tb->max_lod < min_l ? min_l : (tb->max_lod > 15.99f ? 15.99f : tb->max_lod);
         uint32_t min_fx = (uint32_t)(min_l * 256.0f) & 0xfffu;
         uint32_t max_fx = (uint32_t)(max_l * 256.0f) & 0xfffu;
         ts1 = (max_fx << 8) | (min_fx << 20);
      }
      if (tb->unnorm_coords)
         ts1 |= 0x00000020u; /* A5XX_TEX_SAMP_1_UNNORM_COORDS */
      tu_cs_emit(cs, miplin | (magf << 1) | (minf << 3) |
                     ((tb->wrap_s & 7u) << 5) |
                     ((tb->wrap_t & 7u) << 8) |
                     ((tb->wrap_r & 7u) << 11));
      tu_cs_emit(cs, ts1);
      tu_cs_emit(cs, 0x00000000);
      tu_cs_emit(cs, 0x00000000);

      bool is_bgra = (tb->format == VK_FORMAT_B8G8R8A8_UNORM ||
                      tb->format == VK_FORMAT_B8G8R8A8_SRGB ||
                      tb->format == VK_FORMAT_R5G6B5_UNORM_PACK16 ||
                      tb->format == VK_FORMAT_R4G4B4A4_UNORM_PACK16 ||
                      tb->format == VK_FORMAT_R5G5B5A1_UNORM_PACK16 ||
                      tb->format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
      VkComponentSwizzle csw[4] = {
         tb->components.r == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_R : tb->components.r,
         tb->components.g == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_G : tb->components.g,
         tb->components.b == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_B : tb->components.b,
         tb->components.a == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_A : tb->components.a,
      };
      uint32_t sw[4];
      for (int c = 0; c < 4; c++) {
         switch (csw[c]) {
         case VK_COMPONENT_SWIZZLE_ZERO: sw[c] = 4u; break;
         case VK_COMPONENT_SWIZZLE_ONE:  sw[c] = 5u; break;
         case VK_COMPONENT_SWIZZLE_R:    sw[c] = is_bgra ? 2u : 0u; break;
         case VK_COMPONENT_SWIZZLE_G:    sw[c] = 1u; break;
         case VK_COMPONENT_SWIZZLE_B:    sw[c] = is_bgra ? 0u : 2u; break;
         case VK_COMPONENT_SWIZZLE_A:    sw[c] = 3u; break;
         default:                        sw[c] = (uint32_t)c; break;
         }
      }
      uint32_t miplvls = (tb->mip_levels > 1u) ? ((tb->mip_levels - 1u) & 0xfu) : 0u;
      uint32_t tc0 = (0u << 0) |
                     (sw[0] << 4) |
                     (sw[1] << 7) |
                     (sw[2] << 10) |
                     (sw[3] << 13) |
                     (miplvls << 16) |
                     (tu5_vkfmt_to_tfmt(tb->format) << 22);
      uint32_t tc1 = (tb->width & 0x7fffu) | ((tb->height & 0x7fffu) << 15);
      uint32_t tc2 = (tb->pitchalign_val & 0xfu) | (tb->pitch << 7) | (1u << 29);
      uint32_t tc3 = (tb->layer_size >> 12) & 0x3fffu;
      uint32_t tc4 = (uint32_t)(tb->iova & 0xffffffe0ULL);
      uint32_t tc5 = (uint32_t)(tb->iova >> 32) | (1u << 17);
      tu_cs_emit_pkt7(cs, CP_LOAD_STATE4, 3 + 12);
      tu_cs_emit(cs, CP_LOAD_STATE4_0_DST_OFF(s) |
                     CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
                     CP_LOAD_STATE4_0_STATE_BLOCK(SB4_FS_TEX) |
                     CP_LOAD_STATE4_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
      tu_cs_emit(cs, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      tu_cs_emit(cs, tc0);
      tu_cs_emit(cs, tc1);
      tu_cs_emit(cs, tc2);
      tu_cs_emit(cs, tc3);
      tu_cs_emit(cs, tc4);
      tu_cs_emit(cs, tc5);
      for (int k = 6; k < 12; k++)
         tu_cs_emit(cs, 0);
   }

   /* Emit vertex buffer fetches (VFD_FETCH/DECODE/DEST_CNTL) */
   uint32_t vtx_cnt = 0;
   for (uint32_t i = 0; i < vs->inputs_count; i++) {
      if (vs->inputs[i].sysval || !vs->inputs[i].compmask)
         continue;
      uint32_t loc = vs->inputs[i].slot;
      if (loc >= VERT_ATTRIB_GENERIC0)
         loc -= VERT_ATTRIB_GENERIC0;
      const VkVertexInputAttributeDescription *attr = NULL;
      for (uint32_t a = 0; a < gp->vtx_attr_count; a++) {
         if (gp->vtx_attrs[a].location == loc) {
            attr = &gp->vtx_attrs[a];
            break;
         }
      }
      if (!attr || attr->binding >= TU5_MAX_VTX_BUFS)
         continue;
      uint32_t stride = 0;
      uint32_t inst_bit = 0;
      for (uint32_t b = 0; b < gp->vb_binding_count; b++) {
         if (gp->vb_bindings[b].binding == attr->binding) {
            stride = gp->vb_bindings[b].stride;
            if (gp->vb_bindings[b].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
               inst_bit = 0x00020000u; /* A5XX_VFD_DECODE_INSTR_INSTANCED */
            break;
         }
      }
      bool is_int = false;
      uint32_t fmt = tu5_vtx_fmt(attr->format, &is_int);

      uint64_t vb_iova = st->bound_vb[attr->binding].iova + attr->offset;
      if (!st->bound_vb[attr->binding].iova)
         return;
      if (vb_iova >= 0x100000000ULL) {
         tu5_log("BAD_VB b=%u iova=0x%llx sz=%u", attr->binding, (unsigned long long)vb_iova, st->bound_vb[attr->binding].size);
         return;
      }
      uint32_t vb_size = st->bound_vb[attr->binding].size > attr->offset
                         ? st->bound_vb[attr->binding].size - attr->offset : 0;
      tu_cs_emit_pkt4(cs, REG_A5XX_VFD_FETCH(vtx_cnt), 4);
      tu_cs_emit_qw(cs, vb_iova);
      tu_cs_emit(cs, vb_size);
      tu_cs_emit(cs, stride);

      tu_cs_emit_pkt4(cs, REG_A5XX_VFD_DECODE(vtx_cnt), 2);
      tu_cs_emit(cs, vtx_cnt | inst_bit | (fmt << 20) | (1u << 30) | (is_int ? 0u : (1u << 31))); /* UNK30 | FLOAT */
      tu_cs_emit(cs, 1); /* STEP_RATE */

      tu_cs_emit_pkt4(cs, REG_A5XX_VFD_DEST_CNTL(vtx_cnt), 1);
      tu_cs_emit(cs, (vs->inputs[i].compmask & 0xf) | ((vs->inputs[i].regid & 0xff) << 4));
      vtx_cnt++;
   }

   tu_cs_emit_pkt4(cs, REG_A5XX_VFD_CONTROL_0, 6);
   tu_cs_emit(cs, vtx_cnt);
   tu_cs_emit(cs, (vtx_regid & 0xff) | ((inst_regid & 0xff) << 8) | 0xfc0000);
   tu_cs_emit(cs, 0x0000fcfc);
   tu_cs_emit(cs, 0x0000fcfc);
   tu_cs_emit(cs, 0x000000fc);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_VFD_INDEX_OFFSET, 2);
   tu_cs_emit(cs, firstVertex);
   tu_cs_emit(cs, firstInstance);

   /* Issue non-indexed or indexed draw with pipeline topology */
   bool need_post_draw_flush = false;
   if (!st->gmem_active && !is_binning && !indexed && !gp->blend_enable && fs->num_samp > 0) {
      const struct tu5_tex_binding *t0_chk = tu5_find_tex(st, 0);
      if (t0_chk && (int32_t)t0_chk->width == fb_w && (int32_t)t0_chk->height == fb_h)
         need_post_draw_flush = true;
   }
   tu_cs_emit_pkt4(cs, REG_A5XX_PC_RASTER_CNTL, 1);
   tu_cs_emit(cs, 0x00000012);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_RENDER_CNTL, 1);
   tu_cs_emit(cs, is_binning ? 0x00000089u : 0x00000008u);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_CNTL, 1);
   tu_cs_emit(cs, is_binning ? 0x00000009u : 0x00000008u);

   enum pc_di_primtype pt = tu5_prim_type(gp->topology);
   enum pc_di_vis_cull_mode vis = use_vis ? USE_VISIBILITY : IGNORE_VISIBILITY;
   if (indexed) {
      if (!st->bound_ib_iova)
         return;
      if (st->bound_ib_iova >= 0x100000000ULL) {
         tu5_log("BAD_IB iova=0x%llx sz=%u", (unsigned long long)st->bound_ib_iova, st->bound_ib_size);
         return;
      }
      bool is_u16 = (st->bound_ib_type == VK_INDEX_TYPE_UINT16);
      enum a4xx_index_size idx_sz = is_u16 ? INDEX4_SIZE_16_BIT : INDEX4_SIZE_32_BIT;
      uint32_t idx_bytes = is_u16 ? 2 : 4;
      uint32_t max_indices = (uint32_t)(st->bound_ib_size / idx_bytes);
      tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
      tu_cs_emit(cs, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(pt) |
                     CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
                     CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(idx_sz) |
                     CP_DRAW_INDX_OFFSET_0_VIS_CULL(vis));
      tu_cs_emit(cs, instanceCount);
      tu_cs_emit(cs, count);
      tu_cs_emit(cs, firstIndex);
      tu_cs_emit_qw(cs, st->bound_ib_iova);
      tu_cs_emit(cs, max_indices);
   } else {
      tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
      tu_cs_emit(cs, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(pt) |
                     CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
                     CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(INDEX4_SIZE_32_BIT) |
                     CP_DRAW_INDX_OFFSET_0_VIS_CULL(vis));
      tu_cs_emit(cs, instanceCount);
      tu_cs_emit(cs, count);
   }
   if (need_post_draw_flush) {
      VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
      struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
      pthread_mutex_lock(&dr->lock);
      if (!dr->flush_bo) {
         if (tu_bo_init_new(cmd->device, NULL, &dr->flush_bo, 4096,
                            TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_flush") != VK_SUCCESS)
            dr->flush_bo = NULL;
      }
      struct tu_bo *flush_bo = dr->flush_bo;
      pthread_mutex_unlock(&dr->lock);
      tu_cs_reserve_space(cs, 32);
      if (flush_bo) {
         uint64_t ts_iova = flush_bo->iova;
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT((enum vgt_event_type)A5XX_PC_CCU_FLUSH_COLOR_TS));
         tu_cs_emit_qw(cs, ts_iova);
         tu_cs_emit(cs, 0x00000001u);
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH_TS));
         tu_cs_emit_qw(cs, ts_iova + 8);
         tu_cs_emit(cs, 0x00000002u);
      } else {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
      }
      tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0x00000012);
      tu_cs_emit_wfi(cs);
   }
}

static void
tu5_emit_draw(VkCommandBuffer commandBuffer,
              bool indexed,
              uint32_t count,
              uint32_t instanceCount,
              uint32_t firstIndex,
              uint32_t firstVertex,
              uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   if (!st->bound_gfx || !st->bound_fb || !st->bound_fb->color || !st->bound_fb->color->iova)
      return;
   if (st->gmem_active) {
      st->gmem_draw_count++;
      tu5_emit_draw_to_cs(commandBuffer, &cmd->draw_cs, false, st->gmem_binning,
                          indexed, count, instanceCount, firstIndex, firstVertex, firstInstance);
      if (st->gmem_binning) {
         tu5_emit_draw_to_cs(commandBuffer, &cmd->draw_epilogue_cs, true, false,
                             indexed, count, instanceCount, firstIndex, firstVertex, firstInstance);
      }
   } else {
      tu5_emit_draw_to_cs(commandBuffer, &cmd->cs, false, false,
                          indexed, count, instanceCount, firstIndex, firstVertex, firstInstance);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDraw(VkCommandBuffer commandBuffer,
            uint32_t vertexCount,
            uint32_t instanceCount,
            uint32_t firstVertex,
            uint32_t firstInstance)
{
   tu5_emit_draw(commandBuffer, false, vertexCount, instanceCount,
                 0, firstVertex, firstInstance);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDrawIndexed(VkCommandBuffer commandBuffer,
                   uint32_t indexCount,
                   uint32_t instanceCount,
                   uint32_t firstIndex,
                   int32_t vertexOffset,
                   uint32_t firstInstance)
{
   tu5_emit_draw(commandBuffer, true, indexCount, instanceCount,
                 firstIndex, (uint32_t)vertexOffset, firstInstance);
}

static void
tu5_emit_gmem_mrt_linear(struct tu_cs *cs, const struct tu5_image *img)
{
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_BUF_INFO(0), 5);
   tu_cs_emit(cs, tu5_vkfmt_to_rb_info(img->format));
   tu_cs_emit(cs, img->pitch >> 6);
   tu_cs_emit(cs, (img->pitch * img->height) >> 6);
   tu_cs_emit_qw(cs, img->iova);
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_FS_MRT_REG(0), 1);
   tu_cs_emit(cs, tu5_vkfmt_to_sp_mrt(img->format));
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_FLAG_BUFFER(0), 4);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
}

static void
tu5_emit_gmem_mrt_tiled(struct tu_cs *cs, const struct tu5_image *img,
                        uint32_t bin_w, uint32_t bin_h, uint32_t nr_samples)
{
   uint32_t stride = bin_w * img->bpp * nr_samples;
   uint32_t size = stride * bin_h;
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_BUF_INFO(0), 5);
   tu_cs_emit(cs, tu5_vkfmt_to_rb_info(img->format) | A5XX_RB_MRT_TILE5_2 | 0x800u);
   tu_cs_emit(cs, stride >> 6);
   tu_cs_emit(cs, size >> 6);
   tu_cs_emit(cs, 0); /* GMEM base LO */
   tu_cs_emit(cs, 0); /* GMEM base HI */
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_FS_MRT_REG(0), 1);
   tu_cs_emit(cs, tu5_vkfmt_to_sp_mrt(img->format));
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_FLAG_BUFFER(0), 4);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
}

static void
tu5_emit_gmem_blit_event(struct tu_cs *cs, struct tu_bo *ts_bo)
{
   if (!ts_bo) {
      tu_cs_emit_wfi(cs);
      return;
   }
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
   tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(BLIT));
   tu_cs_emit_qw(cs, ts_bo->iova);
   tu_cs_emit(cs, 0x00000000u);
   tu_cs_emit_wfi(cs);
}

static void
tu5_emit_gmem_pass(struct tu_cmd_buffer *cmd, struct tu5_cmd_state *st,
                   uint32_t start_entry, uint32_t end_entry,
                   uint32_t bin_start_entry, uint32_t bin_end_entry)
{
   struct tu_cs *cs = &cmd->cs;
   const struct tu5_image *img = st->bound_fb->color;
   const struct tu5_image *dst_img = st->bound_fb->resolve ? st->bound_fb->resolve : img;
   uint32_t nr_samples = MAX2(1u, st->bound_fb->samples);
   uint32_t bw = st->gmem_bin_w;
   uint32_t bh = st->gmem_bin_h;
   uint32_t gmem_stride = bw * img->bpp * nr_samples;
   uint32_t gmem_size = gmem_stride * bh;
   uint32_t nbx = (img->width + bw - 1u) / bw;
   uint32_t nby = (img->height + bh - 1u) / bh;
   uint32_t rb_dim = A5XX_RB_CNTL_BIN_DIM(bw, bh);

   tu_cs_reserve_space(cs, 160);

   /* Common A530 register init (matches fd5_emit_restore + fd5_emit_tile_init) */
   tu_cs_emit_pkt7(cs, CP_SET_RENDER_MODE, 5);
   tu_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(BYPASS));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0x00000012);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_UPDATE_CNTL, 1);
   tu_cs_emit(cs, 0xfffff);
   tu_cs_emit_pkt4(cs, REG_A5XX_PC_RESTART_INDEX, 1);
   tu_cs_emit(cs, 0xffffffff);
   tu_cs_emit_pkt4(cs, REG_A5XX_PC_RASTER_CNTL, 1);
   tu_cs_emit(cs, 0x00000012);
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_VS_CONFIG_MAX_CONST, 2);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x00000044);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DBG_ECO_CNTL, 1);
   tu_cs_emit(cs, 0x00100000);
   tu_cs_emit_pkt4(cs, REG_A5XX_VFD_MODE_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_PC_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x0000001f);
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x0000001e);
   tu_cs_emit_pkt4(cs, REG_A5XX_SP_DBG_ECO_CNTL, 1);
   tu_cs_emit(cs, 0x40000800);
   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_MODE_CNTL, 1);
   tu_cs_emit(cs, 0x00000544);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, 2);
   tu_cs_emit(cs, 0x00000080);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, 0x00000e60 /* VPC_DBG_ECO_CNTL */, 1);
   tu_cs_emit(cs, 0x00000400);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_MODE_CNTL, 1);
   tu_cs_emit(cs, 1);
   tu_cs_emit_pkt4(cs, REG_A5XX_VPC_MODE_CNTL, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                  CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                  CP_SET_DRAW_STATE__0_GROUP_ID(0));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, 0x0000e099 /* GRAS_SU_CONSERVATIVE_RAS_CNTL */, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_BIN_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, 0x0000e292 /* UNKNOWN_E292 */, 2);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, 0x0000e2a0 /* VPC_FS_PRIMITIVEID_CNTL */, 1);
   tu_cs_emit(cs, 0x000000ff);

   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_CL_CNTL, 1);
   tu_cs_emit(cs, 0x00000080);
   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_PC_POWER_CNTL, 1);
   tu_cs_emit(cs, 3);
   tu_cs_emit_pkt4(cs, REG_A5XX_VFD_POWER_CNTL, 1);
   tu_cs_emit(cs, 3);

   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_CCU_CNTL, 1);
   tu_cs_emit(cs, 0x7c13c080); /* GMEM mode */

   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_CL_GUARDBAND_CLIP_ADJ, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_ALPHA_CONTROL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_PLANE_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_CLEAR_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_SAMPLE_COUNT_CONTROL, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_STENCIL_INFO, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE_LO, 3);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_DEPTH_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_RB_STENCIL_CONTROL, 1);
   tu_cs_emit(cs, 0);

   for (int m = 1; m < 8; m++) {
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_MRT_BUF_INFO(m), 1);
      tu_cs_emit(cs, 0);
   }
   tu_cs_emit_pkt4(cs, REG_A5XX_VPC_SO_OVERRIDE, 1);
   tu_cs_emit(cs, 0);

   tu5_emit_gmem_mrt_tiled(cs, img, bw, bh, nr_samples);
   tu5_emit_msaa(cs, nr_samples);

   /* Optional A530 HW binning pass (VSC_PIPE + CP_SET_BIN_DATA5) */
   bool do_binning = (st->gmem_binning && bin_end_entry > bin_start_entry && (nbx * nby) <= 16u);
   const uint32_t vsc_pipe_stride = 0x20000u; /* 128 KB per pipe */
   uint64_t vsc_size_iova = 0, vsc_pipe_iova = 0;

   if (do_binning) {
      struct tu5_dev_res *dr_vsc = tu5_get_dev_res(cmd->device);
      pthread_mutex_lock(&dr_vsc->lock);
      uint32_t slot = (dr_vsc->vsc_slot++) & 3u;
      if (!dr_vsc->vsc_size_bo[slot]) {
         if (tu_bo_init_new(cmd->device, NULL, &dr_vsc->vsc_size_bo[slot], 4096,
                            TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_vsc_sz") != VK_SUCCESS)
            dr_vsc->vsc_size_bo[slot] = NULL;
      }
      if (!dr_vsc->vsc_pipe_bo[slot]) {
         if (tu_bo_init_new(cmd->device, NULL, &dr_vsc->vsc_pipe_bo[slot], 16u * vsc_pipe_stride,
                            TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_vsc_pipe") != VK_SUCCESS)
            dr_vsc->vsc_pipe_bo[slot] = NULL;
      }
      if (dr_vsc->vsc_size_bo[slot] && dr_vsc->vsc_pipe_bo[slot]) {
         vsc_size_iova = dr_vsc->vsc_size_bo[slot]->iova;
         vsc_pipe_iova = dr_vsc->vsc_pipe_bo[slot]->iova;
      } else {
         do_binning = false;
      }
      pthread_mutex_unlock(&dr_vsc->lock);
   }

   if (do_binning) {
      tu_cs_reserve_space(cs, 196 + (bin_end_entry - bin_start_entry) * 4u);
      /* Zero VSC pipe size counters before binning so recycled slots never hold stale data */
      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 18);
      tu_cs_emit_qw(cs, vsc_size_iova);
      for (uint32_t p = 0; p < 16; p++)
         tu_cs_emit(cs, 0);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
      tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
      tu_cs_emit(cs, 1);
      tu_cs_emit_wfi(cs);
      tu_cs_emit_pkt7(cs, CP_SET_RENDER_MODE, 5);
      tu_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(BINNING));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, CP_SET_RENDER_MODE_3_VSC_ENABLE);
      tu_cs_emit(cs, 0);
      tu_cs_emit_wfi(cs);

      tu_cs_emit_pkt4(cs, REG_A5XX_RB_CNTL, 1);
      tu_cs_emit(cs, rb_dim);
      tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
      tu_cs_emit(cs, A5XX_XY(0, 0));
      tu_cs_emit(cs, A5XX_XY(img->width - 1u, img->height - 1u));
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
      tu_cs_emit(cs, A5XX_XY(0, 0));
      tu_cs_emit(cs, A5XX_XY(img->width - 1u, img->height - 1u));

      tu_cs_emit_pkt4(cs, REG_A5XX_VSC_BIN_SIZE, 3);
      tu_cs_emit(cs, (((bw >> 5) & 0xffu) | (((bh >> 5) & 0xffu) << 9)));
      tu_cs_emit_qw(cs, vsc_size_iova);
      tu_cs_emit_pkt4(cs, REG_A5XX_UNKNOWN_0BC5, 2);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);

      tu_cs_emit_pkt4(cs, REG_A5XX_VSC_PIPE_CONFIG_REG(0), 16);
      for (uint32_t p = 0; p < 16; p++) {
         uint32_t bx = p % nbx;
         uint32_t by = p / nbx;
         if (by < nby)
            tu_cs_emit(cs, (bx & 0x3ffu) | ((by & 0x3ffu) << 10) | (1u << 20) | (1u << 24));
         else
            tu_cs_emit(cs, 0);
      }
      tu_cs_emit_pkt4(cs, REG_A5XX_VSC_PIPE_DATA_ADDRESS_LO(0), 32);
      for (uint32_t p = 0; p < 16; p++)
         tu_cs_emit_qw(cs, vsc_pipe_iova + (uint64_t)p * vsc_pipe_stride);
      tu_cs_emit_pkt4(cs, REG_A5XX_VSC_PIPE_DATA_LENGTH_REG(0), 16);
      for (uint32_t p = 0; p < 16; p++)
         tu_cs_emit(cs, vsc_pipe_stride - 32u);

      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_MODE_CNTL, 1);
      tu_cs_emit(cs, 1u); /* BINNING_PASS */
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(UNK_2C));
      tu_cs_emit_pkt4(cs, REG_A5XX_RB_WINDOW_OFFSET, 1);
      tu_cs_emit(cs, A5XX_XY(0, 0));

      for (uint32_t e = bin_start_entry; e < bin_end_entry; e++)
         tu_cs_emit_ib(cs, &cmd->draw_epilogue_cs.entries[e]);

      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(UNK_2D));
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH_TS));
      tu_cs_emit_qw(cs, vsc_size_iova + 256u);
      tu_cs_emit(cs, 0x00000001u);
      tu_cs_emit_wfi(cs);
      tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0x00000012);
      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_MODE_CNTL, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_VPC_SO_OVERRIDE, 1);
      tu_cs_emit(cs, 1u); /* SO_DISABLE */
      tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
      tu_cs_emit(cs, 1u);
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(LRZ_FLUSH));
      tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
      tu_cs_emit(cs, 0);
   }

   bool need_mem2gmem = (!st->gmem_has_clear &&
                         (st->gmem_force_load || !st->bound_rp || st->bound_rp->load_op == VK_ATTACHMENT_LOAD_OP_LOAD));
   bool need_fast_clear = st->gmem_has_clear || !need_mem2gmem;
   uint32_t fast_clear_rgba = st->gmem_has_clear ? st->gmem_clear_rgba : 0u;

   tu_cs_emit_pkt7(cs, CP_SET_RENDER_MODE, 5);
   tu_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(GMEM));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, CP_SET_RENDER_MODE_3_GMEM_ENABLE);
   tu_cs_emit(cs, 0);

   struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
   pthread_mutex_lock(&dr->lock);
   if (!dr->blit_ts_bo) {
      if (tu_bo_init_new(cmd->device, NULL, &dr->blit_ts_bo, 4096,
                         TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_blitts") != VK_SUCCESS)
         dr->blit_ts_bo = NULL;
   }
   struct tu_bo *blit_ts_bo = dr->blit_ts_bo;
   pthread_mutex_unlock(&dr->lock);

   for (uint32_t by = 0; by < nby; by++) {
      for (uint32_t bx = 0; bx < nbx; bx++) {
         uint32_t x1 = bx * bw;
         uint32_t y1 = by * bh;
         uint32_t tw = MIN2(bw, img->width - x1);
         uint32_t th = MIN2(bh, img->height - y1);
         uint32_t x2 = x1 + tw - 1u;
         uint32_t y2 = y1 + th - 1u;

         tu_cs_reserve_space(cs, 128 + (end_entry - start_entry) * 4u);

         /* tile_prep */
         tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
         tu_cs_emit(cs, A5XX_XY(x1, y1));
         tu_cs_emit(cs, A5XX_XY(x2, y2));
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
         tu_cs_emit(cs, A5XX_XY(x1, y1));
         tu_cs_emit(cs, A5XX_XY(x2, y2));
         if (do_binning) {
            uint32_t p = by * nbx + bx;
            tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
            tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
            tu_cs_emit(cs, 0);
            tu_cs_emit_pkt7(cs, CP_SET_BIN_DATA5, 5);
            tu_cs_emit(cs, (1u << 16) /* VSC_SIZE=1 */ | (0u << 22) /* VSC_N=0 */);
            tu_cs_emit_qw(cs, vsc_pipe_iova + (uint64_t)p * vsc_pipe_stride);
            tu_cs_emit_qw(cs, vsc_size_iova + (uint64_t)p * 4u);
         } else {
            tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
            tu_cs_emit(cs, 1);
         }
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_WINDOW_OFFSET, 1);
         tu_cs_emit(cs, A5XX_XY(x1, y1));

         /* tile_mem2gmem: DRAM linear -> GMEM tiled */
         if (need_mem2gmem) {
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_RENDER_CNTL, 1);
            tu_cs_emit(cs, 0); /* blit */
            tu5_emit_gmem_mrt_linear(cs, img);
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_CNTL, 1);
            tu_cs_emit(cs, rb_dim | A5XX_RB_CNTL_BYPASS);
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_BLIT_FLAG_DST_LO, 4);
            tu_cs_emit(cs, 0);
            tu_cs_emit(cs, 0);
            tu_cs_emit(cs, 0);
            tu_cs_emit(cs, 0);
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_3, 5);
            tu_cs_emit(cs, 0);
            tu_cs_emit(cs, 0); /* GMEM dst LO */
            tu_cs_emit(cs, 0); /* GMEM dst HI */
            tu_cs_emit(cs, gmem_stride >> 6);
            tu_cs_emit(cs, gmem_size >> 6);
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_BLIT_CNTL, 1);
            tu_cs_emit(cs, 0); /* BLIT_MRT0 */
            tu5_emit_gmem_blit_event(cs, blit_ts_bo);
         }

         /* tile_renderprep: render into GMEM */
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_CNTL, 1);
         tu_cs_emit(cs, rb_dim);
         tu5_emit_gmem_mrt_tiled(cs, img, bw, bh, nr_samples);
         tu5_emit_msaa(cs, nr_samples);

         /* Fast clear directly in on-chip GMEM (skips DRAM clear + mem2gmem) */
         if (need_fast_clear) {
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_RENDER_CNTL, 1);
            tu_cs_emit(cs, 0); /* blit */
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_BLIT_CNTL, 1);
            tu_cs_emit(cs, 0); /* BLIT_MRT0 */
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_CLEAR_CNTL, 1);
            tu_cs_emit(cs, 0x000000f2u); /* FAST_CLEAR | MASK(0xf) */
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_CLEAR_COLOR_DW0, 4);
            tu_cs_emit(cs, fast_clear_rgba);
            tu_cs_emit(cs, 0);
            tu_cs_emit(cs, 0);
            tu_cs_emit(cs, 0);
            tu5_emit_gmem_blit_event(cs, blit_ts_bo);
            tu_cs_emit_pkt4(cs, REG_A5XX_RB_CLEAR_CNTL, 1);
            tu_cs_emit(cs, 0);
         }

         /* Replay recorded draw IB2 */
         for (uint32_t e = start_entry; e < end_entry; e++)
            tu_cs_emit_ib(cs, &cmd->draw_cs.entries[e]);

         /* tile_gmem2mem: GMEM tiled -> DRAM linear (auto-resolves MSAA when resolve != NULL) */
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_RENDER_CNTL, 1);
         tu_cs_emit(cs, 0); /* blit */
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_BLIT_FLAG_DST_LO, 4);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_RESOLVE_CNTL_3, 5);
         tu_cs_emit(cs, 0x00000004);
         tu_cs_emit_qw(cs, dst_img->iova);
         tu_cs_emit(cs, dst_img->pitch >> 6);
         tu_cs_emit(cs, (dst_img->pitch * dst_img->height) >> 6);
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_BLIT_CNTL, 1);
         tu_cs_emit(cs, 0); /* BLIT_MRT0 */
         tu_cs_emit_pkt4(cs, REG_A5XX_RB_CLEAR_CNTL, 1);
         tu_cs_emit(cs, 0);
         tu5_emit_gmem_blit_event(cs, blit_ts_bo);
      }
   }

   /* tile_fini */
   tu_cs_reserve_space(cs, 48);
   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
   tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
   tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0x00000012);
   tu_cs_emit_pkt7(cs, CP_SET_RENDER_MODE, 5);
   tu_cs_emit(cs, CP_SET_RENDER_MODE_0_MODE(BYPASS));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, 1);
   tu_cs_emit_wfi(cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdEndRenderPass(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);

   if (st->gmem_active) {
      tu_cs_end(&cmd->draw_cs);
      uint32_t end_entry = cmd->draw_cs.entry_count;
      uint32_t bin_end_entry = 0;
      if (st->gmem_binning) {
         tu_cs_end(&cmd->draw_epilogue_cs);
         bin_end_entry = cmd->draw_epilogue_cs.entry_count;
      }
      if (st->bound_fb && st->bound_fb->color) {
         if (st->gmem_draw_count > 0 && end_entry > st->gmem_draw_start_entry) {
            for (uint32_t k = 0; k < st->gmem_nv12_count; k++) {
               struct tu5_image *ni = st->gmem_nv12_imgs[k];
               if (ni && ni->iova && ni->nv12_rgba_bo) {
                  if (tu5_gpu_nv12_to_rgba(cmd, ni->iova, ni->pitch,
                                           ni->pitch * ni->height,
                                           ni->nv12_rgba_bo->iova,
                                           ni->nv12_rgba_pitch,
                                           ni->width, ni->height,
                                           (ni->format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM) ? 1u : 0u)) {
                     struct tu_cs *cs = &cmd->cs;
                     tu_cs_reserve_space(cs, 24);
                     tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
                     tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
                     tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
                     tu_cs_emit(cs, 0);
                     tu_cs_emit(cs, 0);
                     tu_cs_emit(cs, 0);
                     tu_cs_emit(cs, 0);
                     tu_cs_emit(cs, 0x00000012);
                     tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONFIG, 1);
                     tu_cs_emit(cs, 0);
                     tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_CONFIG, 1);
                     tu_cs_emit(cs, 0);
                     tu_cs_emit_wfi(cs);
                  }
               }
            }
            st->gmem_nv12_count = 0;
            tu5_emit_gmem_pass(cmd, st, st->gmem_draw_start_entry, end_entry,
                               st->gmem_bin_start_entry, bin_end_entry);
         } else if (st->gmem_has_clear) {
            struct tu5_image *img = st->bound_fb->color;
            uint32_t remaining = (img->pitch * img->height) / 4;
            if (!tu5_gpu_clear_u32(cmd, img->iova, remaining, st->gmem_clear_rgba)) {
               uint64_t iova = img->iova;
               while (remaining > 0) {
                  uint32_t chunk = (remaining > 4096) ? 4096 : remaining;
                  tu_cs_reserve_space(&cmd->cs, chunk + 3);
                  tu_cs_emit_pkt7(&cmd->cs, CP_MEM_WRITE, chunk + 2);
                  tu_cs_emit_qw(&cmd->cs, iova);
                  for (uint32_t i = 0; i < chunk; i++)
                     tu_cs_emit(&cmd->cs, st->gmem_clear_rgba);
                  iova += (uint64_t)chunk * 4;
                  remaining -= chunk;
               }
               tu_cs_emit_wfi(&cmd->cs);
            }
         }
      }
      st->gmem_active = false;
      st->gmem_binning = false;
      st->gmem_has_clear = false;
      st->gmem_force_load = false;
      st->gmem_nv12_count = 0;
      st->gmem_draw_count = 0;
      st->bound_fb = NULL;
      st->last_emitted_gfx = NULL;
      st->last_emitted_bin_gfx = NULL;
      st->bound_rp = NULL;
      return;
   }

   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve_space(cs, 48);
   if (st->bound_fb && st->bound_fb->depth && st->bound_fb->depth->lrz_bo &&
       st->bound_fb->depth->lrz_valid) {
      /* fd5_emit_lrz_flush() */
      tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
      tu_cs_emit(cs, A5XX_GRAS_LRZ_CNTL_ENABLE);
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(LRZ_FLUSH));
      tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
      tu_cs_emit(cs, 0);
   }

   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0);

   tu_cs_emit_pkt4(cs, REG_A5XX_GRAS_LRZ_CNTL, 1);
   tu_cs_emit(cs, 0);
   if (st->bound_fb && st->bound_fb->color && st->bound_fb->color->iova) {
      /* Flush CCU color writes to DRAM (per fd5_emit_sysmem_fini) */
      struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
      pthread_mutex_lock(&dr->lock);
      if (!dr->flush_bo) {
         if (tu_bo_init_new(cmd->device, NULL, &dr->flush_bo, 4096,
                            TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_flush") != VK_SUCCESS)
            dr->flush_bo = NULL;
      }
      struct tu_bo *flush_bo = dr->flush_bo;
      pthread_mutex_unlock(&dr->lock);
      if (!flush_bo) {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
         tu_cs_emit_wfi(cs);
         st->bound_fb = NULL;
         st->last_emitted_gfx = NULL;
         st->bound_rp = NULL;
         return;
      }
      uint64_t ts_iova = flush_bo->iova;
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT((enum vgt_event_type)A5XX_PC_CCU_FLUSH_COLOR_TS));
      tu_cs_emit_qw(cs, ts_iova);
      tu_cs_emit(cs, 0x00000001u);
      if (st->bound_fb->depth) {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT((enum vgt_event_type)A5XX_PC_CCU_FLUSH_DEPTH_TS));
         tu_cs_emit_qw(cs, ts_iova + 16);
         tu_cs_emit(cs, 0x00000003u);
      }
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH_TS));
      tu_cs_emit_qw(cs, ts_iova + 8);
      tu_cs_emit(cs, 0x00000002u);
      tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0x00000012);
   } else {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
   }
   tu_cs_emit_wfi(cs);

   st->bound_fb = NULL;
   st->last_emitted_gfx = NULL;
   st->bound_rp = NULL;
}

static bool
tu5_gpu_copy2d(struct tu_cmd_buffer *cmd,
               uint64_t src_iova, uint32_t src_pitch_bytes,
               uint64_t dst_iova, uint32_t dst_pitch_bytes,
               uint32_t width_bytes, uint32_t height,
               bool do_flush)
{
   uint32_t width_dw = width_bytes / 4u;
   if (width_dw == 0 || height == 0 || (uint64_t)width_dw * height < 64u)
      return false;
   if (!src_iova || !dst_iova || (src_iova & 3u) != 0 || (dst_iova & 3u) != 0 ||
       (width_bytes & 3u) != 0 || (src_pitch_bytes & 3u) != 0 ||
       (dst_pitch_bytes & 3u) != 0)
      return false;

   struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
   pthread_mutex_lock(&dr->lock);
   if (!dr->cp_pipe || !dr->cp_param) {
      struct vk_shader_module *mod = (struct vk_shader_module *)
         calloc(1, sizeof(*mod) + sizeof(tu5_copy2d_cs_spv));
      if (!mod) {
         pthread_mutex_unlock(&dr->lock);
         return false;
      }
      vk_object_base_init(&cmd->device->vk, &mod->base, VK_OBJECT_TYPE_SHADER_MODULE);
      mod->size = sizeof(tu5_copy2d_cs_spv);
      memcpy(mod->data, tu5_copy2d_cs_spv, sizeof(tu5_copy2d_cs_spv));

      VkPipelineShaderStageCreateInfo stg = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = vk_shader_module_to_handle(mod),
         .pName = "main",
      };
      VkComputePipelineCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = stg,
      };
      VkPipeline pipe_h = VK_NULL_HANDLE;
      VkResult res = tu5_CreateComputePipelines(tu_device_to_handle(cmd->device),
                                                VK_NULL_HANDLE, 1, &cpci, NULL, &pipe_h);
      vk_object_base_finish(&mod->base);
      free(mod);
      if (res == VK_SUCCESS && pipe_h) {
         dr->cp_pipe = (struct tu5_compute_pipeline *)(uintptr_t)pipe_h;
         if (tu_bo_init_new(cmd->device, NULL, &dr->cp_param, 4096,
                            TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_cpparam") != VK_SUCCESS) {
            dr->cp_param = NULL;
         }
      }
   }
   struct tu5_compute_pipeline *pipe = dr->cp_pipe;
   struct tu_bo *param_bo = dr->cp_param;
   uint32_t slot = dr->cp_slot++ & 63u;
   pthread_mutex_unlock(&dr->lock);

   if (!pipe || !param_bo)
      return false;

   uint64_t param_iova = param_bo->iova + (uint64_t)slot * 32u;
   uint64_t ts_iova = param_bo->iova + 4080u;
   uint32_t src_pitch_dw = src_pitch_bytes / 4u;
   uint32_t dst_pitch_dw = dst_pitch_bytes / 4u;
   uint32_t gx = (width_dw + 7u) / 8u;
   uint32_t gy = (height + 7u) / 8u;

   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve_space(cs, 512);
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 8);
   tu_cs_emit_qw(cs, param_iova);
   tu_cs_emit(cs, 0u);
   tu_cs_emit(cs, 0u);
   tu_cs_emit(cs, src_pitch_dw);
   tu_cs_emit(cs, dst_pitch_dw);
   tu_cs_emit(cs, width_dw);
   tu_cs_emit(cs, height);
   tu_cs_emit_wfi(cs);

   tu5_emit_cs_program(cs, pipe);
   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_CS_TEX_COUNT, 1);
   tu_cs_emit(cs, 0);

   struct tu5_desc_set ds = {};
   ds.ssbos[0].iova = src_iova;
   ds.ssbos[0].size = src_pitch_bytes * height;
   ds.ssbos[0].valid = true;
   ds.ssbos[1].iova = dst_iova;
   ds.ssbos[1].size = dst_pitch_bytes * height;
   ds.ssbos[1].valid = true;
   ds.ssbos[2].iova = param_iova;
   ds.ssbos[2].size = 24u;
   ds.ssbos[2].valid = true;
   tu5_emit_ssbos(cs, &ds);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_NDRANGE_0, 7);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(3) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(7) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(7) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(0));
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(gx * 8u));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(gy * 8u));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(1));
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_KERNEL_GROUP_X, 3);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);

   tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(gx));
   tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(gy));
   tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(1));

   if (do_flush) {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH_TS));
      tu_cs_emit_qw(cs, ts_iova);
      tu_cs_emit(cs, 0x00000001u);
      tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0x00000012);
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONFIG, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_CONFIG, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_wfi(cs);
   }
   tu5_get_cmd_state(cmd, false)->last_emitted_gfx = NULL;
   return true;
}

static bool
tu5_gpu_copy2d_bytes(struct tu_cmd_buffer *cmd,
                     uint64_t src_iova, uint32_t src_pitch_bytes,
                     uint64_t dst_iova, uint32_t dst_pitch_bytes,
                     uint32_t width_bytes, uint32_t height)
{
   if (!src_iova || !dst_iova || width_bytes == 0 || height == 0)
      return false;
   if (src_iova >= 0x100000000ULL || dst_iova >= 0x100000000ULL) {
      tu5_log("BAD_CP2D src=0x%llx dst=0x%llx sp=%u dp=%u w=%u h=%u",
              (unsigned long long)src_iova, (unsigned long long)dst_iova,
              src_pitch_bytes, dst_pitch_bytes, width_bytes, height);
      return false;
   }

   struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
   pthread_mutex_lock(&dr->lock);
   if (!dr->cpb_pipe || !dr->cpb_param) {
      struct vk_shader_module *mod = (struct vk_shader_module *)
         calloc(1, sizeof(*mod) + sizeof(tu5_copy2d_bytes_cs_spv));
      if (!mod) {
         pthread_mutex_unlock(&dr->lock);
         return false;
      }
      vk_object_base_init(&cmd->device->vk, &mod->base, VK_OBJECT_TYPE_SHADER_MODULE);
      mod->size = sizeof(tu5_copy2d_bytes_cs_spv);
      memcpy(mod->data, tu5_copy2d_bytes_cs_spv, sizeof(tu5_copy2d_bytes_cs_spv));

      VkPipelineShaderStageCreateInfo stg = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = vk_shader_module_to_handle(mod),
         .pName = "main",
      };
      VkComputePipelineCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = stg,
      };
      VkPipeline pipe_h = VK_NULL_HANDLE;
      VkResult res = tu5_CreateComputePipelines(tu_device_to_handle(cmd->device),
                                                VK_NULL_HANDLE, 1, &cpci, NULL, &pipe_h);
      vk_object_base_finish(&mod->base);
      free(mod);
      if (res == VK_SUCCESS && pipe_h) {
         dr->cpb_pipe = (struct tu5_compute_pipeline *)(uintptr_t)pipe_h;
         if (tu_bo_init_new(cmd->device, NULL, &dr->cpb_param, 4096,
                            TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_cpbparam") != VK_SUCCESS) {
            dr->cpb_param = NULL;
         }
      }
   }
   struct tu5_compute_pipeline *pipe = dr->cpb_pipe;
   struct tu_bo *param_bo = dr->cpb_param;
   uint32_t slot = dr->cpb_slot++ & 63u;
   pthread_mutex_unlock(&dr->lock);

   if (!pipe || !param_bo)
      return false;

   uint64_t param_iova = param_bo->iova + (uint64_t)slot * 32u;
   uint64_t s_aligned = src_iova & ~3ULL;
   uint64_t d_aligned = dst_iova & ~3ULL;
   uint32_t s_off_b = (uint32_t)(src_iova & 3ULL);
   uint32_t d_off_b = (uint32_t)(dst_iova & 3ULL);
   uint32_t max_dst_dw = (d_off_b + width_bytes + 3u) / 4u;
   uint32_t gx = (max_dst_dw + 7u) / 8u;
   uint32_t gy = (height + 7u) / 8u;

   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve_space(cs, 512);
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 8);
   tu_cs_emit_qw(cs, param_iova);
   tu_cs_emit(cs, s_off_b);
   tu_cs_emit(cs, d_off_b);
   tu_cs_emit(cs, src_pitch_bytes);
   tu_cs_emit(cs, dst_pitch_bytes);
   tu_cs_emit(cs, width_bytes);
   tu_cs_emit(cs, height);
   tu_cs_emit_wfi(cs);

   tu5_emit_cs_program(cs, pipe);
   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_CS_TEX_COUNT, 1);
   tu_cs_emit(cs, 0);

   struct tu5_desc_set ds = {};
   ds.ssbos[0].iova = s_aligned;
   ds.ssbos[0].size = ALIGN(s_off_b + src_pitch_bytes * height, 4u);
   ds.ssbos[0].valid = true;
   ds.ssbos[1].iova = d_aligned;
   ds.ssbos[1].size = ALIGN(d_off_b + dst_pitch_bytes * height, 4u);
   ds.ssbos[1].valid = true;
   ds.ssbos[2].iova = param_iova;
   ds.ssbos[2].size = 24u;
   ds.ssbos[2].valid = true;
   tu5_emit_ssbos(cs, &ds);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_NDRANGE_0, 7);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(3) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(7) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(7) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(0));
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(gx * 8u));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(gy * 8u));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(1));
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_KERNEL_GROUP_X, 3);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);

   tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(gx));
   tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(gy));
   tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(1));

   tu5_get_cmd_state(cmd, false)->last_emitted_gfx = NULL;
   return true;
}

static bool
tu5_gpu_nv12_to_rgba(struct tu_cmd_buffer *cmd,
                     uint64_t src_iova, uint32_t y_pitch_bytes,
                     uint32_t uv_off_bytes, uint64_t dst_iova,
                     uint32_t dst_pitch_bytes, uint32_t width, uint32_t height,
                     uint32_t mode)
{
   if (!src_iova || !dst_iova || width == 0 || height == 0)
      return false;

   struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
   pthread_mutex_lock(&dr->lock);
   if (!dr->nv12_pipe || !dr->nv12_param) {
      struct vk_shader_module *mod = (struct vk_shader_module *)
         calloc(1, sizeof(*mod) + sizeof(tu5_nv12_to_rgba_cs_spv));
      if (!mod) {
         pthread_mutex_unlock(&dr->lock);
         return false;
      }
      vk_object_base_init(&cmd->device->vk, &mod->base, VK_OBJECT_TYPE_SHADER_MODULE);
      mod->size = sizeof(tu5_nv12_to_rgba_cs_spv);
      memcpy(mod->data, tu5_nv12_to_rgba_cs_spv, sizeof(tu5_nv12_to_rgba_cs_spv));

      VkPipelineShaderStageCreateInfo stg = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = vk_shader_module_to_handle(mod),
         .pName = "main",
      };
      VkComputePipelineCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = stg,
      };
      VkPipeline pipe_h = VK_NULL_HANDLE;
      VkResult r = tu5_CreateComputePipelines(tu_device_to_handle(cmd->device),
                                              VK_NULL_HANDLE, 1, &ci, NULL, &pipe_h);
      vk_object_base_finish(&mod->base);
      free(mod);
      if (r != VK_SUCCESS || pipe_h == VK_NULL_HANDLE) {
         pthread_mutex_unlock(&dr->lock);
         return false;
      }
      if (!dr->nv12_param) {
         if (tu_bo_init_new(cmd->device, NULL, &dr->nv12_param, 4096,
                            TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_nv12param") != VK_SUCCESS) {
            dr->nv12_param = NULL;
            pthread_mutex_unlock(&dr->lock);
            return false;
         }
      }
      dr->nv12_pipe = (struct tu5_compute_pipeline *)(uintptr_t)pipe_h;
   }

   uint32_t slot = dr->nv12_slot & 63u;
   dr->nv12_slot++;
   uint64_t param_iova = dr->nv12_param->iova + slot * 64u;
   struct tu5_compute_pipeline *pipe = dr->nv12_pipe;
   pthread_mutex_unlock(&dr->lock);

   uint32_t gx = (width + 7u) / 8u;
   uint32_t gy = (height + 7u) / 8u;

   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve_space(cs, 512);
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 8);
   tu_cs_emit_qw(cs, param_iova);
   tu_cs_emit(cs, y_pitch_bytes);
   tu_cs_emit(cs, uv_off_bytes);
   tu_cs_emit(cs, dst_pitch_bytes >> 2u);
   tu_cs_emit(cs, width);
   tu_cs_emit(cs, height);
   tu_cs_emit(cs, mode);
   tu_cs_emit_wfi(cs);

   tu5_emit_cs_program(cs, pipe);
   tu_cs_emit_pkt4(cs, REG_A5XX_TPL1_CS_TEX_COUNT, 1);
   tu_cs_emit(cs, 0);

   struct tu5_desc_set ds = {};
   ds.ssbos[0].iova = src_iova;
   ds.ssbos[0].size = ALIGN(uv_off_bytes + y_pitch_bytes * ((height + 1u) / 2u), 4u);
   ds.ssbos[0].valid = true;
   ds.ssbos[1].iova = dst_iova;
   ds.ssbos[1].size = ALIGN(dst_pitch_bytes * height, 4u);
   ds.ssbos[1].valid = true;
   ds.ssbos[2].iova = param_iova;
   ds.ssbos[2].size = 24u;
   ds.ssbos[2].valid = true;
   tu5_emit_ssbos(cs, &ds);

   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_NDRANGE_0, 7);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(3) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(7) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(7) |
                  A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(0));
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(gx * 8u));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(gy * 8u));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(1));
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_KERNEL_GROUP_X, 3);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);
   tu_cs_emit(cs, 1);

   tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
   tu_cs_emit(cs, 0x00000000);
   tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(gx));
   tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(gy));
   tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(1));

   tu5_get_cmd_state(cmd, false)->last_emitted_gfx = NULL;
   return true;
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyBufferToImage(VkCommandBuffer commandBuffer,
                         VkBuffer srcBuffer,
                         VkImage dstImage,
                         VkImageLayout dstImageLayout,
                         uint32_t regionCount,
                         const VkBufferImageCopy *pRegions)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, src, srcBuffer);
   struct tu5_image *dst = (struct tu5_image *)(uintptr_t)dstImage;
   if (!dst || !dst->iova)
      return;

   bool need_wfi = false;
   bool pending_gpu_flush = false;
   for (uint32_t r = 0; r < regionCount; r++) {
      const VkBufferImageCopy *reg = &pRegions[r];
      uint32_t mip = reg->imageSubresource.mipLevel;
      if (mip >= dst->mip_levels && dst->mip_levels > 0)
         mip = dst->mip_levels - 1;
      uint32_t layer = reg->imageSubresource.baseArrayLayer;
      if (layer >= dst->array_layers && dst->array_layers > 0)
         layer = 0;
      uint32_t dst_pitch = (dst->mip_levels > 1 && dst->mip_pitch[mip]) ? dst->mip_pitch[mip] : dst->pitch;
      uint32_t dst_off = (dst->mip_levels > 1) ? dst->mip_off[mip] : 0u;
      uint32_t l_sz = dst->layer_size ? dst->layer_size : dst->size;
      uint32_t row_px = reg->bufferRowLength ? reg->bufferRowLength : reg->imageExtent.width;
      uint32_t src_pitch = row_px * dst->bpp;
      uint32_t copy_bytes = reg->imageExtent.width * dst->bpp;
      uint32_t d_xbytes = (uint32_t)reg->imageOffset.x * dst->bpp;
      uint64_t s_base = src->vk.device_address + reg->bufferOffset;
      uint64_t d_base = dst->iova + (uint64_t)layer * l_sz + dst_off +
                        (uint64_t)reg->imageOffset.y * dst_pitch + d_xbytes;
      if (s_base >= 0x100000000ULL || d_base >= 0x100000000ULL) {
         tu5_log("BAD_CB2I s=0x%llx d=0x%llx img=%ux%u p=%u sz=%u off=%d,%d ext=%ux%u",
                 (unsigned long long)s_base, (unsigned long long)d_base,
                 dst->width, dst->height, dst_pitch, dst->size,
                 reg->imageOffset.x, reg->imageOffset.y,
                 reg->imageExtent.width, reg->imageExtent.height);
         continue;
      }
      if (copy_bytes == 0 || reg->imageExtent.height == 0)
         continue;
      if (tu5_gpu_copy2d(cmd, s_base, src_pitch, d_base, dst_pitch,
                         copy_bytes, reg->imageExtent.height, false)) {
         pending_gpu_flush = true;
         continue;
      }
      if ((copy_bytes & 3u) != 0 || (src_pitch & 3u) != 0 ||
          (s_base & 3u) != 0 || (d_base & 3u) != 0) {
         if (tu5_gpu_copy2d_bytes(cmd, s_base, src_pitch, d_base, dst_pitch,
                                  copy_bytes, reg->imageExtent.height)) {
            pending_gpu_flush = true;
            continue;
         }
      }
      uint32_t dwords = copy_bytes / 4;
      if (dwords == 0)
         continue;

      for (uint32_t y = 0; y < reg->imageExtent.height; y++) {
         uint64_t s_iova = src->vk.device_address + reg->bufferOffset + (uint64_t)y * src_pitch;
         uint64_t d_iova = dst->iova + (uint64_t)layer * l_sz + dst_off +
                           (uint64_t)(reg->imageOffset.y + y) * dst_pitch +
                           (uint64_t)reg->imageOffset.x * dst->bpp;
         for (uint32_t i = 0; i < dwords; i++) {
            tu_cs_reserve_space(&cmd->cs, 6);
            tu_cs_emit_pkt7(&cmd->cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(&cmd->cs, 0x00000000);
            tu_cs_emit_qw(&cmd->cs, d_iova + (uint64_t)i * 4);
            tu_cs_emit_qw(&cmd->cs, s_iova + (uint64_t)i * 4);
         }
      }
      need_wfi = true;
   }
   if (pending_gpu_flush) {
      struct tu_cs *cs = &cmd->cs;
      tu_cs_reserve_space(cs, 24);
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
      tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0x00000012);
      tu_cs_emit_pkt4(cs, REG_A5XX_HLSQ_CS_CONFIG, 1);
      tu_cs_emit(cs, 0);
      tu_cs_emit_pkt4(cs, REG_A5XX_SP_CS_CONFIG, 1);
      tu_cs_emit(cs, 0);
      need_wfi = true;
   }
   if (need_wfi)
      tu_cs_emit_wfi(&cmd->cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyImageToBuffer(VkCommandBuffer commandBuffer,
                         VkImage srcImage,
                         VkImageLayout srcImageLayout,
                         VkBuffer dstBuffer,
                         uint32_t regionCount,
                         const VkBufferImageCopy *pRegions)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, dstBuffer);
   struct tu5_image *src = (struct tu5_image *)(uintptr_t)srcImage;
   if (!src || !src->iova)
      return;

   for (uint32_t r = 0; r < regionCount; r++) {
      const VkBufferImageCopy *reg = &pRegions[r];
      uint32_t row_px = reg->bufferRowLength ? reg->bufferRowLength : reg->imageExtent.width;
      uint32_t dst_pitch = row_px * src->bpp;
      uint32_t copy_bytes = reg->imageExtent.width * src->bpp;
      uint32_t dwords = copy_bytes / 4;
      if (dwords == 0)
         continue;

      for (uint32_t y = 0; y < reg->imageExtent.height; y++) {
         uint64_t s_iova = src->iova + (uint64_t)(reg->imageOffset.y + y) * src->pitch +
                           (uint64_t)reg->imageOffset.x * src->bpp;
         uint64_t d_iova = dst->vk.device_address + reg->bufferOffset + (uint64_t)y * dst_pitch;
         for (uint32_t i = 0; i < dwords; i++) {
            tu_cs_reserve_space(&cmd->cs, 6);
            tu_cs_emit_pkt7(&cmd->cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(&cmd->cs, 0x00000000);
            tu_cs_emit_qw(&cmd->cs, d_iova + (uint64_t)i * 4);
            tu_cs_emit_qw(&cmd->cs, s_iova + (uint64_t)i * 4);
         }
      }
   }
   tu_cs_emit_wfi(&cmd->cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyImage(VkCommandBuffer commandBuffer,
                 VkImage srcImage,
                 VkImageLayout srcImageLayout,
                 VkImage dstImage,
                 VkImageLayout dstImageLayout,
                 uint32_t regionCount,
                 const VkImageCopy *pRegions)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_image *src = (struct tu5_image *)(uintptr_t)srcImage;
   struct tu5_image *dst = (struct tu5_image *)(uintptr_t)dstImage;
   if (!src || !src->iova || !dst || !dst->iova)
      return;
   if (src->iova >= 0x100000000ULL || dst->iova >= 0x100000000ULL) {
      tu5_log("BAD_CIMG s=0x%llx d=0x%llx", (unsigned long long)src->iova, (unsigned long long)dst->iova);
      return;
   }

   for (uint32_t r = 0; r < regionCount; r++) {
      const VkImageCopy *reg = &pRegions[r];
      uint32_t copy_bytes = reg->extent.width * src->bpp;
      uint32_t dwords = copy_bytes / 4;
      if (dwords == 0)
         continue;

      for (uint32_t y = 0; y < reg->extent.height; y++) {
         uint64_t s_iova = src->iova + (uint64_t)(reg->srcOffset.y + y) * src->pitch +
                           (uint64_t)reg->srcOffset.x * src->bpp;
         uint64_t d_iova = dst->iova + (uint64_t)(reg->dstOffset.y + y) * dst->pitch +
                           (uint64_t)reg->dstOffset.x * dst->bpp;
         for (uint32_t i = 0; i < dwords; i++) {
            tu_cs_reserve_space(&cmd->cs, 6);
            tu_cs_emit_pkt7(&cmd->cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(&cmd->cs, 0x00000000);
            tu_cs_emit_qw(&cmd->cs, d_iova + (uint64_t)i * 4);
            tu_cs_emit_qw(&cmd->cs, s_iova + (uint64_t)i * 4);
         }
      }
   }
   tu_cs_emit_wfi(&cmd->cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdResolveImage(VkCommandBuffer commandBuffer,
                    VkImage srcImage, VkImageLayout srcImageLayout,
                    VkImage dstImage, VkImageLayout dstImageLayout,
                    uint32_t regionCount, const VkImageResolve *pRegions)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_image *src = (struct tu5_image *)(uintptr_t)srcImage;
   struct tu5_image *dst = (struct tu5_image *)(uintptr_t)dstImage;
   if (!src || !src->iova || !dst || !dst->iova)
      return;
   if (src->iova >= 0x100000000ULL || dst->iova >= 0x100000000ULL) {
      tu5_log("BAD_CIMG s=0x%llx d=0x%llx", (unsigned long long)src->iova, (unsigned long long)dst->iova);
      return;
   }

   for (uint32_t r = 0; r < regionCount; r++) {
      const VkImageResolve *reg = &pRegions[r];
      uint32_t copy_bytes = reg->extent.width * src->bpp;
      uint32_t dwords = copy_bytes / 4;
      if (dwords == 0)
         continue;

      uint64_t s_base = src->iova + (uint64_t)reg->srcOffset.y * src->pitch +
                        (uint64_t)reg->srcOffset.x * src->bpp;
      uint64_t d_base = dst->iova + (uint64_t)reg->dstOffset.y * dst->pitch +
                        (uint64_t)reg->dstOffset.x * dst->bpp;
      if (tu5_gpu_copy2d(cmd, s_base, src->pitch, d_base, dst->pitch,
                         copy_bytes, reg->extent.height, true))
         continue;

      for (uint32_t y = 0; y < reg->extent.height; y++) {
         uint64_t s_iova = src->iova + (uint64_t)(reg->srcOffset.y + y) * src->pitch +
                           (uint64_t)reg->srcOffset.x * src->bpp;
         uint64_t d_iova = dst->iova + (uint64_t)(reg->dstOffset.y + y) * dst->pitch +
                           (uint64_t)reg->dstOffset.x * dst->bpp;
         for (uint32_t i = 0; i < dwords; i++) {
            tu_cs_reserve_space(&cmd->cs, 6);
            tu_cs_emit_pkt7(&cmd->cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(&cmd->cs, 0x00000000);
            tu_cs_emit_qw(&cmd->cs, d_iova + (uint64_t)i * 4);
            tu_cs_emit_qw(&cmd->cs, s_iova + (uint64_t)i * 4);
         }
      }
   }
   tu_cs_emit_wfi(&cmd->cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                    VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                           VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                        VkDeviceSize offset) {}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                    VkDeviceSize dstOffset, VkDeviceSize dataSize, const void *pData)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, dstBuffer);
   uint32_t dwords = (uint32_t)(dataSize / 4);
   if (dwords == 0 || dwords > 64)
      return;
   const uint32_t *src = (const uint32_t *)pData;
   tu_cs_reserve_space(&cmd->cs, dwords + 3);
   tu_cs_emit_pkt7(&cmd->cs, CP_MEM_WRITE, dwords + 2);
   tu_cs_emit_qw(&cmd->cs, dst->vk.device_address + dstOffset);
   for (uint32_t i = 0; i < dwords; i++)
      tu_cs_emit(&cmd->cs, src[i]);
   tu_cs_emit_wfi(&cmd->cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage image,
                       VkImageLayout imageLayout, const VkClearColorValue *pColor,
                       uint32_t rangeCount, const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_image *img = (struct tu5_image *)(uintptr_t)image;
   if (!img || !img->iova || !pColor || img->bpp != 4)
      return;

   uint32_t r = (uint32_t)(CLAMP(pColor->float32[0], 0.0f, 1.0f) * 255.0f + 0.5f);
   uint32_t g = (uint32_t)(CLAMP(pColor->float32[1], 0.0f, 1.0f) * 255.0f + 0.5f);
   uint32_t b = (uint32_t)(CLAMP(pColor->float32[2], 0.0f, 1.0f) * 255.0f + 0.5f);
   uint32_t a = (uint32_t)(CLAMP(pColor->float32[3], 0.0f, 1.0f) * 255.0f + 0.5f);
   uint32_t packed = r | (g << 8) | (b << 16) | (a << 24);
   if (img->format == VK_FORMAT_B8G8R8A8_UNORM || img->format == VK_FORMAT_B8G8R8A8_SRGB)
      packed = b | (g << 8) | (r << 16) | (a << 24);

   for (uint32_t y = 0; y < img->height; y++) {
      uint64_t row_iova = img->iova + (uint64_t)y * img->pitch;
      uint32_t rem = img->width;
      while (rem > 0) {
         uint32_t chunk = (rem > 64) ? 64 : rem;
         tu_cs_reserve_space(&cmd->cs, chunk + 3);
         tu_cs_emit_pkt7(&cmd->cs, CP_MEM_WRITE, chunk + 2);
         tu_cs_emit_qw(&cmd->cs, row_iova);
         for (uint32_t i = 0; i < chunk; i++)
            tu_cs_emit(&cmd->cs, packed);
         row_iova += (uint64_t)chunk * 4;
         rem -= chunk;
      }
   }
   tu_cs_emit_wfi(&cmd->cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdBlitImage(VkCommandBuffer commandBuffer,
                 VkImage srcImage, VkImageLayout srcImageLayout,
                 VkImage dstImage, VkImageLayout dstImageLayout,
                 uint32_t regionCount, const VkImageBlit *pRegions,
                 VkFilter filter)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_image *src = (struct tu5_image *)(uintptr_t)srcImage;
   struct tu5_image *dst = (struct tu5_image *)(uintptr_t)dstImage;
   if (!src || !src->iova || !dst || !dst->iova || src->bpp != 4 || dst->bpp != 4)
      return;

   for (uint32_t r = 0; r < regionCount; r++) {
      const VkImageBlit *reg = &pRegions[r];
      int32_t sx0 = reg->srcOffsets[0].x, sy0 = reg->srcOffsets[0].y;
      int32_t sw = reg->srcOffsets[1].x - sx0, sh = reg->srcOffsets[1].y - sy0;
      int32_t dx0 = reg->dstOffsets[0].x, dy0 = reg->dstOffsets[0].y;
      int32_t dw = reg->dstOffsets[1].x - dx0, dh = reg->dstOffsets[1].y - dy0;
      if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0)
         continue;

      for (int32_t y = 0; y < dh; y++) {
         int32_t sy = sy0 + (y * sh) / dh;
         for (int32_t x = 0; x < dw; x++) {
            int32_t sx = sx0 + (x * sw) / dw;
            uint64_t s_iova = src->iova + (uint64_t)sy * src->pitch + (uint64_t)sx * 4;
            uint64_t d_iova = dst->iova + (uint64_t)(dy0 + y) * dst->pitch + (uint64_t)(dx0 + x) * 4;
            tu_cs_reserve_space(&cmd->cs, 6);
            tu_cs_emit_pkt7(&cmd->cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(&cmd->cs, 0x00000000);
            tu_cs_emit_qw(&cmd->cs, d_iova);
            tu_cs_emit_qw(&cmd->cs, s_iova);
         }
      }
   }
   tu_cs_emit_wfi(&cmd->cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage image,
                              VkImageLayout imageLayout,
                              const VkClearDepthStencilValue *pDepthStencil,
                              uint32_t rangeCount,
                              const VkImageSubresourceRange *pRanges) {}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                        const VkClearAttachment *pAttachments, uint32_t rectCount,
                        const VkClearRect *pRects)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   st->last_emitted_gfx = NULL;
   if (!st->bound_fb || !st->bound_fb->color || !st->bound_fb->color->iova)
      return;

   struct tu5_image *img = st->bound_fb->color;
   struct tu5_image *dimg = st->bound_fb->depth;

   for (uint32_t a = 0; a < attachmentCount; a++) {
      VkImageAspectFlags aspect = pAttachments[a].aspectMask;
      if (aspect & VK_IMAGE_ASPECT_COLOR_BIT) {
         if (img->bpp != 4)
            continue;
         const VkClearColorValue *c = &pAttachments[a].clearValue.color;
         uint32_t r = (uint32_t)(CLAMP(c->float32[0], 0.0f, 1.0f) * 255.0f + 0.5f);
         uint32_t g = (uint32_t)(CLAMP(c->float32[1], 0.0f, 1.0f) * 255.0f + 0.5f);
         uint32_t b = (uint32_t)(CLAMP(c->float32[2], 0.0f, 1.0f) * 255.0f + 0.5f);
         uint32_t al = (uint32_t)(CLAMP(c->float32[3], 0.0f, 1.0f) * 255.0f + 0.5f);
         uint32_t packed = r | (g << 8) | (b << 16) | (al << 24);
         if (img->format == VK_FORMAT_B8G8R8A8_UNORM || img->format == VK_FORMAT_B8G8R8A8_SRGB)
            packed = b | (g << 8) | (r << 16) | (al << 24);

         if (st->gmem_active) {
            bool full_clear = false;
            if (rectCount == 1) {
               const VkRect2D *rc = &pRects[0].rect;
               uint32_t x0 = MAX2(0, rc->offset.x);
               uint32_t y0 = MAX2(0, rc->offset.y);
               uint32_t x1 = MIN2(img->width, x0 + rc->extent.width);
               uint32_t y1 = MIN2(img->height, y0 + rc->extent.height);
               full_clear = (x0 == 0 && y0 == 0 && x1 == img->width && y1 == img->height);
            }
            if (full_clear && st->gmem_draw_count == 0) {
               st->gmem_has_clear = true;
               st->gmem_force_load = false;
               st->gmem_clear_rgba = packed;
               continue;
            }
            tu_cs_end(&cmd->draw_cs);
            uint32_t end_entry = cmd->draw_cs.entry_count;
            uint32_t bin_end_entry = 0;
            if (st->gmem_binning) {
               tu_cs_end(&cmd->draw_epilogue_cs);
               bin_end_entry = cmd->draw_epilogue_cs.entry_count;
            }
            if (st->gmem_draw_count > 0 && end_entry > st->gmem_draw_start_entry) {
               tu5_emit_gmem_pass(cmd, st, st->gmem_draw_start_entry, end_entry,
                                  st->gmem_bin_start_entry, bin_end_entry);
            } else if (st->gmem_has_clear) {
               uint32_t rem = (img->pitch * img->height) / 4;
               if (!tu5_gpu_clear_u32(cmd, img->iova, rem, st->gmem_clear_rgba)) {
                  uint64_t iova = img->iova;
                  while (rem > 0) {
                     uint32_t chunk = (rem > 4096) ? 4096 : rem;
                     tu_cs_reserve_space(&cmd->cs, chunk + 3);
                     tu_cs_emit_pkt7(&cmd->cs, CP_MEM_WRITE, chunk + 2);
                     tu_cs_emit_qw(&cmd->cs, iova);
                     for (uint32_t k = 0; k < chunk; k++)
                        tu_cs_emit(&cmd->cs, st->gmem_clear_rgba);
                     iova += (uint64_t)chunk * 4;
                     rem -= chunk;
                  }
                  tu_cs_emit_wfi(&cmd->cs);
               }
            }
            st->gmem_has_clear = false;
            st->gmem_force_load = true;
            st->gmem_draw_count = 0;
            st->last_emitted_gfx = NULL;
            st->last_emitted_bin_gfx = NULL;
            tu_cs_end(&cmd->draw_cs);
            st->gmem_draw_start_entry = cmd->draw_cs.entry_count;
            if (st->gmem_binning) {
               tu_cs_end(&cmd->draw_epilogue_cs);
               st->gmem_bin_start_entry = cmd->draw_epilogue_cs.entry_count;
            }
         }

         for (uint32_t ri = 0; ri < rectCount; ri++) {
            const VkRect2D *rc = &pRects[ri].rect;
            uint32_t x0 = MAX2(0, rc->offset.x);
            uint32_t y0 = MAX2(0, rc->offset.y);
            uint32_t x1 = MIN2(img->width, x0 + rc->extent.width);
            uint32_t y1 = MIN2(img->height, y0 + rc->extent.height);
            if (x1 <= x0 || y1 <= y0)
               continue;
            if (x0 == 0 && x1 == img->width &&
                tu5_gpu_clear_u32(cmd, img->iova + (uint64_t)y0 * img->pitch,
                                  ((y1 - y0) * img->pitch) / 4, packed))
               continue;
            for (uint32_t y = y0; y < y1; y++) {
               uint64_t row = img->iova + (uint64_t)y * img->pitch + (uint64_t)x0 * 4;
               uint32_t rem = x1 - x0;
               while (rem > 0) {
                  uint32_t chunk = (rem > 64) ? 64 : rem;
                  tu_cs_reserve_space(&cmd->cs, chunk + 3);
                  tu_cs_emit_pkt7(&cmd->cs, CP_MEM_WRITE, chunk + 2);
                  tu_cs_emit_qw(&cmd->cs, row);
                  for (uint32_t k = 0; k < chunk; k++)
                     tu_cs_emit(&cmd->cs, packed);
                  row += (uint64_t)chunk * 4;
                  rem -= chunk;
               }
            }
         }
         tu_cs_emit_wfi(&cmd->cs);
      }

      if ((aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) && dimg && dimg->iova) {
         bool is_s8 = (dimg->format == VK_FORMAT_S8_UINT);
         bool is_d24s8 = (dimg->format == VK_FORMAT_D24_UNORM_S8_UINT ||
                          dimg->format == VK_FORMAT_X8_D24_UNORM_PACK32);
         uint8_t sref = (uint8_t)(pAttachments[a].clearValue.depthStencil.stencil & 0xffu);
         uint32_t sval = (uint32_t)sref * 0x01010101u;
         uint32_t dval = is_d24s8
            ? (((uint32_t)(CLAMP(pAttachments[a].clearValue.depthStencil.depth, 0.0f, 1.0f) * 16777215.0f + 0.5f) << 8) | sref)
            : (is_s8 ? sval : fui(pAttachments[a].clearValue.depthStencil.depth));
         uint32_t bpp = is_s8 ? 1u : 4u;

         for (uint32_t ri = 0; ri < rectCount; ri++) {
            const VkRect2D *rc = &pRects[ri].rect;
            uint32_t x0 = MAX2(0, rc->offset.x);
            uint32_t y0 = MAX2(0, rc->offset.y);
            uint32_t x1 = MIN2(dimg->width, x0 + rc->extent.width);
            uint32_t y1 = MIN2(dimg->height, y0 + rc->extent.height);
            if (x1 <= x0 || y1 <= y0)
               continue;
            if ((x0 == 0 && x1 == dimg->width) &&
                (is_s8 || (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || !is_d24s8)) {
               if (tu5_gpu_clear_u32(cmd, dimg->iova + (uint64_t)y0 * dimg->pitch,
                                     ((y1 - y0) * dimg->pitch) / 4, dval))
                  continue;
            }
            if (is_s8) {
               /* Align byte range to 4-byte dwords for CP_MEM_WRITE */
               uint32_t ax0 = x0 & ~3u;
               uint32_t ax1 = (x1 + 3u) & ~3u;
               if (ax1 > dimg->pitch) ax1 = dimg->pitch;
               uint32_t dw = (ax1 - ax0) / 4;
               for (uint32_t y = y0; y < y1; y++) {
                  uint64_t row = dimg->iova + (uint64_t)y * dimg->pitch + ax0;
                  uint32_t rem = dw;
                  while (rem > 0) {
                     uint32_t chunk = (rem > 64) ? 64 : rem;
                     tu_cs_reserve_space(&cmd->cs, chunk + 3);
                     tu_cs_emit_pkt7(&cmd->cs, CP_MEM_WRITE, chunk + 2);
                     tu_cs_emit_qw(&cmd->cs, row);
                     for (uint32_t k = 0; k < chunk; k++)
                        tu_cs_emit(&cmd->cs, sval);
                     row += (uint64_t)chunk * 4;
                     rem -= chunk;
                  }
               }
            } else {
               for (uint32_t y = y0; y < y1; y++) {
                  uint64_t row = dimg->iova + (uint64_t)y * dimg->pitch + (uint64_t)x0 * bpp;
                  uint32_t rem = x1 - x0;
                  while (rem > 0) {
                     uint32_t chunk = (rem > 64) ? 64 : rem;
                     tu_cs_reserve_space(&cmd->cs, chunk + 3);
                     tu_cs_emit_pkt7(&cmd->cs, CP_MEM_WRITE, chunk + 2);
                     tu_cs_emit_qw(&cmd->cs, row);
                     for (uint32_t k = 0; k < chunk; k++)
                        tu_cs_emit(&cmd->cs, dval);
                     row += (uint64_t)chunk * 4;
                     rem -= chunk;
                  }
               }
            }
         }
         tu_cs_emit_wfi(&cmd->cs);
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                        const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu5_cmd_state *st = tu5_get_cmd_state(cmd, false);
   if (st->gmem_active)
      return;

   struct tu_cs *cs = &cmd->cs;
   struct tu5_dev_res *dr = tu5_get_dev_res(cmd->device);
   pthread_mutex_lock(&dr->lock);
   if (!dr->flush_bo) {
      if (tu_bo_init_new(cmd->device, NULL, &dr->flush_bo, 4096,
                         TU_BO_ALLOC_INTERNAL_RESOURCE, "tu5_flush") != VK_SUCCESS)
         dr->flush_bo = NULL;
   }
   struct tu_bo *flush_bo = dr->flush_bo;
   pthread_mutex_unlock(&dr->lock);

   tu_cs_reserve_space(cs, 32);
   if (flush_bo) {
      uint64_t ts_iova = flush_bo->iova;
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT((enum vgt_event_type)A5XX_PC_CCU_FLUSH_COLOR_TS));
      tu_cs_emit_qw(cs, ts_iova);
      tu_cs_emit(cs, 0x00000001u);
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH_TS));
      tu_cs_emit_qw(cs, ts_iova + 8);
      tu_cs_emit(cs, 0x00000002u);
   } else {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH));
   }
   tu_cs_emit_pkt4(cs, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN_LO, 5);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0x00000012);
   tu_cs_emit_wfi(cs);
}

static VKAPI_ATTR void VKAPI_CALL
tu5_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                            uint32_t firstQuery, uint32_t queryCount,
                            VkBuffer dstBuffer, VkDeviceSize dstOffset,
                            VkDeviceSize stride, VkQueryResultFlags flags) {}

void
tu_a5xx_device_finish(struct tu_device *dev)
{
   if (!dev)
      return;

   pthread_mutex_lock(&g_tu5_dev_res_lock);
   for (uint32_t i = 0; i < g_tu5_dev_res_cnt; i++) {
      struct tu5_dev_res *r = &g_tu5_dev_res[i];
      if (r->dev != dev)
         continue;
      pthread_mutex_lock(&r->lock);
      if (r->flush_bo)
         tu_bo_finish(dev, r->flush_bo);
      if (r->blit_ts_bo)
         tu_bo_finish(dev, r->blit_ts_bo);
      if (r->dz_bo)
         tu_bo_finish(dev, r->dz_bo);
      for (int s = 0; s < 4; s++) {
         if (r->vsc_size_bo[s])
            tu_bo_finish(dev, r->vsc_size_bo[s]);
         if (r->vsc_pipe_bo[s])
            tu_bo_finish(dev, r->vsc_pipe_bo[s]);
      }
      if (r->clr_param)
         tu_bo_finish(dev, r->clr_param);
      if (r->cp_param)
         tu_bo_finish(dev, r->cp_param);
      if (r->cpb_param)
         tu_bo_finish(dev, r->cpb_param);
      if (r->nv12_param)
         tu_bo_finish(dev, r->nv12_param);
      r->flush_bo = NULL;
      r->blit_ts_bo = NULL;
      r->dz_bo = NULL;
      for (int s = 0; s < 4; s++) {
         r->vsc_size_bo[s] = NULL;
         r->vsc_pipe_bo[s] = NULL;
      }
      r->clr_pipe = NULL;
      r->clr_param = NULL;
      r->cp_pipe = NULL;
      r->cp_param = NULL;
      r->cpb_pipe = NULL;
      r->cpb_param = NULL;
      r->nv12_pipe = NULL;
      r->nv12_param = NULL;
      r->dev = NULL;
      pthread_mutex_unlock(&r->lock);
      __atomic_add_fetch(&g_tu5_dev_res_gen, 1, __ATOMIC_RELEASE);
   }
   pthread_mutex_unlock(&g_tu5_dev_res_lock);

   pthread_mutex_lock(&g_tu5_sh_cache_lock);
   for (uint32_t i = 0; i < g_tu5_sh_cache_cnt; i++) {
      struct tu5_sh_cache_entry *e = &g_tu5_sh_cache[i];
      if (e->dev == dev) {
         if (e->bo)
            tu_bo_finish(dev, e->bo);
         if (e->bin_bo)
            tu_bo_finish(dev, e->bin_bo);
         e->bo = NULL;
         e->bin_bo = NULL;
         e->shader = NULL;
         e->variant = NULL;
         e->dev = NULL;
      }
   }
   pthread_mutex_unlock(&g_tu5_sh_cache_lock);
}

void
tu_a5xx_override_entrypoints(struct vk_device_dispatch_table *table)
{
   table->BeginCommandBuffer = tu5_BeginCommandBuffer;
   table->EndCommandBuffer = tu5_EndCommandBuffer;
   table->ResetCommandBuffer = tu5_ResetCommandBuffer;
   table->FreeCommandBuffers = tu5_FreeCommandBuffers;
   table->CmdExecuteCommands = tu5_CmdExecuteCommands;
   table->CmdFillBuffer = tu5_CmdFillBuffer;
   table->CmdCopyBuffer = tu5_CmdCopyBuffer;
   table->CmdCopyBufferToImage = tu5_CmdCopyBufferToImage;
   table->CmdCopyImageToBuffer = tu5_CmdCopyImageToBuffer;
   table->CmdCopyImage = tu5_CmdCopyImage;
   table->CreateDescriptorSetLayout = tu5_CreateDescriptorSetLayout;
   table->DestroyDescriptorSetLayout = tu5_DestroyDescriptorSetLayout;
   table->CreatePipelineLayout = tu5_CreatePipelineLayout;
   table->DestroyPipelineLayout = tu5_DestroyPipelineLayout;
   table->CreateDescriptorPool = tu5_CreateDescriptorPool;
   table->DestroyDescriptorPool = tu5_DestroyDescriptorPool;
   table->AllocateDescriptorSets = tu5_AllocateDescriptorSets;
   table->FreeDescriptorSets = tu5_FreeDescriptorSets;
   table->UpdateDescriptorSets = tu5_UpdateDescriptorSets;
   table->CreateComputePipelines = tu5_CreateComputePipelines;
   table->CreateGraphicsPipelines = tu5_CreateGraphicsPipelines;
   table->DestroyPipeline = tu5_DestroyPipeline;
   table->CmdBindPipeline = tu5_CmdBindPipeline;
   table->CmdBindDescriptorSets = tu5_CmdBindDescriptorSets;
   table->CmdBindVertexBuffers = tu5_CmdBindVertexBuffers;
   table->CmdBindIndexBuffer = tu5_CmdBindIndexBuffer;
   table->CmdPushConstants = tu5_CmdPushConstants;
   table->CmdSetViewport = tu5_CmdSetViewport;
   table->CmdSetScissor = tu5_CmdSetScissor;
   table->CmdSetBlendConstants = tu5_CmdSetBlendConstants;
   table->CmdSetStencilReference = tu5_CmdSetStencilReference;
   table->CmdSetCullMode = tu5_CmdSetCullMode;
   table->CmdSetFrontFace = tu5_CmdSetFrontFace;
   table->CmdSetDepthTestEnable = tu5_CmdSetDepthTestEnable;
   table->CmdSetDepthWriteEnable = tu5_CmdSetDepthWriteEnable;
   table->CreateSampler = tu5_CreateSampler;
   table->DestroySampler = tu5_DestroySampler;
   table->CmdDispatch = tu5_CmdDispatch;
   table->CreateImage = tu5_CreateImage;
   table->DestroyImage = tu5_DestroyImage;
   table->GetSwapchainGrallocUsageANDROID = tu5_GetSwapchainGrallocUsageANDROID;
   table->GetSwapchainGrallocUsage2ANDROID = tu5_GetSwapchainGrallocUsage2ANDROID;
   table->GetImageMemoryRequirements = tu5_GetImageMemoryRequirements;
   table->GetImageMemoryRequirements2 = tu5_GetImageMemoryRequirements2;
   table->BindImageMemory = tu5_BindImageMemory;
   table->BindImageMemory2 = tu5_BindImageMemory2;
   table->CreateImageView = tu5_CreateImageView;
   table->DestroyImageView = tu5_DestroyImageView;
   table->CreateRenderPass = tu5_CreateRenderPass;
   table->CreateRenderPass2 = tu5_CreateRenderPass2;
   table->DestroyRenderPass = tu5_DestroyRenderPass;
   table->CreateFramebuffer = tu5_CreateFramebuffer;
   table->DestroyFramebuffer = tu5_DestroyFramebuffer;
   table->CmdBeginRenderPass = tu5_CmdBeginRenderPass;
   table->CmdBeginRenderPass2 = tu5_CmdBeginRenderPass2;
   table->CmdEndRenderPass = tu5_CmdEndRenderPass;
   table->CmdEndRenderPass2 = tu5_CmdEndRenderPass2;
   table->CmdBeginRendering = tu5_CmdBeginRendering;
   table->CmdEndRendering = tu5_CmdEndRendering;
   table->CmdDraw = tu5_CmdDraw;
   table->CmdDrawIndexed = tu5_CmdDrawIndexed;
   table->CmdDrawIndirect = tu5_CmdDrawIndirect;
   table->CmdDrawIndexedIndirect = tu5_CmdDrawIndexedIndirect;
   table->CmdDispatchIndirect = tu5_CmdDispatchIndirect;
   table->CmdUpdateBuffer = tu5_CmdUpdateBuffer;
   table->CmdClearColorImage = tu5_CmdClearColorImage;
   table->CmdBlitImage = tu5_CmdBlitImage;
   table->CmdResolveImage = tu5_CmdResolveImage;
   table->CmdClearDepthStencilImage = tu5_CmdClearDepthStencilImage;
   table->CmdClearAttachments = tu5_CmdClearAttachments;
   table->CmdPipelineBarrier2 = tu5_CmdPipelineBarrier2;
   table->CmdCopyQueryPoolResults = tu5_CmdCopyQueryPoolResults;
}
