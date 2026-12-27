/*
 * Self-contained ReShade Add-on: Linear OpenEXR (.exr) Frame Capture
 *
 * Captures the current swapchain backbuffer (HDR10 PQ / scRGB / SDR) and saves
 * an uncompressed 32-bit float linear OpenEXR file ready for Darktable + Spektrafilm.
 *
 * Works with ReShade 6.x (Vulkan, DX11, DX12) with zero external dependencies.
 * Compile as a 64-bit DLL and rename the output to `exr_capture.addon64`.
 *
 * Example MSVC build command (from "x64 Native Tools Command Prompt for VS"):
 *   cl /std:c++17 /O2 /LD /EHsc /I"path\to\reshade\include" /I"path\to\imgui" ^
 *      exr_capture_addon.cpp /Fe:exr_capture.addon64 user32.lib
 */

#define ImTextureID ImU64

#include <reshade.hpp>
#include <imgui.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <Windows.h>

extern "C" __declspec(dllexport) const char* NAME = "Linear EXR Capture";
extern "C" __declspec(dllexport) const char* DESCRIPTION =
    "Captures HDR10/scRGB/SDR frames directly to uncompressed 32-bit float linear OpenEXR (.exr) files.";

namespace {

// -----------------------------------------------------------------------------
// User-configurable state
// -----------------------------------------------------------------------------
std::atomic<bool> g_capture_requested{false};
int g_hotkey_vk = VK_F11;
float g_paper_white_nits = 203.0f;  // Used to normalize HDR10 PQ captures so paper white = 1.0
bool g_key_was_down = false;
char g_output_dir[512] = "exr_captures";
std::string g_last_status = "Ready. Press F11 or click 'Capture EXR'.";

// -----------------------------------------------------------------------------
// Color & format conversion helpers
// -----------------------------------------------------------------------------

// IEEE 754 half-precision (float16) to single-precision (float32)
float HalfToFloat(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;

  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      // Subnormal number
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }

  float result;
  std::memcpy(&result, &out, sizeof(result));
  return result;
}

// ST 2084 (PQ) EOTF: converts [0, 1] PQ signal to absolute nits [0, 10000]
float DecodePQToNits(float pq) {
  pq = std::clamp(pq, 0.0f, 1.0f);
  constexpr float m1 = 2610.0f / 16384.0f;
  constexpr float m2 = (2523.0f / 4096.0f) * 128.0f;
  constexpr float c1 = 3424.0f / 4096.0f;
  constexpr float c2 = (2413.0f / 4096.0f) * 32.0f;
  constexpr float c3 = (2392.0f / 4096.0f) * 32.0f;

  float p = std::pow(pq, 1.0f / m2);
  float num = std::max(p - c1, 0.0f);
  float den = c2 - c3 * p;
  if (den <= 0.0f) return 0.0f;
  return std::pow(num / den, 1.0f / m1) * 10000.0f;
}

// BT.2020 linear to Rec.709 (sRGB) linear (used when converting HDR10 PQ captures)
void BT2020ToBT709(float& r, float& g, float& b) {
  float out_r =  1.6604910f * r - 0.5876411f * g - 0.0728499f * b;
  float out_g = -0.1245505f * r + 1.1328999f * g - 0.0083494f * b;
  float out_b = -0.0181508f * r - 0.1005789f * g + 1.1187297f * b;
  r = out_r;
  g = out_g;
  b = out_b;
}

// Standard sRGB EOTF for 8-bit SDR fallback
float SRGBToLinear(float c) {
  c = std::clamp(c, 0.0f, 1.0f);
  return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// -----------------------------------------------------------------------------
// Minimal zero-dependency OpenEXR writer (uncompressed 32-bit float scanlines)
// -----------------------------------------------------------------------------
template <typename T>
void WriteLE(std::ofstream& f, T value) {
  f.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void WriteHeaderAttr(std::ofstream& f, const char* name, const char* type, const void* data, uint32_t size) {
  f.write(name, std::strlen(name) + 1);
  f.write(type, std::strlen(type) + 1);
  WriteLE<uint32_t>(f, size);
  f.write(reinterpret_cast<const char*>(data), size);
}

bool WriteLinearEXR(
    const std::filesystem::path& filepath,
    uint32_t width,
    uint32_t height,
    const std::vector<float>& r_plane,
    const std::vector<float>& g_plane,
    const std::vector<float>& b_plane) {
  std::ofstream out(filepath, std::ios::binary);
  if (!out.is_open()) return false;

  // OpenEXR magic number & version (2, single-part scanline)
  WriteLE<uint32_t>(out, 20000630u);
  WriteLE<uint32_t>(out, 2u);

  // Channels list (MUST be sorted alphabetically: B, G, R)
  std::vector<uint8_t> chlist;
  auto push_channel = [&](const char* name) {
    for (const char* p = name; *p; ++p) chlist.push_back(static_cast<uint8_t>(*p));
    chlist.push_back(0);  // null terminator
    int32_t pixel_type = 2;  // FLOAT (32-bit)
    chlist.insert(chlist.end(), reinterpret_cast<uint8_t*>(&pixel_type),
                  reinterpret_cast<uint8_t*>(&pixel_type) + 4);
    chlist.push_back(0);  // pLinear
    chlist.push_back(0); chlist.push_back(0); chlist.push_back(0);  // reserved
    int32_t sampling = 1;
    chlist.insert(chlist.end(), reinterpret_cast<uint8_t*>(&sampling),
                  reinterpret_cast<uint8_t*>(&sampling) + 4);
    chlist.insert(chlist.end(), reinterpret_cast<uint8_t*>(&sampling),
                  reinterpret_cast<uint8_t*>(&sampling) + 4);
  };
  push_channel("B");
  push_channel("G");
  push_channel("R");
  chlist.push_back(0);  // end of chlist
  WriteHeaderAttr(out, "channels", "chlist", chlist.data(), static_cast<uint32_t>(chlist.size()));

  uint8_t compression = 0;  // NO_COMPRESSION
  WriteHeaderAttr(out, "compression", "compression", &compression, 1);

  int32_t box[4] = {0, 0, static_cast<int32_t>(width) - 1, static_cast<int32_t>(height) - 1};
  WriteHeaderAttr(out, "dataWindow", "box2i", box, sizeof(box));
  WriteHeaderAttr(out, "displayWindow", "box2i", box, sizeof(box));

  uint8_t line_order = 0;  // INCREASING_Y
  WriteHeaderAttr(out, "lineOrder", "lineOrder", &line_order, 1);

  float par = 1.0f;
  WriteHeaderAttr(out, "pixelAspectRatio", "float", &par, sizeof(par));

  float win_center[2] = {0.0f, 0.0f};
  WriteHeaderAttr(out, "screenWindowCenter", "v2f", win_center, sizeof(win_center));

  float win_width = 1.0f;
  WriteHeaderAttr(out, "screenWindowWidth", "float", &win_width, sizeof(win_width));

  // End of header
  uint8_t end_byte = 0;
  out.write(reinterpret_cast<const char*>(&end_byte), 1);

  // Write scanline offset table
  uint64_t table_end = static_cast<uint64_t>(out.tellp()) + static_cast<uint64_t>(height) * sizeof(uint64_t);
  uint64_t scanline_bytes = static_cast<uint64_t>(width) * 3u * sizeof(float);
  uint64_t chunk_bytes = 8u + scanline_bytes;

  for (uint32_t y = 0; y < height; ++y) {
    WriteLE<uint64_t>(out, table_end + static_cast<uint64_t>(y) * chunk_bytes);
  }

  // Write planar scanlines: B, then G, then R
  for (uint32_t y = 0; y < height; ++y) {
    WriteLE<int32_t>(out, static_cast<int32_t>(y));
    WriteLE<int32_t>(out, static_cast<int32_t>(scanline_bytes));
    size_t row_offset = static_cast<size_t>(y) * width;
    out.write(reinterpret_cast<const char*>(b_plane.data() + row_offset), width * sizeof(float));
    out.write(reinterpret_cast<const char*>(g_plane.data() + row_offset), width * sizeof(float));
    out.write(reinterpret_cast<const char*>(r_plane.data() + row_offset), width * sizeof(float));
  }

  return out.good();
}

std::string MakeTimestampFilename() {
  auto now = std::chrono::system_clock::now();
  std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
  localtime_s(&tm_buf, &t);

  std::ostringstream oss;
  oss << "RDR2_linear_" << std::put_time(&tm_buf, "%Y%m%d_%H%M%S") << ".exr";
  return oss.str();
}

// -----------------------------------------------------------------------------
// ReShade capture event
// -----------------------------------------------------------------------------
void CaptureBackbufferToEXR(reshade::api::command_queue* queue, reshade::api::swapchain* swapchain) {
  reshade::api::device* device = swapchain->get_device();
  reshade::api::resource backbuffer = swapchain->get_current_back_buffer();
  reshade::api::resource_desc desc = device->get_resource_desc(backbuffer);

  const uint32_t width = desc.texture.width;
  const uint32_t height = desc.texture.height;
  const reshade::api::format format = desc.texture.format;

  // Only support common HDR/SDR backbuffer formats
  bool is_pq10 = (format == reshade::api::format::r10g10b10a2_unorm);
  bool is_fp16 = (format == reshade::api::format::r16g16b16a16_float);
  bool is_bgra8 = (format == reshade::api::format::b8g8r8a8_unorm ||
                   format == reshade::api::format::b8g8r8a8_unorm_srgb);
  bool is_rgba8 = (format == reshade::api::format::r8g8b8a8_unorm ||
                   format == reshade::api::format::r8g8b8a8_unorm_srgb);

  if (!is_pq10 && !is_fp16 && !is_bgra8 && !is_rgba8) {
    g_last_status = "Unsupported backbuffer format (" + std::to_string(static_cast<int>(format)) + ").";
    return;
  }

  // Create CPU-readable staging texture matching the backbuffer
  reshade::api::resource_desc staging_desc(
      width, height, 1, 1, format, 1,
      reshade::api::memory_heap::gpu_to_cpu,
      reshade::api::resource_usage::copy_dest);

  reshade::api::resource staging = {0};
  if (!device->create_resource(staging_desc, nullptr, reshade::api::resource_usage::copy_dest, &staging)) {
    g_last_status = "Failed to create staging texture.";
    return;
  }

  // Copy backbuffer -> staging texture
  reshade::api::command_list* cmd_list = queue->get_immediate_command_list();
  cmd_list->barrier(backbuffer, reshade::api::resource_usage::present, reshade::api::resource_usage::copy_source);
  cmd_list->copy_resource(backbuffer, staging);
  cmd_list->barrier(backbuffer, reshade::api::resource_usage::copy_source, reshade::api::resource_usage::present);
  queue->flush_immediate_command_list();
  queue->wait_idle();

  // Map staging memory
  reshade::api::subresource_data mapped{};
  if (!device->map_texture_region(staging, 0, nullptr, reshade::api::map_access::read_only, &mapped)) {
    device->destroy_resource(staging);
    g_last_status = "Failed to map staging texture.";
    return;
  }

  // Decode into planar linear Rec.709 RGB float buffers
  const size_t pixel_count = static_cast<size_t>(width) * height;
  std::vector<float> r_plane(pixel_count), g_plane(pixel_count), b_plane(pixel_count);
  const float inv_paper_white = (g_paper_white_nits > 0.0f) ? (1.0f / g_paper_white_nits) : (1.0f / 203.0f);

  const uint8_t* base = static_cast<const uint8_t*>(mapped.data);
  for (uint32_t y = 0; y < height; ++y) {
    const uint8_t* row = base + static_cast<size_t>(y) * mapped.row_pitch;
    size_t dst_row = static_cast<size_t>(y) * width;

    for (uint32_t x = 0; x < width; ++x) {
      float r = 0.0f, g = 0.0f, b = 0.0f;

      if (is_pq10) {
        uint32_t packed = reinterpret_cast<const uint32_t*>(row)[x];
        float pq_r = static_cast<float>((packed >> 0) & 0x3FFu) / 1023.0f;
        float pq_g = static_cast<float>((packed >> 10) & 0x3FFu) / 1023.0f;
        float pq_b = static_cast<float>((packed >> 20) & 0x3FFu) / 1023.0f;

        // Decode ST 2084 PQ -> linear nits -> normalized Rec.709
        r = DecodePQToNits(pq_r) * inv_paper_white;
        g = DecodePQToNits(pq_g) * inv_paper_white;
        b = DecodePQToNits(pq_b) * inv_paper_white;
        BT2020ToBT709(r, g, b);
      } else if (is_fp16) {
        const uint16_t* px = reinterpret_cast<const uint16_t*>(row) + x * 4;
        // scRGB is already linear Rec.709
        r = HalfToFloat(px[0]);
        g = HalfToFloat(px[1]);
        b = HalfToFloat(px[2]);
      } else if (is_bgra8) {
        const uint8_t* px = row + x * 4;
        b = SRGBToLinear(px[0] / 255.0f);
        g = SRGBToLinear(px[1] / 255.0f);
        r = SRGBToLinear(px[2] / 255.0f);
      } else if (is_rgba8) {
        const uint8_t* px = row + x * 4;
        r = SRGBToLinear(px[0] / 255.0f);
        g = SRGBToLinear(px[1] / 255.0f);
        b = SRGBToLinear(px[2] / 255.0f);
      }

      r_plane[dst_row + x] = r;
      g_plane[dst_row + x] = g;
      b_plane[dst_row + x] = b;
    }
  }

  device->unmap_texture_region(staging, 0);
  device->destroy_resource(staging);

  // Save to disk
  std::filesystem::path dir(g_output_dir);
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  std::filesystem::path out_path = dir / MakeTimestampFilename();

  if (WriteLinearEXR(out_path, width, height, r_plane, g_plane, b_plane)) {
    g_last_status = "Saved: " + out_path.string();
  } else {
    g_last_status = "Failed to write file: " + out_path.string();
  }
}

void OnPresent(
    reshade::api::command_queue* queue,
    reshade::api::swapchain* swapchain,
    const reshade::api::rect*,
    const reshade::api::rect*,
    uint32_t,
    const reshade::api::rect*) {
  // Poll hotkey (edge-triggered)
  bool key_down = (GetAsyncKeyState(g_hotkey_vk) & 0x8000) != 0;
  if (key_down && !g_key_was_down) {
    g_capture_requested.store(true);
  }
  g_key_was_down = key_down;

  if (g_capture_requested.exchange(false)) {
    try {
      CaptureBackbufferToEXR(queue, swapchain);
    } catch (const std::exception& e) {
      g_last_status = std::string("Capture error: ") + e.what();
    }
  }
}

// -----------------------------------------------------------------------------
// ReShade ImGui Overlay
// -----------------------------------------------------------------------------
void DrawSettingsOverlay(reshade::api::effect_runtime*) {
  ImGui::TextUnformatted("Linear OpenEXR Frame Capture (Darktable / Spektrafilm)");
  ImGui::Separator();

  ImGui::InputText("Output Folder", g_output_dir, sizeof(g_output_dir));
  ImGui::SliderFloat("Paper White (nits)", &g_paper_white_nits, 80.0f, 500.0f, "%.0f nits");
  ImGui::TextDisabled("Matches RenoDX Game Brightness when using HDR10 PQ.");

  if (ImGui::Button("Capture EXR Now (F11)")) {
    g_capture_requested.store(true);
  }

  ImGui::Spacing();
  ImGui::TextWrapped("%s", g_last_status.c_str());
}

}  // namespace

BOOL APIENTRY DllMain(HMODULE h_module, DWORD fdw_reason, LPVOID) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH:
      if (!reshade::register_addon(h_module)) return FALSE;
      reshade::register_event<reshade::addon_event::present>(OnPresent);
      reshade::register_overlay(nullptr, DrawSettingsOverlay);
      break;
    case DLL_PROCESS_DETACH:
      reshade::unregister_overlay(nullptr, DrawSettingsOverlay);
      reshade::unregister_event<reshade::addon_event::present>(OnPresent);
      reshade::unregister_addon(h_module);
      break;
  }
  return TRUE;
}