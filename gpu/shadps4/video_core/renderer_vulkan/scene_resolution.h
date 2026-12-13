// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace Vulkan::SceneResolution {
struct Size {
    uint32_t width = 1920, height = 1080;
    bool operator==(const Size&) const = default;
};
inline Size ForPreset(int preset, Size output = {}) {
    // Even dimensions for half-resolution effects; match the preset labels exactly.
    constexpr std::array<double, 5> scales{1.0, 1.5, 1.7, 2.0, 3.0};
    const double scale = scales[std::clamp(preset, 0, 4)];
    return {uint32_t(std::max(1l, std::lround(output.width / scale / 2)) * 2),
            uint32_t(std::max(1l, std::lround(output.height / scale / 2)) * 2)};
}
/// The game's own scene size on the live path: 1920x1080, or (ultrawide) the wider scene
/// run.py patches the game to draw (BB_LIVE_SCENE_RES, the HUD canvas, e.g. 2580x1080). Host
/// proxies of its targets take the preset's size; its half (the post-processing chain) too.
inline Size Guest() {
    static const Size guest = [] {
        Size s{};
        if (const char* env = std::getenv("BB_LIVE_SCENE_RES")) {
            unsigned w = 0, h = 0;
            if (std::sscanf(env, "%ux%u", &w, &h) == 2 && w >= 640 && h >= 360 && w % 2 == 0 &&
                h % 2 == 0) {
                s = {w, h};
            }
        }
        return s;
    }();
    return guest;
}
constexpr uint32_t Pack(Size size) { return size.width | (size.height << 16); }
constexpr Size Unpack(uint32_t packed) {
    return packed ? Size{packed & 65535u, packed >> 16} : Size{};
}
// A proxy and the guest-size image hold the same logical surface. Native shader reads
// need a resolve after proxy writes; native writes invalidate the cached proxy.
struct Coherence {
    bool valid = false, dirty = false;
    void ProxyWrite() { valid = dirty = true; }
    void CopiedToProxy() { valid = true; dirty = false; }
    void Resolved() { dirty = false; }
    void NativeWrite() { valid = dirty = false; }
};
} // namespace Vulkan::SceneResolution
