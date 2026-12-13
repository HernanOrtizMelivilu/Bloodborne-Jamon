// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: graphics switches applied while the game runs. The community patches behind depth of
// field, chromatic aberration, model detail and camera auto rotation (patches/Bloodborne.xml)
// change instructions the game runs every frame, so they can change at any time: this file
// writes them (instead of patches.py at start) and follows bbport.ini's values, whichever menu
// changes them (the game's PC pages, the Insert menu, the launcher's file).
//
// Every write fits one atomic store (8 bytes in an aligned quadword, or 16 with cmpxchg16b), so
// a game thread running the code sees either the old or the new instructions, never a mix. Each
// site's bytes are checked first: a game other than 1.09, or a mod that changed them, leaves
// that switch to a restart, as before.

#include "bbport_settings.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

// One write: `size` bytes (2, 8 or 16) at image offset `offset`, aligned so that it is one
// atomic store; `original` the 1.09 bytes there.
struct Site {
    uint32_t offset;
    uint8_t size;
    std::array<uint8_t, 16> original;
};

// Depth of field: `cmp dword [rbx+0x1ac], 0` before the je that skips the pass becomes
// `cmp eax, eax` (always skip); the 16-byte block keeps the call before it and the je.
constexpr Site DofSite{0x21D7BB0, 16, {0xe8, 0xeb, 0xb8, 0x9d, 0xfe, 0x83, 0xbb, 0xac, 0x01, 0x00,
                                      0x00, 0x00, 0x0f, 0x84, 0xde, 0x00}};
constexpr uint8_t DofOff[7] = {0x39, 0xc0, 0x0f, 0x1f, 0x44, 0x00, 0x00};
// Chromatic aberration: the strength copied into the frame's parameters each frame is loaded as
// 0 (`mov eax, [rbp-0xa70]` becomes `mov eax, 0; nop`).
constexpr Site ChromaticSite{0x229FAA8, 8, {0x8b, 0x85, 0x90, 0xf5, 0xff, 0xff, 0x89, 0x83}};
constexpr uint8_t ChromaticOff[6] = {0xb8, 0x00, 0x00, 0x00, 0x00, 0x90};
// Model detail: each model's level adds the game's global bias (`mov ecx, [rip+...]`); a fixed
// bias replaces it (`mov ecx, lod; nop`), as the Model LOD patches do.
constexpr Site LodSite{0x1D6FC08, 8, {0x00, 0x8b, 0x0d, 0x11, 0x81, 0x81, 0x03, 0x03}};
// Camera auto rotation: four 9-byte stores of the camera's turn while moving; `jmp +7` over
// each (the patch fills them with nops).
constexpr Site RotationSites[] = {
    {0x143C6E8, 2, {0xc4, 0xc1}}, {0x143C984, 2, {0xc4, 0xc1}},
    {0x143DDE6, 2, {0xc4, 0xc1}}, {0x143C870, 2, {0xc4, 0xc1}},
};
constexpr uint8_t RotationOff[2] = {0xeb, 0x07};

unsigned char* image;
bool writable; // before the code is protected (bbgpu_pc_menu_prepare)

// The bytes a switch wants at `site`: the original with `change` over it from `at`.
std::array<uint8_t, 16> With(const Site& site, const uint8_t* change, size_t size, size_t at) {
    auto bytes = site.original;
    std::memcpy(bytes.data() + at, change, size);
    return bytes;
}

bool Matches(const Site& site, const std::array<uint8_t, 16>& bytes) {
    return std::memcmp(image + site.offset, bytes.data(), site.size) == 0;
}

void Store(const Site& site, const std::array<uint8_t, 16>& bytes) {
    unsigned char* at = image + site.offset;
    if (writable) {
        std::memcpy(at, bytes.data(), site.size);
        return;
    }
    // The quadword (or 16 bytes) holding the site, its other bytes as they are.
    const uintptr_t start = reinterpret_cast<uintptr_t>(at) & ~uintptr_t(site.size > 8 ? 15 : 7);
#ifdef _WIN32
    DWORD old = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(start), 16, PAGE_EXECUTE_READWRITE, &old)) {
        std::printf("Live settings: cannot write the code at image offset %#x (%lu)\n", site.offset,
                    GetLastError());
        return;
    }
#else
    const uintptr_t page = start & ~uintptr_t(sysconf(_SC_PAGESIZE) - 1);
    mprotect(reinterpret_cast<void*>(page), (start + 16 - page), PROT_READ | PROT_WRITE | PROT_EXEC);
#endif
    if (site.size > 8) {
        auto* block = reinterpret_cast<unsigned __int128*>(start);
        unsigned __int128 expected = *block, desired;
        do {
            desired = expected;
            std::memcpy(reinterpret_cast<unsigned char*>(&desired) + (uintptr_t(at) - start), bytes.data(),
                        site.size);
            // lock cmpxchg16b: the 16 bytes change in one store.
            bool done;
            uint64_t lo = uint64_t(expected), hi = uint64_t(expected >> 64);
            asm volatile("lock cmpxchg16b %1"
                         : "=@ccz"(done), "+m"(*block), "+a"(lo), "+d"(hi)
                         : "b"(uint64_t(desired)), "c"(uint64_t(desired >> 64))
                         : "memory");
            if (done) break;
            expected = (unsigned __int128)hi << 64 | lo;
        } while (true);
    } else {
        auto* word = reinterpret_cast<uint64_t*>(start);
        uint64_t value = __atomic_load_n(word, __ATOMIC_RELAXED);
        std::memcpy(reinterpret_cast<unsigned char*>(&value) + (uintptr_t(at) - start), bytes.data(), site.size);
        __atomic_store_n(word, value, __ATOMIC_SEQ_CST);
    }
#ifdef _WIN32
    VirtualProtect(reinterpret_cast<void*>(start), 16, old, &old);
    FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(start), 16);
#else
    mprotect(reinterpret_cast<void*>(page), (start + 16 - page), PROT_READ | PROT_EXEC);
#endif
}

// A live switch: its sites, and the bytes each takes for a value. `ok` once its sites held the
// 1.09 bytes (or this file's own) at start.
struct Switch {
    const char* name;
    bool ok = false;
    int applied = 0x7fffffff;
};

int EffectIndex(const char* key) {
    for (int e = 0; e < BbSettings::EffectCount; ++e) {
        if (!std::strcmp(BbSettings::Effects[e].key, key)) return e;
    }
    return -1;
}

Switch dof{"depth of field"}, chromatic{"chromatic aberration"}, lod{"model detail"},
    rotation{"camera auto rotation"};
int dof_index, chromatic_index, rotation_index;

std::array<uint8_t, 16> DofBytes(int on) {
    return on ? DofSite.original : With(DofSite, DofOff, sizeof(DofOff), 5);
}
std::array<uint8_t, 16> ChromaticBytes(int on) {
    return on ? ChromaticSite.original : With(ChromaticSite, ChromaticOff, sizeof(ChromaticOff), 0);
}
std::array<uint8_t, 16> LodBytes(int level) {
    if (level == 0) return LodSite.original;
    uint8_t change[6] = {0xb9, 0, 0, 0, 0, 0x90};
    const int32_t value = level;
    std::memcpy(change + 1, &value, 4);
    return With(LodSite, change, sizeof(change), 1);
}
std::array<uint8_t, 16> RotationBytes(const Site& site, int no_rotation) {
    return no_rotation ? With(site, RotationOff, sizeof(RotationOff), 0) : site.original;
}

// The sites hold one of the switch's states: the 1.09 code, or what this file writes.
bool Known(const Site& site, std::array<uint8_t, 16> (*bytes)(int), const int* values, int count) {
    for (int i = 0; i < count; ++i) {
        if (Matches(site, bytes(values[i]))) return true;
    }
    return false;
}

void Check() {
    static constexpr int OnOff[] = {0, 1};
    static constexpr int Levels[] = {-2, -1, 0, 1, 2};
    dof.ok = dof_index >= 0 && Known(DofSite, DofBytes, OnOff, 2);
    chromatic.ok = chromatic_index >= 0 && Known(ChromaticSite, ChromaticBytes, OnOff, 2);
    lod.ok = Known(LodSite, LodBytes, Levels, 5);
    rotation.ok = rotation_index >= 0;
    for (const Site& site : RotationSites) {
        rotation.ok &= Matches(site, site.original) || Matches(site, RotationBytes(site, 1));
    }
    for (const Switch* s : {&dof, &chromatic, &lod, &rotation}) {
        if (!s->ok) std::printf("Live settings: %s: unexpected code, it applies after a restart\n", s->name);
    }
}

// Writes what changed since the last call; `log` prints it.
void Apply(bool log) {
    const auto& s = BbSettings::Get();
    auto follow = [log](Switch& sw, int value, auto&& write) {
        if (!sw.ok || sw.applied == value) return;
        write(value);
        if (log && sw.applied != 0x7fffffff) std::printf("Live settings: %s %d\n", sw.name, value);
        sw.applied = value;
    };
    follow(dof, int(s.effects[dof_index].load()), [](int v) { Store(DofSite, DofBytes(v)); });
    follow(chromatic, int(s.effects[chromatic_index].load()),
           [](int v) { Store(ChromaticSite, ChromaticBytes(v)); });
    follow(lod, s.model_lod.load(), [](int v) { Store(LodSite, LodBytes(v)); });
    follow(rotation, int(s.effects[rotation_index].load()), [](int v) {
        for (const Site& site : RotationSites) Store(site, RotationBytes(site, v));
    });
}

} // namespace

namespace BbLive {

// The switches this file applies (patches.py leaves them out): a change needs no restart.
bool IsLive(const char* key) {
    static const bool enabled = [] {
        const char* env = std::getenv("BB_LIVE_SETTINGS");
        return !(env && env[0] == '0');
    }();
    return enabled && (!std::strcmp(key, "effect_dof") || !std::strcmp(key, "effect_chromatic_aberration") ||
           !std::strcmp(key, "tweak_no_camera_rotation") || !std::strcmp(key, "model_lod"));
}

} // namespace BbLive

// After the patches, before the code is protected (bbgpu_pc_menu_prepare): checks the sites,
// writes the saved values, then follows changes from a thread.
extern "C" void bbgpu_live_patches_prepare(unsigned char* base) {
    if (const char* env = std::getenv("BB_LIVE_SETTINGS"); env && env[0] == '0') return;
    image = base;
    dof_index = EffectIndex("effect_dof");
    chromatic_index = EffectIndex("effect_chromatic_aberration");
    rotation_index = EffectIndex("tweak_no_camera_rotation");
    Check();
    writable = true;
    Apply(false);
    writable = false;
    std::printf("Live settings: depth of field, chromatic aberration, model detail and camera auto "
                "rotation change while playing\n");
    std::thread([] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            Apply(true);
        }
    }).detach();
}
