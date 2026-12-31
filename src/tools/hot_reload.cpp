#include "ooovio/hot_reload.h"
#include "ue/Hash/Blake3.h"
#include "ooovio/rhi.h"
#include "ooovio/telemetry.h"
#include "ooovio/builder.h"
#include "ooovio/engine_host.h"
#include "ooovio/zen_package.h"
#include "ue/Engine/World.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unordered_set>

#ifdef __APPLE__
#include <fcntl.h>
#include <sys/event.h>
#include <sys/time.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace ooovio {

namespace {

static std::string LowerExt(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

static std::string HashFileBlake3Hex(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    OoovioBlake3Hasher hasher;
    ooovio_blake3_init(&hasher);
    char buf[16384];
    while (f) {
        f.read(buf, sizeof(buf));
        std::streamsize n = f.gcount();
        if (n > 0) ooovio_blake3_update(&hasher, buf, static_cast<size_t>(n));
    }
    uint8_t digest[32];
    ooovio_blake3_finalize(&hasher, digest, 32);
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[static_cast<size_t>(i * 2)] = kHex[(digest[i] >> 4) & 0xF];
        out[static_cast<size_t>(i * 2 + 1)] = kHex[digest[i] & 0xF];
    }
    return out;
}

static int64_t GetMtimeNs(const fs::path& p, std::error_code& ec) {
    auto ft = fs::last_write_time(p, ec);
    if (ec) return 0;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count();
}

} // namespace

EHotReloadFileKind FVioHotReloader::ClassifyPath(const std::string& path) {
    std::string ext = LowerExt(path);
    if (ext == ".metal" || ext == ".hlsl" || ext == ".cu" || ext == ".glsl") return EHotReloadFileKind::Shader;
    if (ext == ".uasset" || ext == ".umap" || ext == ".pak" || ext == ".utoc" || ext == ".ucas") return EHotReloadFileKind::Asset;
    if (ext == ".json" || ext == ".ini" || ext == ".uproject") return EHotReloadFileKind::Config;
    if (ext == ".png" || ext == ".jpg" || ext == ".wav" || ext == ".ogg" || ext == ".glb" || ext == ".obj") return EHotReloadFileKind::Media;
    return EHotReloadFileKind::Other;
}

bool FVioHotReloader::ComputeFileState(const std::string& path, TrackedFile& out) const {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return false;
    out.mtime_ns = GetMtimeNs(path, ec);
    if (ec) return false;
    out.file_size = fs::file_size(path, ec);
    if (ec) return false;
    out.blake3_hex = HashFileBlake3Hex(path);
    out.kind = ClassifyPath(path);
    return !out.blake3_hex.empty();
}

FVioHotReloader::~FVioHotReloader() {
    CloseKernelDescriptors();
}

void FVioHotReloader::CloseKernelDescriptors() {
#ifdef __APPLE__
    for (auto& [p, fd] : vnode_fds_) {
        if (fd >= 0) ::close(fd);
    }
    vnode_fds_.clear();
    if (kqueue_fd_ >= 0) {
        ::close(kqueue_fd_);
        kqueue_fd_ = -1;
    }
#elif defined(_WIN32)
    for (auto& [p, hv] : vnode_fds_) {
        HANDLE h = reinterpret_cast<HANDLE>(static_cast<intptr_t>(hv));
        if (h && h != INVALID_HANDLE_VALUE) FindCloseChangeNotification(h);
    }
    vnode_fds_.clear();
    kqueue_fd_ = -1;
#else
    vnode_fds_.clear();
    kqueue_fd_ = -1;
#endif
}

void FVioHotReloader::RegisterKernelPath(const std::string& path) {
#ifdef __APPLE__
    if (!kernel_watcher_enabled_ || kqueue_fd_ < 0 || path.empty()) return;
    if (vnode_fds_.find(path) != vnode_fds_.end()) return;
    int fd = ::open(path.c_str(), O_EVTONLY);
    if (fd < 0) return;
    struct kevent ev{};
    EV_SET(&ev, static_cast<uintptr_t>(fd), EVFILT_VNODE, EV_ADD | EV_CLEAR,
           NOTE_WRITE | NOTE_RENAME | NOTE_DELETE | NOTE_EXTEND | NOTE_ATTRIB, 0, nullptr);
    if (::kevent(kqueue_fd_, &ev, 1, nullptr, 0, nullptr) == 0) {
        vnode_fds_[path] = fd;
    } else {
        ::close(fd);
    }
#elif defined(_WIN32)
    if (!kernel_watcher_enabled_ || path.empty()) return;
    std::error_code ec;
    fs::path dir = fs::is_directory(path, ec) ? fs::path(path) : fs::path(path).parent_path();
    if (dir.empty()) return;
    std::string dir_key = dir.string();
    if (vnode_fds_.find(dir_key) != vnode_fds_.end()) return;
    if (vnode_fds_.size() >= MAXIMUM_WAIT_OBJECTS) return;
    HANDLE h = FindFirstChangeNotificationW(
        dir.c_str(), TRUE,
        FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_SIZE | FILE_NOTIFY_CHANGE_LAST_WRITE);
    if (h != INVALID_HANDLE_VALUE) {
        vnode_fds_[dir_key] = static_cast<int>(reinterpret_cast<intptr_t>(h));
    }
#else
    (void)path;
#endif
}

bool FVioHotReloader::EnableKernelWatcher(bool enable) {
    if (!enable) {
        kernel_watcher_enabled_ = false;
        CloseKernelDescriptors();
        return true;
    }
#ifdef __APPLE__
    if (kqueue_fd_ < 0) {
        kqueue_fd_ = ::kqueue();
        if (kqueue_fd_ < 0) return false;
    }
    kernel_watcher_enabled_ = true;
    for (const auto& wd : watched_dirs_) RegisterKernelPath(wd.path);
    for (const auto& [p, st] : tracked_) RegisterKernelPath(p);
    return true;
#elif defined(_WIN32)
    kernel_watcher_enabled_ = true;
    kqueue_fd_ = 1;
    for (const auto& wd : watched_dirs_) RegisterKernelPath(wd.path);
    for (const auto& [p, st] : tracked_) RegisterKernelPath(p);
    return true;
#else
    kernel_watcher_enabled_ = false;
    return false;
#endif
}

FVioHotReloadPollResult FVioHotReloader::WaitForEvents(int timeout_ms, IRHIDevice* device) {
#ifdef __APPLE__
    if (kernel_watcher_enabled_ && kqueue_fd_ >= 0) {
        struct kevent events[16]{};
        struct timespec ts{};
        const int clamped_ms = std::max(0, timeout_ms);
        ts.tv_sec = clamped_ms / 1000;
        ts.tv_nsec = static_cast<long>(clamped_ms % 1000) * 1000000L;
        int n = ::kevent(kqueue_fd_, nullptr, 0, events, 16, &ts);
        if (n > 0) {
            // Re-open any renamed/deleted vnode descriptors cleanly
            for (int i = 0; i < n; ++i) {
                if ((events[i].fflags & (NOTE_RENAME | NOTE_DELETE)) != 0u) {
                    int ev_fd = static_cast<int>(events[i].ident);
                    std::string reopen_path;
                    for (auto it = vnode_fds_.begin(); it != vnode_fds_.end(); ++it) {
                        if (it->second == ev_fd) {
                            reopen_path = it->first;
                            ::close(it->second);
                            vnode_fds_.erase(it);
                            break;
                        }
                    }
                    if (!reopen_path.empty()) RegisterKernelPath(reopen_path);
                }
            }
        }
    }
#elif defined(_WIN32)
    if (kernel_watcher_enabled_ && !vnode_fds_.empty()) {
        std::vector<HANDLE> handles;
        handles.reserve(vnode_fds_.size());
        for (const auto& [p, hv] : vnode_fds_) {
            HANDLE h = reinterpret_cast<HANDLE>(static_cast<intptr_t>(hv));
            if (h && h != INVALID_HANDLE_VALUE) handles.push_back(h);
        }
        if (!handles.empty()) {
            DWORD rc = WaitForMultipleObjects(
                static_cast<DWORD>(handles.size()), handles.data(), FALSE,
                static_cast<DWORD>(std::max(0, timeout_ms)));
            if (rc >= WAIT_OBJECT_0 && rc < WAIT_OBJECT_0 + handles.size()) {
                FindNextChangeNotification(handles[rc - WAIT_OBJECT_0]);
            }
        }
    }
#else
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(std::max(0, timeout_ms));
    while (true) {
        auto res = Poll(device);
        if (!res.events.empty() || std::chrono::steady_clock::now() >= deadline) {
            return res;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
#endif
    return Poll(device);
}

bool FVioHotReloader::WatchFile(const std::string& file_path) {
    if (file_path.empty()) return false;
    TrackedFile st;
    if (!ComputeFileState(file_path, st)) return false;
    tracked_[file_path] = std::move(st);
    RegisterKernelPath(file_path);
    return true;
}

size_t FVioHotReloader::WatchDirectory(const std::string& dir_path, bool recursive) {
    std::error_code ec;
    if (!fs::is_directory(dir_path, ec)) return 0;
    watched_dirs_.push_back({dir_path, recursive});
    RegisterKernelPath(dir_path);
    size_t added = 0;
    auto scanEntry = [&](const fs::directory_entry& ent) {
        std::error_code e2;
        if (!ent.is_regular_file(e2)) return;
        std::string p = ent.path().string();
        if (ClassifyPath(p) == EHotReloadFileKind::Other) return;
        if (WatchFile(p)) added++;
    };
    if (recursive) {
        for (const auto& ent : fs::recursive_directory_iterator(dir_path, fs::directory_options::skip_permission_denied, ec)) {
            scanEntry(ent);
        }
    } else {
        for (const auto& ent : fs::directory_iterator(dir_path, fs::directory_options::skip_permission_denied, ec)) {
            scanEntry(ent);
        }
    }
    return added;
}

void FVioHotReloader::Clear() {
    CloseKernelDescriptors();
    kernel_watcher_enabled_ = false;
    watched_dirs_.clear();
    tracked_.clear();
}

Uuid7 FVioHotReloader::RegisterCallback(ChangeCallback cb) {
    Uuid7 id = Uuid7::New();
    callbacks_[id] = std::move(cb);
    return id;
}

bool FVioHotReloader::UnregisterCallback(const Uuid7& callback_id) {
    return callbacks_.erase(callback_id) > 0;
}

FVioHotReloadPollResult FVioHotReloader::Poll(IRHIDevice* device) {
    FVioHotReloadPollResult res;
    std::unordered_set<std::string> seen_paths;

    // 1. Discover any newly created files in watched directories
    for (const auto& wd : watched_dirs_) {
        std::error_code ec;
        auto checkNew = [&](const fs::directory_entry& ent) {
            std::error_code e2;
            if (!ent.is_regular_file(e2)) return;
            std::string p = ent.path().string();
            if (ClassifyPath(p) == EHotReloadFileKind::Other) return;
            seen_paths.insert(p);
            if (tracked_.find(p) == tracked_.end()) {
                TrackedFile st;
                if (ComputeFileState(p, st)) {
                    FVioHotReloadEvent ev;
                    ev.path = p;
                    ev.kind = st.kind;
                    ev.blake3_hex = st.blake3_hex;
                    ev.created = true;
                    tracked_[p] = std::move(st);
                    res.events.push_back(std::move(ev));
                }
            }
        };
        if (wd.recursive) {
            for (const auto& ent : fs::recursive_directory_iterator(wd.path, fs::directory_options::skip_permission_denied, ec)) {
                checkNew(ent);
            }
        } else {
            for (const auto& ent : fs::directory_iterator(wd.path, fs::directory_options::skip_permission_denied, ec)) {
                checkNew(ent);
            }
        }
    }

    // 2. Check existing tracked files for modifications or deletions
    std::vector<std::string> to_erase;
    for (auto& [path, st] : tracked_) {
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) {
            FVioHotReloadEvent ev;
            ev.path = path;
            ev.kind = st.kind;
            ev.deleted = true;
            res.events.push_back(std::move(ev));
            to_erase.push_back(path);
            continue;
        }
        int64_t mtime = GetMtimeNs(path, ec);
        uint64_t fsz = fs::file_size(path, ec);
        if (mtime == st.mtime_ns && fsz == st.file_size) continue;

        std::string new_hash = HashFileBlake3Hex(path);
        st.mtime_ns = mtime;
        st.file_size = fsz;
        if (!new_hash.empty() && new_hash != st.blake3_hex) {
            st.blake3_hex = new_hash;
            FVioHotReloadEvent ev;
            ev.path = path;
            ev.kind = st.kind;
            ev.blake3_hex = new_hash;
            res.events.push_back(std::move(ev));
        }
    }
    for (const auto& p : to_erase) tracked_.erase(p);

    // 3. Dispatch callbacks and live shader reload
    bool shader_changed = false;
    for (const auto& ev : res.events) {
        if (ev.kind == EHotReloadFileKind::Shader && !ev.deleted) shader_changed = true;
        for (const auto& [cid, cb] : callbacks_) {
            if (cb) cb(ev);
        }
    }
    if (shader_changed && device) {
        res.shaders_reloaded = device->ReloadShaders();
        Telemetry::Get().EmitLog("LogOoovioHotReload", LogSeverity::Display,
            std::string("Hot-reloaded shaders: ") + (res.shaders_reloaded ? "OK" : "FAILED"));
    }

    res.watched_file_count = tracked_.size();
    return res;
}

std::unordered_map<Uuid7, FVioActorPropertySnapshot> FVioModuleHotReloader::SnapshotWorldPropertyState(void* world_ptr) {
    std::unordered_map<Uuid7, FVioActorPropertySnapshot> out;
    auto* world = static_cast<UWorld*>(world_ptr);
    if (!world) return out;
    for (AActor* a : world->Actors) {
        if (!a || a->IsGarbage() || !a->ObjectId.IsValid()) continue;
        FVioActorPropertySnapshot snap;
        snap.actor_id = a->ObjectId;
        FVector l = a->GetActorLocation();
        FRotator r = a->GetActorRotation();
        FVector s = a->GetActorScale3D();
        snap.loc[0] = l.X; snap.loc[1] = l.Y; snap.loc[2] = l.Z;
        snap.rot[0] = r.Pitch; snap.rot[1] = r.Yaw; snap.rot[2] = r.Roll;
        snap.scl[0] = s.X; snap.scl[1] = s.Y; snap.scl[2] = s.Z;
        EncodeUnversionedProperties(a, snap.unversioned_props);
        out.emplace(a->ObjectId, std::move(snap));
    }
    return out;
}

size_t FVioModuleHotReloader::RestoreWorldPropertyState(void* world_ptr,
                                                        const std::unordered_map<Uuid7, FVioActorPropertySnapshot>& snapshot) {
    auto* world = static_cast<UWorld*>(world_ptr);
    if (!world || snapshot.empty()) return 0u;
    size_t restored = 0u;
    for (AActor* a : world->Actors) {
        if (!a || a->IsGarbage() || !a->ObjectId.IsValid()) continue;
        auto it = snapshot.find(a->ObjectId);
        if (it == snapshot.end()) continue;
        const auto& snap = it->second;
        a->SetActorLocationAndRotation(FVector(snap.loc[0], snap.loc[1], snap.loc[2]),
                                       FRotator(snap.rot[0], snap.rot[1], snap.rot[2]));
        a->SetActorScale3D(FVector(snap.scl[0], snap.scl[1], snap.scl[2]));
        if (!snap.unversioned_props.empty()) {
            DecodeUnversionedProperties(a, snap.unversioned_props.data(), snap.unversioned_props.size());
        }
        ++restored;
    }
    return restored;
}

FVioModuleHotReloadReport FVioModuleHotReloader::ReloadProjectModule(const std::string& uproject_or_lib_path,
                                                                     void* world_ptr) {
    FVioModuleHotReloadReport rep{};
    auto* world = static_cast<UWorld*>(world_ptr);
    auto snap = SnapshotWorldPropertyState(world);

    std::string lib_path = uproject_or_lib_path;
    if (LowerExt(uproject_or_lib_path) == ".uproject") {
        BuildOptions bo{};
        bo.uproject_path = uproject_or_lib_path;
        BuildResult br = BuildProject(bo);
        if (!br.ok) {
            rep.ok = false;
            rep.rolled_back = true;
            rep.version = version_;
            rep.active_dylib_path = last_good_dylib_path_;
            rep.restored_actors = RestoreWorldPropertyState(world, snap);
            rep.error = br.error.empty() ? "Incremental project build failed (rolled back cleanly)" : br.error;
            return rep;
        }
        lib_path = br.output_dylib;
    }

    if (lib_path.empty()) {
        // Pure state snapshot/restore reload when project has no C++ dynamic module
        ++version_;
        rep.ok = true;
        rep.version = version_;
        rep.active_dylib_path = last_good_dylib_path_;
        rep.restored_actors = RestoreWorldPropertyState(world, snap);
        return rep;
    }

    HotReloadResult hr = ReloadGameModule(world, lib_path, true);
    if (!hr.ok) {
        rep.ok = false;
        rep.rolled_back = true;
        rep.version = version_;
        rep.active_dylib_path = last_good_dylib_path_;
        rep.restored_actors = RestoreWorldPropertyState(world, snap);
        rep.error = hr.error.empty() ? "Dynamic module reload failed (rolled back cleanly)" : hr.error;
        return rep;
    }

    ++version_;
    last_good_dylib_path_ = hr.loaded_copy_path;
    rep.ok = true;
    rep.version = version_;
    rep.classes_refreshed = hr.classes_refreshed;
    rep.dylib_path = hr.loaded_copy_path;
    rep.active_dylib_path = last_good_dylib_path_;
    rep.restored_actors = RestoreWorldPropertyState(world, snap);
    return rep;
}

} // namespace ooovio
