#pragma once

#include "ooovio/uuid7.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

class IRHIDevice;

enum class EHotReloadFileKind : uint8_t {
    Other  = 0,
    Shader = 1,
    Asset  = 2,
    Config = 3,
    Media  = 4
};

struct FVioHotReloadEvent {
    Uuid7 event_id = Uuid7::New();
    std::string path;
    EHotReloadFileKind kind = EHotReloadFileKind::Other;
    std::string blake3_hex;
    bool created = false;
    bool deleted = false;
};

struct FVioHotReloadPollResult {
    std::vector<FVioHotReloadEvent> events;
    bool shaders_reloaded = false;
    size_t watched_file_count = 0;
};

// Cross-platform mtime + BLAKE3 content-hash hot-reloader with live shader reload integration.
class FVioHotReloader {
public:
    using ChangeCallback = std::function<void(const FVioHotReloadEvent&)>;

    FVioHotReloader() : reloader_id_(Uuid7::New()) {}
    ~FVioHotReloader();
    FVioHotReloader(const FVioHotReloader&) = delete;
    FVioHotReloader& operator=(const FVioHotReloader&) = delete;

    Uuid7 ReloaderId() const { return reloader_id_; }

    bool WatchFile(const std::string& file_path);
    size_t WatchDirectory(const std::string& dir_path, bool recursive = true);
    void Clear();

    // Native OS kernel file-change watcher (macOS kqueue EVFILT_VNODE)
    bool EnableKernelWatcher(bool enable);
    bool IsKernelWatcherActive() const { return kernel_watcher_enabled_ && kqueue_fd_ >= 0; }
    FVioHotReloadPollResult WaitForEvents(int timeout_ms, IRHIDevice* device = nullptr);

    Uuid7 RegisterCallback(ChangeCallback cb);
    bool UnregisterCallback(const Uuid7& callback_id);

    // Polls all watched files/directories; compares mtime first, confirms with BLAKE3 hash.
    // When `device != nullptr` and any Shader file changed, automatically invokes `device->ReloadShaders()`.
    FVioHotReloadPollResult Poll(IRHIDevice* device = nullptr);

    size_t WatchedFileCount() const { return tracked_.size(); }

    static EHotReloadFileKind ClassifyPath(const std::string& path);

private:
    struct TrackedFile {
        int64_t mtime_ns = 0;
        uint64_t file_size = 0;
        std::string blake3_hex;
        EHotReloadFileKind kind = EHotReloadFileKind::Other;
    };

    struct WatchedDir {
        std::string path;
        bool recursive = true;
    };

    bool ComputeFileState(const std::string& path, TrackedFile& out) const;
    void RegisterKernelPath(const std::string& path);
    void CloseKernelDescriptors();

    Uuid7 reloader_id_;
    std::vector<WatchedDir> watched_dirs_;
    std::unordered_map<std::string, TrackedFile> tracked_;
    std::unordered_map<Uuid7, ChangeCallback> callbacks_;
    bool kernel_watcher_enabled_ = false;
    int kqueue_fd_ = -1;
    std::unordered_map<std::string, int> vnode_fds_;
};

// ============================================================================
// FVioModuleHotReloader — Snapshot UProperty State -> Rebuild/Reload -> Restore
// ============================================================================
struct FVioActorPropertySnapshot {
    Uuid7 actor_id;
    double loc[3] = {0.0, 0.0, 0.0};
    double rot[3] = {0.0, 0.0, 0.0};
    double scl[3] = {1.0, 1.0, 1.0};
    std::vector<uint8_t> unversioned_props;
};

struct FVioModuleHotReloadReport {
    bool ok = false;
    bool rolled_back = false;
    uint32_t version = 0;
    size_t restored_actors = 0;
    int classes_refreshed = 0;
    std::string dylib_path;
    std::string active_dylib_path;
    std::string error;
};

class FVioModuleHotReloader {
public:
    FVioModuleHotReloader() : reloader_id_(Uuid7::New()) {}
    Uuid7 ReloaderId() const { return reloader_id_; }
    uint32_t CurrentVersion() const { return version_; }
    const std::string& ActiveDylibPath() const { return last_good_dylib_path_; }

    static std::unordered_map<Uuid7, FVioActorPropertySnapshot> SnapshotWorldPropertyState(void* world_ptr);
    static size_t RestoreWorldPropertyState(void* world_ptr,
                                            const std::unordered_map<Uuid7, FVioActorPropertySnapshot>& snapshot);

    FVioModuleHotReloadReport ReloadProjectModule(const std::string& uproject_or_lib_path, void* world_ptr);

private:
    Uuid7 reloader_id_;
    uint32_t version_ = 0;
    std::string last_good_dylib_path_;
};

} // namespace ooovio
