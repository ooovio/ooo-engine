#pragma once

#include "ooovio/uuid7.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ooovio {

struct FRDGResourceHandle {
    Uuid7 id;

    FRDGResourceHandle() = default;
    explicit FRDGResourceHandle(const Uuid7& in_id) : id(in_id) {}

    bool IsValid() const { return id.IsValid(); }
    bool operator==(const FRDGResourceHandle& o) const { return id == o.id; }
    bool operator!=(const FRDGResourceHandle& o) const { return id != o.id; }
    bool operator<(const FRDGResourceHandle& o) const { return id < o.id; }
};

enum class ERDGResourceKind : uint8_t {
    Texture2D    = 0,
    Buffer       = 1,
    RenderTarget = 2,
    DepthStencil = 3
};

struct FRDGResourceDesc {
    std::string name;
    ERDGResourceKind kind = ERDGResourceKind::Texture2D;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t bytes = 0;
};

struct FRDGPassDesc {
    Uuid7 pass_id;
    std::string name;
    std::vector<FRDGResourceHandle> reads;
    std::vector<FRDGResourceHandle> writes;
    std::function<void()> execute;
};

struct FRDGPassTiming {
    Uuid7 pass_id;
    std::string name;
    double microseconds = 0.0;
};

// Clean-room Render Dependency Graph (RDG) builder and executor.
// Validates resource dependencies, orders passes topologically, executes them,
// captures per-pass microsecond timings, and dumps JSON diagnostics.
class FRDGBuilder {
public:
    FRDGBuilder() = default;

    FRDGResourceHandle RegisterResource(const std::string& name,
                                        ERDGResourceKind kind = ERDGResourceKind::Texture2D,
                                        uint32_t width = 0,
                                        uint32_t height = 0,
                                        uint32_t bytes = 0);

    FRDGResourceHandle RegisterResource(const FRDGResourceDesc& desc);

    Uuid7 AddPass(const FRDGPassDesc& desc);
    Uuid7 AddPass(const std::string& name,
                  std::vector<FRDGResourceHandle> reads,
                  std::vector<FRDGResourceHandle> writes,
                  std::function<void()> execute);

    // Validates dependencies, resolves topological order, executes all passes, and records timings.
    // Returns false if an unregistered resource is referenced or a dependency cycle is detected.
    bool Execute();

    void Reset();

    const std::vector<FRDGPassTiming>& GetTimings() const { return timings_; }
    const std::vector<std::string>& GetExecutionOrder() const { return execution_order_; }
    double GetTotalMicroseconds() const { return total_us_; }
    const std::string& GetLastError() const { return last_error_; }

    std::string DumpGraphJson() const;

private:
    struct ResourceEntry {
        FRDGResourceHandle handle;
        FRDGResourceDesc desc;
    };

    struct Edge {
        size_t from_pass = 0;
        size_t to_pass = 0;
        FRDGResourceHandle resource;
    };

    std::vector<ResourceEntry> resources_;
    std::vector<FRDGPassDesc> passes_;
    std::vector<Edge> last_edges_;
    std::vector<FRDGPassTiming> timings_;
    std::vector<std::string> execution_order_;
    double total_us_ = 0.0;
    std::string last_error_;
};

} // namespace ooovio

namespace std {
template <>
struct hash<ooovio::FRDGResourceHandle> {
    size_t operator()(const ooovio::FRDGResourceHandle& h) const noexcept {
        return static_cast<size_t>(h.id.Hash());
    }
};
} // namespace std
