#pragma once

#include <atomic>
#include <cstddef>
#include <functional>

namespace ooovio {

// High-throughput C++20 multi-core job system (zero per-call thread spawning!)
class JobSystem {
public:
    static JobSystem& Get();

    size_t WorkerCount() const;

    // Parallelize [0, count) across workers with chunk size `grain`.
    // Exception semantics: if any callback invocation throws, unstarted chunks are
    // cancelled, all already-started worker invocations finish before ParallelFor
    // unwinds, the first captured exception is rethrown to the caller, and both
    // thread-local nesting depth and worker pool liveness are preserved.
    void ParallelFor(size_t count, size_t grain, const std::function<void(size_t begin, size_t end)>& fn);

private:
    JobSystem();
    ~JobSystem();
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace ooovio
