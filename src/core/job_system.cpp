#include "ooovio/job_system.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace ooovio {

namespace {
thread_local int g_job_parallel_depth = 0;

struct DepthGuard {
    DepthGuard() noexcept { ++g_job_parallel_depth; }
    ~DepthGuard() noexcept { --g_job_parallel_depth; }
    DepthGuard(const DepthGuard&) = delete;
    DepthGuard& operator=(const DepthGuard&) = delete;
};

struct ParallelForState {
    size_t count = 0;
    size_t grain = 1;
    size_t num_chunks = 0;
    const std::function<void(size_t, size_t)>* fn = nullptr;
    std::atomic<size_t> next_chunk{0};
    std::atomic<bool> cancelled{false};
    std::mutex done_mtx;
    std::condition_variable done_cv;
    size_t remaining = 0;
    std::exception_ptr first_exception;

    void RecordException(std::exception_ptr ex) noexcept {
        if (!ex) return;
        cancelled.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(done_mtx);
        if (!first_exception) {
            first_exception = std::move(ex);
        }
    }
};

struct WorkerFinishGuard {
    std::shared_ptr<ParallelForState> state;
    ~WorkerFinishGuard() noexcept {
        std::lock_guard<std::mutex> lk(state->done_mtx);
        if (--state->remaining == 0) {
            state->done_cv.notify_one();
        }
    }
};

struct DrainGuard {
    std::shared_ptr<ParallelForState> state;
    ~DrainGuard() noexcept {
        std::unique_lock<std::mutex> lk(state->done_mtx);
        state->done_cv.wait(lk, [&]() { return state->remaining == 0; });
    }
};

void RunParallelForLoop(const std::shared_ptr<ParallelForState>& state) noexcept {
    DepthGuard depth;
    while (!state->cancelled.load(std::memory_order_acquire)) {
        const size_t c = state->next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (c >= state->num_chunks) break;
        const size_t b = c * state->grain;
        const size_t e = std::min(b + state->grain, state->count);
        try {
            (*state->fn)(b, e);
        } catch (...) {
            state->RecordException(std::current_exception());
            break;
        }
    }
}
} // namespace

struct JobSystem::Impl {
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv;
    std::queue<std::function<void()>> queue;
    bool stopping = false;

    Impl() {
        unsigned hw = std::thread::hardware_concurrency();
        size_t n = hw > 2 ? std::min<size_t>(hw - 1, 16) : 1;
        workers.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            workers.emplace_back([this]() {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lk(mutex);
                        cv.wait(lk, [this]() { return stopping || !queue.empty(); });
                        if (stopping && queue.empty()) return;
                        task = std::move(queue.front());
                        queue.pop();
                    }
                    try {
                        task();
                    } catch (...) {
                        // Preserve worker pool liveness even if a task throws unexpectedly.
                    }
                }
            });
        }
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(mutex);
            stopping = true;
        }
        cv.notify_all();
        for (auto& t : workers) if (t.joinable()) t.join();
    }
};

JobSystem::JobSystem() : impl_(new Impl()) {}
JobSystem::~JobSystem() { delete impl_; }

JobSystem& JobSystem::Get() {
    static JobSystem JS;
    return JS;
}

size_t JobSystem::WorkerCount() const {
    return impl_ ? impl_->workers.size() : 0;
}

void JobSystem::ParallelFor(size_t count, size_t grain, const std::function<void(size_t, size_t)>& fn) {
    if (count == 0 || !fn) return;
    grain = std::max<size_t>(1, grain);
    if (count <= grain || !impl_ || impl_->workers.empty() || g_job_parallel_depth > 0) {
        DepthGuard depth;
        fn(0, count);
        return;
    }

    const size_t num_chunks = (count + grain - 1) / grain;
    const size_t dispatch = std::min(num_chunks - 1, impl_->workers.size());

    auto state = std::make_shared<ParallelForState>();
    state->count = count;
    state->grain = grain;
    state->num_chunks = num_chunks;
    state->fn = &fn;

    if (dispatch > 0) {
        size_t pushed = 0;
        {
            std::lock_guard<std::mutex> lk(impl_->mutex);
            for (size_t i = 0; i < dispatch; ++i) {
                try {
                    impl_->queue.push([state]() {
                        WorkerFinishGuard finish{state};
                        RunParallelForLoop(state);
                    });
                    {
                        std::lock_guard<std::mutex> done_lk(state->done_mtx);
                        ++state->remaining;
                    }
                    ++pushed;
                } catch (...) {
                    state->RecordException(std::current_exception());
                    break;
                }
            }
        }
        if (pushed > 0) {
            impl_->cv.notify_all();
        }
    }

    std::exception_ptr rethrow_ex;
    {
        DrainGuard drain{state};
        if (!state->cancelled.load(std::memory_order_acquire)) {
            RunParallelForLoop(state);
        }
    }
    {
        std::lock_guard<std::mutex> lk(state->done_mtx);
        rethrow_ex = state->first_exception;
    }
    if (rethrow_ex) {
        std::rethrow_exception(rethrow_ex);
    }
}

} // namespace ooovio
