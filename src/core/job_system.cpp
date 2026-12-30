#include "ooovio/job_system.h"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace ooovio {

namespace {
thread_local int g_job_parallel_depth = 0;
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
                    task();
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
        ++g_job_parallel_depth;
        fn(0, count);
        --g_job_parallel_depth;
        return;
    }

    size_t num_chunks = (count + grain - 1) / grain;
    size_t dispatch = std::min(num_chunks - 1, impl_->workers.size());
    std::atomic<size_t> next_chunk{0};
    size_t remaining = dispatch;
    std::mutex done_mtx;
    std::condition_variable done_cv;

    auto run_loop = [&]() {
        ++g_job_parallel_depth;
        while (true) {
            size_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= num_chunks) break;
            size_t b = c * grain;
            size_t e = std::min(b + grain, count);
            fn(b, e);
        }
        --g_job_parallel_depth;
    };

    auto worker_task = [&]() {
        run_loop();
        std::lock_guard<std::mutex> lk(done_mtx);
        if (--remaining == 0) {
            done_cv.notify_one();
        }
    };

    if (dispatch > 0) {
        std::lock_guard<std::mutex> lk(impl_->mutex);
        for (size_t i = 0; i < dispatch; ++i) {
            impl_->queue.push(worker_task);
        }
        impl_->cv.notify_all();
    }

    // Calling thread participates too (zero wasted idle wait!)
    run_loop();

    if (dispatch > 0) {
        std::unique_lock<std::mutex> lk(done_mtx);
        done_cv.wait(lk, [&]() { return remaining == 0; });
    }
}

} // namespace ooovio
