#pragma once

#include "CoreMinimal.h"

#include <deque>
#include <mutex>
#include <utility>

template <typename T>
class TSpscQueue {
public:
    TSpscQueue() = default;
    TSpscQueue(const TSpscQueue&) = delete;
    TSpscQueue& operator=(const TSpscQueue&) = delete;

    template <typename... Args>
    void Enqueue(Args&&... InArgs) {
        std::lock_guard<std::mutex> Lock(Mutex);
        Buffer.emplace_back(std::forward<Args>(InArgs)...);
    }

    bool Dequeue(T& OutElem) {
        std::lock_guard<std::mutex> Lock(Mutex);
        if (Buffer.empty()) return false;
        OutElem = std::move(Buffer.front());
        Buffer.pop_front();
        return true;
    }

    TOptional<T> Dequeue() {
        std::lock_guard<std::mutex> Lock(Mutex);
        if (Buffer.empty()) return TOptional<T>();
        TOptional<T> Result(std::move(Buffer.front()));
        Buffer.pop_front();
        return Result;
    }

    T* Peek() {
        std::lock_guard<std::mutex> Lock(Mutex);
        return Buffer.empty() ? nullptr : &Buffer.front();
    }

    const T* Peek() const {
        std::lock_guard<std::mutex> Lock(Mutex);
        return Buffer.empty() ? nullptr : &Buffer.front();
    }

    bool IsEmpty() const {
        std::lock_guard<std::mutex> Lock(Mutex);
        return Buffer.empty();
    }

    void Empty() {
        std::lock_guard<std::mutex> Lock(Mutex);
        Buffer.clear();
    }

private:
    mutable std::mutex Mutex;
    std::deque<T> Buffer;
};

template <typename T>
using TMpscQueue = TSpscQueue<T>;
