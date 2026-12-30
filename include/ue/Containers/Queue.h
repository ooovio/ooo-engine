#pragma once

#include "CoreMinimal.h"

#include <deque>
#include <mutex>
#include <utility>

enum class EQueueMode {
    Mpsc,
    Spsc
};

template <typename ItemType, EQueueMode Mode = EQueueMode::Spsc>
class TQueue {
public:
    TQueue() = default;
    TQueue(const TQueue&) = delete;
    TQueue& operator=(const TQueue&) = delete;

    bool Enqueue(const ItemType& Item) {
        std::lock_guard<std::mutex> Lock(Mutex);
        Buffer.push_back(Item);
        return true;
    }

    bool Enqueue(ItemType&& Item) {
        std::lock_guard<std::mutex> Lock(Mutex);
        Buffer.push_back(std::move(Item));
        return true;
    }

    bool Dequeue(ItemType& OutItem) {
        std::lock_guard<std::mutex> Lock(Mutex);
        if (Buffer.empty()) return false;
        OutItem = std::move(Buffer.front());
        Buffer.pop_front();
        return true;
    }

    bool Pop() {
        std::lock_guard<std::mutex> Lock(Mutex);
        if (Buffer.empty()) return false;
        Buffer.pop_front();
        return true;
    }

    bool Peek(ItemType& OutItem) const {
        std::lock_guard<std::mutex> Lock(Mutex);
        if (Buffer.empty()) return false;
        OutItem = Buffer.front();
        return true;
    }

    ItemType* Peek() {
        std::lock_guard<std::mutex> Lock(Mutex);
        return Buffer.empty() ? nullptr : &Buffer.front();
    }

    const ItemType* Peek() const {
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
    std::deque<ItemType> Buffer;
};
