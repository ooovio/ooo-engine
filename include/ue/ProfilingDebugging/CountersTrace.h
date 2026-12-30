#pragma once

#include "CoreMinimal.h"

#include <atomic>

namespace ooovio_trace {

struct FIntCounter {
    const TCHAR* Name = TEXT("");
    std::atomic<int64> Value{0};

    explicit FIntCounter(const TCHAR* InName) : Name(InName ? InName : TEXT("")) {}

    void Set(int64 InVal) { Value.store(InVal, std::memory_order_relaxed); }
    void Add(int64 Delta) { Value.fetch_add(Delta, std::memory_order_relaxed); }
    void Subtract(int64 Delta) { Value.fetch_sub(Delta, std::memory_order_relaxed); }
    void Increment() { Value.fetch_add(1, std::memory_order_relaxed); }
    void Decrement() { Value.fetch_sub(1, std::memory_order_relaxed); }
    int64 Get() const { return Value.load(std::memory_order_relaxed); }
};

struct FFloatCounter {
    const TCHAR* Name = TEXT("");
    std::atomic<double> Value{0.0};

    explicit FFloatCounter(const TCHAR* InName) : Name(InName ? InName : TEXT("")) {}

    void Set(double InVal) { Value.store(InVal, std::memory_order_relaxed); }
    void Add(double Delta) {
        double Cur = Value.load(std::memory_order_relaxed);
        while (!Value.compare_exchange_weak(Cur, Cur + Delta, std::memory_order_relaxed)) {}
    }
    void Subtract(double Delta) { Add(-Delta); }
    double Get() const { return Value.load(std::memory_order_relaxed); }
};

} // namespace ooovio_trace

#define TRACE_DECLARE_INT_COUNTER(CounterName, CounterDisplayName) \
    ::ooovio_trace::FIntCounter CounterName(CounterDisplayName)

#define TRACE_DECLARE_INT_COUNTER_EXTERN(CounterName) \
    extern ::ooovio_trace::FIntCounter CounterName

#define TRACE_DECLARE_ATOMIC_INT_COUNTER(CounterName, CounterDisplayName) \
    ::ooovio_trace::FIntCounter CounterName(CounterDisplayName)

#define TRACE_DECLARE_MEMORY_COUNTER(CounterName, CounterDisplayName) \
    ::ooovio_trace::FIntCounter CounterName(CounterDisplayName)

#define TRACE_DECLARE_FLOAT_COUNTER(CounterName, CounterDisplayName) \
    ::ooovio_trace::FFloatCounter CounterName(CounterDisplayName)

#define TRACE_COUNTER_SET(CounterName, Value) \
    (CounterName).Set(Value)

#define TRACE_COUNTER_ADD(CounterName, Value) \
    (CounterName).Add(Value)

#define TRACE_COUNTER_SUBTRACT(CounterName, Value) \
    (CounterName).Subtract(Value)

#define TRACE_COUNTER_INCREMENT(CounterName) \
    (CounterName).Increment()

#define TRACE_COUNTER_DECREMENT(CounterName) \
    (CounterName).Decrement()
