#pragma once

#include "CoreMinimal.h"

#include <new>
#include <typeinfo>
#include <utility>

struct FInstancedStruct {
public:
    FInstancedStruct() = default;

    FInstancedStruct(const FInstancedStruct& Other) {
        CopyFrom(Other);
    }

    FInstancedStruct(FInstancedStruct&& Other) noexcept
        : ScriptStruct(Other.ScriptStruct),
          Memory(Other.Memory),
          ByteSize(Other.ByteSize),
          TypeHash(Other.TypeHash),
          CopyConstructFn(Other.CopyConstructFn),
          DestroyFn(Other.DestroyFn) {
        Other.ScriptStruct = nullptr;
        Other.Memory = nullptr;
        Other.ByteSize = 0;
        Other.TypeHash = 0;
        Other.CopyConstructFn = nullptr;
        Other.DestroyFn = nullptr;
    }

    ~FInstancedStruct() { Reset(); }

    FInstancedStruct& operator=(const FInstancedStruct& Other) {
        if (this != &Other) {
            Reset();
            CopyFrom(Other);
        }
        return *this;
    }

    FInstancedStruct& operator=(FInstancedStruct&& Other) noexcept {
        if (this != &Other) {
            Reset();
            ScriptStruct = Other.ScriptStruct;
            Memory = Other.Memory;
            ByteSize = Other.ByteSize;
            TypeHash = Other.TypeHash;
            CopyConstructFn = Other.CopyConstructFn;
            DestroyFn = Other.DestroyFn;
            Other.ScriptStruct = nullptr;
            Other.Memory = nullptr;
            Other.ByteSize = 0;
            Other.TypeHash = 0;
            Other.CopyConstructFn = nullptr;
            Other.DestroyFn = nullptr;
        }
        return *this;
    }

    template <typename T>
    static FInstancedStruct Make() {
        FInstancedStruct S;
        S.InitializeAs<T>();
        return S;
    }

    template <typename T>
    static FInstancedStruct Make(const T& Struct) {
        FInstancedStruct S;
        S.InitializeAs<T>(Struct);
        return S;
    }

    template <typename T, typename... TArgs>
    static FInstancedStruct Make(TArgs&&... InArgs) {
        FInstancedStruct S;
        S.InitializeAs<T>(std::forward<TArgs>(InArgs)...);
        return S;
    }

    template <typename T, typename... TArgs>
    void InitializeAs(TArgs&&... InArgs) {
        Reset();
        void* Raw = ::operator new(sizeof(T));
        new (Raw) T(std::forward<TArgs>(InArgs)...);
        Memory = Raw;
        ByteSize = sizeof(T);
        TypeHash = typeid(T).hash_code();
        ScriptStruct = ResolveScriptStruct<T>();
        CopyConstructFn = [](const void* Src) -> void* {
            void* Dst = ::operator new(sizeof(T));
            new (Dst) T(*static_cast<const T*>(Src));
            return Dst;
        };
        DestroyFn = [](void* Ptr) {
            static_cast<T*>(Ptr)->~T();
            ::operator delete(Ptr);
        };
    }

    void InitializeAs(const UScriptStruct* InScriptStruct, const uint8* InStructMemory = nullptr) {
        Reset();
        if (!InScriptStruct || InScriptStruct->StructSize == 0) return;
        const size_t Sz = InScriptStruct->StructSize;
        uint8* Raw = new uint8[Sz]();
        if (InStructMemory) FMemory::Memcpy(Raw, InStructMemory, Sz);
        Memory = Raw;
        ByteSize = Sz;
        ScriptStruct = InScriptStruct;
        TypeHash = 0;
        CopyConstructFn = nullptr;
        DestroyFn = [](void* Ptr) { delete[] static_cast<uint8*>(Ptr); };
    }

    template <typename T>
    const T* GetPtr() const {
        if (!Memory) return nullptr;
        if (TypeHash != 0 && TypeHash != typeid(T).hash_code()) return nullptr;
        return static_cast<const T*>(Memory);
    }

    template <typename T>
    T* GetMutablePtr() {
        if (!Memory) return nullptr;
        if (TypeHash != 0 && TypeHash != typeid(T).hash_code()) return nullptr;
        return static_cast<T*>(Memory);
    }

    template <typename T>
    const T& Get() const {
        const T* Ptr = GetPtr<T>();
        check(Ptr != nullptr);
        return *Ptr;
    }

    template <typename T>
    T& GetMutable() {
        T* Ptr = GetMutablePtr<T>();
        check(Ptr != nullptr);
        return *Ptr;
    }

    const UScriptStruct* GetScriptStruct() const { return ScriptStruct; }
    const uint8* GetMemory() const { return static_cast<const uint8*>(Memory); }
    uint8* GetMutableMemory() { return static_cast<uint8*>(Memory); }
    bool IsValid() const { return Memory != nullptr; }

    void Reset() {
        if (Memory && DestroyFn) {
            DestroyFn(Memory);
        }
        ScriptStruct = nullptr;
        Memory = nullptr;
        ByteSize = 0;
        TypeHash = 0;
        CopyConstructFn = nullptr;
        DestroyFn = nullptr;
    }

    bool operator==(const FInstancedStruct& Other) const {
        if (Memory == Other.Memory) return true;
        if (!Memory || !Other.Memory || ByteSize != Other.ByteSize || TypeHash != Other.TypeHash) return false;
        return FMemory::Memcmp(Memory, Other.Memory, ByteSize) == 0;
    }
    bool operator!=(const FInstancedStruct& Other) const { return !(*this == Other); }

private:
    template <typename T>
    static const UScriptStruct* ResolveScriptStruct() {
        if constexpr (requires { T::StaticStruct(); }) {
            return T::StaticStruct();
        } else {
            return nullptr;
        }
    }

    void CopyFrom(const FInstancedStruct& Other) {
        if (!Other.Memory) return;
        ScriptStruct = Other.ScriptStruct;
        ByteSize = Other.ByteSize;
        TypeHash = Other.TypeHash;
        CopyConstructFn = Other.CopyConstructFn;
        DestroyFn = Other.DestroyFn;
        if (Other.CopyConstructFn) {
            Memory = Other.CopyConstructFn(Other.Memory);
        } else if (Other.ByteSize > 0) {
            uint8* Raw = new uint8[Other.ByteSize];
            FMemory::Memcpy(Raw, Other.Memory, Other.ByteSize);
            Memory = Raw;
        }
    }

    const UScriptStruct* ScriptStruct = nullptr;
    void* Memory = nullptr;
    size_t ByteSize = 0;
    size_t TypeHash = 0;
    void* (*CopyConstructFn)(const void*) = nullptr;
    void (*DestroyFn)(void*) = nullptr;
};

template <typename BaseStructT>
struct TInstancedStruct {
public:
    TInstancedStruct() = default;

    template <typename T = BaseStructT, typename... TArgs>
    static TInstancedStruct Make(TArgs&&... InArgs) {
        TInstancedStruct Out;
        Out.Storage.template InitializeAs<T>(std::forward<TArgs>(InArgs)...);
        return Out;
    }

    template <typename T = BaseStructT, typename... TArgs>
    void InitializeAs(TArgs&&... InArgs) {
        Storage.template InitializeAs<T>(std::forward<TArgs>(InArgs)...);
    }

    template <typename T = BaseStructT>
    const T* GetPtr() const { return Storage.template GetPtr<T>(); }
    template <typename T = BaseStructT>
    T* GetMutablePtr() { return Storage.template GetMutablePtr<T>(); }
    template <typename T = BaseStructT>
    const T& Get() const { return Storage.template Get<T>(); }
    template <typename T = BaseStructT>
    T& GetMutable() { return Storage.template GetMutable<T>(); }

    bool IsValid() const { return Storage.IsValid(); }
    void Reset() { Storage.Reset(); }

private:
    FInstancedStruct Storage;
};
