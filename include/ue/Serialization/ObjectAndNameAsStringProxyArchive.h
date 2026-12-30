#pragma once

#include "CoreMinimal.h"
#include "Serialization/MemoryReader.h"

#ifndef OOOVIO_FMEMORYWRITER_DEFINED
#define OOOVIO_FMEMORYWRITER_DEFINED 1
class FMemoryWriter : public FArchive {
public:
    explicit FMemoryWriter(TArray<uint8>& InBytes, bool bInIsPersistent = false, bool bSetOffset = false)
        : Bytes(InBytes), Offset(bSetOffset ? static_cast<int64>(InBytes.Num()) : 0) {
        ArIsPersistent = bInIsPersistent;
    }

    virtual void Serialize(void* V, int64 Len) override {
        if (Len <= 0 || !V) return;
        const int64 Required = Offset + Len;
        if (Required > static_cast<int64>(Bytes.Num())) {
            Bytes.SetNumZeroed(static_cast<int32>(Required));
        }
        FMemory::Memcpy(Bytes.GetData() + Offset, V, static_cast<size_t>(Len));
        Offset += Len;
    }

    virtual int64 Tell() override { return Offset; }
    virtual int64 TotalSize() override { return static_cast<int64>(Bytes.Num()); }
    virtual void Seek(int64 InPos) override {
        if (InPos < 0) SetError();
        else Offset = InPos;
    }
    virtual bool IsLoading() const override { return false; }
    virtual bool IsSaving() const override { return true; }

private:
    TArray<uint8>& Bytes;
    int64 Offset = 0;
};
#endif

class FArchiveProxy : public FArchive {
public:
    explicit FArchiveProxy(FArchive& InInnerArchive) : InnerArchive(InInnerArchive) {
        ArIsSaveGame = InInnerArchive.ArIsSaveGame;
        ArIsPersistent = InInnerArchive.ArIsPersistent;
    }

    virtual void Serialize(void* V, int64 Length) override { InnerArchive.Serialize(V, Length); }
    virtual int64 Tell() override { return InnerArchive.Tell(); }
    virtual int64 TotalSize() override { return InnerArchive.TotalSize(); }
    virtual void Seek(int64 InPos) override { InnerArchive.Seek(InPos); }
    virtual bool IsLoading() const override { return InnerArchive.IsLoading(); }
    virtual bool IsSaving() const override { return InnerArchive.IsSaving(); }
    virtual bool IsError() const override { return bError || InnerArchive.IsError(); }

protected:
    FArchive& InnerArchive;
};

class FObjectAndNameAsStringProxyArchive : public FArchiveProxy {
public:
    bool bLoadIfFindFails = false;

    FObjectAndNameAsStringProxyArchive(FArchive& InInnerArchive, bool bInLoadIfFindFails)
        : FArchiveProxy(InInnerArchive), bLoadIfFindFails(bInLoadIfFindFails) {}

    FArchive& operator<<(UObject*& Obj) {
        if (IsSaving()) {
            FString Path = Obj ? Obj->GetPathName() : FString();
            *this << Path;
        } else {
            FString Path;
            *this << Path;
            if (Path.IsEmpty()) {
                Obj = nullptr;
            } else if (bLoadIfFindFails) {
                Obj = ooovio::LoadAssetObject(UObject::StaticClass(), nullptr, *Path);
            } else {
                Obj = nullptr;
            }
        }
        return *this;
    }

    using FArchive::operator<<;
};
