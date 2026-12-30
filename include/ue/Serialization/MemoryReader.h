#pragma once

#include "CoreMinimal.h"

class FMemoryReader : public FArchive {
public:
    explicit FMemoryReader(const TArray<uint8>& InBytes, bool bIsPersistent = false)
        : Bytes(InBytes.GetData()), Length(InBytes.Num()), Offset(0) {}

    FMemoryReader(const uint8* InBytes, int64 InLength)
        : Bytes(InBytes), Length(InLength), Offset(0) {}

    virtual void Serialize(void* V, int64 Len) override {
        if (Len <= 0) return;
        if (!Bytes || Offset < 0 || Offset + Len > Length) {
            SetError();
            FMemory::Memzero(V, static_cast<size_t>(Len));
            return;
        }
        FMemory::Memcpy(V, Bytes + Offset, static_cast<size_t>(Len));
        Offset += Len;
    }

    virtual int64 Tell() override { return Offset; }
    virtual int64 TotalSize() override { return Length; }
    virtual void Seek(int64 InPos) override {
        if (InPos < 0 || InPos > Length) SetError();
        else Offset = InPos;
    }

private:
    const uint8* Bytes = nullptr;
    int64 Length = 0;
    int64 Offset = 0;
};
