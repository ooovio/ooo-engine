#pragma once

#include "CoreMinimal.h"
#include "NiagaraDataChannel.h"
#include "NiagaraDataChannelAccessContext.h"

struct FNiagaraDataChannelEntry {
    TMap<FName, double> Floats;
    TMap<FName, int32> Ints;
    TMap<FName, bool> Bools;
    TMap<FName, FVector2D> Vector2Ds;
    TMap<FName, FVector> Vectors;
    TMap<FName, FQuat> Quats;
    TMap<FName, FLinearColor> Colors;
};

class UNiagaraDataChannelWriter : public UObject {
    OOOVIO_DECLARE_CLASS(UNiagaraDataChannelWriter, UObject, Niagara)
public:
    const UNiagaraDataChannelAsset* ChannelAsset = nullptr;
    FNDCAccessContextInst AccessContext;
    TArray<FNiagaraDataChannelEntry> Entries;
    bool bVisibleToGame = false;
    bool bVisibleToCPU = false;
    bool bVisibleToGPU = false;
    FString DebugSource;

    bool InitWrite(const UNiagaraDataChannelAsset* Channel,
                   const FNDCAccessContextInst& InAccessContext,
                   int32 Count,
                   bool bInVisibleToGame,
                   bool bInVisibleToCPU,
                   bool bInVisibleToGPU,
                   const FString& InDebugSource = FString()) {
        ChannelAsset = Channel;
        AccessContext = InAccessContext;
        bVisibleToGame = bInVisibleToGame;
        bVisibleToCPU = bInVisibleToCPU;
        bVisibleToGPU = bInVisibleToGPU;
        DebugSource = InDebugSource;
        Entries.SetNum(FMath::Max(0, Count));
        return true;
    }

    int32 Num() const { return Entries.Num(); }

    void WriteFloat(FName VarName, int32 Index, double InData) {
        if (Entries.IsValidIndex(Index)) Entries[Index].Floats.Add(VarName, InData);
    }
    void WriteInt(FName VarName, int32 Index, int32 InData) {
        if (Entries.IsValidIndex(Index)) Entries[Index].Ints.Add(VarName, InData);
    }
    void WriteBool(FName VarName, int32 Index, bool InData) {
        if (Entries.IsValidIndex(Index)) Entries[Index].Bools.Add(VarName, InData);
    }
    void WriteVector2D(FName VarName, int32 Index, const FVector2D& InData) {
        if (Entries.IsValidIndex(Index)) Entries[Index].Vector2Ds.Add(VarName, InData);
    }
    void WriteVector(FName VarName, int32 Index, const FVector& InData) {
        if (Entries.IsValidIndex(Index)) Entries[Index].Vectors.Add(VarName, InData);
    }
    void WritePosition(FName VarName, int32 Index, const FVector& InData) {
        WriteVector(VarName, Index, InData);
    }
    void WriteQuat(FName VarName, int32 Index, const FQuat& InData) {
        if (Entries.IsValidIndex(Index)) Entries[Index].Quats.Add(VarName, InData);
    }
    void WriteLinearColor(FName VarName, int32 Index, const FLinearColor& InData) {
        if (Entries.IsValidIndex(Index)) Entries[Index].Colors.Add(VarName, InData);
    }
};

class UNiagaraDataChannelReader : public UObject {
    OOOVIO_DECLARE_CLASS(UNiagaraDataChannelReader, UObject, Niagara)
public:
    TArray<FNiagaraDataChannelEntry> Entries;

    int32 Num() const { return Entries.Num(); }

    double ReadFloat(FName VarName, int32 Index, bool& IsValid) const {
        if (Entries.IsValidIndex(Index)) {
            if (const double* Val = Entries[Index].Floats.Find(VarName)) { IsValid = true; return *Val; }
        }
        IsValid = false;
        return 0.0;
    }

    int32 ReadInt(FName VarName, int32 Index, bool& IsValid) const {
        if (Entries.IsValidIndex(Index)) {
            if (const int32* Val = Entries[Index].Ints.Find(VarName)) { IsValid = true; return *Val; }
        }
        IsValid = false;
        return 0;
    }

    bool ReadBool(FName VarName, int32 Index, bool& IsValid) const {
        if (Entries.IsValidIndex(Index)) {
            if (const bool* Val = Entries[Index].Bools.Find(VarName)) { IsValid = true; return *Val; }
        }
        IsValid = false;
        return false;
    }

    FVector ReadVector(FName VarName, int32 Index, bool& IsValid) const {
        if (Entries.IsValidIndex(Index)) {
            if (const FVector* Val = Entries[Index].Vectors.Find(VarName)) { IsValid = true; return *Val; }
        }
        IsValid = false;
        return FVector::ZeroVector;
    }

    FVector ReadPosition(FName VarName, int32 Index, bool& IsValid) const {
        return ReadVector(VarName, Index, IsValid);
    }

    FLinearColor ReadLinearColor(FName VarName, int32 Index, bool& IsValid) const {
        if (Entries.IsValidIndex(Index)) {
            if (const FLinearColor* Val = Entries[Index].Colors.Find(VarName)) { IsValid = true; return *Val; }
        }
        IsValid = false;
        return FLinearColor::Black;
    }
};
