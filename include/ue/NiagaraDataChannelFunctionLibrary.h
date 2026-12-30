#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "NiagaraDataChannel.h"
#include "NiagaraDataChannelAccessContext.h"
#include "NiagaraDataChannelAccessor.h"

class UNiagaraDataChannelLibrary : public UBlueprintFunctionLibrary {
    OOOVIO_DECLARE_CLASS(UNiagaraDataChannelLibrary, UBlueprintFunctionLibrary, Niagara)
public:
    static UNiagaraDataChannelWriter* WriteToNiagaraDataChannel_WithContext(
        const UObject* WorldContextObject,
        const UNiagaraDataChannelAsset* Channel,
        FNDCAccessContextInst& AccessContext,
        int32 Count,
        bool bVisibleToGame,
        bool bVisibleToCPU,
        bool bVisibleToGPU,
        const FString& DebugSource = FString()) {
        UNiagaraDataChannelWriter* Writer = NewObject<UNiagaraDataChannelWriter>(const_cast<UObject*>(WorldContextObject));
        Writer->InitWrite(Channel, AccessContext, Count, bVisibleToGame, bVisibleToCPU, bVisibleToGPU, DebugSource);
        return Writer;
    }

    static UNiagaraDataChannelWriter* WriteToNiagaraDataChannel_WithContext(
        const UObject* WorldContextObject,
        const UNiagaraDataChannelAsset* Channel,
        const FNDCAccessContextInst& AccessContext,
        int32 Count,
        bool bVisibleToGame,
        bool bVisibleToCPU,
        bool bVisibleToGPU,
        const FString& DebugSource = FString()) {
        UNiagaraDataChannelWriter* Writer = NewObject<UNiagaraDataChannelWriter>(const_cast<UObject*>(WorldContextObject));
        Writer->InitWrite(Channel, AccessContext, Count, bVisibleToGame, bVisibleToCPU, bVisibleToGPU, DebugSource);
        return Writer;
    }

    static UNiagaraDataChannelReader* ReadFromNiagaraDataChannel_WithContext(
        const UObject* WorldContextObject,
        const UNiagaraDataChannelAsset* Channel,
        const FNDCAccessContextInst& AccessContext,
        bool bReadPreviousFrame = false) {
        (void)Channel;
        (void)AccessContext;
        (void)bReadPreviousFrame;
        return NewObject<UNiagaraDataChannelReader>(const_cast<UObject*>(WorldContextObject));
    }
};
