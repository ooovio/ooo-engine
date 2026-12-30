#pragma once

#include "CoreMinimal.h"
#include "NiagaraDataChannelAccessContext.h"

class UNiagaraDataChannel : public UObject {
    OOOVIO_DECLARE_CLASS(UNiagaraDataChannel, UObject, Niagara)
public:
    ooovio::Uuid7 ChannelId;

    UNiagaraDataChannel() : ChannelId(ooovio::Uuid7::New()) {}

    FNDCAccessContextInst GetTransientAccessContext() const {
        return FNDCAccessContextInst::Make<FNDCAccessContextLegacy>();
    }
};

class UNiagaraDataChannelAsset : public UObject {
    OOOVIO_DECLARE_CLASS(UNiagaraDataChannelAsset, UObject, Niagara)
public:
    mutable UNiagaraDataChannel* DataChannel = nullptr;

    const UNiagaraDataChannel* Get() const {
        if (!DataChannel) {
            DataChannel = NewObject<UNiagaraDataChannel>(const_cast<UNiagaraDataChannelAsset*>(this));
        }
        return DataChannel;
    }

    UNiagaraDataChannel* Get() {
        if (!DataChannel) {
            DataChannel = NewObject<UNiagaraDataChannel>(this);
        }
        return DataChannel;
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UObject::AddReferencedObjects(Collector);
        if (DataChannel) Collector.AddReferencedObject(DataChannel);
    }
};
