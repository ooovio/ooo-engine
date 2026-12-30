#pragma once

#include "Dom/JsonObject.h"

template <typename CharType = TCHAR>
class TJsonReader {
public:
    explicit TJsonReader(FString InSource) : Source(std::move(InSource)) {}
    const FString& GetSource() const { return Source; }
private:
    FString Source;
};

template <typename CharType = TCHAR>
struct TJsonReaderFactory {
    static TSharedPtr<TJsonReader<CharType>> Create(const FString& JsonString) {
        return MakeShared<TJsonReader<CharType>>(JsonString);
    }
};

class FJsonSerializer {
public:
    static bool Deserialize(const TSharedPtr<TJsonReader<TCHAR>>& Reader, TSharedPtr<FJsonObject>& OutObject);
    static bool Deserialize(const TSharedPtr<TJsonReader<TCHAR>>& Reader, TArray<TSharedPtr<FJsonValue>>& OutArray);
    static bool Deserialize(const TSharedPtr<TJsonReader<TCHAR>>& Reader, TSharedPtr<FJsonValue>& OutValue);
};
