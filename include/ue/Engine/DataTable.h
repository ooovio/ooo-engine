#pragma once

#include "CoreMinimal.h"
#include "Serialization/JsonSerializer.h"

#include <unordered_map>

class UDataAsset : public UObject {
    OOOVIO_DECLARE_CLASS(UDataAsset, UObject, Engine)
};

class UPrimaryDataAsset : public UDataAsset {
    OOOVIO_DECLARE_CLASS(UPrimaryDataAsset, UDataAsset, Engine)
public:
    FName AssetType;
    virtual FPrimaryAssetId GetPrimaryAssetId() const override {
        FName TypeName = !AssetType.IsNone() ? AssetType : (GetClass() ? FName(GetClass()->ClassName) : FName(TEXT("PrimaryDataAsset")));
        return FPrimaryAssetId(FPrimaryAssetType(TypeName), GetFName());
    }
};

struct FTableRowBase {
    virtual ~FTableRowBase() = default;
};

class UDataTable : public UObject {
    OOOVIO_DECLARE_CLASS(UDataTable, UObject, Engine)
public:
    TMap<FName, TSharedPtr<FJsonObject>> RowJsonMap;
    std::unordered_map<std::string, std::unordered_map<std::string, ooovio::FReflectedPropValue>> RowPropMap;

    bool CreateTableFromJSONString(const FString& InJson) {
        TArray<TSharedPtr<FJsonValue>> arr;
        if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(InJson), arr)) return false;
        RowJsonMap.Reset();
        RowPropMap.clear();
        TypedCache_.clear();
        for (const auto& v : arr) {
            if (!v || v->Type != EJson::Object) continue;
            auto obj = v->AsObject();
            FString rowName = obj->GetStringField(TEXT("Name"));
            if (rowName.IsEmpty()) continue;
            RowJsonMap.Add(FName(rowName), obj);
            auto& pm = RowPropMap[rowName.Std()];
            for (const auto& kv : obj->Values) {
                if (!kv.second) continue;
                if (kv.second->Type == EJson::Number) {
                    pm[kv.first.Std()] = ooovio::FReflectedPropValue::MakeDouble(kv.second->AsNumber());
                } else if (kv.second->Type == EJson::Boolean) {
                    pm[kv.first.Std()] = ooovio::FReflectedPropValue::MakeBool(kv.second->AsBool());
                } else if (kv.second->Type == EJson::String) {
                    pm[kv.first.Std()] = ooovio::FReflectedPropValue::MakeString(kv.second->AsString().Std());
                }
            }
        }
        return true;
    }

    bool CreateTableFromCSVString(const FString& InCsv) {
        TArray<FString> lines;
        InCsv.ParseIntoArray(lines, TEXT("\n"), true);
        if (lines.Num() < 2) return false;
        TArray<FString> headers;
        lines[0].TrimStartAndEnd().ParseIntoArray(headers, TEXT(","), false);
        if (headers.Num() < 1) return false;
        RowJsonMap.Reset();
        RowPropMap.clear();
        TypedCache_.clear();
        for (int32 r = 1; r < lines.Num(); ++r) {
            TArray<FString> cols;
            lines[r].TrimStartAndEnd().ParseIntoArray(cols, TEXT(","), false);
            if (cols.IsEmpty()) continue;
            auto obj = MakeShared<FJsonObject>();
            FString rowName = cols[0].TrimStartAndEnd();
            obj->Values.Add(FString(TEXT("Name")), FJsonValue::MakeString(rowName));
            auto& pm = RowPropMap[rowName.Std()];
            pm["Name"] = ooovio::FReflectedPropValue::MakeString(rowName.Std());
            for (int32 c = 1; c < headers.Num() && c < cols.Num(); ++c) {
                FString h = headers[c].TrimStartAndEnd();
                FString val = cols[c].TrimStartAndEnd();
                char* endp = nullptr;
                double num = std::strtod(*val, &endp);
                if (endp && *endp == '\0' && !val.IsEmpty()) {
                    obj->Values.Add(h, FJsonValue::MakeNumber(num));
                    pm[h.Std()] = ooovio::FReflectedPropValue::MakeDouble(num);
                } else {
                    obj->Values.Add(h, FJsonValue::MakeString(val));
                    pm[h.Std()] = ooovio::FReflectedPropValue::MakeString(val.Std());
                }
            }
            RowJsonMap.Add(FName(rowName), obj);
        }
        return true;
    }

    TSharedPtr<FJsonObject> FindRowJson(FName RowName) const {
        if (const auto* found = RowJsonMap.Find(RowName)) return *found;
        return nullptr;
    }

    TArray<FName> GetRowNames() const {
        TArray<FName> out;
        for (const auto& kv : RowJsonMap) out.Add(kv.first);
        return out;
    }

    int32 GetRowCount() const { return static_cast<int32>(std::max<size_t>(RowJsonMap.Num(), RowPropMap.size())); }

    template <typename T>
    T* FindRow(FName RowName, const FString& ContextString, bool bWarnIfRowMissing = true) const {
        (void)ContextString; (void)bWarnIfRowMissing;
        const std::string key = RowName.ToString().Std();
        auto pit = RowPropMap.find(key);
        if (pit == RowPropMap.end()) return nullptr;
        return GetOrMaterializeRow<T>(key, pit->second);
    }

    template <typename T>
    void GetAllRows(const FString& ContextString, TArray<T*>& OutRowArray) const {
        (void)ContextString;
        OutRowArray.Empty();
        for (const auto& [rname, props] : RowPropMap) {
            if (T* row = GetOrMaterializeRow<T>(rname, props)) {
                OutRowArray.Add(row);
            }
        }
    }

private:
    template <typename T>
    T* GetOrMaterializeRow(const std::string& row_key,
                           const std::unordered_map<std::string, ooovio::FReflectedPropValue>& props) const {
        const std::string cache_key = std::string(typeid(T).name()) + "|" + row_key;
        auto it = TypedCache_.find(cache_key);
        if (it != TypedCache_.end()) {
            return static_cast<T*>(it->second.get());
        }
        auto ptr = std::make_shared<T>();
        if constexpr (requires(T& d, const std::unordered_map<std::string, ooovio::FReflectedPropValue>& p) {
            T::_ooovio_apply_struct_props(d, p);
        }) {
            T::_ooovio_apply_struct_props(*ptr, props);
        }
        T* raw = ptr.get();
        TypedCache_.emplace(cache_key, std::move(ptr));
        return raw;
    }

    mutable std::unordered_map<std::string, std::shared_ptr<void>> TypedCache_;
};

class USaveGame : public UObject {
    OOOVIO_DECLARE_CLASS(USaveGame, UObject, Engine)
public:
    TMap<FString, FString> StringFields;
    TMap<FString, double> NumberFields;
    TMap<FString, int64> IntFields;
};
