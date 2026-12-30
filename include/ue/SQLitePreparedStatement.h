#pragma once

#include "SQLiteDatabase.h"

struct sqlite3_stmt;

enum class ESQLitePreparedStatementStepResult : uint8 {
    Row = 0,
    Done = 1,
    Error = 2
};

class FSQLitePreparedStatement {
public:
    FSQLitePreparedStatement() = default;
    FSQLitePreparedStatement(FSQLiteDatabase& InDatabase, const TCHAR* InStatement);
    ~FSQLitePreparedStatement();
    FSQLitePreparedStatement(const FSQLitePreparedStatement&) = delete;
    FSQLitePreparedStatement& operator=(const FSQLitePreparedStatement&) = delete;

    bool Create(FSQLiteDatabase& InDatabase, const TCHAR* InStatement);
    void Destroy();
    bool IsValid() const { return Stmt != nullptr; }
    bool IsReadOnly() const;

    bool SetBindingValueByIndex(int32 BindingIndex, int32 Value);
    bool SetBindingValueByIndex(int32 BindingIndex, int64 Value);
    bool SetBindingValueByIndex(int32 BindingIndex, double Value);
    bool SetBindingValueByIndex(int32 BindingIndex, const FString& Value);
    bool SetBindingValueByIndex(int32 BindingIndex, const TCHAR* Value);

    bool GetColumnValueByIndex(int32 ColumnIndex, int32& OutValue) const;
    bool GetColumnValueByIndex(int32 ColumnIndex, int64& OutValue) const;
    bool GetColumnValueByIndex(int32 ColumnIndex, double& OutValue) const;
    bool GetColumnValueByIndex(int32 ColumnIndex, FString& OutValue) const;

    ESQLitePreparedStatementStepResult Step();
    bool Execute();
    void Reset();
    void ClearBindings();

private:
    sqlite3_stmt* Stmt = nullptr;
};
