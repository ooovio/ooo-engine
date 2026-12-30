#pragma once

#include "CoreMinimal.h"

struct sqlite3;

enum class ESQLiteDatabaseOpenMode : uint8 {
    ReadOnly = 0,
    ReadWrite = 1,
    ReadWriteCreate = 2
};

class FSQLiteDatabase {
public:
    FSQLiteDatabase() = default;
    ~FSQLiteDatabase();
    FSQLiteDatabase(const FSQLiteDatabase&) = delete;
    FSQLiteDatabase& operator=(const FSQLiteDatabase&) = delete;

    bool Open(const TCHAR* Filename, ESQLiteDatabaseOpenMode OpenMode = ESQLiteDatabaseOpenMode::ReadWriteCreate);
    bool Close();
    bool IsValid() const { return Handle != nullptr; }
    bool Execute(const TCHAR* Statement);
    sqlite3* GetRawHandle() const { return Handle; }

private:
    sqlite3* Handle = nullptr;
};
