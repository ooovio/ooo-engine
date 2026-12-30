param(
    [Parameter(Mandatory=$true)][string]$CmakeExe,
    [Parameter(Mandatory=$true)][string]$ObjDir,
    [Parameter(Mandatory=$true)][string]$DefFile
)
$ErrorActionPreference = "Stop"

if (-not (Test-Path $ObjDir)) {
    throw "ObjDir does not exist: $ObjDir"
}

$objListFile = Join-Path $ObjDir "ooovio_objects.txt"
$objs = Get-ChildItem -Path $ObjDir -Filter "*.obj" -Recurse | ForEach-Object { $_.FullName -replace '\\', '/' }
if (-not $objs -or $objs.Count -eq 0) {
    throw "No .obj files found under $ObjDir"
}
[System.IO.File]::WriteAllLines($objListFile, $objs, (New-Object System.Text.UTF8Encoding($false)))

& $CmakeExe -E __create_def $DefFile $objListFile
if ($LASTEXITCODE -ne 0) {
    throw "cmake -E __create_def failed with exit code $LASTEXITCODE"
}

$lines = [System.IO.File]::ReadAllLines($DefFile)
if ($lines.Count -le 65000) {
    Write-Host "gen_win64_exports: $($lines.Count) lines (within 65535 limit)."
    exit 0
}

# Drop ONLY purely internal MSVC STL / WRL / lambda / template-helper symbols
# that are implicitly inline in headers and push the export table past the
# 65,535 COFF import-library limit. Never drop @ooovio@@ or extern "C" symbols.
$dropPattern = '(WRL@Microsoft|lambda_|^\s+\?\?\$|^\s+\?[A-Za-z0-9_?]+@\?\$?(allocator|char_traits|default_delete|_Hash|_Tree|_List|_Deque|_Compressed_pair|_String_val|_Uninitialized|_Container|_Node|_Iterator|_Ufill|_Umove|_Ucopy|_Alloc_construct_ptr|_Ref_count|_Func_impl))'

$out = New-Object System.Collections.Generic.List[string] ($lines.Count)
$header = $true
foreach ($ln in $lines) {
    if ($header) {
        $out.Add($ln)
        if ($ln.Trim() -eq 'EXPORTS') { $header = $false }
        continue
    }
    if ($ln -match $dropPattern) { continue }
    $out.Add($ln)
}

if ($out.Count -gt 64000) {
    $out2 = New-Object System.Collections.Generic.List[string] ($out.Count)
    $header = $true
    foreach ($ln in $out) {
        if ($header) {
            $out2.Add($ln)
            if ($ln.Trim() -eq 'EXPORTS') { $header = $false }
            continue
        }
        if ($ln -match '^\s+\?[A-Za-z0-9_?]+@\?\$?(vector|basic_string|unordered_map|unordered_set|map|set|deque|list|queue|stack|shared_ptr|unique_ptr|weak_ptr|function)@') { continue }
        $out2.Add($ln)
    }
    $out = $out2
}

[System.IO.File]::WriteAllLines($DefFile, $out, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "gen_win64_exports: reduced $($lines.Count) -> $($out.Count) lines in $DefFile"
