param(
    [string]$Source = (Join-Path $PSScriptRoot '..\.build\fastflowlm'),
    [string]$Xrt = 'C:\Xilinx\XRT',
    [string]$Generator = 'Visual Studio 18 2026',
    [switch]$LegacyRunlist,
    [ValidateRange(1, 16)][int]$Jobs = 4
)

$ErrorActionPreference = 'Stop'
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$sdkPath = (Resolve-Path -LiteralPath $Xrt).Path
$revision = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '2a29fac1fafa02a3dc2ff659d0933663c9b60946') {
    throw 'The FastFlowLM source checkout must be at the pinned revision.'
}

$sdkInclude = Join-Path $sdkPath 'include'
$sdkLib = Join-Path $sdkPath 'lib'
foreach ($path in @((Join-Path $sdkInclude 'xrt\xrt_bo.h'), (Join-Path $sdkLib 'xrt_coreutil.lib'))) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Missing XRT SDK file $path"
    }
}

$compilerFlags = '/Zc:__cplusplus /utf-8 /EHsc'
if ($LegacyRunlist) {
    # XRT 2.19 exports the const-reference overload, but not the equivalent
    # rvalue overload declared in the 2.21 SDK. Leave the installed SDK intact.
    $header = Get-Content -LiteralPath (Join-Path $sdkInclude 'xrt\experimental\xrt_kernel.h') -Raw
    $declaration = 'XRT_API_EXPORT\s+void\s+add\(xrt::run&& run\);'
    if ([regex]::Matches($header, $declaration).Count -ne 1) {
        throw 'The XRT SDK does not match the runlist compatibility recipe.'
    }
    $compatDir = New-Item -ItemType Directory -Path (Join-Path $sourcePath '..\xrt-compat') -Force
    $compatHeader = Join-Path $compatDir.FullName 'xrt-runlist.hpp'
    $patched = $header -replace $declaration, 'void add(xrt::run&& run) { add(static_cast<const xrt::run&>(run)); }'
    Set-Content -LiteralPath $compatHeader -Value $patched -Encoding utf8NoBOM
    $compilerFlags += ' /FI"' + $compatHeader.Replace('\', '/') + '"'
}

$kit = Join-Path $sourcePath 'flm-dev-kit\FLM_DLL'
foreach ($unit in @('q4nx', 'mha', 'gemm', 'dequant', 'lm_head', 'qwen3_5vl_npu')) {
    $unitSource = Join-Path $kit (Join-Path 'detail' $unit)
    $unitBuild = Join-Path $kit (Join-Path 'build' $unit)
    # Report the actual C++ standard to XRT so it uses std::any on MSVC.
    $options = @(
        '-S', $unitSource, '-B', $unitBuild, '-G', $Generator, '-A', 'x64',
        '-DFLM_USE_HRX=OFF', "-DXRT_INCLUDE_DIR=$sdkInclude", "-DXRT_LIB_DIR=$sdkLib",
        "-DFLM_BOOST_INCLUDE_DIR=$sdkInclude", "-DCMAKE_CXX_FLAGS=$compilerFlags"
    )
    & cmake @options
    if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed for $unit" }
    & cmake --build $unitBuild --config Release --parallel $Jobs
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed for $unit" }
}

$engine = Join-Path $kit 'build\lib\qwen3_5vl_npu.dll'
if (-not (Test-Path -LiteralPath $engine -PathType Leaf)) {
    throw "Engine build did not produce $engine"
}
Get-FileHash -LiteralPath $engine -Algorithm SHA256
