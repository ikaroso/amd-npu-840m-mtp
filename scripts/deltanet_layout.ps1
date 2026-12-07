function Get-DeltaNetHostLayout([string]$Source) {
    $header = Join-Path $Source 'flm-dev-kit\FLM_DLL\include\npu_sequences\GateDeltaNetPrefillRuntimeSequence.hpp'
    $text = Get-Content -LiteralPath $header -Raw
    $address = [regex]::Match($text, '\bCT_rtp_address\s*=\s*(\d+)\s*;')
    $lock = [regex]::Match($text, '\bCT_rtp_sync_lock_id\s*=\s*(\d+)\s*;')
    if (-not $address.Success -or -not $lock.Success) {
        throw 'DeltaNet host RTP layout was not found.'
    }
    return @{ Address = [int]$address.Groups[1].Value; Lock = [int]$lock.Groups[1].Value }
}

function Assert-DeltaNetLayout([string]$Mlir, [hashtable]$Layout) {
    $text = Get-Content -LiteralPath $Mlir -Raw
    $buffers = [regex]::Matches($text, 'aie\.buffer\(%tile_(\d+)_(\d+)\)\s*\{[^\r\n]*?\baddress = (\d+) : i32[^\r\n]*?\bsym_name = "rtp_config_(\d+)_(\d+)"')
    if ($buffers.Count -ne 32) { throw "Expected 32 DeltaNet RTP buffers, found $($buffers.Count)." }
    $tiles = [System.Collections.Generic.HashSet[string]]::new()
    foreach ($buffer in $buffers) {
        $column = [int]$buffer.Groups[1].Value
        $row = [int]$buffer.Groups[2].Value
        $actual = [int]$buffer.Groups[3].Value
        if ($actual -ne $Layout.Address) {
            throw "DeltaNet tile ($column,$row) uses RTP address $actual, but the host writes to $($Layout.Address)."
        }
        if ($column -gt 7 -or $row -lt 2 -or $row -gt 5 -or
            $buffer.Groups[4].Value -ne "$row" -or $buffer.Groups[5].Value -ne "$column" -or
            -not $tiles.Add("$column,$row")) {
            throw "Unexpected DeltaNet RTP tile ($column,$row)."
        }
        $lock = "aie\.lock\(%tile_${column}_${row},\s*$($Layout.Lock)\)\s*\{init = 0 : i32\}"
        if (-not [regex]::IsMatch($text, $lock)) {
            throw "DeltaNet tile ($column,$row) is missing synchronization lock $($Layout.Lock)."
        }
    }
}
