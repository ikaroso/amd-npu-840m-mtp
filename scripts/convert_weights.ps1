param(
    [Parameter(Mandatory)][string]$Gguf,
    [Parameter(Mandatory)][string]$Config,
    [string]$TokenizerDir,
    [string]$Output = (Join-Path $PSScriptRoot '..\.build\weights\Qwen3.5-9B-Q4NX'),
    [string]$Source = (Join-Path $PSScriptRoot '..\.build\fastflowlm'),
    [string]$Python = (Join-Path $PSScriptRoot '..\.build\converter-env\Scripts\python.exe')
)

$ErrorActionPreference = 'Stop'
$ggufFile = (Resolve-Path -LiteralPath $Gguf).Path
$configFile = (Resolve-Path -LiteralPath $Config).Path
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$pythonPath = (Resolve-Path -LiteralPath $Python).Path
$revision = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '2a29fac1fafa02a3dc2ff659d0933663c9b60946') {
    throw 'The FastFlowLM source checkout must be at the pinned revision.'
}
$destination = (New-Item -ItemType Directory -Path $Output -Force).FullName
if (Test-Path -LiteralPath (Join-Path $destination 'model.q4nx')) {
    throw 'A model already exists at the output path.'
}

$converterSource = Join-Path $sourcePath 'flm-dev-kit\FLM_Q4NX_Converter'
$converter = Join-Path (Split-Path -Parent $sourcePath) 'q4nx-converter'
if (-not (Test-Path -LiteralPath $converter)) {
    Copy-Item -LiteralPath $converterSource -Recurse -Destination $converter
}
$upstreamModel = Join-Path $converterSource 'q4nx\models\qwen35.py'
$localModel = Join-Path $converter 'q4nx\models\qwen35.py'
$text = Get-Content -LiteralPath $upstreamModel -Raw
$mirror = '(?m)^( +)# new_name = self\.forward_name_map\[gguf_tensor\.name\]\r?\n +# new_name = new_name\.replace\(.*\)\r?\n +# self\.q4nx_tensors\[new_name\] = w.*$'
$guard = '(?m)^( +)# save bf16 copy\r?$'
if ([regex]::Matches($text, $mirror).Count -ne 1 -or [regex]::Matches($text, $guard).Count -ne 1) {
    throw 'The pinned converter no longer matches the BF16 projection recipe.'
}
# The run-time prefill implementation consumes a BF16 copy of the alpha/beta
# projections. Use the same ordering of the quantized tensor as upstream.
$replacement = '${1}new_name = self.forward_name_map[gguf_tensor.name]' + "`n" +
    '${1}new_name = new_name.replace("alpha_proj", "alpha_proj.bf16").replace("beta_proj", "beta_proj.bf16")' + "`n" +
    '${1}self.q4nx_tensors[new_name] = w.to(torch.bfloat16)'
$requireQ8 = '${1}if target_dtype != GGMLQuantizationType.Q8_0:' + "`n" +
    '${1}    raise ValueError(f"{gguf_tensor.name} must use Q8_0 for DeltaNet decoding")'
$text = ($text -replace $mirror, $replacement) -replace $guard, $requireQ8
Set-Content -LiteralPath $localModel -Value $text -Encoding utf8NoBOM -NoNewline

Push-Location -LiteralPath $converter
try {
    & $pythonPath -B -u convert.py -i $ggufFile -o $destination
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $destination 'model.q4nx'))) {
        throw 'Q4NX conversion failed.'
    }
} finally {
    Pop-Location
}
Copy-Item -LiteralPath $configFile -Destination (Join-Path $destination 'config.json')
if ($TokenizerDir) {
    $tokenizerPath = (Resolve-Path -LiteralPath $TokenizerDir).Path
    foreach ($name in @('tokenizer_config.json','chat_template.jinja')) {
        $asset = Join-Path $tokenizerPath $name
        if (Test-Path -LiteralPath $asset -PathType Leaf) {
            Copy-Item -LiteralPath $asset -Destination $destination
        }
    }
}
Get-Item -LiteralPath (Join-Path $destination 'model.q4nx') | Select-Object FullName, Length
