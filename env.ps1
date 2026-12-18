$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
if ([IO.Path]::GetPathRoot($ProjectRoot) -ne 'E:\') { throw 'Project must stay on E drive.' }
$CacheRoot = Join-Path $ProjectRoot '.cache'
$CacheFolders = @{
    HF_HOME='huggingface'; HF_HUB_CACHE='huggingface\hub'; HF_DATASETS_CACHE='huggingface\datasets'
    SENTENCE_TRANSFORMERS_HOME='sentence_transformers'; TORCH_HOME='torch'; XDG_CACHE_HOME='xdg'
    PIP_CACHE_DIR='pip'; UV_CACHE_DIR='uv'; TEMP='tmp'; TMP='tmp'; TMPDIR='tmp'
    GRADIO_TEMP_DIR='gradio'; PYTHONPYCACHEPREFIX='pycache'
}
foreach ($Item in $CacheFolders.GetEnumerator()) {
    $Target = Join-Path $CacheRoot $Item.Value
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    [Environment]::SetEnvironmentVariable($Item.Key, $Target, 'Process')
}
$env:PYTHONNOUSERSITE='1'
$env:PYTHONUTF8='1'
$env:PYTHONUNBUFFERED='1'
$env:GRADIO_ANALYTICS_ENABLED='False'
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:ANONYMIZED_TELEMETRY='False'

