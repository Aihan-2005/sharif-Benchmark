param([string]$ProjectDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "SpaMo-Persian"))
$ErrorActionPreference = "Stop"
$Commit = "aee7f8b6ea8201b710690adcce6f46260dd11bba"
$Repo = "https://github.com/eddie-euijun-hwang/SpaMo.git"

if ((Test-Path $ProjectDir) -and !(Test-Path (Join-Path $ProjectDir ".git"))) {
    throw "$ProjectDir exists but is not a git repository."
}
if (!(Test-Path (Join-Path $ProjectDir ".git"))) {
    git clone $Repo $ProjectDir
    git -C $ProjectDir checkout --detach $Commit
} else {
    $Current = git -C $ProjectDir rev-parse HEAD
    if ($Current -ne $Commit) {
        throw "Existing repository is at $Current, expected $Commit. Use a fresh destination or inspect local changes."
    }
}
Copy-Item -Path (Join-Path $PSScriptRoot "overlay\*") -Destination $ProjectDir -Recurse -Force
Copy-Item -Path (Join-Path $PSScriptRoot "README_FA.md") -Destination (Join-Path $ProjectDir "README_FA.md") -Force
python (Join-Path $ProjectDir "scripts\apply_persian_patches.py") --root $ProjectDir
Write-Host "SpaMo Persian project installed at $ProjectDir"
