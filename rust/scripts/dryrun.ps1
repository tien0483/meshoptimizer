# Phase 0 dry-run verification script for the meshoptimizer Rust workspace.
# Run from `rust/`: pwsh ./scripts/dryrun.ps1 (or powershell -File ./scripts/dryrun.ps1)

$ErrorActionPreference = "Stop"
$RepoRustDir = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRustDir

try {
    Write-Host "=== 1. cargo check --workspace --all-targets ===" -ForegroundColor Cyan
    cargo check --workspace --all-targets
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== 2. cargo check -p meshopt --no-default-features (pure #![no_std] decode) ===" -ForegroundColor Cyan
    cargo check -p meshopt --no-default-features
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== 3. cargo check -p meshopt --no-default-features --features alloc,libm ===" -ForegroundColor Cyan
    cargo check -p meshopt --no-default-features --features alloc,libm
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== 4. cargo check -p meshopt --all-features ===" -ForegroundColor Cyan
    cargo check -p meshopt --all-features
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== 5. cargo test -p meshopt --test smoke (Phase 0 expected RED: not yet implemented) ===" -ForegroundColor Yellow
    $ErrorActionPreference = "Continue"
    cargo test -p meshopt --test smoke
    $smokeExit = $LASTEXITCODE
    if ($smokeExit -ne 0) {
        Write-Host "`n[Phase 0] Smoke tests compiled and failed RED as expected (exit $smokeExit)." -ForegroundColor Yellow
    } else {
        Write-Host "`nSmoke tests passed!" -ForegroundColor Green
    }
} finally {
    Pop-Location
}
