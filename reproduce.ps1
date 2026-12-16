$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if ($args.Count -eq 0) {
    python reproduce_all.py --check-env --quick
} else {
    python reproduce_all.py @args
}
