$env:PYTHONPATH = Join-Path (Split-Path -Parent $PSScriptRoot) "src"
python -m neuromfabci.train.run_toy
