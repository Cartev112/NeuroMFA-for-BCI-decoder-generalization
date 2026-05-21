param(
    [int]$Subject = 1,
    [int]$Components = 6,
    [string]$OutputDir = "results/bnci_csp_baseline"
)

python -m neuromfabci.train.run_bnci_csp_baseline --subject $Subject --n-components $Components --output-dir $OutputDir
