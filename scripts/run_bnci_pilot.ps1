param(
    [int]$Subject = 1,
    [string]$Model = "deep4net",
    [int]$Epochs = 1,
    [string]$OutputDir = "results/bnci_pilot"
)

python -m neuromfabci.train.run_bnci_pilot --subject $Subject --model $Model --epochs $Epochs --output-dir $OutputDir
