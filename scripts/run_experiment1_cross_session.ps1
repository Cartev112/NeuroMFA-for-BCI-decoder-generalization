param(
    [int[]]$Subjects = @(1, 2, 3, 4, 5, 6, 7, 8, 9),
    [string[]]$Models = @("eegnet", "shallowconvnet", "deep4net"),
    [int[]]$Seeds = @(1, 2, 3, 4, 5),
    [int]$Epochs = 100,
    [string]$OutputDir = "results/experiment1_cross_session"
)

python -m neuromfabci.train.run_experiment1_cross_session `
  --subjects $Subjects `
  --models $Models `
  --seeds $Seeds `
  --epochs $Epochs `
  --output-dir $OutputDir `
  --skip-existing
