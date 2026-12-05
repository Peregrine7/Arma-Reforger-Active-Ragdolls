# AMP training: start / stop / pause / resume / status - the generalist (amp\) or a SPECIALIST (amp_walk\, amp_crouch\)
#   .\train.ps1 start [walk|crouch]    resume that run (a new specialist starts from the generalist's amp\latest.pt)
#   .\train.ps1 stop [walk|crouch]     clean stop after the current iteration (from any window)
#   .\train.ps1 pause [walk|crouch]    hold between iterations (workers idle, nothing lost)
#   .\train.ps1 resume [walk|crouch]   continue after a pause
#   .\train.ps1 status [walk|crouch]   last progress line
#   .\train.ps1 newclips               (generalist) resume with the speed curriculum restarted
# pause / resume / stop with no name act on EVERY run (as a test does before Workbench plays)
param([string]$cmd = "status", [string]$spec = "", [int]$workers = 15)
Set-Location $PSScriptRoot
$flags = @("--walk", "--max_std", "0.15", "--lr_d", "5e-5", "--gp", "10", "--workers", "$workers")
$dir = "amp"
if ($spec -ne "") {
    $dir = "amp_$spec"
    $flags += @("--set", $spec, "--out", $dir, "--slope", "0", "--hold", "unarmed")     # specialists: flat ground, unarmed (for now)
    if ($spec -ne "fall") { $flags += @("--hits") }     # random hits + reactions; the fall specialist is knocked over instead
} else {
    $flags += @("--slope", "0.14")
}
$all = @(Get-ChildItem -Directory | Where-Object { ($_.Name -like "amp*" -or $_.Name -like "track_*" -or $_.Name -like "Teacher_*" -or $_.Name -like "Student_*") -and (Test-Path (Join-Path $_.FullName "latest.pt")) } | ForEach-Object { $_.Name })
$targets = @($dir)
if ($spec -eq "" -and ($cmd -eq "pause" -or $cmd -eq "resume" -or $cmd -eq "stop")) { $targets = $all }
switch ($cmd) {
    "start" {
        Remove-Item "$dir\STOP", "$dir\PAUSE" -ErrorAction SilentlyContinue
        if (Test-Path "$dir\latest.pt") { python fs_amp.py @flags --resume "$dir\latest.pt" }
        elseif ($spec -eq "fall") { Write-Host "new FALL specialist: starting from amp_walk\latest.pt"; python fs_amp.py @flags --resume amp_walk\latest.pt }
        elseif ($spec -ne "") { Write-Host "new specialist '$spec': starting from amp\latest.pt"; python fs_amp.py @flags --resume amp\latest.pt --cur_reset }
        else { Write-Host "no amp\latest.pt - starting a FRESH run"; python fs_amp.py @flags }
    }
    "newclips" { Remove-Item amp\STOP, amp\PAUSE -ErrorAction SilentlyContinue; python fs_amp.py @flags --resume amp\latest.pt --cur_reset }
    "stop"   { foreach ($t in $targets) { New-Item -ItemType File "$t\STOP" -Force | Out-Null; Write-Host "stop requested: $t ends after this iteration" } }
    "pause"  { foreach ($t in $targets) { New-Item -ItemType File "$t\PAUSE" -Force | Out-Null; Write-Host "pause requested: $t holds after this iteration" } }
    "resume" { foreach ($t in $targets) { Remove-Item "$t\PAUSE" -ErrorAction SilentlyContinue; Write-Host "resumed: $t" } }
    "status" { foreach ($t in $all) { Write-Host "$t : " -NoNewline; Get-Content "$t\progress.csv" -Tail 1 }; Write-Host "(iter, steps, ep len s, falls, task, style, speed err, D exp, D ours, push, std, seconds)" }
    default  { Write-Host "use: start | stop | pause | resume | status [walk|crouch]" }
}
