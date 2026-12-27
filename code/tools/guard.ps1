# Safety watch for our own WSL jobs only (python started from touchcheck/stage6, 7 or 8). Never touches other programs.
# Hot GPU: pause, resume when cool. Memory or disk nearly full: pause and exit, so that Claude is woken to look.
param([int]$Every = 20, [switch]$Once)
$log = Join-Path $PSScriptRoot 'guard.log'; $paused = $false; $n = 0; $bad = 0; $thin = 0; $last = [datetime]::MinValue
function Send-Jobs($sig) { wsl -d Ubuntu-24.04 -u tc -- pkill "-$sig" -u tc -f 'touchcheck/stage[678]/' | Out-Null }
while ($true) {
  $o = Get-CimInstance Win32_OperatingSystem
  $free = $o.FreePhysicalMemory / 1MB; $commit = $o.FreeVirtualMemory / 1MB
  $g = (nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.total --format=csv,noheader,nounits) -split ',' | ForEach-Object { [double]$_ }
  $vram = ($g[2] - $g[1]) / 1024; $w = (wsl -d Ubuntu-24.04 -u tc -- cat /proc/meminfo) -join ' '
  $wsl = [double]([regex]::Match($w, 'MemAvailable:\s+(\d+)').Groups[1].Value) / 1MB
  $c = (Get-PSDrive C).Free / 1GB; $e = (Get-PSDrive E).Free / 1GB
  $line = '{0:HH:mm:ss} ram_free={1:N1} commit_free={2:N1} wsl_avail={3:N1} vram_free={4:N1} gpu={5}C C={6:N0} E={7:N0} paused={8}' -f (Get-Date), $free, $commit, $wsl, $vram, $g[0], $c, $e, $paused
  if ($n % 15 -eq 0 -or $Once) { Add-Content $log $line }
  if ($Once) { $line; break }
  if (-not $paused -and $g[0] -ge 85) { Send-Jobs STOP; $paused = $true; Add-Content $log "$line HOT, paused" }
  elseif ($paused -and $g[0] -le 72) { Send-Jobs CONT; $paused = $false; Add-Content $log "$line cooled, resumed" }
  # Windows is running out of memory it can promise: ask WSL to give back file cache (cache only, no data). At most every 12 minutes.
  if ($commit -lt 5 -and ((Get-Date) - $last).TotalMinutes -ge 12) {
    $last = Get-Date; Start-Process wsl -WindowStyle Hidden -ArgumentList '-d Ubuntu-24.04 -u root -- sh -c "echo 1 > /proc/sys/vm/drop_caches"'
    Add-Content $log "$line cache released"; Start-Sleep 15; continue }
  # Windows grows its page file in steps, so commit_free dips just before each step. Only a dip that lasts two minutes is a problem.
  if ($commit -lt 0.7) { $thin++ } else { $thin = 0 }
  if ($free -lt 4 -or $commit -lt 0.3 -or $thin -ge 6 -or $wsl -lt 1.2 -or $vram -lt 1 -or $c -lt 10 -or $e -lt 80) { $bad++ } else { $bad = 0 }
  if ($bad -ge 2) { Send-Jobs STOP; "$line LOW, our jobs are paused"; Add-Content $log "$line LOW, paused, guard exits"; break }
  $n++; Start-Sleep $Every
}
