# Registers (or replaces) the weekly AiMemoryBackup scheduled task.
# Sunday 02:45, before the 03:00 scheduled dream. StartWhenAvailable runs a
# missed slot at the next chance (laptop asleep on Sunday night).
# Backups go to <home>\backups and only the newest 8 there are kept;
# manual backups next to memory.db are never touched.
param(
    [string]$DataHome = $(if ($env:AI_MEMORY_HOME) { $env:AI_MEMORY_HOME } else { "C:\ai-mem\data" }),
    [int]$Keep = 8
)
$ErrorActionPreference = "Stop"
$repo = Resolve-Path "$PSScriptRoot\.."
$py = Join-Path $repo ".venv\Scripts\pythonw.exe"
$script = Join-Path $repo "scripts\backup_db.py"
$argList = "`"$script`" `"$DataHome`" --dir `"$DataHome\backups`" --keep $Keep --log `"$DataHome\logs\backup.log`""

$action = New-ScheduledTaskAction -Execute $py -Argument $argList -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At "02:45"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName "AiMemoryBackup" -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "Weekly WAL-safe backup of ai-memory's memory.db (keeps newest $Keep)" -Force | Out-Null

$t = Get-ScheduledTask -TaskName "AiMemoryBackup"
"registered: " + $t.TaskName + " state=" + $t.State + " next=" + (Get-ScheduledTaskInfo -TaskName "AiMemoryBackup").NextRunTime
