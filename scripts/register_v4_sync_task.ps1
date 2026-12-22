# Đăng ký tác vụ Windows tự đồng bộ bản tin v4 từ Modal mỗi ngày (giờ VN).
# - 19:15 hằng ngày (app Modal vnfire-v4-daily phát bản tin lúc 18:30, chạy khoảng 7-10 phút)
# - 07:45 hằng ngày (lượt chấm điểm 07:15 tải điểm cháy vệ tinh ban đêm -> lớp 'đang cháy' mới)
# - Khi đăng nhập Windows (bù nếu máy tắt lúc 19:15); StartWhenAvailable cũng chạy bù lần bị lỡ.
# Chạy:   powershell -ExecutionPolicy Bypass -File scripts\register_v4_sync_task.ps1
# Gỡ:     Unregister-ScheduledTask -TaskName "VNFire v4 sync" -Confirm:$false
$root = Split-Path -Parent $PSScriptRoot
$python = (Get-Command python).Source
$action = New-ScheduledTaskAction -Execute $python -Argument "-X utf8 -m vnfire.ops.sync_local" -WorkingDirectory $root
$triggers = @(
    (New-ScheduledTaskTrigger -Daily -At "19:15"),
    (New-ScheduledTaskTrigger -Daily -At "07:45"),
    (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME)
)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "VNFire v4 sync" -Action $action -Trigger $triggers -Settings $settings `
    -Description "Kiểm tra định mức Modal rồi tải bản tin dự báo cháy rừng v4 về data/v4/predictions" -Force | Out-Null
Get-ScheduledTask -TaskName "VNFire v4 sync" | Select-Object TaskName, State
