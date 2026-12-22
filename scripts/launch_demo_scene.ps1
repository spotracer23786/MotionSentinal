param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("shadow_high", "sudden_brake", "mixed_cl", "mixed_3d", "following_3d", "braking_3d", "wide_3d")]
    [string]$Scene,
    [ValidateSet("live", "replay", "webots3d")]
    [string]$Mode = "live"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path (Split-Path -Parent $RepoRoot) ".venv\Scripts\python.exe"
$WebotsExe = "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe"

switch ($Scene) {
    "shadow_high" {
        $World = Join-Path $RepoRoot "simulation\webots\worlds\roadwise_dense_high.wbt"
        $DefaultLog = Join-Path $RepoRoot "experiments\shadow_20261221_111837"
        $Tag = "demo_shadow_high"
        $Cam = "wide"
    }
    "sudden_brake" {
        $World = Join-Path $RepoRoot "simulation\webots\worlds\roadwise_p7_stage_d_brake.wbt"
        $DefaultLog = Join-Path $RepoRoot "experiments\p7t_d2_sudden_brake_20261222_104431"
        $Tag = "d2_sudden_brake"
        $Cam = "rear_side"
    }
    "mixed_cl" {
        $World = Join-Path $RepoRoot "simulation\webots\worlds\roadwise_p7_stage_e_mixed.wbt"
        $DefaultLog = Join-Path $RepoRoot "experiments\p7t_e1_mixed_20261222_104247"
        $Tag = "e1_mixed"
        $Cam = "chase"
    }
    "mixed_3d" {
        $World = Join-Path $RepoRoot "simulation\webots\worlds\roadwise_demo_mixed_3d.wbt"
        $DefaultLog = Join-Path $RepoRoot "experiments\p7t_e1_mixed_20261222_104247"
        $Tag = "demo_3d_mixed"
        $Cam = "chase"
    }
    "following_3d" {
        $World = Join-Path $RepoRoot "simulation\webots\worlds\roadwise_demo_following_3d.wbt"
        $DefaultLog = Join-Path $RepoRoot "experiments\p7t_c4_restart_20261221_214752"
        $Tag = "demo_3d_following"
        $Cam = "chase"
    }
    "braking_3d" {
        $World = Join-Path $RepoRoot "simulation\webots\worlds\roadwise_demo_braking_3d.wbt"
        $DefaultLog = Join-Path $RepoRoot "experiments\p7t_d2_sudden_brake_20261222_104431"
        $Tag = "demo_3d_braking"
        $Cam = "rear_side"
    }
    "wide_3d" {
        $World = Join-Path $RepoRoot "simulation\webots\worlds\roadwise_demo_wide_3d.wbt"
        $DefaultLog = Join-Path $RepoRoot "experiments\p7t_e1_mixed_20261222_104247"
        $Tag = "demo_3d_wide"
        $Cam = "wide"
    }
}

Push-Location $RepoRoot
try {
    $env:ROADWISE_P7_TRAFFIC_TAG = $Tag
    $env:ROADWISE_P7_CRUISE_KMH = "39.6"
    $env:ROADWISE_P7_DURATION_S = "30.0"
    $env:ROADWISE_DEMO_CAMERA = $Cam
    $env:ROADWISE_DEMO_DURATION_S = "28.0"

    if ($Mode -eq "replay") {
        & $VenvPython (Join-Path $RepoRoot "visualization\app.py") --replay --log-dir $DefaultLog --speed 1.0
    } elseif ($Mode -eq "webots3d") {
        & $WebotsExe --mode=realtime --fullscreen $World
    } else {
        Start-Process -FilePath $WebotsExe -ArgumentList @("--mode=realtime", $World) -WorkingDirectory $RepoRoot
        Start-Sleep -Seconds 2
        & $VenvPython (Join-Path $RepoRoot "visualization\app.py") --live --log-dir $DefaultLog --speed 1.0
    }
} finally {
    Pop-Location
}
