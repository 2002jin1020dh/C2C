<#
  실행 중인 학습/평가 로그를 실시간으로 본다 (Ctrl+C 로 중단).

    .\watch.ps1                      → logs\ 안의 가장 최근 로그
    .\watch.ps1 logs\train_lora.log  → 특정 파일
    .\watch.ps1 -Lines 60            → 더 많이 보기

  진행바(tqdm/Trainer)는 캐리지리턴으로 같은 줄을 덮어쓰므로,
  추가분만 출력하지 않고 '마지막 N줄 다시 그리기' 방식을 쓴다.
  화면에 찍는 문구는 콘솔 코드페이지와 무관하게 깨지지 않도록 영문으로 둔다.
#>
param(
    [string]$Path = "",
    [int]$Lines = 40,
    [int]$IntervalSec = 2
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

try { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) } catch {}

function Resolve-LogPath {
    param([string]$p)
    if ($p) {
        if (-not [System.IO.Path]::IsPathRooted($p)) { $p = Join-Path $root $p }
        return $p
    }
    $newest = Get-ChildItem (Join-Path $root "logs\*.log") -ErrorAction SilentlyContinue |
              Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $newest) { return $null }
    return $newest.FullName
}

# 다른 프로세스가 쓰거나 통째로 덮어쓰는 중이어도 읽히도록 공유 모드로 연다
function Read-Shared {
    param([string]$file)
    $fs = $null
    $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
    try {
        $fs = New-Object System.IO.FileStream($file, [System.IO.FileMode]::Open,
                                              [System.IO.FileAccess]::Read, $share)
        $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8)
        return $sr.ReadToEnd()
    } catch {
        # 복사가 진행 중인 순간이면 잠깐 실패할 수 있다 → 다음 주기에 다시 시도
        Write-Verbose "read failed: $($_.Exception.Message)"
        return $null
    } finally {
        if ($fs) { $fs.Dispose() }
    }
}

$target = Resolve-LogPath $Path
if (-not $target) {
    Write-Host "No log file in logs\. Pass one explicitly:  .\watch.ps1 <path>" -ForegroundColor Yellow
    exit 1
}

Write-Host "Following: $target   (Ctrl+C to stop)" -ForegroundColor Cyan
$lastShown = ""

while ($true) {
    # 인자 없이 띄워둔 경우, 다음 단계 로그가 생기면 자동으로 갈아탄다
    if (-not $Path) {
        $newest = Resolve-LogPath ""
        if ($newest -and $newest -ne $target) {
            $target = $newest
            $lastShown = ""
        }
    }

    $raw = Read-Shared $target
    if ($null -ne $raw) {
        # 캐리지리턴으로 덮어쓴 진행바를 개별 줄로 펼친 뒤 마지막 N줄만
        $parts = $raw -split "[`r`n]+" | Where-Object { $_.Trim() -ne "" }
        $tail = ($parts | Select-Object -Last $Lines) -join "`n"
        if ($tail -ne $lastShown) {
            # 호스트가 화면 지우기를 지원하지 않는 경우(리다이렉션 등)엔 그냥 이어서 출력
            try { Clear-Host } catch {}
            Write-Host "=== $(Split-Path -Leaf $target) ===  refreshed $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Cyan
            Write-Host $tail
            $lastShown = $tail
        }
    }
    Start-Sleep -Seconds $IntervalSec
}
