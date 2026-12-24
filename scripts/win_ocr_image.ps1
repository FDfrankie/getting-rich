param(
    [Parameter(Mandatory=$true)][string]$ImagePath
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    if (-not $netTask.Wait(25000)) {
        throw "WinRT OCR task timed out after 25000ms ($($ResultType.FullName))"
    }
    return $netTask.Result
}

$fullPath = (Resolve-Path -LiteralPath $ImagePath).Path
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($fullPath)) ([Windows.Storage.StorageFile])
$stream = $null
$decoder = $null
$bitmap = $null
try {
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])

    $engine = $null
    try {
        $enLang = [Windows.Globalization.Language]::new("en-US")
        if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($enLang)) {
            $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($enLang)
        }
    } catch {
        $engine = $null
    }
    if ($null -eq $engine) {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    }
    if ($null -eq $engine) {
        throw "No Windows OCR engine available"
    }

    $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    # P272: Stitch words on matching Y-coordinates into single horizontal rows so
    # wide-spaced big-font lines (e.g. "LABS" + "B 352 190 ... C84") never split.
    $words = New-Object System.Collections.ArrayList
    foreach ($line in $res.Lines) {
        foreach ($w in $line.Words) {
            $r = $w.BoundingRect
            [void]$words.Add([PSCustomObject]@{
                Text = [string]$w.Text
                X    = [double]$r.X
                Y    = [double]$r.Y
                H    = [double]$r.Height
                CY   = [double]($r.Y + ($r.Height * 0.5))
            })
        }
    }
    if ($words.Count -eq 0) {
        foreach ($line in $res.Lines) {
            Write-Output $line.Text
        }
    } else {
        $sortedWords = $words | Sort-Object -Property CY, X
        $rows = New-Object System.Collections.ArrayList
        foreach ($w in $sortedWords) {
            $placed = $false
            foreach ($row in $rows) {
                $tol = [Math]::Max(8.0, [Math]::Max($row.AvgH, $w.H) * 0.60)
                if ([Math]::Abs($w.CY - $row.AvgCY) -le $tol) {
                    [void]$row.Items.Add($w)
                    $n = $row.Items.Count
                    $row.AvgCY = (($row.AvgCY * ($n - 1)) + $w.CY) / $n
                    $row.AvgH  = (($row.AvgH * ($n - 1)) + $w.H) / $n
                    $placed = $true
                    break
                }
            }
            if (-not $placed) {
                $items = New-Object System.Collections.ArrayList
                [void]$items.Add($w)
                [void]$rows.Add([PSCustomObject]@{
                    AvgCY = $w.CY
                    AvgH  = $w.H
                    Items = $items
                })
            }
        }
        foreach ($row in ($rows | Sort-Object -Property AvgCY)) {
            $lineText = (($row.Items | Sort-Object -Property X) | ForEach-Object { $_.Text }) -join " "
            Write-Output $lineText
        }
    }
} finally {
    if ($null -ne $bitmap -and ($bitmap -is [System.IDisposable])) {
        try {
            $bitmap.Dispose()
        } catch {
        }
    }
    if ($null -ne $decoder -and ($decoder -is [System.IDisposable])) {
        try {
            $decoder.Dispose()
        } catch {
        }
    }
    if ($null -ne $stream -and ($stream -is [System.IDisposable])) {
        try {
            $stream.Dispose()
        } catch {
        }
    }
}
