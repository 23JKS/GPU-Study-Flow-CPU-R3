#requires -version 5.1
param(
    [ValidateSet('Both','V4','V7','Qwen','Runtime','Embedding')][string]$Models,
    [string]$ImportFrom,
    [switch]$Offline
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $Root
$Repo = '23JKS/GPU-Study-Flow-CPU-R3'
$Downloads = Join-Path $Root '.downloads'
[void][IO.Directory]::CreateDirectory($Downloads)
Add-Type -AssemblyName System.Net.Http
Add-Type -AssemblyName System.IO.Compression.FileSystem
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$httpHandler = [Net.Http.HttpClientHandler]::new()
$httpHandler.AllowAutoRedirect = $false
$Client = [Net.Http.HttpClient]::new($httpHandler)
$Client.Timeout = [timespan]::FromMinutes(10)
$Client.MaxResponseContentBufferSize = 85MB
$Client.DefaultRequestHeaders.UserAgent.ParseAdd('GPU-Study-Flow-R3/1')
$script:Auth = $null
function Get-ReleaseAuth {
    if ($script:Auth) { return $script:Auth }
    if ($Offline) { throw 'Offline mode: local files missing. Choose the correct import folder.' }
    if (!(Get-Command git.exe -ErrorAction SilentlyContinue)) { throw 'Please install Git for Windows with Git Credential Manager.' }
    $request = 'protocol=https' + [char]10 + 'host=github.com' + [char]10 + 'username=23JKS' + [char]10 + [char]10
    $pair = $request | git.exe credential fill
    if ($LASTEXITCODE -ne 0) { throw 'GitHub login failed. Check Git Credential Manager and your private repository access.' }
    foreach ($line in $pair) {
        if ($line.StartsWith('password=')) {
            $script:Auth = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer',$line.Substring(9))
        }
    }
    if (!$script:Auth) { throw 'No GitHub credential. Sign in using Git Credential Manager.' }
    return $script:Auth
}
function Get-GitHubResponse([string]$Path,[string]$Accept) {
    if (!$Path.StartsWith("/repos/$Repo/releases/")) { throw 'Unrecognized API path' }
    $uri = [uri]("https://api.github.com" + $Path)
    for ($hop=0; $hop -lt 5; $hop++) {
        $req = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Get,$uri)
        try {
            if ($hop -eq 0) { $req.Headers.Authorization = Get-ReleaseAuth }
            $req.Headers.Accept.ParseAdd($Accept)
            $response = $Client.SendAsync($req).GetAwaiter().GetResult()
        } finally { $req.Dispose() }
        $code = [int]$response.StatusCode
        if ($code -eq 200) { return $response }
        $next = $response.Headers.Location
        $response.Dispose()
        if (($code -notin @(301,302,303,307,308)) -or !$next) { throw "GitHub HTTP $code. Check Release access." }
        $uri = [uri]::new($uri,$next)
        if ($uri.Scheme -ne 'https' -or $uri.Host -notmatch '(^|\.)(githubusercontent\.com|github\.com)$') { throw 'Unexpected asset host.' }
    }
    throw 'Too many GitHub redirects'
}
function Get-Assets($Index) {
    if ($Index.repo -ne $Repo) { throw 'Unexpected release owner' }
    # Old manifests pin a release ID. A new version can be packaged by tag
    # before GitHub assigns its ID. All part hashes are still checked locally.
    $releaseId = 0L
    if ($Index.PSObject.Properties['release']) { $releaseId = [long]$Index.release }
    if ($releaseId -le 0 -and $Index.tag -notmatch '^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,126}$') {
        throw 'Invalid release tag.'
    }
    for ($attempt=0; $attempt -lt 5; $attempt++) {
        try {
            if ($releaseId -le 0) {
                $response = Get-GitHubResponse "/repos/$Repo/releases/tags/$($Index.tag)" 'application/vnd.github+json'
                try { $releaseInfo = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult() | ConvertFrom-Json }
                finally { $response.Dispose() }
                if ($releaseInfo.tag_name -cne $Index.tag -or $releaseInfo.draft -or [long]$releaseInfo.id -le 0) {
                    throw 'Release tag is not available.'
                }
                $releaseId = [long]$releaseInfo.id
            }
            $path = "/repos/$Repo/releases/$releaseId/assets?per_page=100"
            $response = Get-GitHubResponse $path 'application/vnd.github+json'
            try { $assets = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult() | ConvertFrom-Json }
            finally { $response.Dispose() }
            $map = @{}
            foreach ($asset in $assets) {
                if ($asset.state -eq 'uploaded') { $map[$asset.name] = $asset.id }
            }
            return $map
        } catch {
            if ($Offline -or $attempt -eq 4) { throw 'Cannot list Release files. Check the version, GitHub login and connection.' }
            Start-Sleep -Seconds (3+3*$attempt)
        }
    }
}
function Get-ByteHash([byte[]]$Bytes) {
    $alg = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($alg.ComputeHash($Bytes))).Replace('-','').ToLowerInvariant() }
    finally { $alg.Dispose() }
}
function Get-DeploymentHash([string]$File) {
    $alg=[Security.Cryptography.SHA256]::Create()
    $stream=[IO.File]::OpenRead($File)
    try { return ([BitConverter]::ToString($alg.ComputeHash($stream))).Replace('-','').ToLowerInvariant() }
    finally { $stream.Dispose(); $alg.Dispose() }
}
function Confirm-File([string]$File,$Index) {
    return ([IO.File]::Exists($File) -and ([IO.FileInfo]::new($File).Length -eq [long]$Index.size) -and ((Get-DeploymentHash $File) -eq $Index.sha256))
}
function Install-Artifact([string]$Name,[string]$Folder) {
    $index = Get-Content -LiteralPath "deploy\manifests\$Name-parts.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([IO.Path]::GetFileName($index.name) -ne $index.name) { throw 'Invalid artifact name' }
    [void][IO.Directory]::CreateDirectory($Folder)
    $target = Join-Path $Folder $index.name
    $temp = Join-Path $Downloads ($index.name + '.partial')
    if (Confirm-File $target $index) {
        Write-Host "OK  $($index.name)"
        return $target
    }
    if ([IO.File]::Exists($target)) { throw "File does not match the expected hash. Move it aside and retry: $target" }
    $local = @((Join-Path (Join-Path $Root '.import') $index.name))
    if ($ImportFrom) {
        foreach ($dir in @('.','models','models\embeddings')) {
            $local += Join-Path (Join-Path $ImportFrom $dir) $index.name
        }
    }
    foreach ($file in $local) {
        if (Confirm-File $file $index) {
            Write-Host "Importing $($index.name)"
            [IO.File]::Copy($file,$temp,$true)
            break
        }
    }
    $assets=$null
    $fp=[IO.File]::Open($temp,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
    try {
        $n=0
        foreach ($piece in $index.parts) {
            $n++
            $size=[int]$piece.size
            $offset=[long]$piece.start
            if ($fp.Position -ne $offset -or $size -lt 1 -or $size -gt 80MB) { throw 'Invalid release metadata.' }
            $label = "$($index.name)  [$n/$($index.parts.Count)]"
            if ($fp.Length -ge $offset + $size) {
                $buf = [byte[]]::new($size)
                $read=0
                while ($read -lt $size) {
                    $take=$fp.Read($buf,$read,$size-$read)
                    if (!$take) { throw 'Cannot read local download' }
                    $read+=$take
                }
                if ((Get-ByteHash $buf) -eq $piece.sha256) { Write-Host "OK  $label"; $buf=$null;continue }
            }
            $fp.SetLength($offset)
            $fp.Position=$offset
            if ($Offline) { throw "Missing offline file: $($index.name). Copy it to .import or specify -ImportFrom." }
            if ($null -eq $assets) { $assets=Get-Assets $index }
            $id=$assets[$piece.name]
            if (!$id) { throw "Release file not ready: $($piece.name). Retry later." }
            for ($try=1; $try -le 6; $try++) {
                try {
                    Write-Host "GET $label"
                    $resp=Get-GitHubResponse "/repos/$Repo/releases/assets/$id" 'application/octet-stream'
                    try { $buf=$resp.Content.ReadAsByteArrayAsync().GetAwaiter().GetResult() }
                    finally { $resp.Dispose() }
                    if ($buf.Length -ne $size -or (Get-ByteHash $buf) -ne $piece.sha256) { throw 'Chunk checksum mismatch' }
                    break
                } catch {
                    if ($try -eq 6) { throw "Download failed for $label. Rerun Setup.cmd to resume." }
                    Write-Host 'Retrying the same chunk...'
                    Start-Sleep -Seconds (4*$try)
                }
            }
            $fp.Write($buf,0,$buf.Length)
            $fp.Flush()
            $buf=$null
        }
        $fp.SetLength([long]$index.size)
    } finally { $fp.Dispose() }
    if (!(Confirm-File $temp $index)) { throw 'Final SHA-256 verification failed.' }
    [IO.File]::Move($temp,$target)
    Write-Host "Verified: $($index.name)"
    return $target
}
function Confirm-Runtime {
    $manifest=Get-Content -LiteralPath 'deploy\manifests\runtime-files.json' -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($row in $manifest.PSObject.Properties) {
        $file=Join-Path $Root $row.Name
        if ($row.Name -match '^(data|workbench/enhanced)/') {
            $file=Join-Path (Join-Path $Root 'knowledge') ([IO.Path]::GetFileName($row.Name))
        }
        if (![IO.File]::Exists($file) -or (Get-DeploymentHash $file) -ne $row.Value) { return $false }
    }
    return $true
}
function Install-Runtime {
    if (Confirm-Runtime) { Write-Host 'CPU runtime and course index are ready.';return }
    $file=Install-Artifact 'runtime' $Downloads
    $zip=[IO.Compression.ZipFile]::OpenRead($file)
    try {
        foreach ($entry in $zip.Entries) {
            # The private Git checkout already contains the original byte-for-byte knowledge snapshot.
            if ($entry.FullName -match '^(data|workbench/enhanced)/') {continue}
            $to=[IO.Path]::GetFullPath([IO.Path]::Combine($Root,$entry.FullName))
            if (!$to.StartsWith($Root+'\',[StringComparison]::OrdinalIgnoreCase) -or $entry.FullName -notmatch '^(python/|models/runtime/)') {throw 'Invalid archive entry.'}
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($to))
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$to,$true)
        }
    } finally { $zip.Dispose() }
    if (!(Confirm-Runtime)) { throw 'Runtime integrity check failed. Close the workbench and retry.' }
    Write-Host 'CPU runtime and course index verified.'
}
try {
    if (![Environment]::Is64BitOperatingSystem) {throw 'Windows x64 required.'}
    if (!$Models) {
        Write-Host 'GPU Study Flow | Windows CPU | Select models'
        Write-Host '1. Nanbeige V4 + Qwen (about 9 GB of downloads)'
        Write-Host '2. Nanbeige V4 only (about 3.3 GB)'
        Write-Host '3. Qwen3.5-9B only (about 6.4 GB)'
        Write-Host '4. Runtime and embedding only (no answer model)'
        Write-Host '5. Nanbeige V7 with runtime and embedding (about 3.3 GB)'
        $choice=Read-Host 'Choose 1, 2, 3, 4 or 5 (default 1)'
        $Models=switch ($choice) { '2' {'V4'} '3' {'Qwen'} '4' {'Embedding'} '5' {'V7'} '1' {'Both'} '' {'Both'} default {throw 'Invalid choice'} }
    }
    if ($ImportFrom) { $ImportFrom=(Resolve-Path -LiteralPath $ImportFrom).Path }
    Install-Runtime
    if ($Models -ne 'Runtime') {
        $mod=Join-Path $Root 'models'
        $null=Install-Artifact 'embedding' (Join-Path $mod 'embeddings')
        if ($Models -in @('Both','V4')) { $null=Install-Artifact 'v4' $mod }
        if ($Models -eq 'V7') { $null=Install-Artifact 'v7' $mod }
        if ($Models -in @('Both','Qwen')) { $null=Install-Artifact 'qwen' $mod }
        if ($Models -eq 'Embedding') { Write-Host 'Embedding ready. Install V4, V7 or Qwen to answer questions.' }
        else { Write-Host 'Ready. Start the offline workbench using Start-CPU.cmd.' }
    }
} finally {
    $script:Auth=$null
    $Client.Dispose()
    $httpHandler.Dispose()
}
