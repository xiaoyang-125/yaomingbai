# 药明白一键启动脚本（PowerShell）
# 用法：在项目任意位置执行 scripts\run.ps1，或右键「使用 PowerShell 运行」

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path 'web\node_modules')) {
    Write-Host '[1/3] 安装前端依赖...'
    Push-Location web
    npm install
    Pop-Location
}

Write-Host '[1/3] 构建前端...'
Push-Location web
npm run build
Pop-Location

Write-Host '[2/3] 编译后端...'
& go build -o bin\yaomingbai.exe .\cmd\server

Write-Host '[3/3] 启动服务：http://127.0.0.1:8080'
& .\bin\yaomingbai.exe
