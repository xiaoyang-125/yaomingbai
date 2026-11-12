@echo off
chcp 65001 >nul
REM 药明白一键启动脚本（Windows / cmd）
REM 自动完成：安装前端依赖 -> 构建前端 -> 编译后端 -> 启动服务

setlocal
set ROOT=%~dp0..
cd /d "%ROOT%"

if not exist "web\node_modules" (
    echo [1/3] 安装前端依赖...
    pushd web
    call npm install
    popd
)

echo [1/3] 构建前端...
pushd web
call npm run build
popd

echo [2/3] 编译后端...
go build -o bin\yaomingbai.exe .\cmd\server

echo [3/3] 启动服务：http://127.0.0.1:8080
bin\yaomingbai.exe
