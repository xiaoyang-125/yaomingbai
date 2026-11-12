// Package ocr 对应文档 4.2 OCR 识别模块。
// PaddleOCR（PP-OCRv4）以常驻子进程方式运行，Go 通过 Stdin/Stdout 按 JSON 行协议通信，
// 避免每张图片重复支付模型加载开销。
package ocr

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
)

// Line OCR 识别出的单行文本及其置信度
type Line struct {
	Text  string    `json:"text"`
	Score float64   `json:"score"`
	Box   [4][2]int `json:"box,omitempty"`
}

// Result 一次识别的完整结果
type Result struct {
	Code  int    `json:"code"`
	Text  string `json:"text"` // 全文拼接
	Lines []Line `json:"lines"`
	Error string `json:"error,omitempty"`
}

// request Go -> Python 的请求体
type request struct {
	ImagePath string `json:"image_path"`
	Cmd       string `json:"cmd,omitempty"` // exit 时使用
}

// Engine PaddleOCR 常驻子进程客户端
type Engine struct {
	python  string
	script  string
	mu      sync.Mutex
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	stdout  *bufio.Scanner
	started bool
}

func NewEngine(python, script string) *Engine {
	return &Engine{python: python, script: script}
}

// Start 拉起 OCR 常驻子进程
func (e *Engine) Start() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.started {
		return nil
	}
	cmd := exec.Command(e.python, e.script)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("获取 stdin 管道失败: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("获取 stdout 管道失败: %w", err)
	}
	cmd.Stderr = os.Stderr // Python 侧日志直接透出便于排查
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("启动 OCR 引擎失败: %w", err)
	}
	// 说明书全文可能超过默认 64KB 行缓冲，扩到 8MB
	sc := bufio.NewScanner(stdout)
	sc.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)

	e.cmd = cmd
	e.stdin = stdin
	e.stdout = sc
	e.started = true

	// 消费引擎就绪信号行 {"code":0,"msg":"engine_ready"}
	if sc.Scan() {
		// ready 行直接忽略；若读不到说明引擎启动异常
	}
	return nil
}

// Recognize 识别一张图片。线程安全：同一引擎串行复用。
func (e *Engine) Recognize(imagePath string) (*Result, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if !e.started {
		return nil, fmt.Errorf("OCR 引擎未启动")
	}
	reqBytes, _ := json.Marshal(request{ImagePath: imagePath})
	if _, err := e.stdin.Write(append(reqBytes, '\n')); err != nil {
		return nil, fmt.Errorf("写入 OCR 请求失败: %w", err)
	}
	if !e.stdout.Scan() {
		if err := e.stdout.Err(); err != nil {
			return nil, fmt.Errorf("读取 OCR 响应失败: %w", err)
		}
		return nil, fmt.Errorf("OCR 引擎已退出")
	}
	var res Result
	if err := json.Unmarshal(e.stdout.Bytes(), &res); err != nil {
		return nil, fmt.Errorf("解析 OCR 响应失败: %w", err)
	}
	if res.Code != 0 {
		return nil, fmt.Errorf("OCR 识别错误: %s", res.Error)
	}
	return &res, nil
}

// Close 通知子进程退出并等待
func (e *Engine) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if !e.started {
		return
	}
	exitReq, _ := json.Marshal(request{Cmd: "exit"})
	_, _ = e.stdin.Write(append(exitReq, '\n'))
	if e.cmd != nil && e.cmd.Process != nil {
		_, _ = e.cmd.Process.Wait()
	}
	e.started = false
}
