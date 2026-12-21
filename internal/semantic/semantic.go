// Package semantic 对应流水线 4.5 防幻觉交叉校验的第三道：语义一致性判定。
// 算法本体在 engine/semantic_verify.py：自训 hfl/rbt3 句对二分类模型，
// 判断大模型改写后的文本与说明书原文是否语义一致（阈值来自模型 meta.json）。
package semantic

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"
	"time"
)

// Item 单条待判定句对（a=说明书原文，b=大模型改写）
type Item struct {
	Field string `json:"field"`
	A     string `json:"a"`
	B     string `json:"b"`
}

// Verdict 单条判定结果
type Verdict struct {
	Field      string  `json:"field"`
	Prob       float64 `json:"prob"`
	Consistent bool    `json:"consistent"`
}

// Response 与 engine/semantic_verify.py 输出的 JSON 一一对应
type Response struct {
	OK        bool      `json:"ok"`
	Error     string    `json:"error"`
	Threshold float64   `json:"threshold"`
	Results   []Verdict `json:"results"`
}

// Runner 语义一致性判定子进程调用器
type Runner struct {
	Python string // 图像引擎 Python 解释器
	Script string // semantic_verify.py 绝对路径
}

// Check 批量判定语义一致性，超时 60 秒
func (r *Runner) Check(items []Item) (*Response, error) {
	if len(items) == 0 {
		return &Response{OK: true}, nil
	}
	payload, err := json.Marshal(map[string]interface{}{"items": items})
	if err != nil {
		return nil, fmt.Errorf("语义判定请求序列化失败: %w", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, r.Python, r.Script)
	cmd.Stdin = bytes.NewReader(payload)
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("语义判定执行失败: %w", err)
	}
	// 取最后一行 JSON（防止模型加载时打印其它信息）
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	var resp Response
	if err := json.Unmarshal([]byte(lines[len(lines)-1]), &resp); err != nil {
		return nil, fmt.Errorf("语义判定输出解析失败: %w", err)
	}
	if !resp.OK {
		return nil, fmt.Errorf("语义判定返回异常: %s", resp.Error)
	}
	return &resp, nil
}
