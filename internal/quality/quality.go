// Package quality 对应流水线 4.0 图像质量判定（前置拦截）。
// 算法本体在 engine/quality_gate.py：自训 MobileNetV3-Small（ImageNet 预训练 -> 7 类迁移学习）
// 加规则兜底，输出照片是否可用；不可用时给出重拍原因，避免无效识别。
package quality

import (
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"
	"time"
)

// Result 与 engine/quality_gate.py 输出的 JSON 一一对应
type Result struct {
	OK         bool               `json:"ok"`
	Label      string             `json:"label"`
	Polarity   string             `json:"polarity"`
	Confidence float64            `json:"confidence"`
	Reason     string             `json:"reason"`
	Scores     map[string]float64 `json:"scores"`
}

// Gate 质量判定子进程调用器
type Gate struct {
	Python string // 图像引擎 Python 解释器
	Script string // quality_gate.py 绝对路径
}

// Check 对单张图片执行质量判定，超时 60 秒
func (g *Gate) Check(imagePath string) (*Result, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, g.Python, g.Script, imagePath)
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("质量判定执行失败: %w", err)
	}
	// 取最后一行 JSON（防止模型加载时打印其它信息）
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	var res Result
	if err := json.Unmarshal([]byte(lines[len(lines)-1]), &res); err != nil {
		return nil, fmt.Errorf("质量判定输出解析失败: %w", err)
	}
	if res.Label == "" { // 脚本内部异常兜底（{"ok":true,"error":...}），由上层跳过
		return nil, fmt.Errorf("质量判定返回异常")
	}
	return &res, nil
}
