// Package tts 对应文档 4.6 语音合成模块。
// 调用 Python tts_engine.py 子进程，双引擎设计：
//
//	主引擎 Edge-TTS（zh-CN-XiaoxiaoNeural，-20% 语速，MP3，需联网）
//	降级引擎 Windows SAPI 本地语音（Huihui 女声，放慢语速，WAV，离线可用）
//
// 网络不可达时引擎自动降级，Speak 返回实际生成的文件名（后缀可能是 .wav）。
package tts

import (
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// Speaker TTS 合成器
type Speaker struct {
	Python string // 图像引擎 Python 解释器
	Script string // tts_engine.py 绝对路径
}

// Result 引擎返回的合成结果
type Result struct {
	Code     int    `json:"code"`
	Audio    string `json:"audio"`
	Engine   string `json:"engine"`
	Format   string `json:"format"`
	ErrorMsg string `json:"error"`
}

// Speak 将 text 合成语音写入 outPath（或降级后的 .wav 路径），返回引擎结果
func (s *Speaker) Speak(text, outPath string) (*Result, error) {
	// 截断超长文本，避免单次合成超出服务限制
	runes := []rune(strings.TrimSpace(text))
	if len(runes) > 600 {
		runes = runes[:600]
	}
	if len(runes) == 0 {
		return nil, fmt.Errorf("合成文本为空")
	}
	text = string(runes)

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, s.Python, s.Script, text, outPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("TTS 合成失败: %v, 输出: %s", err, string(out))
	}
	// 从输出中解析引擎 JSON（降级时实际文件路径/格式以 JSON 为准）
	res := &Result{}
	if i := strings.Index(string(out), "{"); i >= 0 {
		if j := strings.LastIndex(string(out), "}"); j > i {
			_ = json.Unmarshal(out[i:j+1], res)
		}
	}
	if res.Audio == "" {
		return nil, fmt.Errorf("TTS 输出未含音频路径: %s", string(out))
	}
	return res, nil
}

// AudioFileName 生成音频文件名（taskID.mp3；降级时引擎会生成同名 .wav）
func AudioFileName(taskID string) string {
	return filepath.Clean(taskID + ".mp3")
}

// NarrationText 拼接最终播报文本：药名 + 通俗化用法 + 禁忌
func NarrationText(drugName string, dosage, contraindication string) string {
	var sb strings.Builder
	if drugName != "" {
		sb.WriteString("您要了解的药是，" + drugName + "。")
	}
	if dosage != "" {
		sb.WriteString("怎么吃： " + dosage + " ")
	}
	if contraindication != "" {
		sb.WriteString("特别注意： " + contraindication)
	}
	return sb.String()
}
