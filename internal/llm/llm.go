// Package llm 对应文档 4.4 LLM 受限改写模块。
// 调用智谱 GLM-4-Flash（OpenAI 兼容协议），强约束 Prompt 强制输出固定键值 JSON，
// 剥离 ```json 标记后 json.Unmarshal，解析失败即标记生成失败。
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Output 受限生成的目标结构
type Output struct {
	Dosage           string `json:"dosage"`
	Contraindication string `json:"contraindication"`
}

// Client 智谱 OpenAI 兼容客户端
type Client struct {
	APIKey  string
	BaseURL string // https://open.bigmodel.cn/api/paas/v4
	Model   string // glm-4-flash
	HTTP    *http.Client
}

func NewClient(apiKey, baseURL, model string) *Client {
	return &Client{
		APIKey:  apiKey,
		BaseURL: strings.TrimRight(baseURL, "/"),
		Model:   model,
		HTTP:    &http.Client{Timeout: 60 * time.Second},
	}
}

const systemPrompt = `你是面向老年患者的用药说明通俗化助手。你的任务是把药品说明书的"用法用量"与"禁忌"
改写为老人能听懂的大白话。必须遵守：
1. 只改写输入中已有的信息，禁止添加、编造、推测任何数字、药品名、剂量、频次、症状。
2. 所有数字、单位、频次必须与原文完全一致，一个字都不能改。
3. 语气口语化，句子短，适合朗读。
4. 必须严格返回纯 JSON，格式为 {"dosage":"...","contraindication":"..."}，不要任何其他文字、解释或 markdown 标记。`

// Rewrite 受限改写：dosageText/contraindicationText 为正则抽取的原文
func (c *Client) Rewrite(ctx context.Context, dosageText, contraindicationText string) (*Output, error) {
	if c.APIKey == "" {
		return nil, fmt.Errorf("未配置 ZHIPU_API_KEY")
	}
	user := fmt.Sprintf("【用法用量原文】\n%s\n\n【禁忌原文】\n%s", dosageText, contraindicationText)

	var lastErr error
	for attempt := 0; attempt < 3; attempt++ { // 最多重试 3 次
		out, err := c.callOnce(ctx, user)
		if err == nil {
			return out, nil
		}
		lastErr = err
		time.Sleep(time.Duration(attempt+1) * time.Second)
	}
	return nil, fmt.Errorf("LLM 生成失败: %w", lastErr)
}

// chatRequest / chatResponse OpenAI 兼容协议结构
type chatRequest struct {
	Model       string    `json:"model"`
	Messages    []message `json:"messages"`
	Temperature float64   `json:"temperature"`
}
type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}
type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Error struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

func (c *Client) callOnce(ctx context.Context, userPrompt string) (*Output, error) {
	reqBody := chatRequest{
		Model: c.Model,
		Messages: []message{
			{Role: "system", Content: systemPrompt},
			{Role: "user", Content: userPrompt},
		},
		Temperature: 0.2, // 低温收敛，减少发散
	}
	raw, _ := json.Marshal(reqBody)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.BaseURL+"/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.APIKey)

	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(body))
	}
	var cr chatResponse
	if err := json.Unmarshal(body, &cr); err != nil {
		return nil, fmt.Errorf("解析响应失败: %w", err)
	}
	if cr.Error.Message != "" {
		return nil, fmt.Errorf("API 错误: %s", cr.Error.Message)
	}
	if len(cr.Choices) == 0 {
		return nil, fmt.Errorf("响应无 choices")
	}
	return parseStrictJSON(cr.Choices[0].Message.Content)
}

// parseStrictJSON 剥离 ```json 标记后严格解析（对应文档 4.4 JSON 解析）
func parseStrictJSON(s string) (*Output, error) {
	s = strings.TrimSpace(s)
	// 剥离 ```json ... ``` 围栏
	if strings.HasPrefix(s, "```") {
		s = strings.TrimPrefix(s, "```json")
		s = strings.TrimPrefix(s, "```")
		s = strings.TrimSuffix(s, "```")
		s = strings.TrimSpace(s)
	}
	// 兜底：截取首个 { 到末个 }
	if i := strings.Index(s, "{"); i >= 0 {
		if j := strings.LastIndex(s, "}"); j > i {
			s = s[i : j+1]
		}
	}
	var out Output
	if err := json.Unmarshal([]byte(s), &out); err != nil {
		return nil, fmt.Errorf("JSON 解析失败: %w, 原文: %.200s", err, s)
	}
	return &out, nil
}
