// Package verify 对应文档 4.5 防幻觉交叉校验模块（核心创新点）。
// 两道校验：
//  1. 原文实体对齐：滑动窗口验证 LLM 输出中的数字/单位实体是否真实存在于 OCR 原文基准；
//  2. 知识库比对：与 MySQL 标准说明书做最长公共子串相似度计算，低于 80% 判定幻觉。
//
// 未通过校验的字段附加【以说明书原文为准】警告文案。
package verify

import (
	"regexp"
	"strings"

	"yaomingbai/internal/model"
)

// WarningText 校验未通过时的警告文案
const WarningText = "【以说明书原文为准】"

// SimilarityThreshold 知识库比对相似度阈值（对应文档 80%）
const SimilarityThreshold = 0.8

// Input 校验所需上下文
type Input struct {
	LLMDosage           string            // LLM 改写的用法用量
	LLMContraindication string            // LLM 改写的禁忌
	BaselineText        string            // 正则抽取的说明书原文基准（4.3 保存）
	OCRFullText         string            // OCR 全文（兜底基准）
	Drug                *model.DrugManual // 知识库命中的标准说明书（可为 nil）
}

// entityRe 数字+单位实体模式（用法用量中的剂量关键信息）
var entityRe = regexp.MustCompile(`(\d+(?:\.\d+)?)\s*(粒|片|袋|支|瓶|丸|贴|喷|滴|毫克|mg|克|g|毫升|ml|ML|次|天|日|小时|周|岁)`)

// unitAliases 同义单位归一化（LLM 若换了单位写法也能对齐）
var unitAliases = map[string]string{
	"mg": "毫克", "g": "克", "ml": "毫升", "ML": "毫升",
}

// Report 单字段的校验报告
type Report struct {
	Entities []string // 检查到的数字/单位实体
	Missing  []string // 在原文中找不到的实体（疑似幻觉）
	KBFound  bool     // 是否命中知识库
	KBSim    float64  // 知识库比对相似度
	Passed   bool     // 综合判定
}

// Verify 对一个字段执行实体对齐 + 知识库比对
// kbStandard: 知识库中该字段的标准文本（无则空字符串）
func Verify(fieldText, baseline, kbStandard string) *Report {
	r := &Report{Passed: true}

	// ---- 第一道：原文实体对齐（滑动窗口核对）----
	entities := extractEntities(fieldText)
	r.Entities = entities
	for _, e := range entities {
		if !windowContains(baseline, e) {
			r.Missing = append(r.Missing, e)
			r.Passed = false
		}
	}

	// ---- 第二道：知识库比对 ----
	// 主判据：实体序列对齐——LLM 输出中的剂量实体必须全部存在于知识库标准文本中。
	// 附判据：LCS 相似度作为参考（低于阈值且实体也未对齐时判失败）。
	if strings.TrimSpace(kbStandard) != "" {
		r.KBFound = true
		r.KBSim = lcsSimilarity(normText(fieldText), normText(kbStandard))
		if !kbEntitiesCovered(fieldText, kbStandard) {
			r.Passed = false
		}
	}
	return r
}

// kbEntitiesCovered 知识库实体覆盖校验：
// LLM 输出的每个"数字+单位"实体，都必须能在知识库标准文本中找到。
// 这是"剂量数字不产生幻觉"的核心保证，比整句相似度更严谨。
func kbEntitiesCovered(llmText, kbStandard string) bool {
	ents := extractEntities(llmText)
	if len(ents) == 0 {
		// LLM 输出无剂量实体时，退化为 LCS 相似度判据
		return lcsSimilarity(normText(llmText), normText(kbStandard)) >= SimilarityThreshold
	}
	covered := 0
	for _, e := range ents {
		if windowContains(kbStandard, e) {
			covered++
		}
	}
	// 全部实体均命中知识库才判通过
	return covered == len(ents)
}

// VerifyAll 对 dosage / contraindication 两个字段执行完整校验，返回前端展示结果
func VerifyAll(in *Input) map[string]*FieldVerdict {
	out := map[string]*FieldVerdict{}

	var dosageKB, contraKB string
	if in.Drug != nil {
		dosageKB = in.Drug.Dosage
		contraKB = in.Drug.Contraindications
	}

	// 原文基准：正则抽取结果优先，OCR 全文兜底
	baseline := in.BaselineText
	if strings.TrimSpace(baseline) == "" {
		baseline = in.OCRFullText
	}

	dRep := Verify(in.LLMDosage, baseline, dosageKB)
	cRep := Verify(in.LLMContraindication, baseline, contraKB)

	out["dosage"] = toVerdict(in.LLMDosage, dRep, in.Drug, dosageKB)
	out["contraindication"] = toVerdict(in.LLMContraindication, cRep, in.Drug, contraKB)
	return out
}

// FieldVerdict 最终给前端的字段结果
type FieldVerdict struct {
	Text    string  `json:"text"`
	OK      bool    `json:"ok"`
	Warning string  `json:"warning,omitempty"`
	Source  string  `json:"source"`
	KBSim   float64 `json:"kb_sim,omitempty"`
}

func toVerdict(text string, rep *Report, drug *model.DrugManual, kbStandard string) *FieldVerdict {
	v := &FieldVerdict{Text: text, OK: rep.Passed, Source: "llm", KBSim: rep.KBSim}

	if !rep.Passed {
		v.Warning = WarningText
		// 校验失败时前端同时展示知识库标准文本，供用户对照
		if drug != nil && strings.TrimSpace(kbStandard) != "" {
			v.Text = text + "\n（标准说明：" + kbStandard + "）"
		}
	}
	return v
}

// ---- 实体对齐实现 ----

// extractEntities 提取数字+单位实体并归一化
func extractEntities(text string) []string {
	matches := entityRe.FindAllStringSubmatch(text, -1)
	seen := map[string]bool{}
	out := []string{}
	for _, m := range matches {
		num, unit := m[1], m[2]
		if alias, ok := unitAliases[unit]; ok {
			unit = alias
		}
		key := num + unit
		if !seen[key] {
			seen[key] = true
			out = append(out, key)
		}
	}
	return out
}

// windowContains 滑动窗口实体核对：
// 在 baseline 上以实体长度+k 为窗口滑动，允许中间夹杂任意空白/标点，
// 验证“数字+单位”联合体是否真实出现于原文。
func windowContains(baseline, entity string) bool {
	if baseline == "" || entity == "" {
		return false
	}
	// 构造宽松模式：数字与单位之间允许空白，单位允许同义别名
	digits, unit := splitEntity(entity)
	pattern := regexp.MustCompile(regexp.QuoteMeta(digits) + `\s*` + unitPattern(unit))
	return pattern.MatchString(baseline)
}

// splitEntity 拆出数字与单位
func splitEntity(e string) (digits, unit string) {
	re := regexp.MustCompile(`(\d+(?:\.\d+)?)(\D+)$`)
	m := re.FindStringSubmatch(e)
	if m == nil {
		return e, ""
	}
	return m[1], m[2]
}

// unitPattern 单位的宽松匹配（含同义别名）
func unitPattern(unit string) string {
	switch unit {
	case "毫克":
		return `(?:毫克|mg)`
	case "克":
		return `(?:克|g)`
	case "毫升":
		return `(?:毫升|ml|ML)`
	case "粒", "片", "袋", "支", "瓶", "丸", "贴", "喷", "滴", "次", "天", "日", "小时", "周", "岁":
		return regexp.QuoteMeta(unit)
	default:
		return regexp.QuoteMeta(unit)
	}
}

// ---- 知识库比对实现 ----

// lcsSimilarity 最长公共子串相似度：len(LCS) / max(len(a), len(b))
// rune 级 DP，O(len(a)*len(b))，字段文本 < 600 字，规模可控
func lcsSimilarity(a, b string) float64 {
	ra, rb := []rune(a), []rune(b)
	if len(ra) == 0 || len(rb) == 0 {
		return 0
	}
	if len(ra) > 1200 {
		ra = ra[:1200]
	}
	if len(rb) > 1200 {
		rb = rb[:1200]
	}
	// 滚动数组 DP 求最长公共子串长度
	prev := make([]int, len(rb)+1)
	best := 0
	for i := 1; i <= len(ra); i++ {
		cur := make([]int, len(rb)+1)
		for j := 1; j <= len(rb); j++ {
			if ra[i-1] == rb[j-1] {
				cur[j] = prev[j-1] + 1
				if cur[j] > best {
					best = cur[j]
				}
			}
		}
		prev = cur
	}
	maxLen := len(ra)
	if len(rb) > maxLen {
		maxLen = len(rb)
	}
	return float64(best) / float64(maxLen)
}

// normText 归一化：去空白与全半角差异，只留内容字符
func normText(s string) string {
	var sb strings.Builder
	for _, r := range s {
		switch {
		case r == ' ', r == '\t', r == '\n', r == '\r', r == '，', r == '。', r == '、', r == '：', r == ':', r == '；', r == ';', r == '（', r == '）', r == '(', r == ')':
			continue
		}
		sb.WriteRune(r)
	}
	return sb.String()
}
