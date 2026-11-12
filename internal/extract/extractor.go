// Package extract 对应文档 4.3 正则特征抽取模块。
// 从 OCR 全文中按板块标题切分说明书字段，作为后续防幻觉校验的"原文基准"。
package extract

import (
	"regexp"
	"strings"
)

// 板块定义：key -> 匹配板块标题的正则
var sectionPatterns = []struct {
	Key   string
	Title string // 用于顺序截断的其他板块标题
	Re    *regexp.Regexp
}{
	{"drug_name", "", regexp.MustCompile(`(?:【?\s*药\s*品\s*名\s*称\s*】?|【?\s*通\s*用\s*名\s*称\s*】?)[\s:：]*([\p{Han}A-Za-z0-9]{2,30})`)},
	{"ingredients", "成分", regexp.MustCompile(`(?:【?\s*成\s*分\s*】?|【?\s*主\s*要\s*成\s*份\s*】?)[\s:：]*([\s\S]{1,200})`)},
	{"dosage", "用法", regexp.MustCompile(`(?:【?\s*用\s*法\s*用\s*量\s*】?|【?\s*用\s*法\s*与\s*用\s*量\s*】?|【?\s*用\s*法\s*】?)[\s:：]*([\s\S]{1,300})`)},
	{"contraindication", "禁忌", regexp.MustCompile(`【?\s*禁\s*忌\s*】?[\s:：]*([\s\S]{1,300})`)},
	{"adverse", "不良反应", regexp.MustCompile(`【?\s*不\s*良\s*反\s*应\s*】?[\s:：]*([\s\S]{1,300})`)},
	{"precautions", "注意事项", regexp.MustCompile(`【?\s*注\s*意\s*事\s*项\s*】?[\s:：]*([\s\S]{1,300})`)},
}

// nextSectionRe 用于截断的"下一个板块标题"关键字
var nextSectionRe = regexp.MustCompile(`(【?\s*(?:成\s*份|成\s*分|主\s*要\s*成\s*份|性\s*状|作\s*用\s*类\s*别|适\s*应\s*症|功\s*能\s*主\s*治|用\s*法\s*用\s*量|用\s*法\s*与\s*用\s*量|用\s*法|规\s*格|不\s*良\s*反\s*应|禁\s*忌|注\s*意\s*事\s*项|孕\s*妇\s*及|儿\s*童|老\s*年|药\s*物|贮\s*藏|包\s*装|有\s*效\s*期\s*至|批\s*准\s*文\s*号|生\s*产\s*企\s*业)\s*】?)`)

// Fields 抽取结果：板块 -> 原文内容
type Fields map[string]string

// Extract 从 OCR 全文抽取各板块，并在遇到下一个板块标题时截断（对应文档 4.3 截断处理）
func Extract(ocrText string) Fields {
	cleaned := strings.Map(func(r rune) rune {
		if r == '\n' || r == '\r' || r == '\t' {
			return ' '
		}
		return r
	}, ocrText)

	out := Fields{}
	for _, sp := range sectionPatterns {
		m := sp.Re.FindStringSubmatch(cleaned)
		if m == nil {
			continue
		}
		seg := strings.TrimSpace(m[1])
		// 截断处理：段内一旦出现下一个板块标题，立即截断
		if loc := nextSectionRe.FindStringIndex(seg); loc != nil {
			seg = strings.TrimSpace(seg[:loc[0]])
		}
		// 过滤纯标题命中（内容为空或过短）
		if len([]rune(seg)) >= 2 {
			out[sp.Key] = seg
		}
	}
	return out
}

// GuessDrugName 从抽取结果或全文猜测药名，用于知识库模糊查询
func GuessDrugName(f Fields, ocrText string) string {
	if v, ok := f["drug_name"]; ok && len([]rune(v)) >= 2 {
		return v
	}
	// 兜底：查找"XXX 说明书"模式
	m := regexp.MustCompile(`([\p{Han}A-Za-z]{2,20})\s*(?:说\s*明\s*书|颗\s*粒|胶\s*囊|片|口\s*服\s*液|糖\s*浆)`).
		FindStringSubmatch(ocrText)
	if m != nil {
		return m[1]
	}
	return ""
}

// BaselineText 拼接所有抽取原文，供实体对齐校验使用
func (f Fields) BaselineText() string {
	keys := []string{"dosage", "contraindication", "ingredients", "adverse", "precautions"}
	var sb strings.Builder
	for _, k := range keys {
		if v, ok := f[k]; ok {
			sb.WriteString(v)
			sb.WriteString(" ")
		}
	}
	return sb.String()
}
