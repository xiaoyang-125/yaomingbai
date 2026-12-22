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
	// 药名标签常嵌套/换行：「【药品名称】通用名称：感冒灵颗粒」「通用名称 英文名称： 谷维素片」，故允许标签连续出现后再取值
	{"drug_name", "", regexp.MustCompile(`(?:(?:(?:【|\[)?\s*药\s*品\s*名\s*称\s*(?:】|\])?|(?:【|\[)?\s*通\s*用\s*名\s*称\s*(?:】|\])?|(?:【|\[)?\s*商\s*品\s*名\s*称\s*(?:】|\])?|(?:【|\[)?\s*英\s*文\s*名\s*称\s*(?:】|\])?)[\s:：]*)+([\p{Han}A-Za-z0-9]{2,30})`)},
	{"ingredients", "成分", regexp.MustCompile(`(?:(?:【|\[)?\s*成\s*分\s*(?:】|\])?|(?:【|\[)?\s*主\s*要\s*成\s*份\s*(?:】|\])?)[\s:：]*([\s\S]{1,200})`)},
	{"dosage", "用法", regexp.MustCompile(`(?:(?:【|\[)?\s*用\s*法\s*用\s*量\s*(?:】|\])?|(?:【|\[)?\s*用\s*法\s*与\s*用\s*量\s*(?:】|\])?|(?:【|\[)?\s*用\s*法\s*(?:】|\])?)[\s:：]*([\s\S]{1,300})`)},
	{"contraindication", "禁忌", regexp.MustCompile(`(?:【|\[)?\s*禁\s*忌\s*(?:】|\])?[\s:：]*([\s\S]{1,300})`)},
	{"adverse", "不良反应", regexp.MustCompile(`(?:【|\[)?\s*不\s*良\s*反\s*应\s*(?:】|\])?[\s:：]*([\s\S]{1,300})`)},
	{"precautions", "注意事项", regexp.MustCompile(`(?:【|\[)?\s*注\s*意\s*事\s*项\s*(?:】|\])?[\s:：]*([\s\S]{1,300})`)},
}

// nextSectionRe 用于截断的"下一个板块标题"关键字（兼容全角【】与半角[]）
var nextSectionRe = regexp.MustCompile(`((?:【|\[)?\s*(?:成\s*份|成\s*分|主\s*要\s*成\s*份|性\s*状|作\s*用\s*类\s*别|适\s*应\s*症|功\s*能\s*主\s*治|用\s*法\s*用\s*量|用\s*法\s*与\s*用\s*量|用\s*法|规\s*格|不\s*良\s*反\s*应|禁\s*忌|注\s*意\s*事\s*项|孕\s*妇\s*及|儿\s*童|老\s*年|药\s*物|贮\s*藏|包\s*装|有\s*效\s*期\s*至|批\s*准\s*文\s*号|生\s*产\s*企\s*业)\s*(?:】|\])?)`)

// dosageHintRe 匹配标题前一句剂量描述（倾斜拍摄时 OCR 会把用法用量首行排到标题之前）
var dosageHintRe = regexp.MustCompile(`[^。；;]*(?:一次|每次|一日|每日|每天)[^。；;]{2,60}。?$`)

// bracketLeaderRe 去掉最后一个板块标题结束符之前的内容（「【规 格】xxx」→「xxx」）
var bracketLeaderRe = regexp.MustCompile(`^[\s\S]*(?:】|\])`)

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
		// 兜底：倾斜拍摄时用法用量首行（如「一次10克（1袋），一日3次。」）会被 OCR 排到标题之前，
		// 段内没有任何剂量数字时回看标题前最近一句剂量描述并拼回。
		if sp.Key == "dosage" && !strings.ContainsAny(seg, "0123456789一二三四五六七八九十") {
			if idx := sp.Re.FindStringSubmatchIndex(cleaned); idx != nil && idx[0] > 0 {
				prefix := strings.TrimRight(cleaned[:idx[0]], " ")
				prefix = bracketLeaderRe.ReplaceAllString(prefix, "")
				if h := strings.TrimSpace(dosageHintRe.FindString(prefix)); h != "" && !strings.Contains(seg, h) {
					seg = h + " " + seg
				}
			}
		}
		if sp.Key == "dosage" {
			seg = keepDosageSentences(seg)
		}
		// 过滤纯标题命中（内容为空或过短）
		if len([]rune(seg)) >= 2 {
			out[sp.Key] = seg
		}
	}
	return out
}

// dosageSentenceRe 判断一句话是否在描述用药方法/剂量（过滤 OCR 串入用法用量段的警示/备注行）
var dosageSentenceRe = regexp.MustCompile(`(服|次|日|天|片|粒|袋|支|瓶|毫升|毫克|克|丸|滴|喷|贴|饭|餐|小时|分钟|医嘱|儿童|成人|小儿|老年|岁)`)

// keepDosageSentences 按句号切分用法用量段，仅保留含用药关键词的句子。
// 实拍 999 感冒灵中「量用药会导致肝肾功能异常。」被 OCR 排进用法用量段，会让改写多出原文没有的医嘱。
func keepDosageSentences(seg string) string {
	parts := strings.SplitAfter(seg, "。")
	kept := parts[:0]
	for _, p := range parts {
		if strings.TrimSpace(p) == "" {
			continue
		}
		if dosageSentenceRe.MatchString(p) {
			kept = append(kept, strings.TrimSpace(p))
		}
	}
	if len(kept) == 0 {
		return seg
	}
	return strings.Join(kept, "")
}

// titleRe 说明书标题模式：「咽炎片说明书」「999感冒灵颗粒说明书」
var titleRe = regexp.MustCompile(`([\p{Han}A-Za-z0-9]{2,20})\s*说\s*明\s*书`)

// GuessDrugName 从抽取结果或全文猜测药名，用于知识库模糊查询
func GuessDrugName(f Fields, ocrText string) string {
	if v, ok := f["drug_name"]; ok && len([]rune(v)) >= 2 {
		return v
	}
	// 兜底 1：说明书标题（OCR 中"通用名称"值被拆行时仍可命中，如「谷维素片说明书」）
	if m := titleRe.FindStringSubmatch(ocrText); m != nil {
		return m[1]
	}
	// 兜底 2：查找"XXX 颗粒/胶囊/片"模式
	m := regexp.MustCompile(`([\p{Han}A-Za-z]{2,20})\s*(?:颗\s*粒|胶\s*囊|片|口\s*服\s*液|糖\s*浆)`).
		FindStringSubmatch(ocrText)
	if m != nil {
		return m[1]
	}
	return ""
}

// ocrFixes 常见 OCR 形近字纠错（实拍说明书识别中观察到的错字 → 正确词）
var ocrFixes = []struct{ wrong, right string }{
	{"感置", "感冒"},
	{"禁总", "禁忌"},
	{"大使", "大便"},
	{"C藏", "贮藏"},
	{"c藏", "贮藏"},
	{"禁 最", "禁忌"},
	{"禁最", "禁忌"},
}

// CorrectOCR 对 OCR 全文做形近字纠错，需在特征抽取前调用，使抽取基准与展示/校验口径一致
func CorrectOCR(text string) string {
	for _, fx := range ocrFixes {
		text = strings.ReplaceAll(text, fx.wrong, fx.right)
	}
	return text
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
