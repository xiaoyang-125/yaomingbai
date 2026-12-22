package extract

import "testing"

func TestExtractDrugNameNestedLabel(t *testing.T) {
	cases := []struct {
		name string
		text string
		want string
	}{
		{"嵌套标签同行", "【药品名称】通用名称：感冒灵颗粒 汉语拼音：Ganmaoling Keli", "感冒灵颗粒"},
		{"标签被OCR拆行", "[药品名称] 通用名称 英文名称： 谷维素片 汉语拼音：Guweisu Pian", "谷维素片"},
		{"普通标注", "通用名称：咽炎片 【成份】玄参", "咽炎片"},
	}
	for _, c := range cases {
		if got := Extract(c.text)["drug_name"]; got != c.want {
			t.Errorf("%s: drug_name = %q, want %q", c.name, got, c.want)
		}
	}
}

func TestGuessDrugNameFallsBackToTitle(t *testing.T) {
	text := "谷维素片说明书 请仔细阅读说明书并按说明使用"
	if got := GuessDrugName(Fields{}, text); got != "谷维素片" {
		t.Errorf("GuessDrugName = %q, want 谷维素片", got)
	}
}

func TestCorrectOCR(t *testing.T) {
	in := "感置灵颗粒 【禁总】尚不明确 大使次数增多 【C藏】密封"
	want := "感冒灵颗粒 【禁忌】尚不明确 大便次数增多 【贮藏】密封"
	if got := CorrectOCR(in); got != want {
		t.Errorf("CorrectOCR = %q, want %q", got, want)
	}
}

func TestExtractStopsAtAsciiBracketSection(t *testing.T) {
	text := "【用法用量】口服。一次5片，一日3次。 [不良反应]恶心、呕吐、皮疹。 [禁忌]对本品过敏者禁用。"
	got := Extract(text)["dosage"]
	want := "口服。一次5片，一日3次。"
	if got != want {
		t.Errorf("dosage = %q, want %q", got, want)
	}
}

func TestExtractDosageBeforeTitleFallback(t *testing.T) {
	// 实拍 999 感冒灵：OCR 行排序把「一次10克…」排到了【用法用量】标题之前
	text := "【规 格】 一次10克（1袋），一日3次。 【用法用量】 开水冲服。 量用药会导致肝肾功能异常。 【禁 忌】严重肝肾功能不全者禁用。"
	got := Extract(text)["dosage"]
	want := "一次10克（1袋），一日3次。开水冲服。"
	if got != want {
		t.Errorf("dosage = %q, want %q", got, want)
	}
}
