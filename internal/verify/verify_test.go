package verify

import (
	"testing"
)

func TestLCSSimilarity(t *testing.T) {
	cases := []struct {
		a, b string
		want float64
		min  float64
		max  float64
	}{
		{"每日三次每次一粒", "每日3次每次1粒", 0, 0, 0.5}, // 数字写法不同，相似度中等
		{"口服成人一次1粒一日2次", "口服成人一次1粒一日2次", 1.0, 0.9, 1.01},
		{"口服一次一片每日两次", "外用涂抹患处每日一次", 0, 0, 0.6},
	}
	for _, c := range cases {
		got := lcsSimilarity(c.a, c.b)
		if got < c.min || got > c.max {
			t.Errorf("lcsSimilarity(%q,%q)=%f, 期望 [%f,%f]", c.a, c.b, got, c.min, c.max)
		}
	}
}

func TestExtractEntities(t *testing.T) {
	ents := extractEntities("每日3次，每次1粒，加250毫克")
	want := map[string]bool{"3次": true, "1粒": true, "250毫克": true}
	for _, e := range ents {
		if !want[e] {
			t.Errorf("意外实体 %q", e)
		}
		delete(want, e)
	}
	if len(want) > 0 {
		t.Errorf("缺失实体 %v", want)
	}
}

func TestWindowContains(t *testing.T) {
	baseline := "口服成人一次1粒，一日2次（早晚各一次）"
	if !windowContains(baseline, "1粒") {
		t.Errorf("1粒 应存在于原文")
	}
	if !windowContains(baseline, "2次") {
		t.Errorf("2次 应存在于原文")
	}
	if windowContains(baseline, "3粒") {
		t.Errorf("3粒 不应存在于原文（应判幻觉）")
	}
	if windowContains(baseline, "5毫克") {
		t.Errorf("5毫克 不应存在于原文（应判幻觉）")
	}
}

func TestVerifyPassed(t *testing.T) {
	// 完全一致：应通过
	r := Verify("一次1粒，一日2次", "口服成人一次1粒，一日2次（早晚各一次）", "口服。成人，一次1粒，一日2次")
	if !r.Passed {
		t.Errorf("一致的字段应通过校验，实际未通过，缺失实体=%v", r.Missing)
	}
}

func TestVerifyHallucination(t *testing.T) {
	// LLM 编造了"5粒"，原文没有，应判失败
	r := Verify("一次5粒，一日2次", "口服成人一次1粒，一日2次", "口服。成人，一次1粒，一日2次")
	if r.Passed {
		t.Errorf("编造数字应判幻觉，实际通过了")
	}
	if len(r.Missing) == 0 {
		t.Errorf("应报告缺失实体")
	}
}
