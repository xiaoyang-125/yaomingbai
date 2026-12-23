// Package pipeline 对应文档 4.7 后端任务流转与并发管理。
// 收到图片后开启 go func 协程，依次调用 4.1~4.6 六个模块，
// 每完成一步更新 sync.Map 中的任务状态，任一环节失败写入 failed。
package pipeline

import (
	"context"
	"fmt"
	"log"
	"path/filepath"
	"strings"

	"yaomingbai/internal/config"
	"yaomingbai/internal/extract"
	"yaomingbai/internal/llm"
	"yaomingbai/internal/model"
	"yaomingbai/internal/ocr"
	"yaomingbai/internal/preproc"
	"yaomingbai/internal/quality"
	"yaomingbai/internal/semantic"
	"yaomingbai/internal/store"
	"yaomingbai/internal/tts"
	"yaomingbai/internal/verify"
)

// ocrMinRunes 文本字符数低于该值直接判定识别失败（对应文档 4.2 拦截规则）
const ocrMinRunes = 20

// Pipeline 异步流水线
type Pipeline struct {
	Cfg   *config.Config
	KB    model.KnowledgeBase
	Store *store.TaskStore
	OCR   *ocr.Engine
	LLM   *llm.Client
}

// Run 单个任务的异步流水线（在独立 goroutine 中执行）
func (p *Pipeline) Run(task *store.TaskState) {
	defer func() {
		if r := recover(); r != nil {
			task.Fail("流水线异常", fmt.Sprintf("%v", r))
			log.Printf("[task %s] panic: %v", task.ID, r)
		}
	}()

	ctx := context.Background()

	// ---- 4.0 图像质量判定（自训 MobileNetV3 迁移学习模型前置拦截）----
	task.SetStatus(store.StatusPreproc, "正在检查照片质量")
	gate := &quality.Gate{Python: p.Cfg.VenvPython, Script: p.Cfg.QualityScript()}
	if q, err := gate.Check(task.RawImagePath); err != nil {
		// 质量判定属增强步骤：模型不可用时跳过，不阻断主流程
		log.Printf("[task %s] 质量判定不可用（跳过）: %v", task.ID, err)
	} else if !q.OK {
		task.Fail("照片质量不合格", q.Reason)
		log.Printf("[task %s] 质量判定拦截: label=%s conf=%.3f", task.ID, q.Label, q.Confidence)
		return
	}

	// ---- 4.1 图像预处理 ----
	task.SetStatus(store.StatusPreproc, "正在优化图片清晰度")
	procPath := filepath.Join(p.Cfg.UploadDir(), task.ID+"_proc.jpg")
	pre := &preproc.Runner{Python: p.Cfg.VenvPython, Script: p.Cfg.PreprocScript()}
	ocrInput := task.RawImagePath
	if err := pre.Run(task.RawImagePath, procPath); err != nil {
		// 预处理属增强步骤：失败不中断，回退原图
		log.Printf("[task %s] 预处理失败（回退原图）: %v", task.ID, err)
	} else {
		ocrInput = procPath
		task.SetInternal(procPath, "", nil)
		task.SetStatus(store.StatusPreproc, "图片优化完成，开始识别")
	}

	// ---- 4.2 OCR 识别 ----
	res, err := p.OCR.Recognize(ocrInput)
	if err != nil {
		log.Printf("[task %s] OCR 识别失败: %v", task.ID, err)
		task.Fail("OCR 识别失败", "文字识别失败，请重新拍照")
		return
	}
	text := res.Text
	if len([]rune(text)) < ocrMinRunes {
		task.Fail("OCR 识别失败", "识别到的文字太少，请靠近说明书、对准焦点后重拍")
		return
	}
	task.SetStatus(store.StatusOCRDone, "文字识别完成，正在理解内容")

	// OCR 形近字纠错（感置→感冒 / 禁总→禁忌 / 大使→大便 / C藏→贮藏）
	text = extract.CorrectOCR(text)

	// ---- 4.3 正则特征抽取（原文基准） ----
	fields := extract.Extract(text)
	task.SetInternal("", text, fields)
	if len(fields) < 2 {
		task.Fail("内容抽取失败", "未能从照片中识别出说明书板块（用法用量/禁忌等），请拍摄完整说明书")
		return
	}
	dosageRaw := fields["dosage"]
	contraRaw := fields["contraindication"]
	if dosageRaw == "" && contraRaw == "" {
		task.Fail("内容抽取失败", "照片中未找到用法用量与禁忌信息，请重新拍摄")
		return
	}

	// ---- 4.4 LLM 受限改写 ----
	if p.LLM.APIKey == "" {
		task.Fail("LLM 未配置", "服务端未配置 ZHIPU_API_KEY")
		return
	}
	llmOut, err := p.LLM.Rewrite(ctx, dosageRaw, contraRaw)
	if err != nil {
		task.Fail("LLM 生成失败", "智能改写失败，请稍后重试")
		return
	}
	task.SetStatus(store.StatusLLMDone, "内容已改写，正在安全核验")

	// ---- 4.5 防幻觉交叉校验 ----
	drugName := extract.GuessDrugName(fields, text)
	drug, err := p.KB.FindByDrugNameLike(drugName)
	if err != nil {
		log.Printf("[task %s] 知识库查询失败: %v", task.ID, err)
		drug = nil
	}
	verdicts := verify.VerifyAll(&verify.Input{
		LLMDosage:           llmOut.Dosage,
		LLMContraindication: llmOut.Contraindication,
		BaselineText:        fields.BaselineText(),
		OCRFullText:         text,
		Drug:                drug,
	})

	// 第三道：语义一致性（自训 hfl/rbt3 句对分类，原文 vs 改写）
	items := []semantic.Item{}
	if strings.TrimSpace(dosageRaw) != "" && strings.TrimSpace(llmOut.Dosage) != "" {
		items = append(items, semantic.Item{Field: "dosage", A: dosageRaw, B: llmOut.Dosage})
	}
	if strings.TrimSpace(contraRaw) != "" && strings.TrimSpace(llmOut.Contraindication) != "" {
		items = append(items, semantic.Item{Field: "contraindication", A: contraRaw, B: llmOut.Contraindication})
	}
	runner := &semantic.Runner{Python: p.Cfg.VenvPython, Script: p.Cfg.SemanticScript()}
	if sresp, err := runner.Check(items); err != nil {
		// 语义判定属增强步骤：模型不可用时跳过，不阻断主流程
		log.Printf("[task %s] 语义判定不可用（跳过）: %v", task.ID, err)
	} else {
		for _, sr := range sresp.Results {
			if v, ok := verdicts[sr.Field]; ok {
				verify.ApplySemantic(v, sr.Prob, sr.Consistent)
				log.Printf("[task %s] 语义判定 field=%s prob=%.4f consistent=%v threshold=%.2f",
					task.ID, sr.Field, sr.Prob, sr.Consistent, sresp.Threshold)
			}
		}
	}

	// 转换为前端展示结构（store.FieldResult）
	taskFields := map[string]*store.FieldResult{}
	for k, v := range verdicts {
		taskFields[k] = &store.FieldResult{
			Text:         v.Text,
			OK:           v.OK,
			Warning:      v.Warning,
			Source:       v.Source,
			SemanticProb: v.SemanticProb,
			SemanticOK:   v.SemanticOK,
		}
	}

	// ---- 4.6 TTS 语音合成（双引擎：Edge-TTS 主 + SAPI 本地降级）----
	narration := tts.NarrationText(drugName, llmOut.Dosage, llmOut.Contraindication)
	audioName := tts.AudioFileName(task.ID)
	audioPath := filepath.Join(p.Cfg.AudioDir(), audioName)
	sp := &tts.Speaker{Python: p.Cfg.VenvPython, Script: p.Cfg.TTSScript()}
	audioURL := ""
	if res, err := sp.Speak(narration, audioPath); err != nil {
		log.Printf("[task %s] TTS 失败（不影响文本结果）: %v", task.ID, err)
	} else {
		// 网络不可达时引擎自动降级为同名 .wav，URL 以引擎实际返回为准
		audioURL = "/audio/" + filepath.Base(res.Audio)
		log.Printf("[task %s] TTS 引擎=%s 格式=%s", task.ID, res.Engine, res.Format)
	}
	imageURL := ""
	if task.ProcImagePath != "" {
		imageURL = "/uploads/" + filepath.Base(task.ProcImagePath)
	}
	task.Finalize(drugName, taskFields, audioURL, imageURL)
	log.Printf("[task %s] success drug=%s kb_hit=%v", task.ID, drugName, drug != nil)
}
