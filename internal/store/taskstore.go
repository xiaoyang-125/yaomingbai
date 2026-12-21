package store

import (
	"crypto/rand"
	"encoding/hex"
	"sync"
	"time"
)

// Status 任务状态机的六种状态（对应文档 4.7）
type Status string

const (
	StatusPending Status = "pending"       // 已接收，排队处理
	StatusPreproc Status = "preprocessing" // 图像预处理中
	StatusOCRDone Status = "ocr_done"      // OCR 完成
	StatusLLMDone Status = "llm_done"      // LLM 改写完成
	StatusSuccess Status = "success"       // 全流程成功
	StatusFailed  Status = "failed"        // 任一环节失败
)

// FieldResult 单个字段的改写结果与校验标记（对应文档 4.5 输出标记）
type FieldResult struct {
	Text         string  `json:"text"`                    // 通俗化改写后的文本
	OK           bool    `json:"ok"`                      // 防幻觉校验是否通过
	Warning      string  `json:"warning,omitempty"`       // 校验未通过时的警告文案
	Source       string  `json:"source"`                  // 来源：llm=大模型改写 / kb=知识库兜底
	SemanticProb float64 `json:"semantic_prob,omitempty"` // 自训语义模型判定的一致概率
	SemanticOK   *bool   `json:"semantic_ok,omitempty"`   // 语义一致性判定结果（nil=未判定）
}

// TaskState 单个异步任务的完整状态
type TaskState struct {
	mu       sync.Mutex
	ID       string                  `json:"task_id"`
	Status   Status                  `json:"status"`
	Stage    string                  `json:"stage"`               // 人类可读的当前阶段
	DrugName string                  `json:"drug_name,omitempty"` // 识别出的药名
	Fields   map[string]*FieldResult `json:"fields,omitempty"`    // dosage / contraindication
	AudioURL string                  `json:"audio_url,omitempty"` // TTS 音频地址
	ImageURL string                  `json:"image_url,omitempty"` // 预处理后图片地址
	Error    string                  `json:"error,omitempty"`
	Created  time.Time               `json:"created_at"`
	Updated  time.Time               `json:"updated_at"`

	// 内部中间产物，不序列化给前端
	OCRText       string            `json:"-"`
	OCRBaseline   map[string]string `json:"-"` // 正则抽取的原文基准（防幻觉用）
	ProcImagePath string            `json:"-"`
	RawImagePath  string            `json:"-"`
}

// SetStatus 线程安全地更新状态与阶段描述
func (t *TaskState) SetStatus(s Status, stage string) {
	t.mu.Lock()
	t.Status = s
	t.Stage = stage
	t.Updated = time.Now()
	t.mu.Unlock()
}

// Fail 线程安全地标记失败
func (t *TaskState) Fail(stage, reason string) {
	t.mu.Lock()
	t.Status = StatusFailed
	t.Stage = stage
	t.Error = reason
	t.Updated = time.Now()
	t.mu.Unlock()
}

// Finalize 线程安全地写入最终结果并标记 success
func (t *TaskState) Finalize(drugName string, fields map[string]*FieldResult, audioURL, imageURL string) {
	t.mu.Lock()
	t.DrugName = drugName
	t.Fields = fields
	t.AudioURL = audioURL
	t.ImageURL = imageURL
	t.Status = StatusSuccess
	t.Stage = "完成"
	t.Updated = time.Now()
	t.mu.Unlock()
}

// SetInternal 线程安全地写入流水线中间产物
func (t *TaskState) SetInternal(procPath, ocrText string, baseline map[string]string) {
	t.mu.Lock()
	if procPath != "" {
		t.ProcImagePath = procPath
	}
	t.OCRText = ocrText
	t.OCRBaseline = baseline
	t.mu.Unlock()
}

// Snapshot 返回可安全序列化的副本（避免流水线并发写时锁住读端）
func (t *TaskState) Snapshot() *TaskState {
	t.mu.Lock()
	defer t.mu.Unlock()

	// 逐字段构造，避免复制 sync.Mutex
	cp := &TaskState{
		ID:            t.ID,
		Status:        t.Status,
		Stage:         t.Stage,
		DrugName:      t.DrugName,
		AudioURL:      t.AudioURL,
		ImageURL:      t.ImageURL,
		Error:         t.Error,
		Created:       t.Created,
		Updated:       t.Updated,
		OCRText:       t.OCRText,
		OCRBaseline:   t.OCRBaseline,
		ProcImagePath: t.ProcImagePath,
		RawImagePath:  t.RawImagePath,
	}
	cp.Fields = make(map[string]*FieldResult, len(t.Fields))
	for k, v := range t.Fields {
		fv := *v
		cp.Fields[k] = &fv
	}
	return cp
}

// TaskStore 全局任务表：sync.Map[taskID] -> *TaskState（对应文档 4.7 全局 sync.Map）
type TaskStore struct {
	m sync.Map
}

func NewTaskStore() *TaskStore { return &TaskStore{} }

// Create 生成 UUID v4 任务并登记
func (s *TaskStore) Create() *TaskState {
	id := newUUID()
	t := &TaskState{
		ID:      id,
		Status:  StatusPending,
		Stage:   "任务已创建，等待处理",
		Created: time.Now(),
		Updated: time.Now(),
	}
	s.m.Store(id, t)
	return t
}

// Get 按 ID 查询任务
func (s *TaskStore) Get(id string) (*TaskState, bool) {
	v, ok := s.m.Load(id)
	if !ok {
		return nil, false
	}
	return v.(*TaskState), true
}

// newUUID crypto/rand 生成 UUID v4（不引入外部依赖）
func newUUID() string {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return hex.EncodeToString(b[:4]) + "-" + hex.EncodeToString(b[4:6]) + "-" +
		hex.EncodeToString(b[6:8]) + "-" + hex.EncodeToString(b[8:10]) + "-" +
		hex.EncodeToString(b[10:16])
}
