package config

import (
	"bufio"
	"os"
	"path/filepath"
	"strings"
)

// Config 全局配置，来源优先级：环境变量 > .env 文件 > 默认值
type Config struct {
	Port        string // HTTP 监听端口
	MySQLDSN    string // MySQL 连接串（GORM 格式）
	ZhipuAPIKey string // 智谱 GLM API Key
	ZhipuModel  string // 模型名，默认 glm-4-flash
	ZhipuBase   string // 智谱 OpenAI 兼容端点

	VenvPython string // 图像引擎 Python 解释器路径
	ScriptsDir string // Python 引擎脚本目录（默认 engine/）
	DataDir    string // 运行时数据目录（uploads / audio）
	SeedFile   string // 知识库种子数据文件
	KBBackend  string // 知识库实现：json（默认） / mysql
	WebDist    string // React 构建产物目录（默认 web/dist）
}

// Load 从工作目录读取 .env 并与环境变量合并
func Load() *Config {
	c := &Config{
		Port:       "8080",
		ZhipuModel: "glm-4-flash",
		ZhipuBase:  "https://open.bigmodel.cn/api/paas/v4",
	}
	loadDotEnv(".env")

	c.Port = getenv("PORT", c.Port)
	c.MySQLDSN = getenv("MYSQL_DSN", "root:@tcp(127.0.0.1:3306)/yaomingbai?charset=utf8mb4&parseTime=True&loc=Local")
	c.ZhipuAPIKey = getenv("ZHIPU_API_KEY", "")
	c.ZhipuModel = getenv("ZHIPU_MODEL", c.ZhipuModel)
	c.ZhipuBase = getenv("ZHIPU_BASE", c.ZhipuBase)

	c.VenvPython = getenv("IMAGE_ENGINE_PY", "python")
	c.ScriptsDir = getenv("SCRIPTS_DIR", "engine")
	c.DataDir = getenv("DATA_DIR", "storage")
	c.SeedFile = getenv("SEED_FILE", "data/seed_drugs.json")
	c.KBBackend = getenv("KB_BACKEND", "json")
	c.WebDist = getenv("WEB_DIST", "web/dist")

	for _, p := range []*string{&c.ScriptsDir, &c.DataDir, &c.WebDist} {
		if abs, err := filepath.Abs(*p); err == nil {
			*p = abs
		}
	}
	return c
}

// UploadDir 原图与预处理产物目录
func (c *Config) UploadDir() string { return filepath.Join(c.DataDir, "uploads") }

// AudioDir TTS 音频输出目录
func (c *Config) AudioDir() string { return filepath.Join(c.DataDir, "audio") }

// IndexHTML React 单页应用入口
func (c *Config) IndexHTML() string { return filepath.Join(c.WebDist, "index.html") }

// PreprocScript 预处理脚本绝对路径
func (c *Config) PreprocScript() string { return filepath.Join(c.ScriptsDir, "preprocess.py") }

// OCRScript OCR 引擎脚本绝对路径
func (c *Config) OCRScript() string { return filepath.Join(c.ScriptsDir, "ocr_engine.py") }

// TTSScript TTS 脚本绝对路径
func (c *Config) TTSScript() string { return filepath.Join(c.ScriptsDir, "tts_engine.py") }

// QualityScript 质量判定脚本绝对路径
func (c *Config) QualityScript() string { return filepath.Join(c.ScriptsDir, "quality_gate.py") }

// SemanticScript 语义一致性判定脚本绝对路径
func (c *Config) SemanticScript() string { return filepath.Join(c.ScriptsDir, "semantic_verify.py") }

func getenv(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// loadDotEnv 极简 .env 解析（KEY=VALUE，# 注释）
func loadDotEnv(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.Trim(strings.TrimSpace(v), `"'`)
		if os.Getenv(k) == "" {
			os.Setenv(k, v)
		}
	}
}
