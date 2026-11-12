// 药明白 —— 适老化用药说明书助手
// 启动流程：加载配置 -> 连接 MySQL（建库/建表/种子数据）-> 拉起 OCR 常驻引擎 -> 启动 Gin
package main

import (
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/gin-gonic/gin"

	"yaomingbai/internal/config"
	"yaomingbai/internal/handler"
	"yaomingbai/internal/llm"
	"yaomingbai/internal/model"
	"yaomingbai/internal/ocr"
	"yaomingbai/internal/pipeline"
	"yaomingbai/internal/store"
)

func main() {
	cfg := config.Load()

	// 运行时目录
	for _, dir := range []string{cfg.UploadDir(), cfg.AudioDir()} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			log.Fatalf("创建目录 %s 失败: %v", dir, err)
		}
	}

	// 知识库：json（默认，本机演示）/ mysql（答辩演示表设计）
	kb, err := buildKnowledgeBase(cfg)
	if err != nil {
		log.Fatalf("初始化知识库失败: %v", err)
	}

	// OCR 常驻子进程
	engine := ocr.NewEngine(cfg.VenvPython, cfg.OCRScript())
	if err := engine.Start(); err != nil {
		log.Fatalf("启动 OCR 引擎失败: %v", err)
	}
	defer engine.Close()

	if cfg.ZhipuAPIKey == "" {
		log.Printf("警告: 未配置 ZHIPU_API_KEY，LLM 改写将不可用")
	}

	taskStore := store.NewTaskStore()
	pl := &pipeline.Pipeline{
		Cfg:   cfg,
		KB:    kb,
		Store: taskStore,
		OCR:   engine,
		LLM:   llm.NewClient(cfg.ZhipuAPIKey, cfg.ZhipuBase, cfg.ZhipuModel),
	}

	gin.SetMode(gin.ReleaseMode)
	r := gin.New()
	r.Use(gin.Logger(), gin.Recovery())

	api := &handler.API{Cfg: cfg, Store: taskStore, Pipeline: pl}
	api.Register(r)

	// 运行时产物：处理后图片 / TTS 音频
	r.Static("/uploads", cfg.UploadDir())
	r.Static("/audio", cfg.AudioDir())

	// 前端：React 构建产物（web/dist），未匹配的路径统一回落到 index.html
	// 开发阶段可只跑 `npm run dev`（Vite 已配置 /api、/uploads、/audio 代理到本服务）
	if _, err := os.Stat(cfg.IndexHTML()); err != nil {
		log.Printf("警告: 未找到前端构建产物 %s，请先执行 `cd web && npm install && npm run build`", cfg.IndexHTML())
	} else {
		r.Static("/assets", filepath.Join(cfg.WebDist, "assets"))
		r.NoRoute(func(c *gin.Context) {
			if strings.HasPrefix(c.Request.URL.Path, "/api/") {
				c.JSON(http.StatusNotFound, gin.H{"error": "接口不存在"})
				return
			}
			c.File(cfg.IndexHTML())
		})
	}

	addr := ":" + cfg.Port
	log.Printf("药明白服务已启动: http://127.0.0.1%s", addr)
	log.Printf("图像引擎: %s | 引擎目录: %s", cfg.VenvPython, cfg.ScriptsDir)
	if err := r.Run(addr); err != nil {
		fmt.Fprintf(os.Stderr, "服务启动失败: %v\n", err)
		os.Exit(1)
	}
}

// buildKnowledgeBase 按配置构建知识库实现。
// json：把 data/seed_drugs.json 读进内存，不需要 MySQL；
// mysql：建库建表并导入种子数据，用于演示数据库设计。
func buildKnowledgeBase(cfg *config.Config) (model.KnowledgeBase, error) {
	if cfg.KBBackend == "mysql" {
		dbURL, dbName := splitDSN(cfg.MySQLDSN)
		if err := model.EnsureDatabase(cfg.MySQLDSN, dbURL, dbName); err != nil {
			return nil, fmt.Errorf("建库失败（请检查 MySQL 是否运行、账号密码是否正确）: %w", err)
		}
		db, err := model.Connect(cfg.MySQLDSN)
		if err != nil {
			return nil, fmt.Errorf("连接数据库失败: %w", err)
		}
		if n, err := model.SeedFromFile(db, cfg.SeedFile); err != nil {
			log.Printf("知识库种子数据导入失败: %v", err)
		} else if n > 0 {
			log.Printf("知识库已导入 %d 条说明书", n)
		}
		log.Printf("知识库: MySQL 实现（drug_manuals 表）")
		return model.NewMySQLKnowledgeBase(db), nil
	}

	kb, err := model.LoadJSONKnowledgeBase(cfg.SeedFile)
	if err != nil {
		return nil, err
	}
	log.Printf("知识库: JSON 实现，已加载 %d 条说明书（%s）", kb.Len(), cfg.SeedFile)
	return kb, nil
}

// splitDSN 把 GORM DSN 拆成「无库名管理串」与「库名」
// 输入形如 root:pass@tcp(127.0.0.1:3306)/yaomingbai?charset=...
func splitDSN(dsn string) (adminURL, dbName string) {
	// 找到 /dbname? 部分
	i := strings.LastIndex(dsn, ")")
	rest := dsn[i+1:] // /db?params
	q := strings.Index(rest, "?")
	if q >= 0 {
		dbName = strings.TrimPrefix(rest[:q], "/")
	} else {
		dbName = strings.TrimPrefix(rest, "/")
	}
	return dsn[:i+1] + "/", dbName
}
