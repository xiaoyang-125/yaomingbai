// Package handler 对应文档 4.7/4.8 的 HTTP 接口层。
// POST /api/upload  接收图片，立即返回 task_id
// GET  /api/result/:task_id  前端 2 秒轮询
package handler

import (
	"io"
	"net/http"
	"os"
	"path/filepath"

	"github.com/gin-gonic/gin"

	"yaomingbai/internal/config"
	"yaomingbai/internal/pipeline"
	"yaomingbai/internal/store"
)

const maxUploadSize = 10 << 20 // 10MB

// API 聚合接口依赖
type API struct {
	Cfg      *config.Config
	Store    *store.TaskStore
	Pipeline *pipeline.Pipeline
}

// Register 注册路由
func (a *API) Register(r *gin.Engine) {
	r.POST("/api/upload", a.Upload)
	r.GET("/api/result/:task_id", a.Result)
	r.GET("/api/health", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{"status": "ok"})
	})
}

// Upload 接收说明书照片，登记任务并启动异步流水线
func (a *API) Upload(c *gin.Context) {
	fh, err := c.FormFile("image")
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "请上传说明书照片（字段名 image）"})
		return
	}
	if fh.Size > maxUploadSize {
		c.JSON(http.StatusBadRequest, gin.H{"error": "图片过大，请小于 10MB"})
		return
	}

	// 生成任务并保存原图
	task := a.Store.Create()
	rawPath := filepath.Join(a.Cfg.UploadDir(), task.ID+"_raw.jpg")
	src, err := fh.Open()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "读取上传文件失败"})
		return
	}
	defer src.Close()
	dst, err := os.Create(rawPath)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "保存图片失败"})
		return
	}
	defer dst.Close()
	if _, err := io.Copy(dst, src); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "写入图片失败"})
		return
	}
	task.RawImagePath = rawPath

	// 异步执行：开协程串联 4.1~4.6（对应文档 4.7 go func）
	go a.Pipeline.Run(task)

	// 主 HTTP 线程直接返回 task_id
	c.JSON(http.StatusOK, gin.H{"task_id": task.ID})
}

// Result 返回任务状态快照供前端轮询
func (a *API) Result(c *gin.Context) {
	id := c.Param("task_id")
	task, ok := a.Store.Get(id)
	if !ok {
		c.JSON(http.StatusNotFound, gin.H{"error": "任务不存在"})
		return
	}
	c.JSON(http.StatusOK, task.Snapshot())
}
