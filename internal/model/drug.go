// Package model 对应文档 3 数据库设计：drug_manuals 表 + GORM 映射 + 知识库种子导入。
package model

import (
	"encoding/json"
	"fmt"
	"os"

	"gorm.io/driver/mysql"
	"gorm.io/gorm"
	"gorm.io/gorm/logger"
)

// DrugManual 说明书结构化知识库（对应文档 3 drug_manuals 表）
type DrugManual struct {
	ID                uint   `gorm:"primaryKey;autoIncrement" json:"id"`
	DrugName          string `gorm:"type:varchar(128);index;comment:药名" json:"drug_name"`
	Ingredients       string `gorm:"type:varchar(512);comment:成分" json:"ingredients"`
	Dosage            string `gorm:"type:varchar(1024);comment:标准用法用量" json:"dosage"`
	Contraindications string `gorm:"type:varchar(1024);comment:禁忌" json:"contraindications"`
	AdverseReactions  string `gorm:"type:varchar(1024);comment:不良反应" json:"adverse_reactions"`
	Precautions       string `gorm:"type:varchar(1024);comment:注意事项" json:"precautions"`
}

// TableName 表名固定为 drug_manuals
func (DrugManual) TableName() string { return "drug_manuals" }

// EnsureDatabase 先用管理串连接并建库（若不存在）
func EnsureDatabase(dsn, adminURL, dbName string) error {
	if dbName == "" {
		return fmt.Errorf("DSN 中未包含库名")
	}
	db, err := gorm.Open(mysql.Open(adminURL), &gorm.Config{
		Logger: logger.Default.LogMode(logger.Silent),
	})
	if err != nil {
		return err
	}
	stmt := fmt.Sprintf("CREATE DATABASE IF NOT EXISTS `%s` DEFAULT CHARACTER SET utf8mb4", dbName)
	return db.Exec(stmt).Error
}

// Connect 业务库连接 + 自动建表
func Connect(dsn string) (*gorm.DB, error) {
	db, err := gorm.Open(mysql.Open(dsn), &gorm.Config{
		Logger: logger.Default.LogMode(logger.Warn),
	})
	if err != nil {
		return nil, err
	}
	if err := db.AutoMigrate(&DrugManual{}); err != nil {
		return nil, err
	}
	return db, nil
}

// seedItem 种子文件条目
type seedItem struct {
	DrugName          string `json:"drug_name"`
	Ingredients       string `json:"ingredients"`
	Dosage            string `json:"dosage"`
	Contraindications string `json:"contraindications"`
	AdverseReactions  string `json:"adverse_reactions"`
	Precautions       string `json:"precautions"`
}

// SeedFromFile 表为空时从 JSON 导入知识库；返回导入条数
func SeedFromFile(db *gorm.DB, path string) (int, error) {
	var count int64
	if err := db.Model(&DrugManual{}).Count(&count).Error; err != nil {
		return 0, err
	}
	if count > 0 {
		return 0, nil // 已有数据，跳过
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	var items []seedItem
	if err := json.Unmarshal(raw, &items); err != nil {
		return 0, err
	}
	batch := make([]DrugManual, 0, len(items))
	for _, it := range items {
		batch = append(batch, DrugManual{
			DrugName:          it.DrugName,
			Ingredients:       it.Ingredients,
			Dosage:            it.Dosage,
			Contraindications: it.Contraindications,
			AdverseReactions:  it.AdverseReactions,
			Precautions:       it.Precautions,
		})
	}
	if err := db.Create(&batch).Error; err != nil {
		return 0, err
	}
	return len(batch), nil
}

// FindByDrugNameLike 知识库模糊查询（防幻觉知识库比对入口）
func FindByDrugNameLike(db *gorm.DB, name string) (*DrugManual, error) {
	if name == "" {
		return nil, nil
	}
	var d DrugManual
	err := db.Where("drug_name LIKE ?", "%"+name+"%").First(&d).Error
	if err != nil {
		if err == gorm.ErrRecordNotFound {
			return nil, nil
		}
		return nil, err
	}
	return &d, nil
}
