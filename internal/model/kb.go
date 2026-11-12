// Package model 的知识库抽象层。
// 同一套查询接口下提供两种实现：
//   - JSON：启动时把 data/seed_drugs.json 读进内存，适合本机演示（默认）
//   - MySQL：GORM 查询 drug_manuals 表，答辩讲数据库设计时切换使用
//
// 两种实现的数据源本来就是同一个 JSON，查询语义保持一致。
package model

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"gorm.io/gorm"
)

// KnowledgeBase 说明书知识库查询接口（防幻觉校验的知识库比对入口）
type KnowledgeBase interface {
	FindByDrugNameLike(name string) (*DrugManual, error)
}

// ---- JSON 实现 ----

// JSONKnowledgeBase 内存知识库
type JSONKnowledgeBase struct {
	drugs []DrugManual
}

// LoadJSONKnowledgeBase 从种子 JSON 加载知识库
func LoadJSONKnowledgeBase(path string) (*JSONKnowledgeBase, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("读取知识库文件失败: %w", err)
	}
	var items []seedItem
	if err := json.Unmarshal(raw, &items); err != nil {
		return nil, fmt.Errorf("解析知识库 JSON 失败: %w", err)
	}
	kb := &JSONKnowledgeBase{drugs: make([]DrugManual, 0, len(items))}
	for i, it := range items {
		kb.drugs = append(kb.drugs, DrugManual{
			ID:                uint(i + 1),
			DrugName:          it.DrugName,
			Ingredients:       it.Ingredients,
			Dosage:            it.Dosage,
			Contraindications: it.Contraindications,
			AdverseReactions:  it.AdverseReactions,
			Precautions:       it.Precautions,
		})
	}
	if len(kb.drugs) == 0 {
		return nil, fmt.Errorf("知识库为空: %s", path)
	}
	return kb, nil
}

// Len 知识库条目数
func (k *JSONKnowledgeBase) Len() int { return len(k.drugs) }

// FindByDrugNameLike 与 SQL 的 drug_name LIKE '%name%' 等价
func (k *JSONKnowledgeBase) FindByDrugNameLike(name string) (*DrugManual, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return nil, nil
	}
	for i := range k.drugs {
		if strings.Contains(k.drugs[i].DrugName, name) {
			d := k.drugs[i]
			return &d, nil
		}
	}
	return nil, nil
}

// ---- MySQL 实现 ----

// MySQLKnowledgeBase 基于 drug_manuals 表的知识库
type MySQLKnowledgeBase struct {
	DB *gorm.DB
}

func NewMySQLKnowledgeBase(db *gorm.DB) *MySQLKnowledgeBase {
	return &MySQLKnowledgeBase{DB: db}
}

func (k *MySQLKnowledgeBase) FindByDrugNameLike(name string) (*DrugManual, error) {
	return FindByDrugNameLike(k.DB, name)
}
