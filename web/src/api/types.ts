// 与 Go 后端 store.TaskState.Snapshot() 的 JSON 结构一一对应。

export type TaskStatus =
  | 'pending'
  | 'preprocessing'
  | 'ocr_done'
  | 'llm_done'
  | 'success'
  | 'failed'

/** 单个字段的大白话改写结果与防幻觉校验标记 */
export interface FieldResult {
  /** 改写后的文本 */
  text: string
  /** 是否通过「原文实体对齐 + 知识库比对」校验 */
  ok: boolean
  /** 校验未通过时的警告文案 */
  warning?: string
  /** llm = 大模型改写 / kb = 知识库兜底 */
  source: string
  /** 自训语义模型判定的一致概率 */
  semantic_prob?: number
  /** 语义一致性判定结果（undefined = 未判定） */
  semantic_ok?: boolean
}

export interface TaskSnapshot {
  task_id: string
  status: TaskStatus
  /** 人类可读的当前阶段，直接展示给用户 */
  stage: string
  drug_name?: string
  fields?: {
    dosage?: FieldResult
    contraindication?: FieldResult
    [key: string]: FieldResult | undefined
  }
  audio_url?: string
  image_url?: string
  error?: string
}
