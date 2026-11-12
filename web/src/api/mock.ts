import type { TaskSnapshot } from './types'

// 只在 VITE_MOCK=1 时被调用：用内存任务表模拟后端状态机流转，
// 让前端在没有 Go / MySQL / PaddleOCR 的机器上也能调界面。
// 追加 ?mock=fail 可预览识别失败分支。

type MockMode = 'success' | 'low-text'

interface MockTask {
  startedAt: number
  mode: MockMode
}

const tasks = new Map<string, MockTask>()

export async function mockUpload(): Promise<string> {
  const id = `mock-${Math.random().toString(36).slice(2, 10)}`
  const mode: MockMode =
    new URLSearchParams(location.search).get('mock') === 'fail' ? 'low-text' : 'success'
  tasks.set(id, { startedAt: Date.now(), mode })
  return id
}

export async function mockResult(taskId: string): Promise<TaskSnapshot> {
  const task = tasks.get(taskId)
  if (!task) throw new Error('任务不存在')

  const elapsed = Date.now() - task.startedAt
  const base = { task_id: taskId }

  if (task.mode === 'low-text') {
    if (elapsed < 2400) {
      return { ...base, status: 'ocr_done', stage: '文字识别完成，正在理解内容' }
    }
    return {
      ...base,
      status: 'failed',
      stage: 'OCR 识别失败',
      error: '识别到的文字太少，请靠近说明书、对准焦点后重拍',
    }
  }

  if (elapsed < 1200) {
    return { ...base, status: 'preprocessing', stage: '正在优化图片清晰度' }
  }
  if (elapsed < 2600) {
    return { ...base, status: 'ocr_done', stage: '文字识别完成，正在理解内容' }
  }
  if (elapsed < 4200) {
    return { ...base, status: 'llm_done', stage: '内容已改写，正在安全核验' }
  }
  return {
    ...base,
    status: 'success',
    stage: '完成',
    drug_name: '布洛芬缓释胶囊',
    fields: {
      dosage: {
        text: '整片吞服，别嚼碎。一次 1 粒，一天 2 次，早晚饭后温水送服。',
        ok: true,
        source: 'llm',
      },
      contraindication: {
        text: '对布洛芬过敏的人不能吃。有胃溃疡、严重肝肾功能不全的人不要用。',
        ok: false,
        warning: '【以说明书原文为准】',
        source: 'llm',
      },
    },
  }
}
