import type { TaskSnapshot } from './types'
import { mockResult, mockUpload } from './mock'

/** `npm run dev:mock` 时启用，无需 Go 服务即可走通完整界面流程 */
export const MOCK_MODE = import.meta.env.VITE_MOCK === '1'

/** 上传说明书照片，返回后端生成的 task_id */
export async function uploadImage(file: File): Promise<string> {
  if (MOCK_MODE) return mockUpload()

  const form = new FormData()
  form.append('image', file)

  const res = await fetch('/api/upload', { method: 'POST', body: form })
  const data = await res.json().catch(() => ({}))
  if (!res.ok || !data.task_id) {
    throw new Error(data.error || '上传失败，请检查网络后重试')
  }
  return data.task_id as string
}

/** 拉取任务状态快照（前端 2 秒轮询） */
export async function fetchResult(taskId: string): Promise<TaskSnapshot> {
  if (MOCK_MODE) return mockResult(taskId)

  const res = await fetch(`/api/result/${encodeURIComponent(taskId)}`)
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(data.error || '查询结果失败')
  }
  return data as TaskSnapshot
}
