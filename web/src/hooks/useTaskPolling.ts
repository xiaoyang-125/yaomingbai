import { useEffect, useState } from 'react'
import { fetchResult } from '../api/client'
import type { TaskSnapshot } from '../api/types'

/** 连续请求失败超过该次数就中止轮询并提示用户 */
const MAX_FAILURES = 3

/** 每 2 秒（首轮立即）拉取一次任务状态，success / failed / 连续出错后自动停止 */
export function useTaskPolling(taskId: string | null) {
  const [snapshot, setSnapshot] = useState<TaskSnapshot | null>(null)
  const [pollError, setPollError] = useState<string | null>(null)

  useEffect(() => {
    if (!taskId) return

    let stopped = false
    let timer: number | undefined
    let failures = 0

    const tick = async () => {
      try {
        const snap = await fetchResult(taskId)
        if (stopped) return
        failures = 0
        setSnapshot(snap)
        if (snap.status === 'success' || snap.status === 'failed') {
          stopped = true
          return
        }
      } catch (err) {
        if (stopped) return
        failures += 1
        if (failures >= MAX_FAILURES) {
          stopped = true
          setPollError(err instanceof Error ? err.message : '查询结果失败，请重试')
          return
        }
      }
      if (!stopped) timer = window.setTimeout(tick, 2000)
    }

    tick()
    return () => {
      stopped = true
      if (timer) window.clearTimeout(timer)
    }
  }, [taskId])

  return { snapshot, pollError }
}
