import type { TaskSnapshot } from '../api/types'
import { FieldBlock } from './FieldBlock'

interface Props {
  task: TaskSnapshot
  onRestart: () => void
}

/** 步骤三：展示大白话用法用量与禁忌，异常字段标红，可播放语音播报 */
export function ResultScreen({ task, onRestart }: Props) {
  const drugName = task.drug_name ? `【${task.drug_name}】` : '药品说明'

  return (
    <section className="card">
      <div className="drug-head">{drugName}</div>

      <div className="section-label">✅ 怎么吃</div>
      <FieldBlock field={task.fields?.dosage} />

      <div className="section-label section-label--danger">⛔ 千万注意</div>
      <FieldBlock field={task.fields?.contraindication} />

      {task.audio_url && (
        <audio className="audio-player" controls preload="none" src={task.audio_url}>
          您的浏览器不支持音频播放
        </audio>
      )}

      <div className="result-actions">
        <button className="btn" type="button" onClick={onRestart}>
          再看一个药
        </button>
      </div>
    </section>
  )
}
