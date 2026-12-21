import type { FieldResult } from '../api/types'

interface Props {
  field?: FieldResult
}

/** 单字段结果：校验通过显示绿色徽标，未通过整块标红并追加警示文案 */
export function FieldBlock({ field }: Props) {
  if (!field || !field.text) {
    return <p className="hint">照片中未识别到该内容</p>
  }

  return (
    <>
      <span className={field.ok ? 'badge badge--ok' : 'badge badge--bad'}>
        {field.ok ? '✔ 已核对原文' : '⚠ 与原文有出入'}
      </span>
      {field.semantic_ok !== undefined && (
        <span className={field.semantic_ok ? 'badge badge--ok' : 'badge badge--bad'}>
          {field.semantic_ok
            ? `✔ 语义一致 ${(field.semantic_prob ?? 0).toFixed(2)}`
            : `⚠ 语义不一致 ${(field.semantic_prob ?? 0).toFixed(2)}`}
        </span>
      )}

      <div className={field.ok ? 'key-info' : 'key-info key-info--danger'}>{field.text}</div>

      {!field.ok && (
        <div className="warn-text">{field.warning || '【以说明书原文为准】'}</div>
      )}
    </>
  )
}
