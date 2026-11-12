interface Props {
  message: string
  onRetry: () => void
}

/** 失败页：OCR 字数不足、识别失败、网络异常等统一在这里提示重拍 */
export function ErrorScreen({ message, onRetry }: Props) {
  return (
    <section className="card">
      <div className="error-box">{message}</div>
      <div className="error-actions">
        <button className="btn" type="button" onClick={onRetry}>
          重新拍照
        </button>
      </div>
    </section>
  )
}
