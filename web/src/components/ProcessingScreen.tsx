interface Props {
  /** 流水线当前阶段，例如「正在优化图片清晰度」 */
  stage: string
}

/** 步骤二：异步流水线执行中，前端每 2 秒轮询一次状态 */
export function ProcessingScreen({ stage }: Props) {
  return (
    <section className="card">
      <div className="status-box">
        <div className="spinner" />
        <div className="status-text">{stage}</div>
        <p className="hint" style={{ marginTop: 12 }}>
          大约需要十几秒
          <br />
          请保持页面打开
        </p>
      </div>
    </section>
  )
}
