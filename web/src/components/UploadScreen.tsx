import { useRef } from 'react'

interface Props {
  onSelectFile: (file: File) => void
}

/** 步骤一：拍照或相册选图。capture=environment 直接调起后置相机。 */
export function UploadScreen({ onSelectFile }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)

  const openPicker = (useCamera: boolean) => {
    const input = inputRef.current
    if (!input) return
    if (useCamera) {
      input.setAttribute('capture', 'environment')
    } else {
      input.removeAttribute('capture')
    }
    input.value = '' // 允许重复选择同一张照片
    input.click()
  }

  return (
    <section className="card">
      <p className="upload-lead">
        把药品说明书
        <br />
        放在镜头前拍一张
      </p>

      <button className="btn" type="button" onClick={() => openPicker(true)}>
        📷 拍照识药
      </button>
      <button
        className="btn btn--secondary btn--spaced"
        type="button"
        onClick={() => openPicker(false)}
      >
        从相册选择
      </button>

      <p className="hint hint--center">
        光线充足 · 对准文字 · 不抖动
        <br />
        识别更准确
      </p>

      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0]
          if (file) onSelectFile(file)
        }}
      />
    </section>
  )
}
