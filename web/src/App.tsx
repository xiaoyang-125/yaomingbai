import { useEffect, useState } from 'react'
import { uploadImage } from './api/client'
import { AppHeader } from './components/AppHeader'
import { ErrorScreen } from './components/ErrorScreen'
import { ProcessingScreen } from './components/ProcessingScreen'
import { ResultScreen } from './components/ResultScreen'
import { UploadScreen } from './components/UploadScreen'
import { useTaskPolling } from './hooks/useTaskPolling'

type Screen = 'upload' | 'processing' | 'result' | 'error'

const DEFAULT_STAGE = '正在识别，请稍候…'

export default function App() {
  const [screen, setScreen] = useState<Screen>('upload')
  const [taskId, setTaskId] = useState<string | null>(null)
  const [stage, setStage] = useState(DEFAULT_STAGE)
  const [error, setError] = useState('')

  const { snapshot, pollError } = useTaskPolling(taskId)

  // 轮询结果驱动页面切换
  useEffect(() => {
    if (!snapshot) return
    if (snapshot.status === 'success') {
      setScreen('result')
    } else if (snapshot.status === 'failed') {
      setError(snapshot.error || '处理失败，请重新拍照')
      setScreen('error')
    } else {
      setStage(snapshot.stage || DEFAULT_STAGE)
      setScreen('processing')
    }
  }, [snapshot])

  useEffect(() => {
    if (!pollError) return
    setError(pollError)
    setScreen('error')
  }, [pollError])

  const handleSelectFile = async (file: File) => {
    setError('')
    setStage('正在上传照片…')
    setTaskId(null)
    setScreen('processing')

    try {
      const id = await uploadImage(file)
      setTaskId(id)
    } catch (err) {
      setError(err instanceof Error ? err.message : '上传失败，请检查网络后重试')
      setScreen('error')
    }
  }

  const restart = () => {
    setTaskId(null)
    setError('')
    setStage(DEFAULT_STAGE)
    setScreen('upload')
  }

  return (
    <div className="app">
      <AppHeader />
      <main className="main">
        {screen === 'upload' && <UploadScreen onSelectFile={handleSelectFile} />}
        {screen === 'processing' && <ProcessingScreen stage={stage} />}
        {screen === 'result' && snapshot && <ResultScreen task={snapshot} onRestart={restart} />}
        {screen === 'error' && <ErrorScreen message={error} onRetry={restart} />}
      </main>
    </div>
  )
}
