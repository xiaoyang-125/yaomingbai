// Package preproc 对应文档 4.1 图像预处理模块的 Go 调用层。
// 算法本体在 engine/preprocess.py（OpenCV 实现），通过 os/exec 子进程调用，
// 管线：灰度 -> 高斯去噪 -> 形态学开运算 -> Canny+最大外接矩形透视拉平 -> 自适应二值化。
package preproc

import (
	"context"
	"fmt"
	"os/exec"
	"time"
)

// Runner 预处理子进程调用器
type Runner struct {
	Python string // 图像引擎 Python 解释器
	Script string // preprocess.py 绝对路径
	Binary bool   // 是否输出二值化图（默认输出对比度增强图，更适合 OCR）
}

// Run 对 input 图片执行完整预处理管线，结果写入 output。
// 超时 60 秒；预处理属于增强步骤，失败时由上层决定是否回退原图。
func (r *Runner) Run(input, output string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	args := []string{r.Script, input, output}
	if r.Binary {
		args = append(args, "--binary")
	}
	cmd := exec.CommandContext(ctx, r.Python, args...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("预处理失败: %v, 输出: %s", err, string(out))
	}
	return nil
}
