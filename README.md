# 手写数字识别

一个使用 Tkinter 和 scikit-learn 制作的手写数字识别小程序。你可以在窗口中写一个数字，程序会显示它最可能是什么，以及模型对 0 到 9 的预测概率。

这是一个学习项目，开发过程中使用了 AI 辅助。

## 功能

- 用鼠标在白色区域点击并拖动来写数字。
- 按 `D` 开启或关闭触控板书写模式；开启后，把指针移入左侧白色区域并移动即可书写。
- 按 `C` 清除笔迹。
- 实时显示 0 到 9 的预测概率和最可能的数字。

## 环境和安装

已验证环境：macOS、Python 3.15.2、Tk 9.0、NumPy 2.5.5、scikit-learn 1.9.1。运行 GUI 需要可用的 Tkinter。

创建并启用虚拟环境，然后安装依赖：

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5 scikit-learn==1.9.1
```

如果你的 Python 3.15 可执行文件不叫 `python3.15`，请将命令替换为对应的 Python 3.15 路径。

## 运行

```bash
python digits_demo.py
```

首次运行需要联网下载 MNIST，并训练模型。数据集来自 [OpenML 的 MNIST 数据集](https://www.openml.org/d/554)；程序使用其中 60,000 张图片训练。数据集不会被提交到这个仓库。

训练好的模型保存在 `~/.cache/digits_demo/mnist_mlp_28_v1.joblib`，之后启动时会加载缓存。若想重新训练，删除该缓存文件后再运行程序。右侧显示的是模型估计的概率，不保证代表真实准确率或绝对置信度。

## 许可说明

本仓库不包含 MNIST 数据集。使用或重新分发数据前，请查看 OpenML 页面列出的数据集许可和使用条款。
