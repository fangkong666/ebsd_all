- `ebsd`                 六通道输入六通道输出，多头
- `ebsd_6d`              六通道输入四通道输出，多头
- `ebsd_no_6d`           四通道输入六通道输出，多头
- `ebsd_no_6d_all`       四通道输入四通道输出，多头
- `ebsd_6d_singular_dot` 六通道输入六通道输出，单头
- `ebsd_jiazhou`         四通道输入四通道输出，单头
- `ebsd_new`             六通道输入六通道输出，多头加梯度损失

`ebsd_new` 每个完整训练轮次结束后，会原子保存 `checkpoints/latest.pt`，其中包含模型、Adam、已完成轮次、最佳权重、指标历史及随机数状态。完整续训时，将 `ebsd_new/config.py` 中的 `resume_checkpoint` 设为该文件路径，再从 `ebsd_new` 目录执行 `python train.py`。`num_epochs` 表示累计目标轮数。

推理使用 `best_model.pth` 和 `model_epN.pth` 中的纯模型权重。将旧版纯权重文件作为 `resume_checkpoint` 时，会从第 1 轮开始微调，并在日志中提示重新初始化优化器与历史。

三处修复的回归检查可在仓库根目录执行，需要已安装项目依赖和 `pytest`。

```sh
python -m pytest ebsd_new/tests -q
```

旋转转换和角误差归一化修复后的真实数据指标，需要使用修复后的代码重新评估，并记录对应代码版本。
