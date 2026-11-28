# myCobot OpenVLA 实验归档

从 OpenVLA-7B 预训练权重开始对 myCobot 280 Pi 与官方 Adaptive Gripper 进行仿真抓放微调。

归档进度以 [验收记录](archive/archive-complete.json) 和 [清理结果](archive/cleanup-result.json) 为准；对应文件尚未发布时，该步骤仍未完成。

[下载实验总结 Word 文档](docs/OpenVLA-experiment-report-20261128.docx)

## 结果

- 早期三类任务从 0/9 提升到独立 60 场中的 49/60。
- 五类物体的近期固定 10 场放置成功数为 6–7 场。25200 步为 7/10。
- 1417 条原始五类训练示范经画质和动作筛查后，保留 1061 条。
- 165 条留出示范经筛查保留 126 条。验证损失计算固定抽取五类各 6 条，共 30 条、1524 个动作帧。
- 同一筛选验证集上，19200 与原配置 26400 步的交叉熵分别为 1.7340 和 2.2521，退爪专项 26400 步为 2.2298。
- 专项分支的单步退爪命中为 4/15。新完整退爪标准下的闭环对照待执行。

早期若干评测有图像颗粒、背景道具、桌面高度保护或驱动差异，成绩须随各轮配置解释。

## 归档位置

- 代码与研究记录 https://github.com/n3115702251-crypto/mycobot-openvla-experiments
- 专家示范与评测证据 https://huggingface.co/datasets/jklrc/mycobot-openvla-experiments
- 适配器与恢复训练状态 https://huggingface.co/jklrc/mycobot-openvla-adapters

## 恢复

[固定版本恢复步骤](RESTORE.md)提供本次归档的提交号、命令和环境说明。

在空间充足的新目录运行 Python 3.9 以上版本。

```bash
python restore_archive.py --output /path/to/restored-vla-project
```

可用 --kind dataset 或 --kind model 分别恢复。正式归档完成后，以发布清单中的 dataset 和 model 提交号替换默认 main，即可固定版本。恢复下载时检查分片大小、SHA-256 和内部对象哈希，再展开到原实验相对路径。归档上传阶段比对平台登记的文件大小和 LFS SHA-256，不执行全部文件回下载。

恢复后合并 GitHub 中的源码和配置，例如在克隆本仓库后执行 `cp -a mycobot-openvla-experiments/project/. /path/to/restored-vla-project/`。补充的仪表盘 HTML 与环境截图见 `environment/supplemental-source-manifest.json`。

恢复完成还需按依赖清单恢复 Python 环境，并从 OpenVLA 官方模型页下载 openvla-7b。数据 manifest 与模型 policy 里记录的旧绝对路径需要改为恢复位置。动作统计、相机矩阵、历史编码版本、对应的专家和训练脚本均应一起使用。

## 许可

原创实验代码 MIT。原创专家示范 CC BY 4.0。OpenVLA 上游代码与权重保留 MIT 说明，机器人模型和其他第三方资源采用各自许可证。Isaac Sim 安装包和 OpenVLA 官方底模通过原发布方获取。

