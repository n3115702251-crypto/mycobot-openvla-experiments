# 恢复实验数据与权重

本归档由 GitHub 保存代码、报告与指标，Hugging Face 保存原始示范、评测证据和 41 份适配器。上传验收只比对官方平台记录的文件大小和 LFS SHA-256，不执行全量回下载。

## 固定版本

- GitHub 标签：archive-20261129
- Dataset 提交：0f7cc4257c5176c25035ad93d99d8177319f7c66
- Model 提交：2f7874f0d996d9674676edeb4b8478dbb6b2b2fc
- OpenVLA-7B 底模：47a0ec7fc4ec123775a391911046cf33cf9ed83f

全部恢复建议至少留出 80 GiB 空间，不含另行安装的运行环境和底模。下载与恢复不需要 GPU。下面命令只用于需要恢复文件时，本次归档验收不会执行它们。

## 恢复全部材料

在全新的目录运行；不要先把代码复制进恢复目标，以免与待恢复文件冲突。

~~~bash
git -c http.version=HTTP/1.1 clone --depth 1 --branch archive-20261129 https://github.com/n3115702251-crypto/mycobot-openvla-experiments.git /root/autodl-tmp/mycobot-openvla-archive
python /root/autodl-tmp/mycobot-openvla-archive/restore_archive.py \
  --output /root/autodl-tmp/vla-restored \
  --dataset-revision 0f7cc4257c5176c25035ad93d99d8177319f7c66 \
  --model-revision 2f7874f0d996d9674676edeb4b8478dbb6b2b2fc
cp -a /root/autodl-tmp/mycobot-openvla-archive/project/. /root/autodl-tmp/vla-restored/
~~~

恢复脚本按分片下载、比较大小及 SHA-256，再检查内容对象并重建数据视图的相对链接。每个分片处理后删除临时 tar，原始 JPG 编码保持不变。Windows 不能创建相对链接时会复制文件，需要更多空间。

只要权重时，在恢复命令后增加 --kind model；只要专家数据和评测证据时增加 --kind dataset。两个选项仍会读取公共文件清单。恢复完成后再合并 GitHub 中的源码、仪表盘 HTML 与配置。补充文件见 environment/supplemental-source-manifest.json。

## 可恢复训练的三个检查点

- runs/mycobot-expert-filter-v2-continuous/checkpoints/step-00025200
- runs/mycobot-expert-filter-v2-continuous/checkpoints/step-00026944
- runs/mycobot-retreat-training-25200/checkpoints/step-00026400

这些目录保留优化器、随机与采样状态。其他检查点用于推理和历史比较。原配置与退爪专项的 26400 必须用完整路径区分。使用各检查点配套的动作归一化、历史编码和相机/控制配置。

## 运行环境

本次清理保留 AutoDL 上的 Isaac Sim、OpenVLA 环境、OpenVLA-7B、机器人资产及必要源码配置，不删除本机已有实验资料。

新服务器的环境快照见 environment/openvla-pip-freeze.txt、environment/isaac-sim-pip-freeze.txt、environment/isaac-sim-version.txt 和 environment/source-versions.json。Isaac Sim 实际构建为 6.0.0-rc.59+release.41464.5f2772bc.gl，内置 Python 3.12.13。上游依赖与机器人资源保留各自许可证。

底模大权重未放入本归档；本次服务器已保留。迁移时从 openvla/openvla-7b 的固定提交获取，按 environment/base-model-manifest.json 核对。底模运行代码和配置另保存在 environment/base-model-runtime。

重复 RLDS 转换不归档。需要重新训练时，用恢复的原始示范、1061 条训练清单和已有转换工具重建，保持该分支的动作统计。数据清单、policy 和配置中的旧绝对路径需要调整到实际恢复位置。不要混用不同分支的统计，也不要把历史问题示范直接并入当前训练集。

## 清理与验收记录

- archive/archive-complete.json：平台文件大小和 SHA-256 验收及固定提交号
- archive/receipts/：逐分片结果
- archive/cleanup-plan.jsonl.gz：清理前清单
- archive/cleanup-receipts.jsonl.gz 与 archive/cleanup-result.json：执行明细与实测释放空间
- archive/restore-smoke-test.json：恢复脚本的小型本地演练，未回下载真实归档

