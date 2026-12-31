# 运行资源和跨机交接

便携包解压后包含技能、检查器和限定范围的建模源码。保留整个目录。仓库版本也可以直接调用现有工具。无需安装为系统技能，无需启动网站或常驻服务。启动前用准备好的 Python 运行 `python scripts/photo3d.py doctor --photo INPUT.png`。

## 资源

- 经过验证的构建环境使用 Blender 4.5 LTS、Python 3.13、PyTorch 2.10、Transformers 5.2。指定其他 Blender 路径时设置环境变量 `BLENDER_BIN`。Blender 处理建模、材质、导出和环绕检查，Python 负责离线推理和组织流程。不同版本或精度可能改变分割边界。
- 需要 NumPy、Pillow、OpenCV、Shapely 2（GEOS 3.10 以上）、SciPy 1.9 以上、requests、PyTorch、Transformers、Hugging Face Hub 和 `depth_anything_3` 及其对应依赖。运行 `doctor` 能发现缺少的模块和模型，但实际前向推理仍需实测。在有现成环境的机器上运行，工具不会在线安装依赖。
- 深度估计使用离线缓存 `depth-anything/DA3-LARGE-1.1`。确保当前 Python 的 Hugging Face 缓存能定位该版本的 config.json 和 model.safetensors。可用 HF_HOME 指向现有缓存根目录。若在另一台机器完成全流程，将整个技能和原图交给该机器，不要提交模型和凭据。
- `--pbr` 接受材质目录，例如 `PBR_CACHE/asphalt_02/asphalt_02_diff_2k.jpg` 以及同名 `nor_gl`、`rough` 图。可省略，使用程序材质时要注明与基线差异。包内没有深度权重、专用检测模型、真实照片或先前的模型成品。
- 预估可用显存低于 5500 MiB 时，建模任务保守选 CPU。用户要求禁用显卡时，在一开始就显式指定 `--device cpu`，同时设 `PHOTO3D_CPU_ONLY=1` 和 `CUDA_VISIBLE_DEVICES=-1`。参数 `--threads` 限制计算线程。Windows 路径包含空格时加双引号，运行目录应使用较短路径。

## 只用 CPU

V8.2 将 CPU 选择传到深度估计、建模、光照拟合、实拍机位对照、环绕和降噪。每次渲染前检查 Cycles 后端和 CPU，关闭 GPU 降噪与合成器。单独指定 CUDA 环境变量不足以控制图形渲染。旧版的 EEVEE 实拍对照和光照搜索可能使用显卡。独立运行分割或检测步骤时也要按其设备选项单独指定 CPU。

机器已有 `psutil` 和 `nvidia-smi` 时，可通过以下可选入口额外抽查 NVIDIA 计算进程。先按照片情况调整输入。这个入口会附加 `--device cpu`，所以命令行不重复写该参数。它只跟踪本次启动的子进程，发现匹配时停止本次任务。进程抽查可能漏掉很短的调用，须和逐帧设置记录一起查看。无监测条件时可以直接执行 `photo3d.py build ... --device cpu` 并说明未做进程抽查。

```sh
python scripts/cpu_run.py --record cpu-audit.json -- build --photo capture/input.png --survey capture/grouped.json --observations boxes.json --pbr materials --expect cars trees --quality multiview --stereo-detail required --threads 3 --width 960 --samples 6 --max-repairs 2 --out run
python scripts/photo3d.py check --run run
```

检查 `cpu-audit.json` 中的 `matches`、`observed` 和 `returncode`。另核对选中轮的 `sun_fit.json`、`qc/renderer.json` 和 `orbit/views.json`。有实拍补充相机时，所有校正对照图都必须有对应渲染记录。

## 另一台机器负责检测

向已授权的检测端交付原始字节，保持尺寸和方向一致。可让现有服务导出下方格式，或在已经具备检测环境的机器用 `python scripts/detect.py --photo INPUT.png --model DETECTOR_DIR --out boxes.json`。此脚本可单独复制，只需 Pillow、PyTorch、torchvision、Transformers 和现有 GroundingDINO 权重，不要求安装 Blender、深度模型或 accelerate。模型和服务都可以留在检测端，建模端只接收文件。不要让它猜测图片内容或从旧场景导出框。

```json
{
  "source_sha256": "原始图片文件的 SHA-256 十六进制值",
  "machine": "detector-host",
  "model": "实际模型标识",
  "size": [1600, 900],
  "cars": [[241.2, 305.0, 276.7, 328.6, 0.71]],
  "trees": [[318, 240, 362, 322, 0.63]]
}
```

示例只说明字段。每行依次是左、上、右、下、置信度，使用原图像素和 0 至 1 的分数。工具也兼容本项目按 RGB 像素哈希保存的 observations 文件。前者用文件哈希校验，后者用解码像素哈希校验。两种格式都检查尺寸。使用辅助检测的结果必须与纯单图结果分开报告。只要未做人工标框，就说明这是另一模型对同一原图的机器推断。

在检测命令末尾附加 `--trees` 可将树木检测结果一起带回。只有树木框时保留空的 `cars` 数组。若要求树木且深度提取会漏掉落叶树，优先将包含两类物体的检测结果交给 `--observations`。备用模式只在出现对应证据缺口时启用。画面边缘不完整的大树、连成一片的林带、尺度异常或与街道及建筑相交的候选都可能被排除。

## 可复制的独立实验

每个参与者使用单独的空输出路径。只提供技能、原始照片、预装依赖和明确允许的附加证据，先冻结输入和质量要求。保留原始运行记录、命令、软件版本及检查图。验收前不得把其他执行者的产物或统计目标给被测模型。检查未达标时用另一个新目录重跑，避免覆盖可用于定位差异的证据。
