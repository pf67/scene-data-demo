# 从单张或多张航拍照片重建可环绕的街区

多视角材质、遮挡补测、排屋侧翼和独立复现见 [V9.6 实拍复核与交付](PHOTO3D_V9.md)。[图文报告](../output/pdf/Photo3D-V9.6-Review-compact.pdf)可直接查看同机位对比，无需下载工程或原片。

先读[建模方法](../skills/photo-to-realistic-3d/references/method.md)和[验收与返工](../skills/photo-to-realistic-3d/references/acceptance.md)。前期过程见 [V8 立面识别和几何测量](PHOTO3D_V8.md)、[V7 工具链与验证记录](PHOTO3D_V7.md) 和 [V6 独立复现记录](PHOTO3D_REPRODUCTION.md)。

[建模技能](../skills/photo-to-realistic-3d/SKILL.md)和[命令行工具](../skills/photo-to-realistic-3d/scripts/photo3d.py)可以直接从本仓库使用，也可以交给另一个有执行能力的模型。适用于低层建筑群、排屋与村庄。主要产物是带材质的 GLB、打包贴图的 Blender 工程和原始验收帧。单图看不见的侧面、背面与被遮挡地面会根据几何和同类构造补全。

## 带到另一台机器

在项目根目录执行以下命令，输出文件名需尚未使用。

```sh
python tools/package_photo3d_skill.py --out artifacts/photo-to-realistic-3d-v9.6.1.zip
```

打包脚本仅收录技能、说明、检查器、建模代码和逐文件摘要。没有旧场景、项目示例检测记录、照片、模型权重、密钥或预渲染帧。解压后保留整个 `photo-to-realistic-3d` 文件夹。只把仓库内的 SKILL.md 单独复制过去会缺少可执行工具。可将解压目录提供给模型作为工作资料，不需要全局安装或常驻服务。

建模端复用已具备的 Python、Blender、深度模型与可选通用材质。另一台已经有检测模型的机器可以单独运行 `python scripts/detect.py --photo input.png --model DETECTOR_DIR --trees --out detector.json`，向建模端返回车辆与树木的原图坐标。检测端不需要安装 Blender 或深度模型。详见[运行环境与跨机交接](../skills/photo-to-realistic-3d/references/environment.md)。

## 最小工作流

有多角度实拍时，先按[相机与照片说明](../skills/photo-to-realistic-3d/references/capture.md)分开建模图和验收图。如有可用的侧后方航线，再按[补测流程](../skills/photo-to-realistic-3d/references/revisits.md)检查遮挡、材料和被裁短的楼体。保留测量来源与返工依据，另找未用于建模的机位核对。下方的单图示例适用于没有补充视角的任务。

下例从解压后的技能根目录运行。输入照片中可见汽车与树木，因此将两者设为必须出现的实体。照片不含某一类时按情况修改。示例中 `work` 目录与技能目录相邻。

```sh
python scripts/photo3d.py doctor --photo ../work/input.png --pbr ../work/materials
python scripts/photo3d.py build --photo ../work/input.png --out ../work/run --expect cars trees --pbr ../work/materials --recovery-observations ../work/detector.json --device cpu --threads 6 --width 960 --samples 6 --max-repairs 2
python scripts/photo3d.py check --run ../work/run
```

- 没有材质缓存时省略 `--pbr`，程序会生成基础材质。深度模型仍需可用。
- 要先单图推断、缺少某一必验类别时补充检测结果，用 `--recovery-observations`。直接采用当前图像的检测框时用 `--observations`。没有外部检测就省略两者。只有确认大型坡顶住宅层数后才用 `--storeys`。
- 每次输出到新目录。脚本不会覆盖已有目录，也不会因为返工而降低验收标准。默认最多自动返工两次，可以在运行前设为 0 到 3 次。
- 已有合格版本，只改门窗或材质时，用原始 `--survey` 配合 `--baseline` 和 [独立立面修正清单](../skills/photo-to-realistic-3d/references/survey.md#已有自动模型只改门窗或墙色)。保留机器轮廓的原始来源和其他楼栋的布局。
- 24 个角度是固定的相机数量。每隔 15° 一张，另加街景和俯视。参数 `--samples 6` 指单张画面采样次数。更高采样可以降低噪点，不能补齐几何。
- 使用 `inspect` 时只对已导出的模型重新渲染。该操作无法证明模型能够从照片独立重建。

## 怎么验收

默认 `structure` 只确认结构和环绕可检查。要核对同图一致性，提供 `--survey` 并明确指定 `--quality reference`。有实拍配准和独立机位时执行 [多角度工作流](../skills/photo-to-realistic-3d/references/capture.md)，指定 `--quality multiview`。保留原任务的要求和失败轮次，补齐资料后新建一次任务。

| 证据 | 要检查的内容 |
| --- | --- |
| `run.json` 和 `events.jsonl` | 使用的技能包、软件和输入版本，每轮失败原因、行动和最终选中目录 |
| `input_evidence.json` | 原图有效采样覆盖、取景方式、车辆位置筛选、门前冲突数和屋顶推断来源 |
| `entrances.json` | 门前灌木的具体冲突位置、排除的推断植株和复查结果 |
| `village_spec.json` | 每栋的轮廓、高度来源、屋顶修正、相机、各类实体位置 |
| `*.topology.json` 与 `report.json` | 主体是否闭合、真实体积、窗洞进深、车身和轮胎、跨栋屋檐接触、环绕取景和文件完整性 |
| `index.html` 与 `orbit/` | 相同镜头和光线下，从最终 GLB 重新渲染的 26 个机位 |
| `qc/01_ref_compare.png` | 对照原机位、道路、屋脊和主要物体，识别相机错位、漏建和材质误判 |
| `buildings.html` 与 `repair_plan.json` | 同机位逐栋叠图、受影响的邻楼、低证据角度优先核对的墙面 |
| `surface_evidence.json` | 墙色来自本墙、借用同栋或基础材质，以及每个机位的可见范围和拒绝原因 |
| `report.json` 的 `fidelity` | 原始分片和成组屋面的重合度、模型实体、机位复核、24 方向的本墙取色占比和变化 |

自动检查的退出码 0 表示结构及规定的机位检查通过。退出码 2 表示输入、环境或验收未通过。读 `run.json` 中的 `selected` 找到交付轮次。不要直接拿编号最大的目录当成品。逐帧目视结论单独留档，`manual_review=pending` 不会被工具自动改成人工验收通过。

### 给另一个模型的独立实验任务

> 仅使用本目录提供的航拍原图、技能包、明确允许的通用材质和同图检测文件。先阅读 SKILL.md，自行选择命令并实际从照片开始建模。把照片中要求保留的物体列入验收，检查侧面、背面、原相机和街道，保留失败轮和自动返工。不得使用已有模型或历史标注，不能降低要求或重绘验收图。记录执行命令、输入假设、实际成品、检查结果和看图发现。无法看图时明确说明。

为各执行者准备独立目录并冻结输入。不要把目标数量、参考场景、解决步骤或其他模型的结论交给被测者。结束后核对原图和技能包摘要，在另一进程复跑 `check`，再查看相同机位。目录隔离与指令约束不能替代操作系统级沙箱。

## 可追溯的改进

| 发现 | 调整 | 验收依据 |
| --- | --- | --- |
| 同一批贴片分散在大区域，整体也有厚度 | 合并材质接缝后按相连三角形拆开逐件测量 | 车身、座舱、轮胎和树冠的三维结构 |
| 纯图漏车、预览数量限制丢车 | 缺证据时停止或使用同图备用检测，保留通过尺度和碰撞检查的检测车 | 原图摘要、检测候选和逐类排除数量 |
| 灌木挡门 | 从同一套门洞算法算出入口，排除与入口冲突的程序化灌木 | 原始入口明细、排除清单和街景 |
| 楼房主体互不相交，伸出的屋檐仍相撞 | 按每条边到邻楼的距离约束出檐，导出后再查三角面 | 屋檐归属和跨栋接触配对 |
| 低角度远景拉偏取景，旋转后建筑消失 | 根据照片实际采样密度重选建模区域，沿相机射线重新校正地面 | 原图及前景采样覆盖、车辆越界数、每帧主体轮廓 |
| 暖光下平顶被误判为红瓦坡顶 | 结合当前照片的屋面深度剖面、持续明暗分界和颜色强度 | 屋顶改动清单和原图对照 |
| 层数和实际窗排不一致 | 按单栋楼层上限和净高排窗，再从真实窗洞边线检查 | 每栋窗台和窗顶高度、超额楼栋列表 |
| 小树被漏掉，树林被检测为一整棵 | 结合树干触地点、实际尺度和相邻物体净距，保留可定位的独立树冠 | 每张照片的候选、尺度、重复和遮挡筛选统计 |

更详细的判断边界见[建模方法](../skills/photo-to-realistic-3d/references/method.md)和[验收与返工](../skills/photo-to-realistic-3d/references/acceptance.md)。运行 `python -B -m unittest discover -s tests -p "test_photo3d_skill.py" -v` 可复核便携性、失效保护、返工预算和几何检查。
