# 用环拍实测几何，留出相机复查

需要自动识别立面时，另读 [多视角门窗与附属结构](facades.md)。建模后还有新照片时，可以单独检查交付的 GLB，原模型和验收结果都不改动。

这里有两种入口。少量已量过的对应点可直接用 [手工配准](survey.md)。已经有航拍照片、镜头参数和摄影测量姿态时，用下面的 `calibrated.py`。单张照片跳过本页。

## 输入

- 提供照片目录和 COLMAP 文本模型里的 `cameras.txt`、`images.txt`。只读取镜头、姿态与照片名称，不读取已有建筑、点云、贴图或网格。坐标系应以 Z 为竖直向上，单位默认米。若使用其他尺度，显式提供 `--meters-per-unit`。未经定向或定尺度的稀疏模型先完成标定。
- 镜头支持 PINHOLE、SIMPLE_PINHOLE、SIMPLE_RADIAL、RADIAL、OPENCV、FULL_OPENCV。文件分辨率和朝向必须和镜头记录一致。输入原始像素，脚本按镜头参数去畸变。不要在脚本外先裁切或旋转。
- 选择一张向下斜拍、能看到立面的主图。每个建模方向尽量提供一组三张相邻且互相重叠的照片。选择左右有位移、能在多张图看到相同屋顶和路面的视图。过大的角度跳跃、大片无纹理区域、变焦、移动植被和反光会导致匹配失败。
- 另外预留侧后方照片，只用于验证。它们应能与附近的两张建模图匹配，且与最近的建模方向相差至少 12°。主图、补充建模图和独立验收图总计 3 至 19 张，至少两张补充建模图。多角度验收必须包含预留实拍。相机来源 `--provenance` 需要如实填写 `photo` 或 `synthetic`。

## 命令

所有输出使用新的目录或文件名。示例中的文件名需与 `images.txt` 中相对照片目录的名称一致。

```sh
python scripts/calibrated.py --directory photos --cameras sparse/cameras.txt --images sparse/images.txt --reference front.jpg --fit front_left.jpg front_right.jpg rear_left.jpg rear.jpg rear_right.jpg --holdout side_rear.jpg --provenance photo --out capture
```

工具产生 `capture/input.png`、`view-01.png` 等去畸变图、`capture.json` 和 `survey.json`。根据 `capture.json` 核对照片角色和来源摘要。照片默认缩放到长边 1536，可用 `--max-side` 调整。如有已测的原坐标系地面标高，用 `--ground-m` 以米指定。自动标高来自建模视图中较低的密集点群，在坡地和极密建筑上可能偏移。

在已有分割环境上对 **去畸变后** 的主图和必要的建模视图取轮廓。不要分割留出图后送回建模。用 [分割说明](survey.md) 中的服务或现有离线权重。这里假设 `shot-04` 被标为 fit。

```sh
python scripts/segment.py --photo capture/input.png --repo SAM3_REPO --weights EXISTING_WEIGHTS --classes roof wall window door shutter tree car road --out front.json --boxes-out boxes.json --device cpu
python scripts/segment.py --photo capture/view-04.png --repo SAM3_REPO --weights EXISTING_WEIGHTS --classes roof wall window door tree --out back.json --device cpu
python scripts/photo3d.py combine --photo capture/input.png --capture capture/survey.json --masks front.json --fit-masks shot-04 back.json --out capture/combined.json
python scripts/photo3d.py build --photo capture/input.png --survey capture/combined.json --observations boxes.json --quality multiview --max-repairs 3 --device cpu --threads 5 --out run
python scripts/photo3d.py check --run run
```

没有补充区域时删去 `--fit-masks`，有多组时重复这个参数。只有相机资料也可直接将 `capture/survey.json` 交给 build，此时缺少屋顶轮廓的原因会保留。只在要求相符时选择 structure。禁止通过切换等级挽回一次失败的多角度验收。

每组第一个参数取自 `survey.json` 内同一条记录的 `id` 或 `file`。例如 `shot-04` 和 `view-04.png` 指向同一张校正图时任选其一，不能重复传。原始文件名与校正后的命名可能不同。工具只接受唯一匹配的建模图，并且复核图像内容的摘要。验收照片、其他机位的标注或已替换的校正图都会被拒绝。原照片的检测框走 `--observations`，不要作为分割标注传入。

## 把斜屋面和整栋楼区分开

同一栋楼的屋脊、侧翼和老虎窗可能分成几块。若主图和相邻实拍能形成有效立体对，可先运行以下步骤。保留原始 `combined.json`，另外建模时显式传入 `--survey capture/grouped.json`。

```sh
python scripts/roof_groups.py --photo capture/input.png --survey capture/combined.json --out capture/grouped.json
```

工具只用主图参与的实拍建模对。在看到任何生成结果前，检查掩膜的实测高度区间、相邻距离、重叠和面积。相贴的小碎片或重复区域只有在高度连续时才可合并。大部分测距贴地的区域以及被边界截断且测不到高度的区域会另列。没有可靠立体对时这一步会停止，保留原资料。整栋和分片的定义不同，两者的分数不能直接相减来宣称精度提升。

检查 `report.json` 的 `fidelity.roof_grouping`、`raw_roof_evidence` 和 `roof_evidence`。原始输入完整保存在 `survey.json` 的 `detector.roof_intake.raw`。原始任务要求对每片分别验收时，继续以原始轮廓运行。禁止手动删除难匹配的区域或按验收图修改分组。

## 确定下一批补充照片

已经有成组补测照片，或要按各角度缺失的墙面面积筛选已有航片时，按 [选择补测照片](revisits.md#选择补测照片) 和 [接入已有实拍](revisits.md#接入已有实拍) 执行。保留原有主相机和验收机位。

在 `buildings.html` 点开优先复查的楼栋和墙边编号。工具按缺少直接取色依据的墙面在各方向画面中的面积排列。可以单独对之前的完整环绕运行下列命令，包括有完整画面的失败轮。

```sh
python scripts/revisit.py --attempt run/attempt-01 --out needs.json
python scripts/revisit.py --attempt run/attempt-01 --capture capture/capture.json --images sparse/images.txt --cameras sparse/cameras.txt --out candidates.json
```

第二条从同一组相机表中找出未用的候选照片对。要求原始镜头、姿态、照片摘要和用途相符，避开验收方向。候选只看几何和预计分辨率，无法断言现场没有树木遮挡或照片可用。工具不读取候选图像、不联网、不将排名计入验收。优先为每对补足第三张相邻实拍，使每个机位有其他两张照片交叉定位。保留原验收图，在新目录重新配准、建模和验收。新范围的中心可能变化，必须再次检查与验收机位的角度间距。

补充视图里的车辆、树冠和路面也能作为观测。车辆需要支持车身的测距、尺度和空地，记录在 `detail_evidence.supplemental_vehicle_records`。同一辆车只放一次。路面只传递地面类别，树冠需有相符的高度和深度。已测屋顶优先。增加机位时，模型只采用主图观测范围及其周边的三维点，完整点云仍可另存。

## 对照真实测量和推断结构

立体测距还能排除推断出的假树。程序在树冠体积内取样，检查至少两个不同方向是否都能看到它后面的物体。遇到有力的相反测距就保留。无测距、只有一个方向、合成机位或留出图都不能作为移除依据。保留独立框确认的树。结果写入 `detail_evidence.rejected_crowns`，包含树的位置、大小、机位及能穿过该区域的测距比例。落叶稀疏或测距错配仍可能误判，需要对照原始实拍。

在 build 前后都可使用本工具。输入为同一份配准后的图像与相机数据。若照片授权要求署名，附加 `--credit "作者、来源、许可、处理过程"`。

```sh
python scripts/measure.py --photo capture/input.png --survey capture/survey.json --out measured
```

在支持 WebGL 2 的浏览器打开 `measured/index.html`，或在 Blender 中导入 `measured/measured.ply`。点云输出采用米制 Z 朝上，编辑器内的 X、Y、Z 相应转换为 X、−Z、Y。页面可以离线切换至各实拍方向，拖动查看遮挡边界。`measurement.json` 记录各组配对与像素命中率。命中率按固定宽度、单像素光栅统计。重叠点只算一次，显示点径不改变它。采样可能存在飞点、漂移和缺失，也会保留原始阴影。该页面不能替代导出 GLB 的环绕验收。

## 留出屋面复核

明暗相似不能保证屋顶位置正确，光影不一致也不一定是几何偏移。完成建模后，可在去畸变后的留出照片上另画屋顶轮廓。每张图使用一份原始像素坐标清单，只给 `id` 和 `polygon`，不指定关联楼栋。按[轮廓说明](survey.md)生成与该照片绑定的调查表。下例用 `view-06.png`，实际选择须与相机清单中预先指定的 holdout 对应。

```sh
python scripts/photo3d.py survey --photo capture/view-06.png --source reviewed --labels outlines.json --out held-06.json
python scripts/check_holdout.py --run run --labels held-06.json --out held-measurements.json
```

多张相机时在 `--labels` 后并列多个调查表。工具验证相机身份、照片摘要与环绕结果，从导出模型取出屋面三角形，投影到留出机位，裁到画面边界并做一对一比较。会保留未匹配的零分、投影坐标和原始任务状态。主图、建模机位、合成图、重复图、指定楼号都不能当作独立验收。检查器可以复核几何完整的失败轮，正常输出仅表示复核计算完成。它不改动任何模型、验收记录或 `manual_review`。

优先画未被遮挡的完整屋面。标注靠近画面边界、被树遮住或多片连接时，报告具体局限。此处比较的是裁到画面的屋顶外边界，没有扣除树、相邻楼栋或老虎窗的遮挡。请单独报告每个角度及样本量，避免以某个角度的一片屋顶代表整个背面。

## 如何判断定位可信

1. 相机轨迹模式保持原姿态固定。每个被检查的像点都由另外两张建模照片交会出空间位置。选择可互相匹配的特征，检查两张建模照片的投影误差和视差，再独立测量第三张的误差。每台相机至少 12 个交叉点，其中至少 10 个且不少于 75% 通过。通过点覆盖至少 2.5% 的画面，容差为长边的 0.6% 且至少 3 像素。报告保留全部误差统计。
2. 主图的单图估深由对应点校正尺度。相邻建模照片用双向立体匹配测距，检查左右视差、颜色一致性和有效高度。只融合通过的空间点。额外机位的近物体会遮挡远处墙面，缺少立体依据的位置不从相应深度图强行补值。
3. 同一屋顶从不同方向得到的边界可以约束地面占地。对比平顶和沿两条轴线起脊的误差，测量墙高及屋脊高度。另一面清楚覆盖碎片、深度连续且不侵入道路或保护物体时才允许合并。受影响的邻楼、合并对象和机位会记录在 `layout_fit` 与 `repair_plan.json`。
4. 留出图的像素只用于检查相机对应点和最后的画面。它们不参与估深、选光、区域定位、立体匹配、材质或门窗生成。若输入姿态是第三方用全部照片预先求出的，应注明共享了外部标定。不能据此声称从头完成了完全独立的摄影测量。

链路只覆盖普通低层建筑与可见街道。树冠遮挡、游泳池、连体住宅的老虎窗、坡地、玻璃反射和室内都可能需要额外观测。自动验收成功仍需对照输入核实物体、轮廓和背景。
