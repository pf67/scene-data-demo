# 逐栋证据、补充机位和修正

## 建立与原图绑定的记录

输入使用原文件字节，图像像素从左上角开始，横向向右、纵向向下。先查看原图方向。不要把裁切图、同名文件、生成的另一面或模型画面当作当前原图。尺寸写成宽、高。

```sh
python scripts/photo3d.py survey --photo input.png --out survey.json
python scripts/photo3d.py survey --photo input.png --labels roof-rings.json --source project --out project-survey.json
python scripts/photo3d.py build --photo input.png --out fit-run --survey project-survey.json --quality reference --device cpu --threads 6 --max-repairs 3
python scripts/photo3d.py check --run fit-run
```

第一条生成可填写的空模板。第二条只在已核对标注确实对应同一原图时使用。它接受二维多边形列表、下表的屋顶对象列表，或每条含 `id` 与 `roof_uv` 或 `roof` 的列表。最后一种只导入二维轮廓，忽略旧三维坐标、材质和建筑参数。导入时工具无法替你证明旧标注来源，须如实记录。第三条示范带轮廓的重建，按任务追加车辆树木框、必须出现物体、材质、楼层或基线参数。

不要编辑模板中的 `format`、`source_sha256`、`size`。顶层 `source` 为 `reviewed`（按原图核对）、`project`（已授权的项目资料）或 `machine`（机器分割）。所有 ID 合并后必须唯一，由 1 至 48 个字母、数字、下划线或短横线组成。填入的轮廓按顺序绕一圈，至少 3 点，不能自交或出图。每个文件都可单独留存和复核。

| 数组 | 输入 |
|---|---|
| `roofs` | 每栋一条，含 `id`、`polygon` 和可选 `score`（0 至 1）。描屋面外沿，不用整栋外接框，不把相邻两栋连成一个。 |
| `regions` | 每个局部一条，含 `id`、`polygon`、`kind`、可选 `score`。支持 window、door、shutter、sign、solar_panel、wall、tree、car、road、pole、exclude。车树实体仍以目标检测和落地检查为准。 |
| `views` | 每个补充相机一条，见后面的配准方法。 |

## 修正一栋或一面墙

在 `buildings.html` 找到建筑，核对原图、边编号和 `repair_plan.json`。用有真实依据的轮廓定位，引用已有楼号时还要带上对应轮廓。步骤会检查原位置是否与轮廓相交。改变取景、估深版号或原图后，不能依赖旧编号。以下只展示一条 `roofs` 记录的形式，坐标和尺寸需针对实际场景填写。

```json
{
  "id": "row-west",
  "polygon": [[190, 170], [267, 152], [315, 177], [232, 200]],
  "building": "house_07",
  "height_m": 5.8,
  "stories": 2,
  "ridge_rise": 1.15,
  "roof_swatch": "slate_roof",
  "facades": [
    {"edge": 0, "swatch": "red_brick",
     "openings": [{"kind": "door", "x": 2.2, "sill": 0.12, "width": 1.0, "height": 2.05}]}
  ]
}
```

- 除 `id` 和 `polygon` 外都可以省略。机器轮廓不能携带强制改动。复核后的人工修正另存新文件，保留原机器标注。
- `height_m` 是墙脚至檐口高度，`ridge_rise` 是脊高相对檐口的增量，0 为平顶。`stories` 支持 1 至 3 层，每层净高需满足工具的最小构造要求。高度单位是当前重建坐标中的米，缺乏测量时只能视为估计。
- `roof_swatch` 可用 terracotta_tile、slate_roof、concrete_roof、corrugated_blue、corrugated_silver。`wall_swatch` 或 `facades[].swatch` 可用 plaster_grey、plaster_white、plaster_warm、red_brick。
- `edge` 从 0 开始，边 i 从第 i 个檐角到下一角。开口 `x` 是沿边到中心的距离，`sill` 是下缘离地高度，`width`、`height` 是宽高。四项都用米。`kind` 可用 window、door、shutter。提供 `openings` 会替换这面墙的全部开口，空数组表示无开口，省略表示保留推断。每层窗尽量统一窗台和窗顶，保持 0.2 米角距、0.14 米横向间距和 0.15 米檐下空间。共墙不能开口。
- 小面积边缘标志和窗框不足以识别一整面墙。没有把握时应省略开口、楼层或材质，检查器会记录推断。主图普通门窗区域微调已有开口。补充照片的门窗、主图和补充照片的卷帘可按可见墙的平面定位，精确数量仍须逐墙给出。机器光伏板还会核对屋面占比、颜色和格栅，整片金属屋顶容易被误识别。杆件按窄长区域估计杆脚和高度，不推断电缆走向。

## 已有自动模型只改门窗或墙色

先打开合格轮次的 `buildings.html`，选中楼栋，看清墙边的编号、方向和长度。对照真实建模照片，按对应墙面平面量取开口位置。不确定的部位请先复核。若只修改一面墙，用下列独立文件保留原来机器分割的来源和范围。尺寸只作格式示例。

```json
{
  "format": "photo3d-facades/1",
  "changes": [
    {"building": "house_07", "camera": "shot-04",
     "facades": [
       {"edge": 1, "swatch": "plaster_white",
        "openings": [
          {"kind":"shutter","style":"sectional_white","x":3.0,"sill":0.1,"width":4.9,"height":2.2},
          {"kind":"shutter","style":"sectional_white","x":8.7,"sill":0.1,"width":4.9,"height":2.2}
        ]}
     ]}
  ]
}
```

`camera` 写 `ref` 或原调查表中的建模实拍编号，不能用留出照片。只改颜色时省略 `openings`。提供 `openings` 时会整面替换，包含仍需保留的全部门窗。前面已单独修过的墙请一起列出。楼高、轮廓和层数不在局部修改范围。

局部修正文件内，`shutter` 默认为深色金属卷帘。有浅色分节车库门依据时，可以指定 `"style":"sectional_white"`。它会生成 4 块有厚度的浅色门板、压纹和背后密封层。仅适用于宽至少 1.8 米且高至少 1.5 米的车库开口。板数和压纹是构造假设，需要目视核对。导出后会核对门洞、每块门板和密封层的几何位置。

复制上次成功命令，保留原始照片、原始调查表、检测输入、材质、楼层和质量选项，换一个空输出目录，追加 `--baseline run --facade-edits changes.json`。示例如下。

```sh
python scripts/photo3d.py build --photo capture/input.png --survey capture/grouped.json --observations boxes.json --pbr materials --expect cars trees --quality multiview --device cpu --threads 3 --max-repairs 2 --baseline run --facade-edits changes.json --out run-edited
python scripts/photo3d.py check --run run-edited
```

程序从原图重新计算布局。它仅把已通过核验的基线结果作为比对依据。楼栋位置、檐角高度、楼层、屋脊、树车位置或未指定的墙面发生变化时会拒绝应用。不要为了绕过拒绝而改墙号。先复核输入、轮廓和机位，确需改布局时另开完整建模任务。明确修正会保存在 `run.json` 的 `settings.facade_revision`，`repair_plan.json` 会列出对应楼栋和边。模型位置和参考照片之间仍可能存在误差，应从至少两个视角检查。

## 补充实拍机位

已经有带尺度的相机轨迹时使用 [多视角实测入口](capture.md)。下面是手工控制点方式。先用同一输入跑出参考坐标系。照片必须去畸变，放在 survey 同目录或子目录，使用相对路径。每条 `views` 包含以下字段。

- `id`、`file`、`sha256` 是视图名称、照片相对路径和文件摘要。可用 `python -c "import hashlib,pathlib;print(hashlib.sha256(pathlib.Path('side.png').read_bytes()).hexdigest())"` 核对。
- `role` 取 `fit` 或 `holdout`。前者用于可见墙面和屋面取色，后者只在建模后对照，不参与选址、估深、选光或材质取样。两类视图均需相机对齐。
- `provenance` 必填。独立实拍填 `photo`，生成图、演示渲染或虚拟镜头填 `synthetic`。工具会检查相同解码像素的复用，无法从像素独立证明拍摄来源。合成资料不能代替实拍验收。
- `intrinsics` 为去畸变后像素单位的 `[fx,fy,cx,cy]`。相机焦距和画面中心应来自标定。不可把镜头毫米数当成像素焦距。
- `control` 至少 6 组分散在画面各处的对应点用于求解，`check` 至少另留 3 组。每一对可以写成 `{"pixel":[130,205],"world":[12.3,5.8,-7.1]}`。像素坐标来自补充照片，三维坐标为场景坐标，Y 朝上。若用原图配对，则写成 `{"pixel":[130,205],"reference":[415,238]}`，后者沿原图射线读取深度，容易受遮挡与估深偏差影响。
- 优先选择跨视角可确认的檐角、墙脚与屋脊，尽量包含不同深度和高度。相机求解至少 6 个且不低于 65% 的点成为内点。预留检查点误差中位数不超过长边的 0.6%（最低 3 像素），最大误差不超过该值两倍。失败时修正点位，不能拿验收点反复拟合。

## 已有分割环境的另一台机器

如果机器已有 EfficientSAM3 服务，优先在该机器上运行下列客户端。它只连接回环地址，不跟随重定向，也不会加载第二份模型。若需鉴权，仅从该进程的 `PHOTO3D_SAM_KEY` 环境变量读取。不要把密钥写入技能、标注、日志或命令参数。核对使用者已授权此机器处理的照片。

```sh
python scripts/segment.py --photo input.png --service http://127.0.0.1:18080 --out roof-masks.json --classes roof --tiles 1 --max-side 640
```

示例端口需替换成该机器实际的服务端口。协议为 `POST /sam3/predict`，请求设 `return_masks=true`，返回行优先的交替零一段长和图像尺寸。服务的 Python 客户端只需 requests、NumPy、OpenCV 与 Pillow。不要在已有服务占用显存时再启动重复推理。

仅在可以独占所需资源且已有可信源码与权重时，也可以让该机器直接离线分割。

```sh
python scripts/segment.py --photo input.png --repo SAM3_REPO --weights LOCAL_WEIGHTS --out masks.json --classes roof --tiles 1 --max-side 640
```

脚本单独使用现有 EfficientSAM3 安装和可信权重。先小范围检查，再考虑 `--tiles 2 --classes roof window door shutter solar_panel wall road sign pole tree car --boxes-out boxes.json`。可用 `--device cpu` 在检测端顺序执行。boxes 文件用于 build 的 `--observations`。同一类跨块去重，内部边缘被裁断的掩膜会被过滤。保留每次的原始文件，不自动下载模型。推理端需要其已有的 PyTorch、OpenCV、Pillow 和模型依赖。检查输入、设备余量和输出轮廓后才送入建模。机器掩膜仍有漏检或误合并，不能当成独立实拍验证。
