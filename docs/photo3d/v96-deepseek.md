# Photo3D V9.6 实拍三维复现报告

> 这是 Orca 中 DeepSeek 独立复现的记录，保留执行者的第一人称结论。仓库版省略本机目录前缀，整理了标题、换行和下方勘误。原始数据、模型和日志单独保存。对照结果见 [V9.6 复核](../PHOTO3D_V9.md)。
>
> **勘误**　原文第 9 节把两扇车库门的证据机位合计为 5 个。逐项复核发现两扇门分别有 5 个和 4 个机位，其中 3 个重复，合计 6 个。下文保留原计数和机位列表，统计以复核为准。

## 0. 结论摘要（实际状态）

- **当前实际状态**：自动构建 `pass`，选中 `attempt-01`；自动返工 1 次（`attempt-00` 因 `blocked_entrances` 失败）；全流程约 2367.68 s（约 39 分 28 秒）；`cpu-audit.json` 退出码 0、`matches=[]`。
- **独立只读 `check`**：退出码 0；`check-output.json` 的 `status=pass`、`errors=[]`、`warnings=["explicit_vehicle_annotations"]`、`manual_review=pending`、`fidelity.status=measured`、`fidelity.errors=[]`、`fidelity.review=[]`；`check-error.log` 为空。
- **人工目视状态**：我已查看主参考渲染、90°/180°/270°/全圈缩略图、街景、俯视，以及两张留出实拍各自同机位渲染；`manual_review` 在工具记录中保留为 `pending`（我没有改动工具字段）。我的目视意见单独写在本报告第 9、10 节。
- **核心结论**：自动验收通过（`run.status=pass`、独立 `check` 退出码 0，但 `manual_review=pending` 且目视为中等偏示意），模型具备可环绕的街区/建筑体量、主要屋面、门窗洞、部分阳台/平台/楼梯和部分补测修正；但视觉还原只达到**中等偏示意/建筑体量模型**，未达到照片级或高保真。技术检查通过不等于真实感通过，详见第 9–11 节。

## 1. 工作范围、约束与版本

- 全部新产物只写入 `artifacts/photo3d-v9/independent-96/` 内。每条 shell 都先 `Set-Location` 到该目录。
- 每个 shell 显式设置：
  `PHOTO3D_CPU_ONLY=1`、`OIDN_DEFAULT_DEVICE=CPU`、`CUDA_VISIBLE_DEVICES=-1`、`HIP_VISIBLE_DEVICES=-1`、`ROCR_VISIBLE_DEVICES=-1`、`OPENCV_OPENCL_RUNTIME=disabled`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=3`、`PYTHONUTF8=1`。
- 未安装、未联网取数据、未上传原图、未推送、未委派、未操作前台窗口、未使用 GPU；未直接调用 Blender/EEVEE，构建只走 `cpu_run.py --record cpu-audit.json -- build` 监控入口，且未在命令行重复写 `--device`（由入口附加 CPU）。
- 未修改技能、源照片、输入标注/检测框或运行结果去通过检查；未使用 baseline、未手调参数或人工改表。

### 确切版本

| 项 | 值 |
|---|---|
| Python | 3.13.11 |
| Blender | 4.5.9 LTS（hash `8bf95cbd38d1`，构建 2026-04-21 01:33:45） |
| 技能包 | `photo-to-realistic-3d`，`doctor` 包摘要 `657c60d407b4d285cb5484f2ea164cbf0059e4605e1bb2e3b5305e418cb5d2a1`，127 个文件 |
| 深度模型 | 离线 `depth-anything/DA3-LARGE-1.1`，revision `0e109ae307c5982f319a67cf6f9f99ccdc0ec97c` |
| 场景规格 | `village_spec.json` 的 `version=3`、`photo3d_version=9`、`survey_source=machine` |
| 实拍数据源 | `source_revision=8d8ae21df5f346d35e9ae67e4d810cd8c9146f9e`（清单 attribution：Thirteen Mission Waypoint Drone Survey, Plymouth, MN, Matthew Guertin, CC BY 4.0） |
| 原始输入 | `photos/` 19 张原始 JPG（4096×3072），`revisit-inputs/` 33 张补测 JPG；`cameras.txt` 为 FULL_OPENCV，`images.txt` 为 COLMAP 姿态表 |

## 2. 输入角色、分辨率、mask 绑定与补测

### 2.1 主组角色（严格按 `capture-list.json` 顺序）

- **reference**：`DJI_20261022154008_0770_D.JPG` → `capture/input.png`（去畸变，长边 1536，实际 1536×1152）。
- **fit（16 张，按清单顺序）**：`view-01..view-16.png` 依次对应
  `0769, 0771, 0622, 0623, 0624, 0579, 0580, 0581, 0610, 0611, 0612, 0595, 0596, 0597, 0625, 0626`（均为 `DJI_2026102215xxxx_xxxx_D.JPG`）。
  其中 `view-04=0623`、`view-07=0580`、`view-13=0596` 被绑定机器 mask。
- **holdout（2 张，仅验收，不参与建模）**：`DJI_20261022154017_0773_D.JPG` → `view-17.png`；`DJI_20261022152736_0620_D.JPG` → `view-18.png`。二者未传入分割、估深、选光、立体匹配或材质采样；`fidelity` 会检查 holdout 是否泄漏到表面采样。
- **长边/像素**：主组 `calibrated.py --max-side 1536` 输出 1536×1152；原始相机表 4096×3072 与 4096×3072 原片一致。`capture.json` 记录 19 个视图、相机表/影像表 SHA-256、每图 SHA-256 与 `ground_m=6.638`。

### 2.2 `mask_binding`（全部使用）

| 校正图 | 绑定文件 | 内容摘要 |
|---|---|---|
| `input.png` | `plymouth-s5.json` | source=machine，15 roofs，31 regions（car 1、tree 21、wall 2、window 3、road 4） |
| `view-04.png` | `shot04-s6.json` | source=machine，4 roofs，17 regions（door 1、window 4、wall 7、tree 5） |
| `view-07.png` | `shot07-scene-s7.json` | source=machine，6 roofs，34 regions（car 15、road 9、tree 10） |
| `view-13.png` | `shot13-s7.json` | source=machine，54 regions（window 25、wall 5、tree 16、road 8） |
| `boxes` | `plymouth-boxes.json` | 1536×1152，cars 1 框、trees 20 框；送入 `--observations` |

`photo3d.py combine` 结果：`15 raw, 4 attached, 3 set aside, 8 retained`（15 个原始屋顶 → 8 个保留屋顶，31 个 regions，19 个视图）。随后 `roof_groups.py` 只用主图参与的立体对整理为 `capture/grouped.json`：8 个分组，其中 4 个片并入父片、3 个 set-aside（`roof-0010`、`roof-0013` 为 `clipped_unmeasured`，`roof-0014` 为 `ground`），原始片完整保存在 `detector.roof_intake.raw`。分组前后的屋顶分数分开在 `report.json` 的 `roof_evidence` / `raw_roof_evidence` 中。

### 2.3 补测清单（11 组 × 3 张，全部使用，长边 2560）

补测清单 `revisit-inputs/revisits.json` 共有 11 组，每组第一张为中间机位；校准后放入 `capture/enriched-views/revisit_00..32.png`（2560×1920）。11 组依次为：

| 组 | 相机编号 | 原始文件名（顺序按清单） | 独立定位（inliers / median px） |
|---|---|---|---|
| 0 | revisit_00..02 | 0810, 0811, 0809 | 244/0.178、246/0.401、246/0.400 |
| 1 | revisit_03..05 | 0652, 0651, 0593 | 19/0.223、19/0.302、13/0.584 |
| 2 | revisit_06..08 | 0193, 0194, 0192 | 508/0.264、506/0.561、510/0.590 |
| 3 | revisit_09..11 | 0535, 0536, 0534 | 116/0.338、116/0.634、117/0.641 |
| 4 | revisit_12..14 | 0284, 0285, 0283 | 419/0.189、421/0.411、421/0.406 |
| 5 | revisit_15..17 | 0572, 0571, 0573 | 20/0.307、20/0.784、20/0.654 |
| 6 | revisit_18..20 | 0790, 0791, 0789 | 125/0.134、125/0.344、125/0.340 |
| 7 | revisit_21..23 | 0639, 0638, 0640 | 149/0.182、150/0.544、150/0.570 |
| 8 | revisit_24..26 | 0804, 0805, 0803 | 90/0.142、90/0.326、90/0.323 |
| 9 | revisit_27..29 | 0605, 0604, 0606 | 149/0.312、151/0.652、151/0.648 |
| 10 | revisit_30..32 | 0591, 0590, 0592 | 298/0.260、253/0.908、298/0.350 |

`capture_revisits.py` 退出码 0；`capture/enriched.json` 包含 8 roofs、31 regions、18 views、33 revisits（全部 `role=revisit`、`provenance=photo`），原始 `capture/capture.json` 与 `capture/grouped.json` 未被修改。补测 33 张与主组/留出图按 SHA-256 与像素摘要查重，无复用；每组中位定位误差均低于 2 px 门槛。补测组 1、4、5 仅进入注册与立体深度支持，最终开口/结构记录没有单独署名这三组；这不等于没有使用它们的深度匹配。

## 3. 确切命令与处理流程

所有命令均在目标目录内运行，并带第 1 节环境变量。关键命令按执行顺序如下：

1. 环境检查：
```powershell
python 'photo-to-realistic-3d\scripts\photo3d.py' doctor --photo 'photos\DJI_20261022154008_0770_D.JPG'
```
结果 `ok=true`、`problems=[]`、`modules_missing=[]`。

2. 主组标定（长边 1536）：
```powershell
python 'photo-to-realistic-3d\scripts\calibrated.py' --directory photos --cameras cameras.txt --images images.txt --reference DJI_20261022154008_0770_D.JPG --fit DJI_20261022154005_0769_D.JPG DJI_20261022154011_0771_D.JPG DJI_20261022152742_0622_D.JPG DJI_20261022152745_0623_D.JPG DJI_20261022152748_0624_D.JPG DJI_20261022152457_0579_D.JPG DJI_20261022152500_0580_D.JPG DJI_20261022152503_0581_D.JPG DJI_20261022152706_0610_D.JPG DJI_20261022152709_0611_D.JPG DJI_20261022152712_0612_D.JPG DJI_20261022152621_0595_D.JPG DJI_20261022152624_0596_D.JPG DJI_20261022152627_0597_D.JPG DJI_20261022152751_0625_D.JPG DJI_20261022152754_0626_D.JPG --holdout DJI_20261022154017_0773_D.JPG DJI_20261022152736_0620_D.JPG --provenance photo --max-side 1536 --out capture
```

3. 合并机器 mask：
```powershell
python 'photo-to-realistic-3d\scripts\photo3d.py' combine --photo 'capture\input.png' --capture 'capture\survey.json' --masks 'plymouth-s5.json' --fit-masks 'view-04.png' 'shot04-s6.json' --fit-masks 'view-07.png' 'shot07-scene-s7.json' --fit-masks 'view-13.png' 'shot13-s7.json' --out 'capture\combined.json'
```

4. 自动屋面分组：
```powershell
python 'photo-to-realistic-3d\scripts\roof_groups.py' --photo 'capture\input.png' --survey 'capture\combined.json' --out 'capture\grouped.json'
```

5. 补测接入（长边 2560）：
```powershell
python 'photo-to-realistic-3d\scripts\capture_revisits.py' --capture 'capture\capture.json' --survey 'capture\grouped.json' --cameras cameras.txt --images images.txt --directory revisit-inputs --manifest 'revisit-inputs\revisits.json' --side 2560 --out 'capture\enriched.json'
```

6. 受监控 CPU 建模（固定参数；`cpu_run.py` 自动附加 `--device cpu`，故未重复指定）：
```powershell
python 'photo-to-realistic-3d\scripts\cpu_run.py' --record cpu-audit.json -- build --photo 'capture\input.png' --survey 'capture\enriched.json' --observations 'plymouth-boxes.json' --pbr 'materials' --expect cars trees --quality multiview --stereo-detail required --threads 3 --width 960 --samples 6 --max-repairs 2 --out run
```

7. 独立只读检查（保存 stdout 到 `check-output.json`）：
```powershell
cmd /c "python photo-to-realistic-3d\scripts\photo3d.py check --run run > check-output.json 2> check-error.log"
```
退出码与结果见第 6 节。

8. 我另做的只读证据汇总与联系表（不改 `run/`）：`analysis/summarize_evidence.py`、`analysis/make_contact.py`。

## 4. CPU 设备与监测记录

- 构建入口记录：`cpu-audit.json` 最终 `returncode`/退出、`matches`、`observed` 详见下文；日志 `build.log`、`run/events.jsonl`。
- 每个渲染阶段由技能写入 `PHOTO3D_CPU` 自检行；例如 `fit_sun.log` 中可见 `"engine": "CYCLES", "device": "CPU", "gpu_denoising": false, "compositing": false, "threads": 3`，`samples` 分别为 2（搜索）/6（正式）。
- `run/attempt-01/sun_fit.json` 的 `render_policy`：搜索 `CYCLES / CPU / denoise=OFF / samples=2`，终选 `CYCLES / CPU / denoise=OPENIMAGEDENOISE / gpu_denoising=false / samples=6`；最终选中太阳 `azimuth=315°`、`elevation=23°`、`energy=6.076`，天空 `rgb=[0.56,0.68,1.0]`、`strength=0.46`。
- `run/attempt-01/orbit/views.json`：`renderer=CYCLES`、`device=CPU`、`from_export=true`、`samples=6`、`width=960`、`height=600`，与选中 GLB 的 `glb_sha256` 绑定。
- 监测期间未出现 GPU 进程匹配报警；如最终审计有变化，以第 6 节记录为准。

## 5. 自动返工与失败项

- **attempt-00（initial）**：`access` 阶段 31 个入口中 `blocked_before=1`，冲突为 `house_13` 边 2 的门（x≈54.026，z≈-59.122）被编号 8 的灌木（xz≈[55.56,-59.56]，高 1.5 m，半径 0.59 m）阻挡；`excluded_shrubs=0`，`blocked=1`，因此在建模前失败：`errors=["blocked_entrances"]`，`stage=access`。保留在 `run/attempt-00/`，其中 `report.json` 只有失败证据。
- **attempt-01（clear_entrances）**：复用 attempt-00 已冻结的估深与场景资料（`phase=reuse_estimate`），自动排除该门前灌木（`excluded_shrubs=1`），入口仍 31 个、`blocked=0`。随后通过 `model → visibility → bake → fit_sun → audit_blend → export → geometry → evidence_check → inspect → orbit…`。`run/attempt-01/entrances.json` 记录了排除前后的对照。
- 本次只有这 1 次自动返工；没有其他失败轮或手工修补。最终 `attempt-01` 全部自动检查通过（`status=pass`，`stage=publish_local`；`build.log` 记录 `elapsed=2367.68`、`repairs=1`、`EXIT_CODE=0`）。

## 6. 自动验收、独立检查和输入质量事实

- `run/run.json`：`format=2`、`status=pass`、`selected=attempt-01`、`manual_review=pending`；attempts 为 `attempt-00:fail(blocked_entrances, stage=access)`、`attempt-01:pass(stage=publish_local, errors=[])`；`source_sha256=f52bfb...`、`survey_sha256=0020a6...`；设置 `width=960, samples=6, threads=3, quality=multiview, stereo_detail=required, expect=[parked_cars,trees], max_repairs=2, cpu_only=true`；`software` 记录 package_sha256、Blender 4.5.9 LTS、DA3 revision、`pbr_jpeg_maps=66`。
- 独立 `check`：上述 check 输出（3,102,209 bytes）与 report 同结构；`fidelity.scope=multiview`、`photorealism=unverified`、`roof_comparison=same_input_grouped_constraints`；`missing_supplemental_boxes=[]`、`bad_projection=[]`、`missing_boxes=[]`、`missing_tree_boxes=[]`、`unresolved_edits=[]`；`metric_capture.registration`：method=calibrated_tracks，checks=344、inliers=344、fraction=1.0、median_px=0.1776、p90=0.5614、max=1.8838。
- `manual_review` 保持 `pending`；`fidelity.photorealism="unverified"`，`scope="multiview"`。
- 输入质量/筛选：
  - `source_coverage`：`used=0.96742`、`foreground=1.0`、`in_bounds=0.96742`、`outside_cars=0`（满足 used≥0.65、foreground≥0.70）；`bev_obs_coverage_pct=72.59`。
  - 车辆：观测框 1 个（来自 `plymouth-boxes.json`），`vehicle_filter` 判定 1 个 `scale_mismatch`、主框 placed=0；最终 2 辆车来自 `survey_06` 的补充车辆记录（`car_00`、`car_01`，`median_y_m≈1.62/1.58`），其中另有 13 个候选为 `weak_or_clipped`、1 个 `outside`。因此 `observations="matched"` 会生成警告 `explicit_vehicle_annotations`。
  - 树木：框候选 21 个（weak_or_unscaled 15、outside 1、duplicate 5，放置 0）；最终场景 74 棵树（来自自动分割/立体支撑），27 个 `crown_fits`，8 个 `rejected_crowns` 因多方向立体视线穿过被拒绝（例如 tree_007/013/015 的 `through` 比例可达 0.94–1.0）。198 个建模灌木 + 1 个门前排除灌木（统计 199）。
- 拓扑/布局：拓扑 `verdict=pass`、closed_buildings=16/16、failure_count=0、warning_count=0、总渲染网格 93；布局审计无建筑重叠、无道路/裙边侵入（road_intrusion_count=0、building_overlap_count=0、max_corner_skew_deg=0.002、footprint_density=20.0%）；check 几何 16 栋、278,430 三角形、最小建筑跨度 3.149 m、窗洞返回边 652、PBR 建筑 16、檐口净距 checked_rims=15/unmatched_parts=0；`geometry.openings={window:163,door:19,shutter:12,vent:0}`（导出网格口径，勿与规格 `apertures` 86/10/12 或 48 个实测洞口相加）。
- 屋顶分组前后分数（同为输入约束，不可当作独立实测精度）：
  - `roof_evidence`：8 个分组中 matched 7、median IoU 0.70012、mean 0.60675、≥0.5 共 6；逐项为 house_01 roof-0001 0.83042、house_03 roof-0002 0.60767、house_02 roof-0004 0.81835、house_15 roof-0005 0.79258、house_05 roof-0007 0.82668、house_16 roof-0008 0.57877、house_04 roof-0015 0.39952、roof-0006 未匹配 0。
  - `raw_roof_evidence`：15 个原始片：matched 8、median 0.0214、mean 0.31876、≥0.5 共 6（未并入/被 set-aside 的原片记 0；这组与分组分数口径不同，不能直接相减宣称精度提升）。

## 7. 开口、窗头、窗格、板缝、层数与屋顶连接证据

### 7.1 开口计数（分开列，互不重复相加）

以下数字均来自 `run/attempt-01/report.json` 的 `fidelity.stereo_detail` 与 `village_spec.json`；统计口径不同，不能相加：

1. **主组完整立体开口**（`stereo_detail.kinds` / `kinds` 记录）：`kinds` 合计 48 个（window 36、shutter 8、door 2、dark_bay 2）；`stereo_detail.openings` 逐项核对 48 条（window 36、shutter 10〔其中 2 个 dark_bay 也归在 shutter 门的几何口径〕、door 2）。这些是由主组 fit 相机多机位确认并核对导出几何的完整开口，不是全部成片门窗。
2. **补测修正/补出开口**（`detail_evidence.revisit_frames` 16 条；报告 `revisit_openings` 按完整洞口核对）：16 个（14 window + 2 door）。其中 **8 个 `previous_sill=true`** 替换了原先较高的窗台/窗高估计，**8 个 `previous_sill=false`** 为新增框；分布：house_04 边 0（2，组6 的 revisit_18–20）、边 1（1，组2 的 revisit_06–08）、边 3（12，组0/7/8 的 revisit_00–02、21–23、24–26，其中 9 window 里 8 个 `previous_sill=true`，另 2 door）、house_18 边 1（1，组3+10 的 revisit_09–11、30–32）。`jamb_depth` 全部标注 inferred；`lower_edge` 为 `measured_frame`。
3. **只见部分/局部窗**（`partial_openings` / 报告 `partial_windows`）：house_04 边 3 在中间记录中有 8 条 `partial_sill`（`camera=survey_15`，`aligned_bays=5`，`height_source=inferred`，窗台 bottom=3.375、高 0.881）。这 8 条位于上排窗带，与上述 8 个 `previous_sill=true` 的补测窗位置几乎逐窗重叠（中心偏差约 0.01–0.2 m）；最终 `fidelity.stereo_detail.partial_windows=[]`（剩余部分开口 0 条），即它们没有作为额外独立窗保留，也不能与补测 16 相加。
4. **按重复图案推断的窗**（`repeated_openings`）：house_02 边 3 共 3 个（x=21.292、25.333，三格窗，`inferred_from_repeated_frames`，证据 camera=survey_15，另有 survey_14 独立重复相关），属于推断重复，不计入主组完整实测。
5. **深凹车库暗湾**：`dark_bays` 出现在 house_10 边 2（1 处）和 house_15 边 1（1 处）；它们按深色凹处证据修正，仍不等于能确认车库内部、物品或门开闭。
6. **全部门窗总数 vs 证据**：`village_spec.json` 中所有墙面 `apertures` 合计 108 个（window 86、door 10、shutter 12；`export_details.checked.apertures=108`、`defects=[]`），每个 aperture 可能带多重 evidence（`stereo_frame`、`revisit_frame`、`partial_revisit`、`inferred_stair_access`、`repeated_head`、`offset_frame` 等）；不能把 108 全当作实测，也不能把未列入上述自动证据的剩余开口全当作“纯模板”。多数剩余开口是程序按墙长/层高的规则模板并叠加自动修正/遮挡后保留的。`fidelity` 另给出 `divided_windows=11`、`bright_pane_solids=3`、`inferred_repeated_windows=3`、`inferred_stair_doors` 等子项，口径均不可与主组 48/补测 16 简单相加。
7. **只见窗头的遮挡窗**（`occluded_heads`）：仅 1 条，house_16 边 0，x=4.0 m、宽 1.125、底 2.917、高 1.042 的窗；来源为 x=10.27 m 的重复窗头（`source_x=10.27`、`divisions=2`），5 个机位（survey_08/09、revisit_06/07/08）的 `whole` 仅 0.437–0.527，相关 0.891–0.952；`evidence="repeated_head"`，其 `sill/height/recess/glass` 均标为推断。旁边 `screen_plants` 位于 house_16 边 0 的 x=3.846 与 9.235（各 8 株），说明窗头/近墙被遮挡是证据缺口，而非完整实测；该处没有把被挡部分计成完整洞口。

### 7.2 窗格明暗与玻璃响应

- `detail_evidence.measured_lights` 共 24 组（house_02 7、house_04 2、house_07 13、house_16 2），窗格数分布为 1 格 3 组、2 格 9 组、3 格 12 组；三格窗中常见 `Ink/Smoke/Deep` 暗调组合，也有如 `Smoke/Mist/Smoke`、`Deep/Mist/Pearl` 等亮暗差不一，说明不是统一一档玻璃。
- `glass_response.rows` 共 57 条逐格记录（网格 8）：色调分布 Ink 25、Deep 15、Smoke 9、Mist 6、Pearl 2；21 条同时有沿/竖向渐变，7 条仅沿向，9 条仅竖向，20 条无渐变。`inferred` 包含 `surface_bow/roughness/transmission/edge_shadow/hidden_interior`。这些只说明实测相对明暗与分格，不证明室内、窗帘、密封或玻璃真实反射率。
- 主组与补测机位中窗格交叉支持见 `report.json` 的 `divided_windows`、`bright_pane_solids`（若有）；`bright_panes` 仅用于一层墙的三亮格窗，不能推广到全部窗。

### 7.3 可观测板缝/饰带（`panel_ribs`）

- house_02 边 3：横向，x=0–30.35 m，间距 0.2735 m，相干度 0.895，观测机位 survey_03 + revisit_00/01/02；外推与截面轮廓属推断。
- house_04 边 0：竖向，x=0–12.42 m，间距 0.1808 m，相干度 0.72，观测 survey_03/04 + revisit_18/19/20。
- house_04 边 2：竖向，x=0–12.42 m，间距 0.1823 m，相干度 0.379，观测 revisit_21/22/23（仅 3 个补测机位）。
- house_07 边 0：横向，x=11.58–24.92 m，间距 0.2013 m，相干度 0.907，观测 survey_08/09/10；相邻段 17.63–24.92 m 作为 adjacent。
- 以上记录 `inferred` 统一包含 `profile/material/depth/individual_starts/extrapolation_between_observations`：即“板缝节距”有实测支持，但板型、真实缝深、单板起止和外推段是推断；护栏木纹（`rail_finish` 3 条：house_02 两个 balcony、house_03 porch；以及 house_07 两个 balcony 的 `rail_fit`）同样只取大致木色，树种/微观纹理/仪器响应为推断。

### 7.4 多角度层数与屋顶连接

- 场景 `buildings` 16 栋，`stories`：2 层 4 栋（house_02/04/07/17），1 层 12 栋；`height_source`：stereo 13 栋、depth 3 栋（house_11/13/14 的蓝色金属/平顶小体量）；`roof_profile_source` 中 stereo_hip 8、revisit_stereo 2、transverse_stereo 1、paired_walls 1、aligned_group 1、depth 2、estimated 1。
- 屋顶连接/合并证据（`layout_fit`）：
  - 15 个原始 mask 屋顶 → 8 个分组；布局阶段 `house_06` 被 `house_04` 吸收（`adjoined_hips`，伸入约 4.211 m、gap 1.11 m、多对立体条带 0.1038 m 中位误差），`house_08` 并入 `house_04`（`joined`，`measured_vertices=6692`）；另外从立体资料补出 `house_15`、`house_16`（`recovered`，IoU 0.521/0.532）。
  - `house_07` 作为排屋对齐组主楼（`aligned_rows` 含 house_07/09/10），末端通过 `end_recovery` 延长 5.2 m（overhang 0.4 m），末端新增两个封闭体块 `house_17`（高段，2 层，height 5.072 m，ridge_rise 3.914 m）与 `house_18`（低段，1 层，height 4.094 m，ridge_rise 3.607 m）；`terminal_returns` 以组 3、9、10 的墙面/坡面复核（35 站、test_cells 86、before 0.6944 m → after 0.0843 m；wall x≈12.85/12.805/13.11 m，约 12.85 m 实测墙段；`height_source=revisit_stereo`）。`tail_joint` 分段闭合 4 个截面；它们不是两栋独立新住宅，不能按新增住户报数。
  - `house_16` 有 `end_transition`（edge 0，receiving house_02）：旧参数 old_height=5.183 m、old_rise=1.444 m、old_stories=2，经端墙/坡面多对支持修正为 1 层（新 height=4.488 m、ridge_rise=3.049 m）；`layout_fit.end_transitions` 只列 [`house_16`]。斜接处内部空间、防水/收边仍属推断。
  - `house_03` 边 3 有 `wing_growth`：向 house_02 方向增长 2.842 m（实测 2.4 m、推断 0.442 m，与邻楼 gap 3.202 m），由 7 个 pair 的墙/坡样本支持；端部外沿与内部为推断。
  - `house_12` 为横接车库（`terminal_returns[0].transverse`）：旧独立轮廓被 house_07 连续屋面修正，坡面残差 before 0.7289 m → after 0.1634 m（test_cells 96、support [7,44,51]），带 cross_gable（x=9.122、宽 6.712、rise 2.052、深 3.596，before 0.7681 → after 0.2107）；其屋顶下原推断树 `tree_067` 因多组（组2/3/9/10）测距证明树冠会被屋面包住而移除（`reason=inferred_tree_below_verified_roof`）。
  - `house_12` 两个车库门/卷帘的 `setback_panels`（不同深度）：门 1 x=3.021、宽 5.0、底 0.894、高 2.273，凹入 0.746 m；门 2 x=8.771、宽 5.229、底 0.839、高 2.119，凹入 0.123 m。证据机位 survey_05、survey_07、revisit_23、revisit_30/31/32；门洞有凹进返回和板件，但接缝内部、板件数、五金、地面过渡仍属推断。

## 8. 侧背面：哪些是实测、推断和缺口

### 8.1 按机位/立体组的支持分工（与最终证据对应）

- **主组 fit**：survey_00..15（即 view-01..16）是 16 个建模机位；survey_00（0769）与 survey_01（0771）紧邻参考视角；survey_02..05 朝 clubhouse/泳池侧（house_04）；survey_06..10 覆盖 house_07/house_16/邻街方向；survey_08..10 是 house_07、house_16 窗头/侧墙的关键；survey_11..13 覆盖另一侧小体量 house_01/05/09/10 的墙面；survey_14/15 覆盖 house_02 后侧 balcony 窗排与 house_04 边 3 的局部窗带。
- **主组各机位相对参考的方位角（度）**：survey_00 8.75、survey_01 18.42、survey_02 158.97、survey_03 152.46、survey_04 146.08、survey_05 78.69、survey_06 61.30、survey_07 42.79、survey_08 119.05、survey_09 126.00、survey_10 132.89、survey_11 24.03、survey_12 29.73、survey_13 35.52、survey_14 139.84、survey_15 133.60；holdout `survey_16` 为 59.31°（距最近 fit 23.79°），`survey_17` 为 172.19°（距最近 fit 13.22°，满足≥12°的留出间距）。主组立体对 `metric_capture.stereo.pairs` 共 12 组（pair 0..11，含 `roof_groups` 使用的 [0,1]/[0,2]）。
- **补测组 0（0810/0811/0809）**：house_04 边 3 窗排/门的 6 机位之一（rev00–02），并支持 house_04 横向板缝、house_02 端部平台/花箱/栏杆木色、house_03 门廊/隔屏。
- **组 1（0652/0651/0593）**：仅注册与深度支持，最终开口/结构未署名；定位 inliers 只有 13–19（中位 0.22–0.58 px），是补测中支持最弱的一组，不能拿来增加独立票数。
- **组 2（0193/0194/0192）**：house_16 窗头遮挡/遮窗植物的 5 机位之一（rev06–08），同时支持 house_04 边 1 单窗、house_07 下部平台（lower_landing）、house_07 ground_border、house_04 service_return。
- **组 3（0535/0536/0534）**：house_18 边 1 窗（rev09–11）与 house_17 端部上层平台（rev09–11）；也参与 house_18 墙漆（registered_paint）与 house_07 末端排屋复核。
- **组 4（0284/0285/0283）**：仅注册与深度支持，未在最终开口/结构署名；inliers 419–421，定位本身可信，但没有直接进入最终洞口表。
- **组 5（0572/0571/0573）**：仅注册与深度支持，未在最终开口/结构署名；inliers 20（中位 0.31–0.78 px）。
- **组 6（0790/0791/0789）**：house_04 边 0 上排窗（rev18–20）、house_04 竖向板缝（边0）、house_04 service_return。
- **组 7（0639/0638/0640）**：house_04 边 3 一扇窗（rev21–23 作为额外机位）、house_04 边 2 竖向板缝、house_12 不同深度门洞的见证（rev23）；也辅助 house_02 ground_border。
- **组 8（0804/0805/0803）**：house_04 边 3 上排窗/门的 6 机位之一（rev24–26）；house_02 住宅端 deck/花箱/ground_border；house_03 门廊与隔屏。
- **组 9（0605/0604/0606）**：house_18 下层端部平台（rev27/29）、house_18 墙漆（rev27–29）、以及 house_01 的 `surface_fragments` 小片中性色；并与 house_17/18 末端屋面的补测深度记录重叠（revisit_27–29），未单独署名新的开口。
- **组 10（0591/0590/0592）**：house_12 门洞见证（rev30–32）、house_18 边 1 窗与 house_17 端部平台（rev30–32）、house_18 墙漆（rev30–32）。

### 8.2 实测（有直接多角度支持）

- **主建筑后侧（house_02 边 3）**：survey_14/15 + revisit_00/01/02/24/25/26 支持 2 处 balcony（x=1.97 宽 3.74 深 2.286、x=14.72 宽 9.6 深 2.309，top 3.212 m）、9 组完整开口（含 3 个三格窗）、3 个重复推断窗、registered_paint（field_fraction 0.416、full_fraction 0.114、10 个机位见证）、栏杆木色；端部 deck x=28.843、宽 2.795、深 2.365、top 3.212 的 `outer_end`/`level_from_adjacent_slabs` 为推断，不能当作完整测到。
- **clubhouse（house_04）**：补测覆盖了边 0（2 窗）、边 1（1 窗）、边 3（12 个补测完整框：10 窗 + 2 门；其中上排 8 个替换了原先 8 条局部窗台估计）；service_return 第 1 边的 14 级楼梯/平台（x=15.306、宽 18.883、深 1.922、landing 3.118、top 3.23）由组 2/6 支持；边 3 的白色墙面 registered_paint full_fraction 0.254；边 0 的 0.221；边 1 的 0.076。边 2 为 party wall/无开口（0 个 apertures）。
- **house_07/17/18 末端与侧背**：house_07 的 2 处 balcony（top 3.076 m）、lower_landing（x=5.816、宽 3.494、深 2.318、top 1.554、4 步）、plant_box 与 ground_border 由组 2 支持；house_17/18 端部 end_deck 由组 3/10 和组 9 支持（top 3.076/1.517 m，4 步 lower），house_18 的 1 扇边 1 窗（14 条 revisit 窗之一）由组 3/10 支持，且 house_18 边 1 有 registered_paint（field 0.329/full 0.245）。
- **house_16 端墙/窗头**：survey_08/09 + 组2 支持 1 个被挡窗头（x=4.0）和两处 screen_plants（各 8 株），并触发 `end_transition` 的层数修正。
- **house_12 横接车库**：主组 survey_05/07 + 组7/10 共同支持两个不同凹深的门洞；补测组 10 同时帮助区分门洞深度。
- **墙面直接取色统计**：52 面主墙中 `local=13`、`same_building=13`、`base=26`；13 个 local 中 9 个带补测 `registered_paint`（house_01 e1、house_02 e3、house_05 e0/e1、house_07 e0、house_04 e3/e0/e1、house_18 e1）。`roof_observed=0`：屋面材料主要来自通用/程序材质与有限 roof_courses 节距，没有把屋面整面当作已直接取色恢复。`surface_fragments` 仅 3 个小片`small_neutral_fragment_only`（house_01 两片、house_02 一片），不能扩成整墙实测。

### 8.3 推断与缺口（侧背面影响最大者）

- **未观测/不可见墙面**：52 面墙有 26 面为 `base`（`wall_reasons.not_visible=26`），13 面 `same_building`；`local` 只有 13 面，且 9 面补测墙的 full_fraction 只有 0.076–0.277。侧背面大量墙面颜色、污渍、真实纹理和老化是借用/基础材质或推断，不是逐墙实测。
- **屋面**：虽有 `roof_courses` 13 栋的节距记录（坡度/行距），但 `roof_observed=0` 面、无逐栋直接屋面RGB恢复；`roof_transfers` 为空；山墙/坡顶边缘、檐口收边、天沟/落水管、烟囱/通风帽等多靠模板或推断；某些谷线/接缝处只能看体量闭合，不能证明真实防水构造。
- **平台/阳台/楼梯的遮挡端**：house_17 端部 deck 的 `outer_end`、`level_from_adjacent_slabs`、`post_spacing`、`rail_detail` 为推断；house_18 端部 deck 为 `inferred_from_handrail`（仅靠扶手推 level），下沿/门洞/栏杆背后不可见；house_07 lower_landing 的 `post_spacing/stair_width/treads_from_rise/divider_base/junction_flashing` 为推断；house_04 service_return 的 `landing_width/top_tread/rail_profile/door_head/step_count/covered_ends/inside` 为推断。被树/屋檐遮住的错层平台（house_07/17/18 端部）只能确认体量与相邻高度借值，不能确认每根柱、每级踏步或隐藏门洞。
- **树后遮挡**：`rejected_crowns` 8 棵、`screen_plants` 2 处（各 8 株）、house_16 窗头只看到 0.44–0.53；但最终 3D 树木为程序化树冠，轮廓圆钝、密度与真实树冠差异大，树后墙面和窗头存在既可能漏建也可能被简化遮挡的缺口。`measured_lights` 只覆盖 24 组，部分窗后/树后玻璃只有粗略色调。
- **边界与邻域**：模型只建立 16 栋选定体量；两张留出和所有 fit 实拍中可见的远处湖面、完整道路网/停车线、围栏、游乐场、背景公寓与邻街联排、成熟大树/针叶树群大多没有对应实体；俯视图和 90°/180°/270° 环绕显示模型外是大片平坦绿色占位。这不是“通过检查”能弥补的画面差距。
- **开口统计边界**：`stereo_detail` 只覆盖有证据的截面，不等于整栋每扇门窗；剩余开口多数是规则模板叠加局部修正/遮挡后的结果。因无人工标注/未逐窗截图，不能给出全场真实窗洞召回率或精度；原始 `partial_openings` 8 条与补测 8 个 `previous_sill` 同带重叠，最终 `partial_windows=[]`（0 条剩余），已在 7.1 明确说明，避免重复计票。

## 9. 截断排屋、连续高低屋面、端墙、遮挡错层平台、横接车库、不同深度门板（逐项状态）

| 项目 | 自动处理 | 证据与状态 | 未恢复/推断 |
|---|---|---|---|
| 被原始取样边界截断的排屋 | house_07 aligned row + end_recovery 延长 5.2 m | 恢复出 2 个封闭端部体块 house_17（高）/house_18（低），残差 0.694→0.084 m，由组3/9/10 复核；该排屋仍只能确认实测到约 12.85 m 的连续墙段 | 实际完整排屋总长、画面外延续、内部共墙/住户数量未确认；不能把 2 个末端体块当作 2 户新住宅；overhang 0.4 m 为估算 |
| 连续高低屋面 | house_07→17/18 的 `tail_joint` 与 `terminal_returns` | 高段 5.072 m/ridge 3.914、低段 4.094 m/ridge 3.607；4 个闭合截面与两组立体墙/坡面支持；端部平台高度 3.076/1.517 m | 屋面板厚/防水/接缝内部、17 与 18 之间的内部空间、檐沟连接未实测；`outer_end`/`level_from_adjacent_slabs`/`inferred_from_handrail` 为推断 |
| 端墙 | house_16 `end_transition`；house_03 wing_growth；house_07/17/18 端部 | house_16 由旧 2 层（5.183 m/rise 1.444）修正为 1 层（4.488 m/rise 3.049），多组端墙/坡面见证；house_03 翼增长 2.842 m（实测 2.4、推断 0.442）；端墙窗/门与土坡有立体支持 | 修正后的收边/防水、端部平台外端、遮挡下墙脚、未见的端窗/门洞仍是推断；house_16 边 0 的窗头被挡只部分观测 |
| 遮挡的错层平台 | house_07 lower_landing（top 1.554、4步）；house_17/18 end_deck（3.076/1.517） | 组2 支持 house_07 下层平台与隔板/扶手；组3/10 支持 house_17 上层；组9 的 revisit_27/29 支持 house_18 下层；house_02 两个 balcony 由主组+补测实测（top 3.212） | house_17 outer_end、house_18 由扶手推 level；post spacing、栏杆截面/间距、板缝、隐藏门洞与平台下方地面均为推断/近似；不能确认“看到全部平台” |
| 横接车库 | house_12 被并入 house_07 横接屋面（`transverse`） | 坡面残差 0.729→0.163 m，cross_gable rise 2.052，由组2/3/9/10 的坡/墙样本支持；屋顶下推断树 tree_067 依据 4 组测距剔除 | 车库内部、门开闭、横接处防水/结构连接、屋面下隐藏物未实测；不能确认内部物品 |
| 不同深度门板 | house_12 两扇 shutter 的 `setback_panels` | 实测凹深 0.746 m 与 0.123 m（x=3.021 宽 5.0 高 2.273；x=8.771 宽 5.229 高 2.119），5 个机位见证（survey_05/07、revisit_23、revisit_30/31/32）；几何含凹进返回面与独立门板 | 门板分节数、五金、密封、门内空间、地面过渡仍是推断；`setback_panels` 只证明深度差，不证明门类型 |

（另：house_04 的 `adjoined_hips` 将 house_06 吸收，`joined` 将 house_08 并入；这些是分栋/屋脊连通处理，不增加独立建筑计数。）

## 10. 360°、街景、俯视与两张留出实拍目视比较

### 10.1 全圈/角度指标和目视方法

- 我实际查看了 `run/attempt-01/orbit/view_000.jpg` 至 `view_023.jpg` 的全部 24 帧（另制有带角度标注的联系表 `analysis/orbit_contact_00_11.jpg`、`analysis/orbit_contact_12_23.jpg`）、`street.jpg`、`top.jpg`，并按帧检查 0°/90°/180°/270°；另查看 `run/attempt-01/qc/01_ref_raw.png`、`04_orbit_right30.png`、`05_orbit_left35.png`、`06_rear_180.png`、`07_street_level.png`、`08_top_overview.png`、两张 holdout 同机位 `survey_16_raw.png`/`survey_17_raw.png` 与对应 `capture/view-17.png`/`view-18.png`。全圈均由同一导出 GLB 在 CPU Cycles 重渲染，未见换面/整图投影/切照片；但每帧都有程度不同的程序化植被、简单地面、统一材质和远景缺失，以下按方向归纳。
- 角度覆盖的数值口径（按可见主墙图表面积统计，排除门窗/树车/地形，不是照片像素还原率）：`angular.weak_angles=[]`（24 个方向 local 均≥0.05）；全圈 local 范围 0.0896（330°）–0.3676（270°），base 范围 0.2533–0.6710；90°: local 0.2847 / same 0.3304 / base 0.3849 / away 0.5758；180°: local 0.1936 / same 0.1835 / base 0.6229 / away 0.9895；270°: local 0.3676 / same 0.1647 / base 0.4677 / away 0.6647。`away_from_input` 在 180° 达 0.9895、195° 达 0.9690、165° 达 0.8839；330° local 最低 0.0896 且 base 最高 0.6710。注意该指标只统计可见主墙的取色来源面积，不是真实感评分。
- **最差角度**：口径分开列出。① 数值上最缺本墙取色的是 330°（local 0.0896、base 0.6710），其次 345°（0.1174、0.6662）和 315°（0.1213、0.5768）；而背离原图观测最多的方向是 180°（away 0.9895）与 195°（0.9690）。② 目视最差的是 270° 附近（端部/横接车库侧：黑色车库门大面、端墙/山墙简化、背景空）和 90° 附近（白色大墙面/高白隔屏、侧背细节和背景空）；180° 阳台侧虽结构可读，但背景、地表、树冠、材质仍不足以照片级。原因不是单一几何失败，而是局部取色只覆盖 13/52 墙、屋面缺少逐面直接观测、车库门/板缝/植被/地面材质简化，以及邻域背景未建；自动指标把 270° 的局部覆盖计得较高，不能据此否定目视缺陷。

### 10.2 两张留出实拍（同一相机位置）对照

**holdout 1：`view-17.png`（DJI_...0773） vs `qc/survey_16_raw.png`**

- 实拍可见：主排屋前/侧向，白色分节车库门受光清楚可见，山墙/老虎窗多、屋顶深蓝灰瓦、烟囱/通风帽、车道/路缘/人行道/草坪岛屿、秋色大树与针叶树、游泳池与 clubhouse 背景、道路/远端湖面/背景建筑；屋顶和墙面具有真实风化、瓦片行距、阴影与遮挡层次。
- 渲染可见：主要四坡/山墙屋顶组合、老虎窗、clubhouse 与泳池的大致位置可辨；但**近景车库门在渲染中成为大面积纯黑/近黑板面**（与实拍白色受光门板明显不符），车库门分节、浅色压纹与门框基本读不出；屋顶瓦片/脊瓦/烟囱/通风帽和雨水管缺失或弱化；墙面偏白、缺纹理/污渍/真实阴影；道路/车道、路缘、草岛与人行道位置只大致近似；树冠是圆团/稀疏的通用叶片，缺少实拍中遮挡主楼的大片真实秋叶、针叶树和树影；背景湖面、远路、邻居建筑、围栏/游乐设施未建，远端是绿色平面。屋顶/山墙的大形能对上，但不能称为照片级。
- 数值：check/fidelity 的 holdout 记录显示 survey_16 `luma_corr=0.5008`、`mae_luma=31.53`、checks=36/inliers=32（fraction 0.8889，median 0.6855 px，p90 11.46 px）、`azimuth_from_reference=59.312°`、`nearest_fit_azimuth=23.79°`、`local_walls=0`（留出图未参与取色）；survey_17 `luma_corr=0.4084`、`mae_luma=36.78`、checks=16/inliers=14（fraction 0.875，median 0.4879 px，p90 14.13 px）、`azimuth_from_reference=172.187°`、`nearest_fit_azimuth=13.221°`、`local_walls=0`。明暗相关/误差只说明同机位全图明暗相近程度，不说明车库门颜色、背景缺项或真实感。

**holdout 2：`view-18.png`（DJI_...0620） vs `qc/survey_17_raw.png`**

- 实拍可见：左侧 clubhouse/社区建筑（屋顶 HVAC、深色屋面、外墙白/浅灰）与两个蓝色设备/附属箱体、草坪上一个斜向主路与十字/分支步道、大片落叶区、中央高大秋色阔叶树群、右侧两棵大针叶树、背景道路/邻街建筑、远处树带；建筑阴影从 clubhouse 向草地拉长。
- 渲染可见：左侧 clubhouse 体量、屋顶设备箱、两个蓝灰附属箱体、主楼群、部分树与道路大致位置可识；但**步道在草地上变成断续/错位的细线**，草坪与落叶区纹理模糊/错误（树列旁出现条状棕色斑块）；树冠仍是明显程序化圆团/稀疏叶簇，缺少大针叶树、密实树群和真实树枝；背景道路、邻街房屋、树带缺失，远处为平坦绿色/空天际线；墙面过白、屋顶设备与墙面细节简化；阴影方向与长度只近似（选光单一全局太阳+天空）。室内、围栏、微小构件、地面材质精确类别不可从该渲染确认。

### 10.3 墙漆、屋面、树后遮挡、体积、楼梯、阳台/平台、真实地面与板缝的目视问题清单

- **墙漆**：模型白/浅灰墙面整体过亮过干净，缺少实拍中的灰色阴影面、墙脚污渍、材质起伏和局部色差；`surface_summary` 仅 13/52 墙 local、9 面 registered_paint 且 full_fraction 0.076–0.277，因此多数侧背墙只是基础/同栋借色。渲染中的白色正立面看似一致，但不能说明各侧真实墙漆已恢复。
- **屋面**：大形（四坡、山墙、cross gable、末端高低段）能辨认，但所有屋顶颜色/纹理统一偏灰；实拍中屋面瓦行、脊瓦、通风帽、烟囱、天沟、落水管、屋面高低接缝阴影不足；`roof_observed=0` 表示没有逐面直接RGB观测，`roof_courses` 13 栋的节距只说明部分行距拟合。
- **树后遮挡与树木体积**：渲染树的体积存在，但树冠多呈球状/椭圆状落叶块，枝条密度、颜色层次、真实遮挡轮廓与实拍差距明显；`rejected_crowns` 表明自动剔除了 8 棵被立体视线穿过的假树，但真实树冠的透空/遮挡并未达到实拍；house_16 被挡窗头、house_07/17/18 平台端部即由树/檐遮挡导致推断。部分树影方向/长度与实拍不一致，使草地和立面明暗失真。
- **体积**：主楼群/clubhouse/pool/横接车库/末端排屋的高低体量基本成立，且 `layout_audit` 无道路侵入/建筑重叠；但 3D 体块太“干净”，外墙、檐口、屋脊、山墙与地面之间的过渡偏方块化，平台/隔屏有生硬白板（尤其街景中央的高竖向隔板/楼板边缘），远处邻域体量缺失使街区尺度不成立。
- **楼梯**：house_04 service_return 的 14 级楼梯 + 1.92 m 深平台在街景/侧背可见，house_07 lower_landing 4 步、house_17/18 端部平台端部 4 步等有实体；但栏杆/扶手细、踏步与地面交接处简化，隐藏端/柱距/顶部踏步为推断；街景未显示能核实的完整楼梯上端/门洞关系。
- **阳台和平台**：house_02 两处 balcony 的木板色、立柱、栏杆、隔屏和支撑柱在街景中可辨（形体确实存在），house_03 门廊/隔屏、house_07 两处 balcony/lower_landing、house_17/18 端部平台也有几何；但栏杆细密间距、柱截面、隐私隔板厚度与实拍有差，house_17/18 端部平台高度部分靠借值/扶手推断，不能声称全实测。
- **近墙前景与真实地面**：街景前草坪和树影糊成一片，近墙处看不到实拍中清晰的人行道/花坛/灌木/碎石/墙脚收边；留出图里步道断裂、路缘/草地边界不准、地面材质类别（铺装/落叶/土/草）只有大致合成纹理；树前灌木数量与位置不精确；不存在“真实地面”作为扫描表面，只是程序地表+合成纹理。
- **可观测板缝与窗格**：`panel_ribs` 4 面墙的节距可见于渲染墙面（街道侧水平/竖向挂板缝）；但板缝深度与单板边界是推断，某些墙（house_04 e2 coherence 0.379）确定性弱。窗格明暗在渲染中有若干亮暗差异（Ink/Deep/Smoke/Mist/Pearl），但整体玻璃偏统一深蓝灰，部分窗在阴影/背光下接近全黑，不能核实室内、窗帘、反射与真实透射；`measured_lights` 仅 24 组，覆盖面有限。
- **俯视/街景问题**：`top.jpg` 显示只有三组建筑体量+泳池，四周是大块均匀草地与硬边深度覆盖块；`street.jpg` 显示近景地面纹理糊、无墙脚细节/人物/车辆、天空纯色；`06_rear_180.png`/`view_012.jpg` 远处空地/地平线明显空白，背景公寓、湖、道路林带缺失。

### 10.4 90°/180°/270° 与最差角度归因

- **90°（`view_006.jpg`）**：主排屋长侧/后侧与端部、相邻体量和阳台可见；问题是侧面/端部墙面多为基础浅色、部分墙面过白，出现不自然的白色竖向隔板/端墙伸出屋顶轮廓；树冠遮挡简化，背景邻域为空；街景尺度不真实。
- **180°（`view_012.jpg`）**：正对后侧庭院方向，长排屋的阳台/窗排能读，clubhouse 屋顶与屋面设备在前景可见；但大块屋顶与墙面均一、真实材质弱；草地步道连续性/位置错误，近景树木与实拍秋色树差异大；右侧地平线空、背景缺失。
- **270°（`view_018.jpg`）**：house_07 末端/横接车库一侧及远端高体量可见；屋面连接和端部体量总体闭合，但右侧/端部仍出现大片黑色车库门面、端墙与山墙细节简化、墙体偏灰/纹理缺失；这是侧背视觉最弱方向之一：几何体量存在，但车库门、墙面、地面和背景的真实感都明显不足。
- **最差角度判定**：从“可见建筑真实感”而非自动指标看，最差的是 **270° 附近（含端部/车库侧）与 90° 附近的侧背端墙视角**：前者黑色车库门面与简化端墙/屋顶接缝最突出，后者白色大墙/异常白色竖向隔板与空旷背景突出；180° 阳台侧虽结构可辨但仍有空背景、步道/植被/材质问题。原因是：侧背墙面直接取色覆盖低（base 26/52、same_building 13/52）、车库门/板缝材质与阴影未恢复、程序化植被/地表与缺失邻域背景，并非简单“多边形不足”。

## 11. 交付文件与保留记录

- 主要交付：`run/run.json`、选中轮 `run/attempt-01/` 下的 `PHOTO3D.glb`（最终 GLB）、`village_master.blend`（打包工程）、`PHOTO3D.json`、`PHOTO3D.topology.json`、`village_spec.json`、`input_evidence.json`、`survey.json`、`surface_evidence.json`、`uv_atlas_map.json`、`bake.json`、`sun_fit.json`、`qc/`（原机位对照、各 fit/holdout 同机位渲染与指标）、`orbit/`（`view_000..023.jpg` + `street.jpg` + `top.jpg` + `views.json`）、`repair_plan.json`、`buildings.html`、`index.html`。
- 失败/过程记录：`run/attempt-00/`（失败轮，保留）、`build.log`、`cpu-audit.json`、`capture/`（原始去畸变图、标定与分组/enriched 调查表、补测校正图）、`capture_revisits.log`、`progress.md`、`worklog.md`、`analysis/`（只读汇总与联系表）、`check-output.json`、`check-error.log`、`result.md`。
- 未修改 `photo-to-realistic-3d/`、`photos/`、`revisit-inputs/`、`materials/`、原始 cameras/images、输入 mask/boxes 或 `run/` 里的结果文件。

报告生成日期 2026-12-30；本报告所有相对路径均相对于 `independent-96/`。人工目视意见不替代独立人工验收；若需将 `manual_review` 改为通过，应由验收人复核并另行记录；本次未改动 `manual_review` 字段。`build.log` 由 PowerShell `Tee-Object` 写出，编码为 UTF-16LE；`check-output.json`、`result.md`、`progress.md`、`worklog.md` 为 UTF-8。
