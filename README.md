# AI 图生三维场景与高保真数据闭环 Demo (`scene-data-demo`)

> 以单张无人机/航拍图作为输入，串联 **AI 三维几何感知 → 多视角 AI 补全与几何配准 → 盲区融合与水密精模重构 → WebGL2 实时三维交互编辑与重光照 → 装备像素遮罩保护下的 AI 实景风格重绘**，实现从单图建景到高逼真合成训练样本导出的完整工程闭环。

![3D 实时渲染精模与 AI 实景风格重绘对照](docs/images/showcase/hero_3d_vs_redraw.jpg)

**想看模型转到侧面、背面后的效果？** [360° 建模方法与同机位对比](docs/RECONSTRUCTION_360.md) 展示了两轮建模的变化、原图机位的取舍和检查方法。新版 Blender 示例让各个机位共用同一套几何和材质，遮挡处的门窗、车辆朝向等细节仍有推断成分。[用自己的航拍图构建](docs/CONSTRUCTION.md#航拍照片的自动建模与效果检查)

**用多角度实拍重建建筑。** [Photo3D Skill 与离线工具链](docs/PHOTO3D_SKILL.md)支持相机标定、侧翼补测、材质恢复、360° 检查和自动返工。[V9.6 验证记录](docs/PHOTO3D_V9.md)附逐机位数据和独立复现步骤。[六页图文报告](output/pdf/Photo3D-V9.6-Review-compact.pdf)展示同机位实拍、重建效果和仍被遮挡的区域。

---

## 核心能力与五阶段技术链路

```mermaid
flowchart LR
    A["01 AI 三维几何感知<br/>单图深度与姿态估计<br/>地面标定 · 拓扑求解"] --> B["02 AI 多视角补全<br/>3D 白模结构引导<br/>侧/背视角生成 · ECC 锁位"]
    B --> C["03 盲区融合与精模<br/>正面锚定防漂移<br/>盲区补洞 · 2K PBR 烘焙"]
    C --> D["04 实时 3D 场景编辑<br/>WebGL2 精模交互<br/>装备布设 · 太阳阴影重算"]
    D --> E["05 AI 实景风格重绘<br/>双图参考实景迁移<br/>装备遮罩无损回贴 · VOC 导出"]
```

- **单图公制重建**：支持从单张航拍原图恢复相机内参、地平面法向与建筑/路网/植被结构，自动求解闭合水密建筑网格与道路资产。
- **可选的多视角补全**。用初版模型渲染 `-60° / +60° / 180°` 结构引导图，生成并对齐侧面和背面参考图。优先使用实拍资料，过滤阴影和植被干扰。补全后的原图机位和其他视角分别评估。
- **实时 WebGL2 编辑与物理光影**：浏览器零插件加载 2K PBR 场景模型，支持装备拖拽布设、平移/旋转/缩放变换（非变换页签自动隐藏坐标轴）、预设机位巡检及太阳方位/高度/强度/色温与接触阴影实时联动。
- **AI 实景风格重绘与样本闭环**：基于「3D 视口截图 + 原图风格参考」双图引导进行实景光学质感迁移，对装备区域按像素遮罩无损回贴原始渲染像素，输出高清实景成图（如 `1856×2176`）与含 Pascal VOC 标注框的数据压缩包。

---

## 效果展示（实测效果图）

### 1. 从单张航拍图到全要素三维精模构建

仅输入单张航拍照片，无需多架次倾斜摄影采集，自动拆分建筑、道路、院墙与植被要素并还原 2K PBR 材质：

![单张航拍图到三维精模构建过程](docs/images/showcase/single_to_3d_pipeline.jpg)

### 2. 正面建模（0°）vs 背面建模（180° AI 补全）对比

通过原图主体锚定防止正面轮廓漂移，结合 3D 白模引导 AI 补全背面视角与盲区融合，消除单图背面空洞与拉伸伪影：

![正面建模 0° 与背面建模 180° 对比](docs/images/showcase/front_vs_rear_180.jpg)

<details>
<summary>查看 180° 背面 3D 结构引导与 AI 生成对齐详情（ECC 相关度 0.90）</summary>

![3D 白模 180° 引导与 AI 背面补全配准对比](docs/images/showcase/multiview_alignment_rear180.jpg)

</details>

### 3. 在同一机位检查光照与天气

工作台支持晴昼、日落、阴天、雨天、雪天和夜景。固定相机和物体位置后，可以调整太阳方位、高度、强度、色温和环境补光，也能分别控制云量、降水、地表湿润度和积雪。[光照与天气优化复盘](docs/LIGHTING_WEATHER.md)包含新旧画面对比、亮度数据和复查步骤。

| 村庄街道 · 雨夜 | 同一机位 · 雪天 |
| --- | --- |
| ![雨夜路灯和水洼倒影](docs/images/lighting/street-rain-night.png) | ![积雪落在路肩和车顶，车道留下轮迹](docs/images/lighting/street-snow.png) |

<details>
<summary>查看早期的晴昼、日落和阴天对比</summary>

![同视角晴昼日落阴天三态光照对比](docs/images/showcase/multilighting_compare.jpg)

</details>

### 4. AI 实景风格重绘工作台与合成数据输出

支持左右分屏即时核对几何轮廓锁位与实拍质感迁移效果，并打包导出 `PNG + Pascal VOC XML + manifest.json` 数据集：

![AI 实景风格重绘交互工作台](docs/images/showcase/redraw_workbench.jpg)

---

## 仓库目录结构

| 目录 / 文件 | 说明 |
| --- | --- |
| `frontend/` | 独立 Vue 3 + TypeScript + Three.js WebGL2 三维场景编辑器与重建工作台 |
| `builder/` | 场景构建 Schema、单/多图相机与几何求解器、纹理导出及 HTTP 工具集 |
| `server.mjs` | 零第三方运行依赖的 Node.js 资产托管、会话持久化、重绘调度与 ZIP 数据集导出服务 |
| `refinement/` | 图像风格重绘、视角补充与推理管线适配模块 |
| `tools/blender_village/` | 基于单图泛化的全自动三维建景流水线（特征提取、拓扑求解、多视角引导、Blender 重建与视觉质检） |
| `tools/village_scene/` | 屋顶轮廓标注、地面拟合、视频帧/多视角表面细化与检查脚本 |
| `tools/scene_pipeline/` | 深度估计、视角配准、通用精模导出与验证工具 |
| `assets/scene_sources/` | 公开示例无人机航拍源图 |
| `tests/` | Node 端到端接口测试与 Python 自动化单元测试 |
| `docs/` | 完整构建规范、部署手册、接口约定及实测展示图 |

> **说明**：大体积三维模型二进制文件（`*.glb`、`*.ply`）及本地汇报演示文稿（`*.pptx`）已通过 `.gitignore` 排除在 Git 版本库之外。本地运行示例或需重建场景精模时，可按下方流水线脚本按需生成并加载。

---

## 快速启动与部署

运行环境要求：**Node.js 22+**、支持 **WebGL2** 的现代浏览器；如需在本机重新运行三维建景或重绘适配器，另需 **Python 3.10+**。

### 本地启动工作台

```sh
npm --prefix frontend ci
python -m pip install -r builder/requirements.txt
npm run typecheck
npm run build
npm start
```

启动后访问 `http://127.0.0.1:8090` 即可进入工作台。可选接入视觉/生图服务端点（详见 [refinement 依赖与配置](docs/ORBIT_API.md) 和 [.env.example](.env.example)）。

### 沙盘与无人机仿真

打开 [程序化沙盘](http://127.0.0.1:8090/?route=sandbox)，选择乡村院落、密集城镇或山地公路，生成场景并放置装备。沙盘可直接生成几何模型，无需预先下载 GLB。在「无人机侦察」面板可运行实时模拟、查看二维态势图，或生成多视角视频并下载任务报告。航迹、观测和经纬度均为仿真数据。

实时预览在浏览器中运行。导出 MP4 需要支持 H.264 编码的 FFmpeg，验证视频还需要 FFprobe。将两个程序加入系统 PATH，或用 `FFMPEG_BIN`、`FFPROBE_BIN` 指向各自的可执行文件。服务器启动时可从 `.env` 读取配置，直接运行测试时请在终端设置环境变量。

### Docker 容器化部署

```sh
docker compose up --build -d
```

详细离线构建镜像与接口说明见 [部署与接口](docs/DEPLOYMENT.md)。

---

## 自动化验证测试

建议使用 Node.js 24，先按上面的步骤构建前端并准备 FFmpeg 和 FFprobe。新克隆的仓库可以直接运行以下四组测试。

```sh
node --test tests/recon.test.mjs tests/procedural.test.mjs tests/occlusion.test.mjs tests/sceneDetailDressing.test.mjs
```

完整回归还依赖本地构建产物，这些大文件不随 Git 分发。

- Node.js 服务与建景测试需要 `assets/scene_meshes/` 下的 `VILLAGE_BLENDER.glb`、`VILLAGE_COMPLETE.glb`、`VILLAGE_CALIBRATED.glb` 和 `assets/equipment_3d/Tank_model1.glb`。
- Python 模型验收还会读取 `UK_VILLAGE_BLENDER.glb`、`UK_VILLAGE_HD.glb`、`artifacts/blender_village/` 下的场景规格与环绕结果，以及 `artifacts/generalization_test/uk_houses/` 下的场景规格、多视角报告和质检数据。

仓库内置完整的 Python 单元测试与 Node.js 服务/流程端到端测试：

```sh
python -m unittest discover -s tests -p "test_*.py"
npm test
```

## 更多文档

- [构建工具与模型接入](docs/CONSTRUCTION.md)
- [完整生产流程](docs/WORKFLOW.md)
- [API 与 MCP 接入示例](docs/ORBIT_API.md)
- [运行依赖清单](docs/DEPENDENCIES.md)
- [测试与部署验证记录](docs/VALIDATION.md)
