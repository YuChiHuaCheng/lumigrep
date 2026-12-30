# LumiGrep

**专为中文场景、截图与摄影工作流打造的纯本地、单文件「语义 + OCR」搜图引擎。**

一句话（中文或英文）、一张参考图、或图片里的精确文字（公司名、税号、报错码、UI 文案），毫秒级检索本地文件夹里的照片、截图、发票与**相机 RAW 原片**。零 Python、零 PyTorch、24 MB 单文件二进制，既能给 Claude Code / Codex / Cursor 等 AI Agent 当省 Token 的本地搜图 CLI，也能作为常驻 Sidecar 引擎直接嵌入 [LumiCull 择光](https://github.com/YuChiHuaCheng/LumiCull) 等桌面软件。

<p>
  <a href="https://github.com/YuChiHuaCheng/lumigrep/releases/latest"><strong>下载安装包与模型</strong></a>
  ·
  <a href="#真实婚礼样片盲测效果">实测效果</a>
  ·
  <a href="#双档位模型与性能实测">双档对比</a>
  ·
  <a href="#快速上手">快速上手</a>
  ·
  <a href="#作为桌面软件-sidecar-接入">Sidecar 接入</a>
  ·
  <a href="#sponsor"><img alt="请作者喝杯咖啡" src="https://img.shields.io/badge/%E8%AF%B7%E4%BD%9C%E8%80%85%E5%96%9D%E6%9D%AF%E5%92%96%E5%95%A1-Sponsor-FFDD00?style=flat&logo=buymeacoffee&logoColor=FFDD00&labelColor=222222" align="absmiddle" /></a>
</p>

---

## 真实婚礼样片盲测效果

在 103 张未标注的真实婚礼实拍图库中，直接用中文细粒度描述检索并自动拼出编号联系表（`pro` 档实测）：

| 搜「交换戒指特写」 | 搜「中式婚礼红双喜」 |
| --- | --- |
| ![交换戒指特写检索联系表](assets/demo-wedding-ring.png) | ![中式婚礼红双喜检索联系表](assets/demo-wedding-chinese.png) |

| 搜「新郎把新娘背在背上」（4/4 全中） | 搜「漫天飞舞的白色彩带纸屑」 |
| --- | --- |
| ![新郎把新娘背在背上检索联系表](assets/demo-wedding-piggyback.png) | ![漫天飞舞的白色彩带纸屑检索联系表](assets/demo-wedding-confetti.png) |

---

## 为什么做 LumiGrep？（定位与差异）

先说实话：**LumiGrep 没有从零重新预训练视觉大模型**，底层图文表征基于成熟的开源 `Chinese-CLIP`；我们做的是把开源中文 CLIP **彻底工程化与轻量化**，补上当前开源生态里空缺的一块：

- **对比国外单文件 CLI（如 `visiongrep`）**：原版仅内置纯英文模型、无 Windows 预编译包，且模型加首次图优化缓存占约 750 MB；**LumiGrep** 原生中文+英文双语、跨平台支持 **macOS / Windows / Linux**，且通过不对称混合压缩把双档模型压到 **110.6 MB（`lite`） / 281.7 MB（`pro`）**，无额外磁盘图缓存副本。
- **对比国内现有中文搜图工具（如 MaterialSearch / ImgSearch）**：大多依赖完整 PyTorch + Python 运行时（体积动辄 1.5 GB+）且不支持相机 RAW；**LumiGrep** 是 **23 MB 静态单文件 Rust 二进制**，内嵌 ONNX Runtime 与 SQLite，解压即跑。
- **对比重型本地相册软件（如 illuTag / local-gallery）**：它们面向人工点选浏览，难以嵌入其他工作流；**LumiGrep** 同时提供 **Agent-first CLI（JSON + 编号联系表）** 与 **JSONL stdio Sidecar 协议**，可直接接入 Claude Code / Codex 与 [LumiCull 择光](https://github.com/YuChiHuaCheng/LumiCull)。

---

## 核心能力

1. **原生中文 / 英文自然语言搜图（CLIP 视觉语义）**
   直接输入中文场景、服饰、动作、道具或风格描述（如「新娘拿着团扇坐在红色床上」「黑白照片里的接吻」「穿红色长裙的伴娘」「多层白色婚礼蛋糕」），毫秒级返回排序路径与相似度。
2. **「CLIP 语义 + 本地 OCR」双路混合检索（v0.2.0 新增）**
   加上 `--ocr` 即可同步检索图片内的中英文小字（公司名称、发票抬头、18 位税号、报错码、按钮文案），并直接在终端/JSON 中返回 `[OCR: ...]` 命中摘要；纯查文字还可用 `--ocr-only`（免加载 CLIP 模型）。
   - **macOS**：内置原生 Apple Vision Framework（`zh-Hans / zh-Hant / en-US`），**0 MB 额外模型体积**，神经网络引擎加速；
   - **Windows / Linux**：自动检测 `tesseract` CLI（`chi_sim+eng`），未安装时平滑回退纯语义模式。
   - SQLite 独立缓存 `ocr_texts` 表，切换 CLIP 档位不丢失 OCR 缓存。
3. **多参考图以图搜图（最多 8 张）**
   传入 1~8 张参考图，按平均余弦相似度召回同构图、同氛围或同场景照片，自动排除参考图本身。
4. **文字 + 参考图混合检索（Robust Z-Score 融合）**
   通过中位数绝对偏差（MAD）自动对齐文搜图与图搜图的分数分布，在 JSON 中同时返回综合 `score`、`text_score` 与 `image_score`。
5. **纯 Rust 相机 RAW 内嵌预览直搜 + EXIF 自动纠偏**
   免装 ExifTool，原生从 `.cr2 / .cr3 / .nef / .nrw / .arw / .dng / .raf / .rw2 / .pef / .orf` 提取高清内嵌预览，自动按 EXIF 方向摆正竖拍照片。
6. **一键生成编号联系表（`--contact-sheet`）**
   自动拼出最多 36 张带高对比度编号角的 PNG 联系表（内置像素数字字体，零系统字体依赖），让 AI Agent 一次扫完并按编号取回路径，大幅节省多模态上下文 Token。
7. **FP16 紧凑增量索引 & 不污染原片目录**
   向量以 FP16 半精度存入 SQLite（512 维仅 1 KB/张，1 万张照片索引约 10 MB），按 `(size, mtime)` 毫秒级跳过未改动与不可读文件；支持 `--index-path` 外置数据库路径，**绝不往相机卡或原片目录写隐藏文件**。
8. **懒加载双塔 + Sidecar 常驻服务（`serve --stdio`）**
   建索引只加载视觉模型；常驻模式下新中文词检索仅 **~7 ms**，支持随时调用 `unload_text` / `unload_all` 主动释放内存。

---

## 双档位模型与性能实测

测试环境：Apple M5（16 GB 内存，纯 CPU 推理）。引擎通过 `manifest.json` 驱动，官方同时提供两个经过不对称混合压缩的离线模型包，可按需一键切换：

| 档位 | 底座与压缩策略 | 下载 / 解压体积 | 103 张婚礼冷索引 | 细粒度 9 题盲测 Top-1 | 适合场景 |
| --- | --- | ---: | ---: | ---: | --- |
| **`pro`** *(默认推荐)* | `Chinese-CLIP ViT-B/16`<br>*(视觉选择性 INT8 + 文本无损 FP16，`text_cos=1.000`)* | **240 MB** / 281.7 MB | **9.86 秒**（10.4 张/秒） | **9 / 9（100%）** | 婚礼/活动精细选片、复杂动作/道具/纸屑氛围检索 |
| **`lite`** *(极速轻量)* | `Chinese-CLIP RN50`<br>*(视觉 FP16 权重 + 文本 INT8 动态量化)* | **90 MB** / 110.6 MB | **2.23 秒**（46.1 张/秒） | **7 / 9** | 万张大目录极速扫图、普通轻薄本 |

补充实测数据（234 文件基准库，`lite` 档）：
- **发布版单文件二进制大小（macOS arm64）**：**23 MB**（静态链接 ONNX Runtime + SQLite）
- **增量复检 234 个未变更文件**：**1 ms**
- **Sidecar 常驻模式单次中文新词检索**：**7 ms**
- **无中生有负例（「一只白色的猫」）**：`pro` 档最高分骤降至 `0.3509`（与真命中 `0.45–0.50` 拉开 `+0.10` 以上断层）

---

## 快速上手

### 方式 1：Homebrew 安装（macOS / Linux）

```bash
brew install YuChiHuaCheng/tap/lumigrep
lumigrep models download --pack pro    # 下载高精版（240 MB），或 --pack lite（90 MB 极速版）
```

### 方式 2：一行命令全自动安装（macOS / Linux / Windows）

自动完成：**下载单文件二进制 → 装入系统 PATH → macOS 自动解除隔离 → 下载并校验离线模型包**，装完直接搜图：

**macOS (Apple Silicon) / Linux (x64)**：

```bash
curl -fsSL https://raw.githubusercontent.com/YuChiHuaCheng/lumigrep/main/install.sh | sh
```

**Windows (PowerShell)**：

```powershell
irm https://raw.githubusercontent.com/YuChiHuaCheng/lumigrep/main/install.ps1 | iex
```

> 可选参数（通过环境变量指定）：
> - 想装更轻更快的 `lite` 档（90 MB）：`LUMIGREP_PACK=lite curl -fsSL https://raw.githubusercontent.com/YuChiHuaCheng/lumigrep/main/install.sh | sh`
> - 国内网络配加速前缀：`LUMIGREP_MIRROR=https://gh-proxy.com curl -fsSL ... | sh`
> - 只装二进制、暂不下模型：`LUMIGREP_PACK=none curl -fsSL ... | sh`

<details>
<summary>手动下载安装包（适合内网或想自行校验的同学）</summary>

1. 从 [GitHub Releases](https://github.com/YuChiHuaCheng/lumigrep/releases/latest) 下载对应平台压缩包并解压：
   - **macOS (Apple Silicon)**: `lumigrep-macos-arm64.tar.gz`（首次运行执行 `xattr -dr com.apple.quarantine ./lumigrep`）
   - **Windows (x64)**: `lumigrep-windows-x64.zip`
   - **Linux (x64)**: `lumigrep-linux-x64.tar.gz`
2. 下载离线模型包（自动校验 SHA-256，下完即 100% 离线可用）：
   ```bash
   lumigrep models download --pack pro    # 高精版（240 MB 下载，细粒度最强）
   # 或 lumigrep models download --pack lite   # 极速版（90 MB 下载，46~60 张/秒）
   ```

</details>

### 开始搜图

```bash
# 1) 预建索引（可选，外置 --index-path 不污染原片目录）
lumigrep index --dir ./wedding-photos --index-path ~/.cache/lumigrep/wedding.db

# 2) 中文自然语言搜图 + 生成编号联系表
lumigrep "交换戒指特写" --dir ./wedding-photos --top 6 --json --contact-sheet /tmp/ring.png

# 3) 截图 / 发票「CLIP 语义 + 本地 OCR」混合检索（同时查画面与公司名/文字）
lumigrep "杭州衍境 电子发票" --dir ./screenshots --ocr --top 5

# 4) 纯 OCR 精准查税号 / 报错码 / 按钮文案（免加载 CLIP 模型）
lumigrep "91330110MAKP7TF92K" --dir ./screenshots --ocr-only --top 5

# 5) 切换轻量档搜图
lumigrep --pack lite "海边沙滩情侣" --dir ./wedding-photos --top 10

# 6) 以图搜图（支持最多 8 个 --image）
lumigrep --image ./ref.jpg --dir ./wedding-photos --top 10

# 7) 文 + 图混合检索（像这张图，但偏日落逆光）
lumigrep "日落逆光" --image ./ref.jpg --dir ./wedding-photos --top 10 --json

# 8) 与 fd / xargs 管道组合（只检索 RAW 和 JPG 并复制命中结果）
fd -0 -e jpg -e cr3 . ./wedding-photos \
  | lumigrep "新娘手捧花" --dir ./wedding-photos --files0-from - --top 12 -0 \
  | xargs -0 -I{} cp {} ./picks/
```

### 4. 接入 Claude Code / Codex / Antigravity

将仓库内置的 Agent Skill [skills/lumigrep/SKILL.md](skills/lumigrep/SKILL.md) 复制到 `~/.claude/skills/lumigrep/` 或 `~/.codex/skills/lumigrep/`，即可让编程 Agent 自动使用 `lumigrep` 配合编号联系表找图，告别逐张读图狂烧 Token。

---

## 作为桌面软件 Sidecar 接入

通过 `lumigrep serve --stdio` 启动行分隔 JSONL 常驻进程（专供 Electron / Tauri / [LumiCull 择光](https://github.com/YuChiHuaCheng/LumiCull) 集成）：

```json
{"id":1,"op":"ping"}
{"id":2,"op":"index","dir":"/path/to/photos","index_path":"/path/to/cache/proj.db"}
{"id":3,"op":"search","dir":"/path/to/photos","index_path":"/path/to/cache/proj.db","query":"交换戒指特写","top":12}
{"id":4,"op":"similar","dir":"/path/to/photos","index_path":"/path/to/cache/proj.db","images":["/path/to/ref.jpg"],"top":10}
{"id":5,"op":"unload_text"}
{"id":6,"op":"shutdown"}
```

- `index` 会实时推送 `"event": "progress"` 进度行 `{"done": N, "total": M}`；
- `unload_text` / `unload_all` 可在界面关闭搜索栏后立即释放模型内存。

---

## 已知边界（不吹牛）

- **跨平台 OCR 差异**：macOS 已内嵌原生 Apple Vision OCR（零依赖、开箱即用）；Windows / Linux 的 `--ocr` 模式需要本机已安装 `tesseract` 及中文字库（未安装时平滑回退纯 CLIP 语义搜索）。
- **单主题图库建议看排序/联系表而非低死阈值**：整场全是婚礼照片时，任意婚礼词的基准余弦都会偏高（`pro` 档约 `0.38–0.42`，真命中约 `0.45–0.50`），建议配合 `--top N` 或 `--contact-sheet` 快速挑图。
- **RAW 依赖相机内嵌预览**：与 Lightroom / 择光快速模式一致，短边 `< 256px` 或无内嵌预览的占位 RAW 会被安全跳过。

---

<details>
<summary>开发者：从源码编译与复现模型压缩</summary>

### 1. 编译 Rust 发布版

```bash
cargo test --locked
MACOSX_DEPLOYMENT_TARGET=13.4 cargo build --release --locked   # macOS
# cargo build --release --locked                               # Windows / Linux
```

### 2. 复现模型导出与压缩

```bash
cd model-tools
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision transformers onnx onnxruntime onnxscript pillow numpy sentencepiece tokenizers protobuf huggingface_hub cn-clip timm socksio
.venv/bin/python export_cn_clip.py --arch vit-b-16 --out-dir ../models/cn-clip-vit-b-16
.venv/bin/python export_cn_clip.py --arch rn50 --out-dir ../models/cn-clip-rn50
```

### 3. 端到端回归测试

```bash
./scripts/verify_e2e.sh
```

</details>

---

<a id="sponsor"></a>

## 请作者喝杯咖啡 ☕

LumiGrep 完全免费、纯本地 MIT 开源。如果它帮你省下了选片找图时间或 Agent Token，欢迎点个 **Star** 支持，也可以扫码请作者喝杯咖啡～

<p align="center">
  <img src="assets/sponsor-wechat.jpg" alt="微信赞赏码" height="220" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/sponsor-alipay.jpg" alt="支付宝收款码" height="220" />
</p>
<p align="center">
  <sub>微信赞赏（左） · 支付宝（右）</sub>
</p>
