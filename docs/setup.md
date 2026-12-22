# 安装、迁移与本地打包

## 选择安装范围

以 Ubuntu 22.04、x86-64、系统 Python 3.10 为参考。宿主机需要 Python、pip、EGL、OpenGL、GLFW 及标准 C++ 运行库。窗口需要图形显示和 Noto CJK 字体。本地模型首次构建还要 CMake、C++ 编译器、curl 和 tar。以下为 Ubuntu 依赖示例，系统包由使用者管理。

```bash
sudo apt-get install python3 python3-pip libegl1 libgl1 libglfw3 fonts-noto-cjk build-essential cmake curl ca-certificates
./scripts/setup.sh base
./run stand
./run check
./start.sh rgb --seed 403
```

- `base` 安装 Python 包和 SONIC，不需要模型解码器。G1 网格在源码包内。启动模型前另运行 `./scripts/setup.sh qwen`，也可选 `internvl`、`smolvlm` 或 `all`。完整评测与模型可用性测试使用 all。首次安装请预留模型、构建和 Python 包空间，建议至少 8 GB 空闲磁盘。
- 脚本使用项目内 `.runtime/bin/python3`。新安装默认链接系统 `/usr/bin/python3`，也可预先放置兼容的 Python 3.10–3.12。已实测 3.10。第三方包装在 `.deps`，以 `-BS` 启动。不要跨 Python 次版本或架构复制二进制包。已有环境会被保留。缺包时将旧 `.deps` 改名后重新安装。
- 联网安装使用 [直接依赖](../requirements.txt)。本轮完整版本见 [锁定清单](../requirements.lock)。脚本下载固定修订的模型和 llama.cpp 源码，校验摘要后安装。模型推理显式离线，ONNX Runtime 遥测关闭。脚本不读取令牌。资源详情见 [NOTICE](../NOTICE.md)。
- 无头服务器使用 `./run check` 和 `./run rua --policy rules --instruction '抓红色纸团' --seed 403`。若 EGL 初始化失败，检查宿主 EGL 驱动。仅有 SSH 终端时不要运行实时窗口。F12 或项目里的 `tmp/STOP` 会禁止动作，解除停手后需要手动移走标记并按 R 复位。

## 离线迁移

将源码包解压到一个新目录。把文件来源目录设为包含 `assets/` 的旧项目根目录，可直接从磁盘导入并校验。基础环境可使用预先下载的兼容 wheel 目录。若已存在兼容的 `.deps`，安装脚本跳过 pip。

```bash
ASSET_SOURCE=../offline-source WHEELHOUSE=../wheels ./scripts/setup.sh base
./run python scripts/assets.py all --from-dir ../offline-source
./run python scripts/assets.py all --check
```

离线使用模型时，另将可信的同平台 `llama-mtmd-cli` 放在 `.runtime/bin/` 并保留其许可证。或将 b8192 的官方源码压缩包放到 `tmp/build/llama-b8192.tar.gz` 后运行 `./scripts/build-decoder.sh`。安装器遇到摘要不符的旧资产会退出，避免覆盖本地文件。只做报告复算时无需下载模型或编译解码器。

## 重跑和清理

```bash
./run python -m unittest discover -s tests -p test_lab.py -v
./run python scripts/report.py --input reports --out tmp/recheck
./run python scripts/package.py
(cd dist && sha256sum -c G1-RUA-Bench.zip.sha256)
```

发布脚本按白名单生成 zip，保留脚本执行位，检查 G1 摘要和 Markdown 相对链接。发布目录只需要源码包与校验文件。工作目录中的 `tmp/` 含可续跑的原始结果，清理前先备份。删除 `tmp/build/` 不影响已安装的解码器。分发前确认 [许可状态](../NOTICE.md)。默认没有联网发布步骤。

## 源码包边界

解压后以 `G1-RUA-Bench/` 为项目根目录。该目录中应直接看到 README、run、start.sh、src、tests、scripts、assets、docs、reports 以及隐藏的 .gitignore 和 .gitattributes。项目运行无需任何同级实验目录。源码包与校验文件可以单独分发，权重和运行依赖按上文安装。保留隐藏文件和脚本执行权限。
