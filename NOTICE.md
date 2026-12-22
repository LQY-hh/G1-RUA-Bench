# 来源与分发说明

本项目自编代码、文档与实验报告采用 [MIT License](LICENSE)（Copyright © 2026 LQY-hh）。下列第三方组件各自遵循上游条款，不属于本项目 MIT 许可的适用范围。项目与各上游团队没有官方隶属关系。

| 组件 | 来源及处理 |
| --- | --- |
| G1 29-DoF URDF 与 36 个 STL | 来自 [Unitree ROS](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description)，保留 [BSD 3-Clause 声明](assets/g1/LICENSE)。网格的 80 字节非几何文件头归零。文件版本由 [SHA-256 清单](assets/SHA256SUMS) 确定。夹爪、场景与额外渲染在运行时构建。 |
| GEAR-SONIC | [NVIDIA 发布版](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f)，见 [上游条款](assets/sonic/LICENSE)。仅安装根目录编码器、解码器和观测配置。控制参数参考 [G1 部署实现](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref)。 |
| Qwen3-VL 2B | [原模型](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 与 [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF/tree/8dcb98e52a1d1d02dce9249e5ab15bae8121c666)，[许可](assets/qwen/LICENSE)。 |
| InternVL3 1B | [原模型](https://huggingface.co/OpenGVLab/InternVL3-1B-Instruct) 与 [GGUF](https://huggingface.co/ggml-org/InternVL3-1B-Instruct-GGUF/tree/c622c04f3b46dc8ef733ca64ffb25a800c4041cc)，[MIT](assets/internvl/LICENSE-MIT) 与 [Apache](assets/internvl/LICENSE-APACHE)。 |
| SmolVLM 500M | [原模型](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) 与 [GGUF](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/tree/72e986006ef53e37cdd3f6d4241c90b0f01df376)，[许可](assets/smolvlm/LICENSE)。 |
| 运行依赖 | [MuJoCo](https://github.com/google-deepmind/mujoco)、[ONNX Runtime](https://github.com/microsoft/onnxruntime)、[llama.cpp b8192](https://github.com/ggml-org/llama.cpp/tree/b8192)、[Noto CJK](https://github.com/notofonts/noto-cjk) 及 [Python 包](requirements.lock) 单独安装。 |

压缩包不携带 ONNX、GGUF、字体、解释器或推理二进制。安装脚本只下载所选组件。模型使用前请查阅各自的说明及许可。实验为独立的本地仿真，未参加官方评测，未控制硬件。
