# 本地 RUA 接口

在项目目录启动 `./run serve`。本地策略通过标准输入每行写入一个 JSON 对象并刷新，逐行读取标准输出。每次 move 返回动作完成后的新观测。等待指令期间仿真时间冻结，当前协议适合单步实验，不评估推理延迟。没有网络监听、外部 API 或任意代码执行接口。

```jsonl
{"op":"reset"}
{"op":"observe"}
{"op":"camera"}
{"op":"move","frame":"world","xyz":[0.218,0.165,0.914],"xyzw":[0,0,0,1],"width_m":0.122,"seconds":1.6}
{"op":"camera"}
{"op":"quit"}
```

- reset 清空历史和计分，站立 1 秒后返回。observe 只读。quit 退出，无返回行。
- camera 更新 tmp/head.png 和 tmp/wrist.png，返回 images 字段中的相对路径。分辨率为 640 × 360。需要历史帧时由本地策略在下一次调用前读入。桶口确认视角不供策略使用。
- move 控制左夹爪中心。frame 支持 world 或 pelvis，后者按指令开始时骨盆位姿换算。世界系 X 向前，Y 向左，Z 向上。xyz 为米，xyzw 为单位四元数，width_m 为两指内侧目标间距，范围 0.006 至 0.126 m。seconds 为 0.2 至 5 秒，按 20 ms 取整。开度从动作开始生效，位姿用前 80% 的时间插值，其余时间保持。
- 观测包含 sim_s、pelvis_xyz、pelvis_wxyz、q_rad、dq_rad_s、left_tcp_world、left_tcp_xyzw、aperture_m、left_contact 和 score。注意根姿态按 MuJoCo 的 wxyz 表示，夹爪和指令按 xyzw 表示。本体向量按左腿、右腿、腰、左臂、右臂的 URDF 顺序排列。
- score 是调试和评测反馈。研究纯视觉策略时请在策略输入中屏蔽该字段。纸团真值只在本地试验日志中输出。非法请求返回 error。超过工作区边界的动作会被拒绝，边界内仍可能出现不可达或碰撞，应对比实际末端位姿。
- Python 内部接口为 control.Lab、task.motion 和 task.observation。参考 tests/test_lab.py 中的协议测试。当前未开放行走、脚步规划、底盘转向或可执行脚本。

## 随机复位与相机标定

```jsonl
{"op":"reset","seed":105}
{"op":"camera"}
{"op":"quit"}
```

reset 的可选 seed 为 0 至 4294967295 的整数。省略或传 null 时使用原始居中位置。camera 除 images 外还返回 calibration。head 和 wrist 分别提供世界系光心 xyz、相机到世界的 3 × 3 旋转矩阵 rotation、垂直视场角 fovy_deg。局部负 Z 为光轴，正 Y 向上，图像从左上角计数。请求不返回纸团的位置。

运行 `./run client --seed 105` 即可用独立的本地策略进程验证协议。src/client.py 启动本地模拟器并通过 JSONL 交换状态和命令。act 接收请求函数，从头部图像和标定估算目标，依据双指接触检查夹取和提升。若接触缺失，结束当前尝试。可加 --inward 启用近身姿态调整。逐阶段输出的分数只作记录。并发 client 会复用同名相机文件，建议一次运行一个客户端。批量实验使用进程内图像，不共享这些文件。

## 双纸团决策接口

`./run rua` 默认使用 [Harness](protocol.md) 的双物体路径，原有 `serve` 仍服务于单纸团客户端。首次选目标时策略只返回画面 L、R 或 S，分别表示画面左侧、右侧或停止。候选中心与颜色由 RGB 连通域求得，场景真值仅用于评分。通过 `--attempts 1` 禁止二次尝试，默认最多两次。触发 --fault 时，首次 Grasp 的闭爪命令会被忽略，夹爪实际保持张开。

本地策略由 `src/rua_bench.py` 的 `make_policy` 创建。Qwen、SmolVLM 和 InternVL3 共用 `src/rua_policy.py` 的离线解码器，各自加载项目内的模型及视觉投影文件。单次决策使用 RGB 裁剪图和指令，动作字母经过语法限制和解析检查。运行时不调用外部 API。
