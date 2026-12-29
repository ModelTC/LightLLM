---
name: contribute-code
description: 编写或修改 LightLLM 的 Python 代码、推理后端、Triton 算子和服务时，遵循项目的接口、命名、状态管理、测试约定，并同步读取 ai-code-review 中的规则细则与简化规则对代码进行约束。
---

# 修改 LightLLM 代码

[English](SKILL.md) | 简体中文

只对本次新增或修改的代码应用这些约定。沿用相邻模块的命名、领域术语、单位和私有前缀，保留无关代码的签名、调用方式和声明顺序。

## 通用约定

- **D-01 字段注释**　为 `Config`、`Metadata`、`Inputs`、`BuildInfo`、dataclass 等结构的每个新增或变更字段单独写中文注释。说明含义、消费者和必要的单位、边界、shape、dtype、padding 或尾部约定。改名或语义变化时同步更新。
- **D-02 调用与类型**　新函数的参数与返回值均须带准确的类型标注（尤其是主框架流程、公共接口与复用函数；无返回值标 `-> None`，避免用 `Any` 掩盖真实返回契约，多态对象优先用具体类型、`Protocol`、`TypedDict` 或泛型表达）。新调用显式写 `name=value`，避免用 `*args` 或 `**kwargs` 隐藏一组实参。保留内置函数、仅支持按位置传参的接口和 `items.append(x)` 等惯用写法。Triton 启动时张量、标量、编译期常量和 `num_warps` 等启动参数全部具名。
- **D-03 生产接口**　只接收真实推理所需的数据。测试、benchmark 和对照实现所需的参数、函数和分支留在对应测试或 benchmark 中。
- **D-04 状态归属**　将状态、阈值、配置和分块大小放在局部作用域、所属对象或显式参数中。未经用户明确要求，不新增模块级全局变量、缓存单例或常量。
- **D-05 声明顺序**　文件、类及内聚的代码块中，公开接口在前，私有实现靠后。
- **D-07 函数拆分**　简短且只用一次的步骤留在主流程。遇到稳定复用、复杂独立职责或不同算法路径时再拆分。
- **D-12 环境变量**　统一经 [envs_utils.py](../../../lightllm/utils/envs_utils.py) 读取。布尔开关复用 `enable_env_vars`，其他类型用带类型标注的专用函数。用中文说明用途、收益、默认值、合法范围与单位、异常和回退行为、生效时机及副作用。面向用户或运维的配置同步更新中英文文档。
- **D-13 初始化边界**　类初始化时不用 `max`/`min` 默默钳制参数范围，有范围约束直接用 `assert` 显式暴露，再直接赋值（明确约定的饱和截断除外）。
- **D-14 RPyC 按值边界**　RPyC 契约优先传不可变值类型（`str`/`int`/`float`/`bool`/`bytes`/`None`/`tuple`）并在边界用 `obtain(...)` 转为本地值；不在远程 `netref` 上做业务操作，也不在 `allow_pickle=False` 下传 `list`/`dict`。
- **D-15 直接属性访问**　读取 `args`、`config` 等参数对象的已知属性直接写 `args.foo`，非必要不用 `getattr(args, "foo", default)` 掩盖拼写错误或缺失字段。
- **D-16 Prefill 图注解**　新增或修改模型的 Prefill 路径必须显式接入 `@eager_on_prefill_graph`：标准注意力在预分配 `out` 后统一调用 `TransformerLayerInferTpl._run_att_backend(...)`，带动态前置逻辑或非 attention 原地算子在无返回值辅助方法上直接标注 `@eager_on_prefill_graph`，禁止裸调 `backend.forward(...)` 或手写流捕获分支。
- **D-17 核心步骤独立成行**　不要将核心前向调用、带副作用的算子/回调或关键状态变更直接内联在外层转换/高阶包装函数的参数中；先在独立一行执行并赋给具名局部变量，下一行再做后处理或转换，提升可读性与排障清晰度。
- **D-18 不可变类变量**　类似 `platform_name`、`runtime_cls` 的类变量仅用于类定义后永久不变的类级元信息或子类覆写契约，建议标注 `ClassVar[...]` 并使用不可变类型；禁止在类变量上存放运行时可变状态（统一放进实例属性 `self._xxx`），也不要把仅在单个方法内使用一次的局部常量/标志位（如驱动 bitmask）提成类变量，直接内联写死并配简短注释即可。
- **D-19 关键变量类型标注（建议）**　在主框架与复用流程中，接收函数/方法调用返回值且右侧看不出具体类型的关键变量，建议尽量写成 `a: Type = b()`，方便不依赖 IDE 跳转直接通读类型流转（非强制但尽量遵循；直白字面量/直接类构造无需冗余标注，且不得为此破坏模块分层边界）。

## 专项规则

- 同一服务内进程间的 ZMQ 通道遵循 [D-06 内部通信](references/service-internal-ipc_zh.md)。
- 修改 Triton kernel、参数或调用时检查 [D-08 至 D-11 寻址与特化](references/triton_zh.md)。
- 设计优化路径、attention backend、硬件后端、协议、多态接口、节点内 RPyC 调用、模块层级排布或接口取舍时参考 [S-01 至 S-10 设计规则](references/design_zh.md)。
- 编写或修改代码时，也须同步读取 `ai-code-review` 的 [代码实现细节规则](../ai-code-review/references/code-detail-rules_zh.md) 与 [简化规则](../ai-code-review/references/simplification-rules_zh.md)，结合其中的检查要点、示例与边界条件约束代码实现和设计（若存在仅面向 review 的放宽规则，如 `D-02` 的参数个数阈值，编写代码时以本 skill 的约定为准）。

## 验证

先跑受影响的 `unit_tests/`，按 [仓库配置](../../../.pre-commit-config.yaml) 检查改动的 Python 文件。涉及模型行为的回归按 [inference-tests](../inference-tests/SKILL_ZH.md) 选择场景。交付时说明已执行的检查和未验证的路径。
