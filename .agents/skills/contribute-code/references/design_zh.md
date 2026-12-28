# 实现方案取舍

[English](design.md) | 简体中文

在行为、边界和性能契约相同的前提下，优先让调用者直接看懂路径选择。为隔离独立实现可以保留少量重复。

| 场景 | 判定与处理 |
| --- | --- |
| S-01 算子特化 | 不同 shape 或对齐条件需要不同算法时，在统一入口分派到独立的通用和加速 kernel。仅调整 `BLOCK`、`num_warps`、`num_stages` 或分支很小时可共用实现。 |
| S-02 内部协议 | 同一部署、代码和模型的节点沿用启动校验和能力字段，避免逐跳传递 tokenizer 哈希或协议版本。公开协议、持久化格式和真实多版本混部需保留兼容机制，过渡方案说明移除条件。 |
| S-03 可达性 | 沿调度、预处理和所有调用入口确认不可达后，省去热路径上的额外分支、mask 或 kernel。必要时在 CPU 构造输入处验证契约，避免 GPU 张量断言引入同步或破坏 CUDA Graph。保留真实边界保护。 |
| S-04 增量接入 | 新场景尽量并列接入，不顺手改动现有阈值、条件和路径。确需调整时说明行为差异并验证新旧分支。 |
| S-05 Attention backend | [具体后端](../../../../lightllm/common/attention/backend/backends/) 分为 `<impl>_prefill.py` 与 `<impl>_decode.py`，分别直接继承 `PrefillAttentionBackend` 和 `DecodeAttentionBackend`。`__init__.py` 放配置和输入结构。各自维护 metadata、构造、可用性检查和 forward。共享逻辑用无状态函数，回退直接调用 kernel，避免中间基类、mixin 或继承其他具体后端。 |
| S-06 多态边界 | 基类和通用包装器只调用统一接口，专属状态及行为留给子类。工厂和注册表可选择具体类型，执行路径不按子类类型分支或读取其私有字段。 |
| S-07 节点内 RPyC | 同节点 RPyC 与 D-06 ZMQ 一样属于信任域：复用启动建立的长连接并配置较长 `sync_request_timeout`（如 150s），不套 `asyncio.wait_for`；出错捕获 `BaseException` 记日志后直接 `os._exit(1)`，不做重连重试或吞异常降级。 |
| S-08 自顶向下排布 | 多层模块与 `D-05` 协同按架构层级自顶向下组织：顶层门面/主控对象在前，核心子组件/抽象基类居中，底层协议/类型别名与私有辅助靠后（配合 `from __future__ import annotations`）；直接继承的父类仍须先于子类定义。 |
