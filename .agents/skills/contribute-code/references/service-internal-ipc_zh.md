# D-06 节点内 ZMQ

[English](service-internal-ipc.md) | 简体中文

适用于 `lightllm/server/**/*.py` 中同一服务的内部进程通信。调用方提供地址，通道负责收发对象。

- 启动时尚未向 launcher 回报 `init ok`，绑定失败继续抛给启动流程处理。
- 运行时发送、接收或反序列化失败，记录包含地址和异常的日志，随即 `os._exit(1)`。不重试、休眠、丢弃消息或只打日志继续运行。
- 任务取消时继续抛出 `CancelledError`，让进程正常退出。
