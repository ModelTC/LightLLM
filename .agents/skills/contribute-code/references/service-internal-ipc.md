# D-06 Intra-node ZMQ

English | [简体中文](service-internal-ipc_zh.md)

Apply this rule to communication between processes of the same service in `lightllm/server/**/*.py`. The caller supplies the address and the channel sends and receives objects.

- Before reporting `init ok` to the launcher, propagate bind failures to the startup code.
- If sending, receiving, or deserializing fails at runtime, log the address and exception, then call `os._exit(1)` immediately. Never retry, sleep, drop the message, or keep running after logging the failure.
- Propagate `CancelledError` on task cancellation so the process can shut down normally.
