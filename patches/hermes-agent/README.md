# Hermes 宿主补丁

**简体中文** | [English](README_en.md)

## 按任务指定的格式返回结果

[`delegate-output-format.patch`](delegate-output-format.patch) 修复子助手输出格式与宿主默认汇报样式不一致的问题：任务明确要求 JSON 等严格格式时，只返回该格式内容；任务没有指定格式时，仍给简明工作汇报。它不修改结果解析器、权限、评分门槛或模型调用次数。

适用于包含 `tools/delegate_tool_progress.py` 和 `_COMPLETION_INSTRUCTIONS` 的 Hermes 源码版本。在 **Hermes 源码仓库根目录**执行，将下方补丁路径替换为本仓的实际位置：

```bash
git apply --check /path/to/WeftPersona/patches/hermes-agent/delegate-output-format.patch
git apply /path/to/WeftPersona/patches/hermes-agent/delegate-output-format.patch
```

应用后重启正在运行的 Hermes 进程，使后续子助手加载新提示。若宿主已有同等修复，无需重复应用；检查不通过时先核对宿主差异。

补丁已对修复前的宿主文件验证可应用，结果与通过真实 worker 回放及独立复核的版本一致。上游来源与许可见 [NOTICE](../../NOTICE)。

## 共用原子落盘底座

将 [`host/hermes_atomic.py`](../../host/hermes_atomic.py) 复制到 Hermes 源码根目录，然后在该目录应用 [`atomic-file-io.patch`](atomic-file-io.patch)：

```bash
git apply --check /path/to/WeftPersona/patches/hermes-agent/atomic-file-io.patch
git apply /path/to/WeftPersona/patches/hermes-agent/atomic-file-io.patch
```

补丁让既有 `utils` 公开接口重导出同一实现，YAML 写入等宿主调用者也共用该底座。它保留现有权限、符号链接、同步和替换行为；独立脚本可直接加载轻量模块，无须模型依赖。检查不通过时先核对宿主版本，不覆盖整份 `utils.py`；宿主已有相同底座和重导出时无需重复应用。

## 私聊原话与送达回执

[`authored-user-message.patch`](authored-user-message.patch) 为 Gateway 的 `pre_llm_call` 钩子和送达回执添加可选字段 `authored_user_message`。它记录当轮本人说的话以及可用的本人语音转写，排除引用和附件说明。既有 `user_message` 和旧插件签名继续使用原有契约。空字符串表示该条消息没有本人正文，`None` 表示没有独立原话来源。原生入站由另一个事件对象执行时，实际回执沿用该次执行的会话、轮次和原话。

补丁基于 Hermes `48a537f1f`。在 **Hermes 源码仓库根目录**把下方路径换成补丁实际位置，先检查再应用。应用后重启 Hermes。检查未通过时先核对宿主版本。

```bash
git apply --check /path/to/WeftPersona/patches/hermes-agent/authored-user-message.patch
git apply /path/to/WeftPersona/patches/hermes-agent/authored-user-message.patch
```

## 常驻写入的策略接管回执

[`memory-mutation-handled.patch`](memory-mutation-handled.patch) 让内置 `memory` 工具识别策略已接管的写入。接管成功时，工具返回 `success: true` 与 `handled: true`，并按成功记录工具指标。单笔与批量调用都使用同一契约。拒绝和审批继续优先。

补丁以 Hermes `b3119fef9` 为基线。在宿主源码仓库根目录检查并应用。

```bash
git apply --check /path/to/WeftPersona/patches/hermes-agent/memory-mutation-handled.patch
git apply /path/to/WeftPersona/patches/hermes-agent/memory-mutation-handled.patch
```

## 提示词渲染公开契约

[`prompt-rendering-contract.patch`](prompt-rendering-contract.patch) 公开宿主的中途插话标记和技能引导原文。补丁基于 Hermes `a56a7afef`。从 `b3119fef9` 起步时，先应用 [常驻写入接管补丁](memory-mutation-handled.patch)，再检查并应用本补丁。

## 持久化延后入站

[`durable-inbound-hold.patch`](durable-inbound-hold.patch) 接入插件可委托的持久收件延后。原生消息先完成身份核对和耐久登记，处理前继续保留原始载荷、附件、到达时刻和去重键。插件决定放行或保留至绝对时刻。补丁基于 Hermes `631204f05`，应用后对应宿主 `b12fcf7a6` 的源码树。可在宿主仓库根目录依次使用 `git apply --check <补丁路径>` 和 `git apply <补丁路径>`。

## 定时任务启动前门禁

[`personal-cron-pre-agent-gate.patch`](personal-cron-pre-agent-gate.patch) 把持久任务的可信绑定传给插件，通过门禁的任务才会创建代理。无代理脚本保留原有执行路径。补丁基于 Hermes `b12fcf7a6`，应用后对应宿主 `e8f05975d` 的源码树。先应用入站延后补丁，再检查并应用本补丁。

## 正在提供服务的网关时钟

[`live-profile-clock.patch`](live-profile-clock.patch) 通过宿主现有网关巡检，将真实墙钟和正在处理消息的状态传给当前 profile 注册的回调。补丁基于 Hermes `e8f05975d`，应用后对应宿主 `920b09ca0` 的源码树。

## 保留消息合并进同一次请求

[`held-ingress-batch-wire.patch`](held-ingress-batch-wire.patch) 让原生 Gateway 从同一个已认领批次组装第一轮请求，保留逐条作者、原时间、引用和附件。补丁基于 Hermes `920b09ca0`，应用后对应宿主 `7a33b5fc1` 的源码树。先检查并应用前面的网关时钟补丁。

## 同一会话的保留消息一起放行

[`held-ingress-batch-storage.patch`](held-ingress-batch-storage.patch) 从同会话的持久队列认领可放行的原生收件。一次实际执行分别结算每条原收件，重启或送达结果未明时沿用宿主恢复规则。补丁基于 Hermes `7a33b5fc1`，应用后对应宿主 `d7b72b16d` 的源码树。先检查并应用请求装配补丁，再应用本补丁。

## 主会话暂存期间的隔离测试

[`held-test-route.patch`](held-test-route.patch) 将已授权的 `T:` 送进单独的测试会话。测试沿用正式只读权限并保留测试多轮历史。正式未读仍随原队列放行，测试不产生正式送达账或记忆写入。自带即时回复的网关命令（如 `/status`）保持可用，回复只做命令确认。同一补丁从 Hermes `d7b72b16d` 复原到 `85b2db0f8` 的源码树，接在整批释闸补丁之后。

## 睡眠收件、回执与恢复

- [sleep-inbound-event-count.patch](sleep-inbound-event-count.patch) 按睡中原事件计数，结合整个角色在处理的个人工作判断能否入睡。 宿主补丁从 `85b2db0f8` 还原到 `1de84d053` 的源码树。

- [held-group-reply-anchor.patch](held-group-reply-anchor.patch) 多人未读合并回复时，平台回执与引用保留同一条原文的真实作者。 宿主补丁从 `1de84d053` 还原到 `73939791d` 的源码树。

- [held-input-pause-recovery.patch](held-input-pause-recovery.patch) 持有策略或合批结算出错时通知原等待者，保留供确认或恢复的结果。 宿主补丁从 `73939791d` 还原到 `56084df28` 的源码树。

- [recovered-ingress-sleep-policy.patch](recovered-ingress-sleep-policy.patch) 重启后重新判断待处理入站时，按真实正在运行的对话与个人工作判断睡态。 宿主补丁从 `56084df28` 还原到 `ba0806743` 的源码树。

- [held-busy-event-count.patch](held-busy-event-count.patch) 睡中图片或队列模式文本即使到达繁忙适配器，也保留独立事件和原附件。 宿主补丁从 `ba0806743` 还原到 `205c48a77` 的源码树。

- [managed-cron-execution.patch](managed-cron-execution.patch) 将已核验的定时触发和中性上下文交给当前 profile 注册的执行器。普通定时继续使用既有提示与发送路径。 从 `205c48a77` 应用到 `57646a0f2`。

- [bound-assistant-delivery.patch](bound-assistant-delivery.patch) 按已绑定的会话与处理进度检查是否发送，确认后只向父历史写入一次助手成品。 从 `57646a0f2` 应用到 `ec7b269b7`。

- [detached-agent-tools.patch](detached-agent-tools.patch) 复用现有分叉执行受限工具；分叉指令和近期参考作为独立上下文进入模型。 从 `ec7b269b7` 应用到 `63f34a8c1`。

- [profile-owned-detached-turn.patch](profile-owned-detached-turn.patch) 让当前 Gateway 所有者从已核对的父会话或独立上下文启动旁路。 从 `63f34a8c1` 应用到 `fd0a40fa1`。

- [private-wake-context-and-reading.patch](private-wake-context-and-reading.patch) 把已绑定对话的近期前情交给私下分叉，允许经核准的只读工具在自身范围内完成阅读。 从 `fd0a40fa1` 应用到 `891aabf08`。

- [background-image-generation.patch](background-image-generation.patch) 在真实绘图入口核对调用身份，沿当前供图设置生成并登记结果。 从 `891aabf08` 应用到 `745147d73`。

- [image-completion-and-delivery.patch](image-completion-and-delivery.patch) 在拥有该会话的 Gateway 派发受控附件，按原投递回执对账。 从 `745147d73` 应用到 `6f08bd53c`。

- [authored-conversation-evidence.patch](authored-conversation-evidence.patch) 从已核权的实际会话中取得当天真实发言的来源。 从 `6f08bd53c` 应用到 `648606709`。

- [cron-execution-agent-started.patch](cron-execution-agent-started.patch) 在定时执行台账记录确定性的 `agent_started` 标记，免去靠耗时猜测代理是否真正启动。 从 `648606709` 应用到 `f0c157e31`。

- [profile-wake-persona-and-memory-toggle.patch](profile-wake-persona-and-memory-toggle.patch) 向受限旁路唤醒暴露只读 profile 人格设定契约与受限记忆 provider 开关。 从 `f0c157e31` 应用到 `5c38a6226`。

- [inbound-turn-now-epoch-timestamp.patch](inbound-turn-now-epoch-timestamp.patch) 将延后释放的入站消息时间戳格式化锚定到当前实际处理时刻 `now_epoch`。 从 `5c38a6226` 应用到 `22e2d1767`。

- [detached-delivery-dedup-and-reasoning.patch](detached-delivery-dedup-and-reasoning.patch) 后台生图直发按 SHA-256 物理去重、旁路送达剥净残留 `MEDIA:` 标签、回写 `api_content` 保留 `detached_assistant_delivery` 标记并落盘旁路推理链。 从 `22e2d1767` 应用到 `480eb2be2`。

- [background-image-worker-flock.patch](background-image-worker-flock.patch) 为 `resume_background_images` 增加 POSIX 进程级文件锁，避免定时任务进程误打断主网关正在进行的后台生图。 从 `480eb2be2` 应用到 `1e48474a3`。
