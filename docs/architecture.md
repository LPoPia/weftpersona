# WeftPersona 系统架构与核心机制详解

> 🌐 **Language**: **简体中文** | [**English**](en/architecture.md)

如果你已经在首页看过「她的一天怎么过」，想进一步了解**记忆暂存、生物钟睡眠、三路旁路**具体是怎么配合运转的，这篇用尽量直白的话把骨架拆开讲清楚；底层的心理学依据看 [`how-to-simulate-a-living-person.md`](how-to-simulate-a-living-person.md)。

---

## 一、一轮对话怎么跑通（3 个阶段）

### 1. 收到消息先看作息，再合并短句
消息进来先查生物钟账本：
- 如果她白天只是打个盹或大补觉，你发一条消息就能直接把她喊醒。
- 如果她夜里真睡着了，消息先存进硬盘暂存队列，不吵醒主脑。等她天亮自然醒，或者你在短时间内连发几条达到叫醒门槛，再把未读消息按原顺序一次递给她看。
- 清醒私聊时，你连发几句短话会自动合在一起；以前发过的熟表情包按图片指纹直接认出来，省掉看图模型的开销。

### 2. 开口前只带当下用得上的信息
为了让缓存复用率高、又让角色保持本色，上下文分三层拼装：
- **最前面放稳定的内容**：工具说明、长期档案（`MEMORY.md` / `USER.md`）和行为原则（`BEHAVIOR.md`），尽量不每轮变动。
- **最末尾压住性格和灵魂**：把 `SOUL.md` 和角色设定放在最后，紧贴接下来的对话。
- **当轮临时贴上「眼下近况 + 此刻心里话」**：开口前先按需做一次轻量联想，再把最新印象、刚做过的事、在途画图进度和此刻心情临时贴在发给模型的请求末尾。聊完就撤走，绝不写进聊天记录，避免历史越滚越脏。

### 3. 确认真发出去后，后台才慢慢消化
消息发到一半断了、发送失败，或者刚写完草稿对方又发来新话被作废——这些没送到对方手里的内容**一条都不会写进记忆**。

只有平台回报「已真实送达」，后台才会按顺序做五件事：
1. 记下这轮经历（纯私事严格仅限本人可见；只有包含公共话题时，才另提炼一句不含隐私的话题投影 `shared_view`）；
2. 更新维护者的当日动态与好奇心小尾巴；
3. 刷新常驻记忆里被聊到的条目时间；
4. 记录、兑现或取消待办承诺；
5. 结合本轮对话更新她的六轴心境、续写 2～4 句第一人称心里话、微调人物印象，并记一笔精力消耗。

---

## 二、三大核心机制怎么工作

### 1. 记忆暂存缓冲筐（为什么不前台硬拦）
以前聊天中途她想往长期档案（`USER.md` / `MEMORY.md`）记一笔，在前台直接拦截会打断气氛，直接放行又容易把气话、脑补或自我检讨写进去。

现在的做法是**先收进缓冲筐，后台慢慢核真**：
- 前台写入统一落进 `memory_staging` 表，系统自动把最近 **30 分钟内（最多 10 轮）** 你说过的原话一起打包存进去；就算中途重启，也能从对话库里把原话找回来。
- 后台先由轻量决策槽分流，再交离线深审模型对照你的逐字原话核对。有据的事实才带版本保护写进档案、长期记忆或梗库（支持纯文字私梗）；气话、瞎猜和自我立规矩直接拦掉，不改任何文件。

### 2. 生物钟、白天三档休息与四类醒来体感
以前困不困混在心理心情里，隔几小时就会复位。现在单独维护一张生理账本（`sleep_rhythm_state`），和心情彻底分开：
- **夜间作息与醒来清账**：基准按北京时间 `00:00–08:00 ± 45 分钟`。入睡时按睡前状态算出今晚需要睡多久（7～10 小时）并存进数据库；天亮醒来按实际睡了多久一笔算清精力、清零欠觉。
- **耗能方式**：平时聊天扣点很轻，画图、看完整视频、独立查资料这类重活按完整事件和时间块算账并有每日封顶。精力归零后进入疲惫状态，继续硬撑会更快攒出睡眠债。
- **白天三档休息（绝不白天锁死 8 小时）**：
  - **安静歇着**：只是精力掉得慢一点，不倒涨精力也不消欠觉。
  - **短盹（30～60 分钟）**：白天真累了或她自己提去眯一会儿才触发，一天最多 2 次，回一点精力，傍晚不触发。
  - **3 小时大补觉**：实在扛不住且离晚上还早时触发，一天最多 1 次，只回半管精力，帮她撑过下午又不会睡成昼夜颠倒。
  - 短盹和大补觉都**一喊就醒**，也不会误触发夜里的睡后整理。
- **入睡缓冲与四类醒来白描**：夜里到点不会硬关机，要道完晚安安静满 15 分钟（期间又聊起来就自动取消）或夜间窗口安静满 60 分钟才睡；半夜被连发消息吵醒后，停聊满 18 分钟还能顺势睡回笼觉。醒来严格区分**整夜自然醒 / 短盹喊醒 / 大补觉中途叫醒（第 1～2 轮渐退、第 3 轮起清醒）/ 半夜连发吵醒（第 1～2 轮渐退、第 3 轮起清醒）**四种客观描述，不替她写起床气，也不会因为犯困就截断她的联想和记忆。

### 3. 三路后台旁路、统一底座与异步画图
以前为了防止把私聊内容带到公开场合，把她独自刷视频或半夜回想的提示词删得只剩一句话，结果像换了个人。

现在所有后台活动统一走同一个底座组装函数（`build_sanae_wake_base`），按场景精准切分加载范围与权限：私下活动（`private_owner`）与睡后回想（`no_outbound`）保留完整性格、魂层、行为层、常驻档案（`MEMORY.md` / `USER.md`）与心境视野；公开浏览（`public_clean`）保留角色人格、魂层、行为层与只读公共记忆检索，不加载 `USER.md`、`MEMORY.md` 与私聊心境/动态视野：
- **私下活动（放空、主动问候、睡前晚安、画图回调）**：带着近期私聊前情运行；如果刚写好一句想发的话，发现你正好发来新消息，她会轻看一眼决定顺嘴接上还是安静收场，不会生硬打断你。
- **公开浏览（刷视频）**：隔离「私聊原文尾巴」、个人档案（`USER.md` / `MEMORY.md`）与外发私聊能力，允许她只读翻查公共记忆库与梗库并使用受限公开配图工具（`image_generate` / `image_gen`）；看完视频的感受自然回流日常。
- **睡后回想（完全不外发）**：只在整夜睡稳满 15 分钟（或凌晨 3:30 熬夜兜底）触发，白天打盹绝不触发。物理禁止外发和写库，只允许她按需翻查几步自己的旧记忆；把今晚的想法拆成「客观经历线索（送去缓冲筐核真，不把查出的旧事重复当今天新事）」和「可选的一句睡后余韵（温和带到明早醒来）」，再分别安排好明天的放空、逛视频和睡前时间（三项排程各自独立，一项失败不影响另两项）。
- **后台异步画图**：聊天里或放空时画图会立刻转去后台慢慢画，不卡住当前对话，画图期间也不会突然入睡；进度只在视野里占一行，画完可靠回调送达（自主放空每天最多画 5 张防止跑飞）。

---

## 三、数据与源码速查表

### 数据存放位置（相对于 `$HERMES_HOME`）

| 位置 | 存什么 |
|---|---|
| `sanae-mem/sanae.db` | SQLite 数据库（Schema `v16`），保存事件、通用来源材料及其他认知状态。通用材料位于 `source_materials`；永久视频专库位于 `video_watches`。两库不复制内容、不互相引用；`source_experiences` 仅用 `(store_kind, target_id)` 指向所属记录。新库直建 `v16`，`v8–v15` 旧库首次可写打开时迁移；旧库首次只读时在当前连接中提供兼容视图，不改数据库文件。 |
| `sanae-mem/models/bge-base-zh-v1.5/` | 本地编码模型（默认优先 `models/bge-base-zh-v1.5/`，兼容回退 `models/bge-small-zh-v1.5/`；更换编码模型后可用 `storage/reencode_events.py` 离线重编码）。按权限筛选后，直接对 SQLite 中的 `events.vec` 批量计算相似度。跨人共享事件仅对授权的 `shared_view` 重新编码。 |
| `memories/MEMORY.md`、`memories/USER.md` | 常驻长期档案；经缓冲筐核真更新，满 45 天未触达自动归档并下沉回长期事件库。 |
| `BEHAVIOR.md`、`SOUL.md` | 行为原则与主体内核，分别放在系统提示前段与最末尾。 |
| `memory-archive/` | 删前冷归档目录（事件压缩、常驻退居、承诺销账均先落盘归档，失败则不删）。 |

### 核心模块入口（`plugins/sanae_mem/`）

| 模块 | 入口文件 | 负责什么 |
|---|---|---|
| 主入口与结算 | [`__init__.py`](../plugins/sanae_mem/__init__.py)、[`runtime/private_delivery_settler.py`](../plugins/sanae_mem/runtime/private_delivery_settler.py) | 插件注册与当轮装配，按真实送达回执结算各领域状态 |
| 记忆暂存与核真 | [`runtime/staging_window.py`](../plugins/sanae_mem/runtime/staging_window.py)、[`governance/staging_review.py`](../plugins/sanae_mem/governance/staging_review.py) | 30 分钟/10 轮原话窗、冷重启回溯、五路分流与逐字核真 |
| 生物钟与睡眠门禁 | [`infra/sleep_rhythm.py`](../plugins/sanae_mem/infra/sleep_rhythm.py)、[`runtime/sleep_policy.py`](../plugins/sanae_mem/runtime/sleep_policy.py) | 精力与睡眠债账本、白天三档休息、睡中暂存与连发叫醒 |
| 后台旁路与夜记 | [`runtime/internal_wake.py`](../plugins/sanae_mem/runtime/internal_wake.py)、[`runtime/sleep_policy.py`](../plugins/sanae_mem/runtime/sleep_policy.py) | 统一底座、私下放空复看、公域隔离、睡后反刍与次日排程 |
| 心境、印象与联想 | [`cognitive/turn.py`](../plugins/sanae_mem/cognitive/turn.py)、[`cognitive/impression.py`](../plugins/sanae_mem/cognitive/impression.py)、[`cognitive/state/bridge_recall.py`](../plugins/sanae_mem/cognitive/state/bridge_recall.py) | 当轮收集心境和记忆视野，送达后结算六轴与心里话，保留四类醒来体感、慢印象和联想 |
| 遗忘、承诺、视频与梗 | [`storage/event_store.py`](../plugins/sanae_mem/storage/event_store.py)、[`domains/commitments.py`](../plugins/sanae_mem/domains/commitments.py)、[`domains/video_memory.py`](../plugins/sanae_mem/domains/video_memory.py)、[`domains/memes.py`](../plugins/sanae_mem/domains/memes.py) | 遗忘曲线与三阶坍缩、承诺 20 天自动归档、视频与梗库 |
| 公共底座 | [`infra/auxiliary.py`](../plugins/sanae_mem/infra/auxiliary.py)、[`infra/atomic_io.py`](../plugins/sanae_mem/infra/atomic_io.py)、[`infra/clock.py`](../plugins/sanae_mem/infra/clock.py)、[`infra/status_store.py`](../plugins/sanae_mem/infra/status_store.py) | 三槽位模型路由与兜底、原子写入、04:00 睡眠日、组件健康状态 |

### 4. 外部来源的通用接入

任意已安装并绑定的来源插件都使用同一组接口：`ingest_source_material(payload, *, create_memory_event=False, importance=None)` 提交来源记录，`record_source_read(payload, *, receipt, turn_id, channel, shared_object_id='', public_excerpt='', verification=None)` 在真实阅读和可信回执确认后记录经历，`lookup_source_material(platform, source_object_id, *, store_kind='material', segment_id=None)` 按来源定位查复用，`get_source_detail(store_kind, target_id)` 按需读取详情。后台归档不等于阅读；未确认的材料不能写成已读经历。插件绑定提供来源身份和权限，平台适配器提交可信公开回执与实际证据，核心不按平台名分支。公开原始材料的核验证据须包含同一 `raw_locator` 和实际出现在材料正文中的连续原文；加工摘要不能充当原文核验。

通用材料留在 `source_materials`，永久视频留在独立 `video_watches`；两库不复制内容、不互相引用。`source_experiences` 以 `(store_kind, target_id)` 指向唯一所属记录，同数值 ID 在两库中也互不相认。视频内容不会复制进通用库。详见 [`sanae_mem 插件接口`](../plugins/sanae_mem/README.md#5-external-source-contract)。
