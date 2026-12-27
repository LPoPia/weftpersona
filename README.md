<div align="center">

# WeftPersona

**给长期虚拟人物做的记忆、作息与心境框架**  
摆脱「越聊越像客服」和「错题本越加越僵硬」，让角色在几个月相处里真的记得事、有自己的作息，也有随时间流动的心情。

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](plugins/sanae_mem)
[![Host: Hermes Agent](https://img.shields.io/badge/Host-Hermes%20Agent-6E56CF.svg)](NOTICE)

🌐 **简体中文** | [**English**](README_en.md)

[**她的一天怎么过**](#daily-life) · [**核心设计**](#design) · [**快速上手**](#getting-started) · [**研究结论**](#findings) · [**文档导航**](#documentation)

</div>

---

> [!NOTE]
> **名字由来**：`Weft` 是织布时的「纬线」。静态设定只是底层的经线，活生生的人物是在长期相处里，由一件件经历、一点点余温和真实作息一梭梭织出来的。代码里保留 `sanae_mem` / `sanae_*` 前缀是为了纪念首个长期运行实例并兼容旧接口；角色名、称呼、关系和代词都可以直接改配置换成你自己的角色。

> [!WARNING]
> - **长期运行提醒**：这套遗忘、审核和夜间整理能省掉绝大部分维护精力，但还做不到完全无人值守。建议偶尔备份并抽看一次 `MEMORY.md`、`USER.md` 和待办清单。
> - **已知局限（商用模型与提示词边界）**：本框架工作在推理期上下文与外部记忆层，不修改模型权重。商用闭源模型自带的顺从/解释反射与自回归复读惯性，无法单靠提示词彻底根除；同时，人格、主体性、行为层、常驻记忆与动态状态会拼入同一上下文共同生效，存在多层提示词耦合与注意力稀释的固有代价——继续堆叠规则往往边际收益递减，甚至把表达拉向审慎与复盘腔。

---

<a name="daily-life"></a>

## 一、她的一天怎么过

```mermaid
flowchart LR
    A["你发来消息"] --> B{"她现在睡着了吗？"}
    B -->|"整夜睡着了"| C["消息安静存着<br/>醒来或连发叫醒后按序看"]
    B -->|"醒着 / 白天小憩"| D["带上眼下近况与心里话<br/>主脑自然回复"]
    D --> E["确认消息真送达"]
    E --> F["后台慢慢消化<br/>记经历 · 写心里话 · 算精力 · 核真记忆"]
    F -.->|"延续到下一轮与独处时光"| D
```

1. **早上醒来**：昨晚睡得足不足一次算清，偶尔还会带着昨晚留到今早的一句淡淡余韵；她睡着期间你发来的未读消息，醒来后会按原来的顺序一起看。
2. **白天和你聊天**：
   - 你连发几句短话会自动合在一起，熟表情包她一眼就能认出来。
   - 说话前，她只带眼下用得上的近况和心里话，聊完就撤走，不会塞进历史记录越攒越厚；聊着聊着，偶尔会冷不丁想起很久前的旧事，或者顺嘴问起几天前没下文的约定。
   - 只有确认消息真的发到你手里，后台才开始慢慢消化：记下刚才的事、续写她的心里话、微调对你的印象、记一笔精力消耗。听到新鲜没展开的话题会自动留个好奇心小尾巴；想记进长期档案的重要事实会先放进缓冲筐，核对过你的原话再正式落档，防止一时气话或脑补把记忆写脏。
   - 聊久了或做完重活会慢慢觉得乏，实在困了白天会眯一小会儿或补个觉——只要你发消息，随时一喊就醒。找她画图也会转去后台慢慢画，不卡住眼前的聊天。
3. **白天不聊天时的独处**：空闲时她会按自己的节奏出来逛逛——顺着好奇心去查资料、翻笔记、刷公开视频或随手画张画。真觉得有意思的会留着下次顺嘴提一句，没啥好说的就安静收尾；在外头群聊或公域受了点气，心情余味会带回私聊，但绝不会迁怒你。
4. **深夜入睡与记忆新陈代谢**：夜里不会到点机械断电，道完晚安安静一会儿（或深夜一直没动静）才自然入睡；睡着后消息先存着不打扰她，除非你连续发几条把她喊醒（聊完停下来还能接着睡回笼觉）。睡稳以后，她会安静回想今天发生了什么、定好明天想在什么时候出来逛逛；后台同时默默做一轮新陈代谢——琐事慢慢淡成大概印象，跨天反复聊起的变深刻，45 天没提的旧档案退居抽屉，久无进展的一次性待办自动归档。

---

<a name="design"></a>

## 二、为什么要这样设计

自动摄入由后台模型结合语境判断信息性质和长期价值，不再用 Python 语义词表决定入库。事件保留主体、陈述性质、确定程度和原话依据；事实后来发生变化与旧认知被纠正分别记录，当前事实可指向后继版本。外部材料按权限范围和真实阅读/观看回执记录各次经历，正文材料可复用，私人关系与感受仍按原权限隔离。

- **性格放最后，近况用完即撤**：大模型对最后看到的话印象最深。我们把工具、长期档案和行为原则放在前面，把她的性格和灵魂压在最后；至于「眼下的近况」和「此刻的心里话」，只在开口前悄悄贴在当前消息后面，说完就撤，既省缓存又不污染历史。
- **缓冲筐核真，记忆会淡忘但不乱删**：前台想记事实不硬拦，先放进缓冲筐并带上最近半小时你的原话，等后台核对过再正式落档。所有记忆按自然规律代谢，压缩或退场前都会先留归档，绝不静默丢数据：

| 记忆类型 | 怎么变化 | 会不会悄悄丢掉 |
|---|---|---|
| **日常琐事** | 鲜活原话 → 大概印象 → 深层休眠或冷归档 | 不会（压缩前先留冷归档） |
| **重要 / 跨天重提的事** | 隔天再聊会越记越牢，夜间晋升长期记忆 | 不会（平时休眠，追问仍能想起） |
| **长期档案（`MEMORY.md` / `USER.md`）** | 45 天没提自动退回长期事件库（核心身份受保护） | 不会（退回事件库并留归档） |
| **待办 / 视频 / 梗库** | 办完、取消或 20 天无进展自动归档；视频和梗库不衰减 | 不会（销账前均先归档） |

- **作息独立算账，白天绝不锁死失联**：把精力和心情拆开，夜里按 `00:00–08:00` 左右的自然生物钟睡和醒；白天就算聊到很累，也只分「歇着 / 短盹 / 3 小时大补觉」，而且**白天睡着一喊就醒**。犯困只影响体感和作息，不会让她「一累就失忆」。
- **独处和公域也不拆空她本人**：以前为了防泄密，把逛视频或半夜回想的提示词砍得只剩一句话，结果像换了个人。现在所有后台活动共享统一角色底座：私下放空（`private_owner`）与睡后回想（`no_outbound`）保留完整性格、常驻档案（`MEMORY.md` / `USER.md`）与心境视野；公开浏览（`public_clean`）保留角色人格、魂层、行为层与只读公共记忆检索，不加载 `USER.md`、`MEMORY.md` 与私聊心境/动态视野，精准隔离私聊原文尾巴与个人隐私。

---

<a name="getting-started"></a>

## 三、快速上手（最低只需多配一个快模型）

### 1. 原版宿主能跑多少
本插件基于 [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) 的 `MemoryProvider` 构建：
- **原版 Hermes**：记忆库、遗忘曲线、检索、梗图工具与外部来源统一契约可直接运行（视频详情工具由外部来源插件按统一契约提供）。
- **扩展宿主契约**：送达后再结算、睡中暂存未读与连发叫醒、后台旁路与异步画图、群聊控场需要接入宿主扩展（原版上会自动降级跳过，接入细节见 [宿主扩展说明](docs/host-extensions.md)）。

### 2. 模型配置（最低 2 个模型就能跑通全部功能）

| 槽位 | 配置键 | 是否必配 | 干什么用 | 没配时会怎样 |
|---|---|---|---|---|
| **主脑** | `model` | **必配** | 主对话、睡后回想 | — |
| **快模型 Flash** | `auxiliary.sanae_daily_flash` | **必配（须关思考）** | 写心里话、日常短抽取、承诺跟踪（需在 1–3 秒内快速出结果，避免下一轮干等） | 不回退主脑，避免把高频小活打进主脑 |
| **深审慢槽** | `auxiliary.sanae_extract` | 可选 | 缓冲筐核真、夜间蒸馏、冷退场 | **默认自动回退主脑兜底**（想省主脑额度可显式关掉） |
| **轻量决策槽** | `plugins.sanae_mem.decision` | 可选增强 | 开口前跨界联想、心境判档、暂存分流 | 自动回退 Flash 判档 ＋ 灵光一闪 |

外部来源使用与平台无关的绑定接口：通用材料进入 `source_materials`，视频永久保存在独立的 `video_watches`；两库不复制或互相引用，经历按 `(store_kind, target_id)` 关联所属记录。后台归档不等于实际阅读；只有可信回执确认后才记录阅读经历。第三方来源插件可沿相同契约提交、确认阅读、查询记录并按需取详情。见[插件接口](plugins/sanae_mem/README.md)。

### 3. 安装与最小配置
1. 把 [`plugins/sanae_mem`](plugins/sanae_mem) 放到 `$HERMES_HOME/plugins/sanae_mem`（新库会自动建好 Schema `v16`；已有 `v8–v15` 库在首次可写打开时迁移）；
2. 把 [`prompts/SOUL.md`](prompts/SOUL.md) 和 [`prompts/BEHAVIOR.md`](prompts/BEHAVIOR.md) 放到 `$HERMES_HOME/`；
3. 在 `$HERMES_HOME/config.yaml` 写入最小配置（完整参数与群聊配置见 [插件手册](plugins/sanae_mem/README.md)）：

```yaml
memory:
  provider: sanae_mem
  memory_enabled: false
  user_profile_enabled: false

plugins:
  enabled: [sanae_mem]
  sanae_mem:
    shadow: false
    read_gate: explicit
    semantic_backend: sqlite
    persona_name: "早苗"        # 改成你的角色名
    partner_name: ""            # 可选：后台提示里对你的称呼
    partner_role: "对话伙伴"
    partner_pronoun: "他"
    memory_identity:
      platform: "qqbot"
      user_id_env: "MAINTAINER_USER_ID"

auxiliary:
  # 唯一必配的辅助槽：选响应快、且关闭思考（reasoning_effort: none）的模型
  sanae_daily_flash:
    provider: deepseek
    model: deepseek-flash
    base_url: https://api.deepseek.com/v1
    api_mode: chat_completions
    reasoning_effort: none
  # sanae_extract 和 decision 都可不配；省略时 sanae_extract 会自动用主脑兜底
```

旧配置 `semantic_backend: chroma` 仍可用，检索统一走 SQLite。原有 `chroma_site_packages` 路径继续用于加载本地编码依赖。模型和依赖的安装位置见[插件手册](plugins/sanae_mem/README.md)。

---

<a name="findings"></a>

## 四、跨模型踩坑总结

在 DeepSeek、Kimi、GPT、Gemini 四类底座上跑完六轮消融实验后，最反直觉的三条经验（详细数据和原始抓拍见 [实测样本集](docs/benchmark-samples.md) 和 [研究方向](docs/research-directions-and-laws.md)）：

1. **行为层绝不写具体情绪词和禁令词表**：哪怕只留一个「难受」，模型也会把它当填空题高频复读（实测 90%–100%）；常驻记忆里极少见的身份免责词和咨询套话也要清净，否则一遇冲突就会原句背诵。
2. **用单路判断代替并列规则**：把「错就认、没错就反驳」并列写在一起，模型很容易拼出「前半句道歉、后半句辩解」的客服对账体；改成顺序单路评估后直接清零。
3. **日常聊天别盲目拉高思考档位**：拉到 `high` 档容易过度思考、飙英文分析甚至触发急诊盘问；日常保持 `low` 档快思考、并把工单流程指令从聊天入口拿掉，说话最自然。

---

<a name="documentation"></a>

## 五、文档与源码导航

- **[系统架构与核心机制详解](docs/architecture.md)** — 想深入了解暂存缓冲、生物钟、三路旁路与数据库表结构看这篇
- **[如何用大模型模拟一个活人](docs/how-to-simulate-a-living-person.md)** — 不贴代码，专门讲长期虚拟人物的设计经验
- **[实测样本集](docs/benchmark-samples.md)** · **[研究方向与五条工程定律](docs/research-directions-and-laws.md)** · **[宿主扩展说明](docs/host-extensions.md)** · **[插件配置手册](plugins/sanae_mem/README.md)**
- **[`prompts/SOUL.md`](prompts/SOUL.md)** · **[`prompts/BEHAVIOR.md`](prompts/BEHAVIOR.md)** · **[角色示例](prompts/examples/persona_sanae.example.md)** · **[宿主补丁](patches/hermes-agent/README.md)**

---

## 六、许可证与致谢

- 采用 [MIT License](LICENSE) 开源；宿主接口基于 [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)（MIT License），详见 [NOTICE](NOTICE)。
- 参考实例角色「东风谷早苗」源自上海爱丽丝幻乐团（ZUN）《东方Project》系列，遵循东方Project二次创作规约。
