# 湾区 Startup GitHub 研究：LMCache / Liquid AI / Normal Computing

数据日期：2026-12-12。来源为 GitHub 公开 API、仓库与官网页面。issue 和 PR 状态变化很快，动手前再看一次。

## 0. 结论

| 优先级 | 目标 | 和我的匹配度 | 湾区 | 判断 |
|---|---|---|---|---|
| 1 | **Liquid AI** | 高 | 主要在 SF 和 Boston | 主攻。LoRA/SFT、评估、多模态都对得上，竞争比 LMCache 小 |
| 2 | **LMCache（公司是 Tensormesh）** | 中 | SF（第三方资料，未核实） | 练 LLM infra。活跃度高、合并快，但好 issue 抢得很凶 |
| 3 | **Normal Computing** | 低 | Mountain View 有办公室，主要办公室在 NYC 和 London | 只做少量尝试。公司方向已转到 AI 推理硬件 |

### 融资与人数（加分项）

评分规则：融资多、资金宽裕加分。★★★ 为累计 2 亿美元以上，★★ 为 5000 万到 2 亿，★ 为 5000 万以下。

| 公司 | 累计融资 | 最近一轮 | 人数（估计） | 资金加分 |
|---|---|---|---|---|
| Liquid AI | 约 2.9–3.0 亿美元 | 2024-12 A 轮 2.5 亿，AMD Ventures 领投；常见估值口径约 23.5 亿（也有来源写 20 亿） | 约 90–150 | ★★★ |
| Normal Computing | 超过 8500 万美元（公司口径） | 2026-03 的 5000 万战略轮，Samsung Catalyst 领投 | 约 45–103，来源差异大 | ★★ |
| Tensormesh（LMCache） | 2850 万美元 | 2026-12 Samsung Catalyst 投资；2026-05 融资 2000 万 | 约 25（截至 2026-07） | ★ |

**加分后的排序不变**：Liquid AI 匹配度和资金都最好。Normal 资金强于 Tensormesh，但方向和我的背景差得远，仍排第三。

注意：融资多不等于招 junior。Liquid 最近一次公开融资已是两年前；Tensormesh 钱少但最近刚进账、团队小，个人贡献更容易被看到（这是我的判断）。

来源：[Liquid 融资](https://aibusinessweekly.net/p/liquid-ai-250-million-series-a-foundation-models)、[Liquid 轮次汇总](https://www.premieralts.com/companies/liquid-ai/funding-rounds)、[Normal 公告](https://www.vcaonline.com/news/2026032512/normal-computing-raises-50m-led-by-samsung-catalyst-to-accelerate-silicon-design-and-solve-ai-hardware-energy-crisis/)、[Normal 人数](https://profiles.crustdata.com/company/normal-computing)、[Tensormesh 2000 万公告](https://www.tensormesh.ai/blog-posts/tensormesh-raises-20m-launches-inference-platform)、[Tensormesh 2850 万](https://wisevoter.com/world/us/2026/12/10/tensormesh-platform-v1-1-kv-cache-management)、[Tensormesh 人数](https://tracxn.com/d/companies/tensormesh/__kKdIIHwJI2VD9IlQlpWH1SeWoYXQf0TsOAKFeXJX9VA)。人数来自第三方数据库，只能当量级参考。

**我的切入点：评估和测量的正确性**（指标算错、样本太小、benchmark 不可复现、结果误导）。
依据：实验设计与 bootstrap 项目、类别不平衡下的指标选择（AUPRC）、防数据泄露的划分、LoRA/SFT/GRPO 实践。这类问题很多不需要读懂整个系统，却能直接和 maintainer 讨论。

**短板（如实看待）**：没有 vLLM、CUDA、Rust、分布式系统经验。LMCache 的核心和 Normal 的硬件方向短期内切不进去。

---

## 1. Liquid AI（https://github.com/Liquid4All）

### 在做什么
- MIT CSAIL 分拆出来的公司，做端侧和高效率的基础模型（LFM 系列），覆盖文本、视觉、音频和 decision model（d1）。
- 靠企业合作赚钱。官网列出的合作方有 Shopify、Mercedes-Benz、G42、Capgemini、Qualcomm 等。

### 做得怎么样
- 官网自述：65 个 LFM、7510 万次下载。
- [cookbook](https://github.com/Liquid4All/cookbook) ★2819，[liquid-audio](https://github.com/Liquid4All/liquid-audio) ★615，[antidoom](https://github.com/Liquid4All/antidoom) ★419，[liquid-finetune](https://github.com/Liquid4All/liquid-finetune) ★256。
- 2026-09-12 以来新建的 PR 查到 222 条。抽看最近 100 条：已合并的有团队成员 10 条、collaborator 20 条、以往贡献过的外部人 24 条；另有 28 条首次贡献者的 PR 仍开着。**预期首个 PR 会等比较久。**（首次贡献者一旦被合并，身份标签会变，所以不能据此算首次合并率。）
- pipette 系列仓库靠定期从内部同步（"sync with internal"），外部改动能否进去不确定。

### 瓶颈（我从 issue 推断）
- **示例和 notebook 的评估不够严谨**：[cookbook#141](https://github.com/Liquid4All/cookbook/issues/141)、[cookbook#119](https://github.com/Liquid4All/cookbook/issues/119)。
- **长生成的重复循环**：[antidoom#2](https://github.com/Liquid4All/antidoom/issues/2)。
- **端侧 SDK 稳定性**：iOS 的 leap-sdk 有一批 2026-08-07 的崩溃和输出异常 issue，没有回复。
- **tool calling 可靠性**：[docs#130](https://github.com/Liquid4All/docs/issues/130)、[docs#73](https://github.com/Liquid4All/docs/issues/73)。
- **issue 响应慢**：很多外部 issue 是 0 评论。

### 适合我的任务

| 任务 | 现状 | 我能做什么 |
|---|---|---|
| [cookbook#141](https://github.com/Liquid4All/cookbook/issues/141) SFT notebook 用 100 条测试样本，把提升从 +1 夸大到 +5 | 查不到关联 PR | 先问原作者和 maintainer 是否需要 PR；改为全量评估，加置信区间和配对检验。**首选** |
| [toktoktok#1](https://github.com/Liquid4All/toktoktok/issues/1) 转换脚本校验失败仍写出文件并返回 0 | 查不到关联 PR | 小型 Python 修复加测试。仓库 2026-08 后没更新，可能没人审 |
| [cookbook#119](https://github.com/Liquid4All/cookbook/issues/119) 单标签指标错误 | 已有 [PR#140](https://github.com/Liquid4All/cookbook/pull/140) | 不要重复提，可以复现后帮忙 review |
| 审计其他 cookbook notebook 的评估方法 | 需要自己找 | 照 #141 的思路查测试集大小、泄露、指标定义，发现问题提 issue。**最能体现我的长处** |
| liquid-finetune 跑 LoRA SFT，记录踩坑 | 需要自己找 | 我做过 Qwen LoRA，上手成本低。注意 LFM3 支持正在改（PR#57–59、#62） |
| [AudioFC](https://github.com/Liquid4All/audio-fc) 语音函数调用评估 | 0 个开放 issue | 跑一遍，检查评分逻辑 |

### 相关岗位
[careers 页](https://www.liquid.ai/careers)列出 SF 的 Evaluations、Post Training (Applied)、Pre-Training Data 等岗位。页面说很多岗位不要求 PhD，团队有余力带人时会招少量实习和初级工程师。**列表里没有明确的 new grad 岗**，单个岗位的要求我没有逐一查看。

---

## 2. LMCache / Tensormesh（https://github.com/LMCache/LMCache）

### 在做什么
- LLM 推理的 **KV cache 管理层**：把算过的 KV cache 存到 CPU 内存、SSD、Redis、S3 等，下次直接复用，从而降低首 token 延迟、提高吞吐。适合长上下文、agent、多轮对话和 RAG。
- 支持 vLLM、SGLang 等；2025-10 加入 PyTorch Foundation。
- 商业化公司是 [Tensormesh](https://www.tensormesh.ai)：卖企业版推理缓存平台，官网称融资 2850 万美元（AMD Ventures、CoreWeave、NVentures 等）。2025-10 种子轮为 450 万美元。

### 做得怎么样
- ★12,625，fork 2,281；开放 issue 312、开放 PR 777。
- 2026-11-12 到 12-12 合并了 342 个 PR，非常活跃。最近 100 个里有 52 个来自非 collaborator 的贡献者。
- 有正式的新人路径：[good first issues](https://github.com/LMCache/LMCache/issues/3372)、[good second issues](https://github.com/LMCache/LMCache/issues/5751)，还有 Slack。
- Tensormesh 官网称首 token 延迟降低 10 倍（厂商自述，未独立验证）。

### 瓶颈
- **评审跟不上**：777 个开放 PR。
- **正确性 bug 多**：最近的 issue 集中在 MP（多进程）模式，如读锁超时、静默丢数据、输出损坏（[#6778](https://github.com/LMCache/LMCache/issues/6778)、[#7340](https://github.com/LMCache/LMCache/issues/7340)）。
- **新架构还在重构**：gRPC 传输层、client 拆包、Rust raw-block。
- **benchmark 和 CI 不够可信**：结果不稳定（[#5402](https://github.com/LMCache/LMCache/issues/5402)）、无效测量不报错（[#6794](https://github.com/LMCache/LMCache/issues/6794)）、超时被记成 cache miss（[#6743](https://github.com/LMCache/LMCache/issues/6743)）。
- 2026 Q3 路线图见 [#4025](https://github.com/LMCache/LMCache/issues/4025)。

### 适合我的任务

**看起来简单的 issue 基本都有人了**：

| Issue | 现状 |
|---|---|
| [#7049](https://github.com/LMCache/LMCache/issues/7049) QA 数据预处理抽样错误 | 已有 [PR#7058](https://github.com/LMCache/LMCache/pull/7058) |
| [#7121](https://github.com/LMCache/LMCache/issues/7121) 配额溢出返回 500 | 已有 [PR#7122](https://github.com/LMCache/LMCache/pull/7122) |
| [#5402](https://github.com/LMCache/LMCache/issues/5402) benchmark 不可复现 | 3 个开放 PR |
| #6743、#6741、#6794、#6802、#6218 | 已有人认领或已有 PR |

所以要走**自己找问题**的路线：
1. **跑 benchmark 工具并挑错**（`benchmarks/`、`lmcache bench`、`lmcache tool cache-simulator`）。#6741 和 #6743 的复现步骤用的是 CPU 模式，不需要 GPU。我的机器是 macOS，能否直接跑需要先验证，跑不了就用 Linux 容器或云主机。
2. **review 别人的 benchmark 类 PR**：例如比较 #5402 的三个 PR 是否真的控制了随机性。777 个 PR 在排队，认真的 review 很稀缺。
3. **[#6718](https://github.com/LMCache/LMCache/issues/6718) 用 AI 选择 CI 测试**：和我的 LLM agent 经历相关，可以参与讨论评估方法（漏选率怎么测）。maintainer 明确说还不能开始实现。
4. 从 #5751 里挑当天新增、无人认领的项。

### 相关岗位
LMCache 团队发过招聘帖，联系邮箱 hiring@tensormesh.ai（帖子无日期）。没有找到当前的官方招聘页。

---

## 3. Normal Computing（https://github.com/normal-computing）

### 在做什么
- 给的链接下**只剩一个 `.github` 仓库**。开源项目在 [normal-computing-oss](https://github.com/normal-computing-oss)。
- 公司现在主打 AI 推理硬件（Kelvin 服务器和机架，compute-in-memory，"thermodynamic computing"），官网称推理吞吐每瓦 11 倍，处于 early access。
- 官网称融资超过 8500 万美元，战略轮由 Samsung Catalyst 领投。

### 开源做得怎么样

| 仓库 | 内容 | 状态 |
|---|---|---|
| [posteriors](https://github.com/normal-computing-oss/posteriors) ★391 | PyTorch 不确定性量化 | 2026-11 仍有合并。**最值得看** |
| [thermox](https://github.com/normal-computing-oss/thermox) ★70 | JAX 精确 OU 过程 | 2026-10 有更新 |
| [fuji-web](https://github.com/normal-computing-oss/fuji-web) ★598 | 浏览器 AI agent | 主要是依赖升级，基本停滞 |
| [DRAMBench](https://github.com/normal-computing-oss/DRAMBench) ★2 | agent 把 DRAM 规范形式化的 benchmark | 很新，和硬件业务相关 |

### 瓶颈
- 开源不是业务重心，部分仓库停滞或归档。
- posteriors 有数值正确性问题（[#160](https://github.com/normal-computing-oss/posteriors/issues/160)、[#162](https://github.com/normal-computing-oss/posteriors/issues/162)、[#164](https://github.com/normal-computing-oss/posteriors/issues/164)），同期已有人提交对应 PR。

### 适合我的任务
- posteriors 做一个**不确定性校准教程**（例如不平衡分类上的 Laplace 或 VI），对应开放的 [#85 More tutorials](https://github.com/normal-computing-oss/posteriors/issues/85)。需要先学贝叶斯深度学习，投入大。
- 招聘入口是 https://careers.normalcomputing.com （未查看；`.github` 里的 Ashby 链接已 404）。

---

## 4. 怎么通过 GitHub 和 startup 建立有效沟通

1. **先复现，再说话。** 评论里给版本、命令、输出、结论。
2. **先问再写。** 问 maintainer 想要哪种修法，避免撞车。
3. **一次只认领一个**，做不完就主动释放。
4. **review 也是贡献。** 在排队的仓库里更容易被记住。
5. **用 AI 可以，但每一行自己能解释、自己跑过。** 批量生成的 PR 很容易被忽略。
6. **合并 2–3 个 PR 之后再联系招聘**，邮件里附链接。

评论模板（英文）：

> Hi, I reproduced this on `<commit>` (`<OS / Python>`). Steps and output below.
> My reading is that the cause is `<...>`. I'd suggest `<approach>`, plus a test that fails before the change.
> Is anyone already working on this, and would you like a PR along these lines?

cookbook#141 的评论草稿（发之前要自己复现）：

> I'd like to help turn this into a PR: evaluate on the full Banking77 test set and report a 95% interval next to the accuracy, so readers can see the noise level. @maintainers, would you take that change? And to the original reporter: if you're already working on it, I'm happy to review instead.

实际发送时把 `@maintainers` 换成具体的维护者账号。

---

## 5. 没查到或未核实
- 三家的人数都没有官方数字。
- Tensormesh 总部在 SF 来自[第三方资料](https://www.employbl.com/companies/tensormesh)。
- 各公司对签证和 new grad 的具体政策。
- 只看了最近或最热的一部分 issue，不是全量。
- 没有在本地运行任何项目。
