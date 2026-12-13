# Progress：湾区 Startup 开源贡献

研究报告：[bay_area_startup_github_research.md](bay_area_startup_github_research.md)

## 当前状态
- [x] 2026-12-12 完成三家公司的初步研究
- [ ] 还没有发出任何评论、issue 或 PR

## 研究要求：先确认公司有没有开源项目

研究任何一家公司，第一步先确认它是否有自己的开源项目，再决定要不要投入。需要记录：GitHub 组织地址、仓库是否为公司自研（不是 fork）、最近是否更新、是否接受外部 PR。

| 公司 | 有开源项目吗 | 依据（2026-12-12） | 待确认 |
|---|---|---|---|
| Liquid AI | 有 | [Liquid4All](https://github.com/Liquid4All)：cookbook、liquid-finetune、antidoom 等，12 月仍在更新 | 首次贡献者的 PR 多久能合并 |
| LMCache / Tensormesh | 有，主体是 LMCache | [LMCache](https://github.com/LMCache/LMCache) 非常活跃。[Tensormesh-Production](https://github.com/Tensormesh-Production) 另有 tensormesh-cli、kv-cache-trace-analysis 等小仓库（均 0 star） | 该账号是否确为公司官方；这些仓库是否接受外部贡献 |
| Normal Computing | 有，但不在给定链接下 | [normal-computing](https://github.com/normal-computing) 只有 `.github`；代码在 [normal-computing-oss](https://github.com/normal-computing-oss)（posteriors、thermox 等） | 公司还投入多少人维护 |

## 研究要求：记录融资和人数

每家公司都要记录累计融资、最近一轮、人数。融资多、资金宽裕作为加分项（★★★ ≥2 亿美元，★★ 5000 万–2 亿，★ <5000 万）。

| 公司 | 累计融资 | 人数（第三方估计） | 资金加分 | 综合优先级 |
|---|---|---|---|---|
| Liquid AI | 约 2.9–3.0 亿美元 | 约 90–150 | ★★★ | 1 |
| LMCache / Tensormesh | 2850 万美元 | 约 25 | ★ | 2 |
| Normal Computing | 超过 8500 万美元 | 约 45–103 | ★★ | 3 |

来源见研究报告第 0 节（查询日期 2026-12-12）。

## 4 周计划

### 第 1 周（12/14–12/20）：Liquid 首个贡献
- [ ] 复现 cookbook#141（跑 notebook，做全量评估）
- [ ] 在 #141 下评论，问是否接受 PR
- [ ] 本地或容器里装 LMCache，确认 CPU 模式能否运行

### 第 2 周（12/21–12/27）
- [ ] 提交 #141 的 PR
- [ ] 审计另外 2 个 cookbook notebook 的评估方法，有问题就提 issue
- [ ] 加入 LMCache Slack，读 CONTRIBUTING 和 #3372

### 第 3 周（12/28–1/3）
- [ ] 在 LMCache review 1 个 benchmark 类 PR
- [ ] 跑 `lmcache bench`，记录异常行为

### 第 4 周（1/4–1/10）
- [ ] 提 1 个自己发现的 LMCache issue 或 PR
- [ ] 复盘：回复率和合并情况，决定下个月重点
- [ ] 有合并的 PR 后，投 Liquid SF 相关岗位；考虑联系 Tensormesh

Normal Computing 暂缓，等前两家有结果再看 posteriors。

## 贡献记录

| 日期 | 仓库 | 链接 | 类型（评论/issue/PR/review） | 状态 | 对方回应 | 下一步 |
|---|---|---|---|---|---|---|
| | | | | | | |

## 联系与投递记录

| 日期 | 公司 | 对象或岗位 | 方式 | 结果 |
|---|---|---|---|---|
| | | | | |

## 学到的东西
- 
