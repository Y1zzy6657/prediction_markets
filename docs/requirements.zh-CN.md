# prediction_markets：预测市场的价格算不算好概率

> 状态：需求文档（代码你自己写）。预计 2–3 周。
> 一句话目标：用 Kalshi 和 Polymarket 已结算市场的公开数据，检验"价格 = 概率"成不成立：整体校准如何、有没有系统性偏差（热门低估、冷门高估）、跨平台同一事件的价差扣费后还剩多少。
> **只做数据研究，不下单。** 想实盘的话，先查清楚平台规定和 F-1 身份的限制。

## 为什么做
- QT 面试的核心就是概率和定价，这个项目直接讲"市场价格里的概率有多准"
- 你原来列的五个项目里，只剩它还没做
- 题材新，跟前三个项目也不重复

## 数据（12 月 11 日实测都能免费访问，不需要 API key）

**Kalshi**：`https://api.elections.kalshi.com/trade-api/v2`
- `GET /markets?status=settled`：已结算市场，带 `result`（yes/no）、`close_time`、`volume_fp`、`event_ticker` 等字段；用 `cursor` 翻页
- `GET /markets/trades?ticker=...`：逐笔成交，`yes_price_dollars` 就是 YES 的成交价
- K 线：`/series/{series}/markets/{ticker}/candlesticks`，参数看官方文档
- 有限流，实测会返回 429：必须做指数退避重试，结果缓存到本地
- **要过滤掉组合市场**：ticker 以 `KXMVE` 开头的是多腿组合（parlay），不是单一事件的二元合约

**Polymarket**：
- `https://gamma-api.polymarket.com/markets?closed=true`：已结束的市场，含 `outcomes`、`outcomePrices`、`clobTokenIds`、`endDate`、`category`
- 历史价格：CLOB 的 `prices-history` 接口（`market=<token_id>`），参数动手前看文档确认

## 目录结构（建议）
```
prediction_markets/
  pm/kalshi.py  pm/polymarket.py   # 抓数据 + 缓存 + 退避重试
  pm/panel.py                      # 统一成一张表
  pm/calibration.py                # Brier、可靠性图、分解
  pm/bias.py                       # 偏差回归
  pm/arb.py                        # 跨平台配对
  data/matched_events.csv          # 手工配对表（进 git）
  experiments/ tests/ figures/ results/
```

## 分步任务

### P1 数据面板
要求：一行对应 (市场 $i$, 距结算时间 $\tau$)，字段包括：平台、市场 id、事件 id、类别、$\tau$、该时刻 YES 价格 $p_{i,\tau}$、累计成交量、结果 $y_i \in \{0,1\}$。
- $\tau \in \{1\text{h}, 1\text{d}, 7\text{d}, 30\text{d}\}$。$p_{i,\tau}$ 取 $close\_time - \tau$ 之前最后一笔成交价；那之前没有成交就记为缺失，不要插值
- 只保留结果明确的二元市场；作废、退款的单独统计

验收：
- [ ] Kalshi 至少几千个市场（过滤后），Polymarket 至少一千个
- [ ] 一张数据概览表：各平台、各类别的市场数和成交量分布
- [ ] 测试：$p \in [0,1]$；每个市场的 $y$ 唯一；不能用结算之后的价格

### P2 校准
指标（$N$ 个市场，固定 $\tau$）：
$$ \mathrm{BS} = \frac{1}{N}\sum_i (p_i - y_i)^2,\qquad \mathrm{LL} = -\frac{1}{N}\sum_i \big[y_i\ln p_i + (1-y_i)\ln(1-p_i)\big] $$
Murphy 分解（按价格分 $K$ 个箱，$\bar p_k$、$\bar y_k$ 是箱内均值，$\bar y$ 是总均值）：
$$ \mathrm{BS} \approx \underbrace{\sum_k \tfrac{n_k}{N}(\bar p_k - \bar y_k)^2}_{\text{可靠性 REL}} - \underbrace{\sum_k \tfrac{n_k}{N}(\bar y_k - \bar y)^2}_{\text{分辨力 RES}} + \underbrace{\bar y(1-\bar y)}_{\text{不确定性 UNC}} $$

验收：
- [ ] 可靠性图：$\bar y_k$ 对 $\bar p_k$，误差棒用 **按事件聚类的 bootstrap**（同一事件下的多个市场高度相关，不能当成独立样本）
- [ ] BS、LL、REL、RES 按平台 × 类别 × $\tau$ 列表
- [ ] 结论：哪里校准好、哪里差；$\tau$ 越小是不是越准

### P3 系统性偏差
模型（校准回归）：
$$ \Pr(y_i = 1) = \sigma\big(a + b\,\mathrm{logit}(p_i)\big) $$
完美校准是 $a=0,\ b=1$。$b>1$ 说明价格不够极端（低估了确定性），$b<1$ 说明价格过于极端。热门低估、冷门高估（favourite–longshot bias）的表现是低价合约的实际胜率低于价格。

按箱算买 YES 的平均收益：$\overline{y - p}$。要扣掉手续费：Kalshi 的费率公式目前形如 $\lceil 0.07\cdot C\cdot P(1-P)\rceil$（单位美分，以官网为准）；Polymarket 按其当前规则算。

验收：
- [ ] $a$、$b$ 的估计和聚类标准误，按平台、类别、成交量高低分组
- [ ] 图：每个价格箱的平均收益（扣费前、扣费后），带置信区间
- [ ] 一段结论：偏差存不存在，扣费后还剩不剩

### P4 跨平台价差
要求：
- 手工配对 30–50 个两边都有的同一事件（美联储议息、CPI、选举、体育等），写进 `matched_events.csv`，**并写明两边结算规则有没有差异**
- 价差时间序列 $g_t = p^{K}_t - p^{P}_t$
- 套利条件：在 A 买 YES、在 B 买 NO，成本 $p^A + (1-p^B) + \text{fees} < 1$ 才有无风险利润（前提是结算规则完全一致）

验收：
- [ ] $|g_t|$ 的分布；扣费后满足套利条件的时间占比、平均持续多久
- [ ] 讨论：为什么价差没被套掉（资金跨平台的成本、结算规则风险、额度限制、资金占用到结算日）

### P5（可选）再校准模型
- 用时间较早的一半数据拟合 P3 的回归（可加入类别、$\tau$、成交量等特征），在较晚的一半上测试
- Brier 技能分 $\mathrm{BSS} = 1 - \mathrm{BS}_{model}/\mathrm{BS}_{market}$；检验修正后的概率能不能超过市场价格本身

验收：
- [ ] 样本外 BSS 和置信区间；不显著就如实写

### P6 收尾
- [ ] README.md（英文）+ README.zh-CN.md，前三行写清楚结论
- [ ] 原始抓取数据不进 git，只提交配对表和汇总结果；写明数据来源和抓取日期
- [ ] 推到 GitHub，主页 README 加一行

## 常见的坑
- 幸存者偏差：只抓"热门"市场会偏向高成交量；抓数据时要按时间段全量翻页
- 一个事件下有多个互斥市场（比如多个区间）：它们的概率加起来应该约等于 1，这本身也可以检验
- 成交稀少的市场，"最后成交价"可能已经过时很久；要记录这个价格离 $\tau$ 时刻有多远，太远的剔除
- 限流：先把原始 JSON 存到本地，后面所有分析都从缓存读
