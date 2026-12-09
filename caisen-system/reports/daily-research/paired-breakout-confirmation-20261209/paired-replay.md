# 配对突破确认回放

固定输入、截止日及撮合成本/止损规则一致；目标启用规则属于被比较的策略差异。
仅用于研究，不代表参数已获准进入生产。

## 数据与完成性

- 冻结行情：`f12ad7f9c4f91ba42e00d421287c541696a09656f7d019663b05b744c8353488`
- 冻结 Universe：`6831ad66cc3349175a855697bc24cb5b101cfd032378cd81bbc0d6494515aac7`
- 截止日：`2026-12-07`
- 每套账户数：1000（要求 1000 个账户均完成）

## 组合结果

| 口径 | 成交 | 胜率 | 净收益 | PF | 最大回撤 | 同日冲突 | 总耗时（秒） |
|---|---:|---:|---:|---:|---:|---:|---:|
| production_v8 | 16622 | 0.3770 | 40023739.8353 | 1.4147 | 0.0374 | 282 | 863.1122 |
| frozen_confirmation | 17182 | 0.3761 | 40243906.3476 | 1.4009 | 0.0451 | 262 | 548.3876 |
| frozen_confirmation_flag | 12885 | 0.3669 | 35102863.8185 | 1.4738 | 0.0342 | 240 | 562.9841 |

## 按形态的确认事件

V8 原始账户未保存待确认尝试历史；该口径的确认数由已发出的确认信号计数，尝试、取消、失效和到期记为未记录。

| 口径 | 形态 | 发出信号 | 启动尝试 | 确认 | 取消 | 结构失效 | 到期 | 平均等待 K 线 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| production_v8 | bull_flag | 5969 | — | 5969 | — | — | — | — |
| production_v8 | pure_neckline_bottom | 9239 | — | 9239 | — | — | — | — |
| production_v8 | support_spring | 6644 | — | 6644 | — | — | — | — |
| production_v8 | triangle_bottom | 734 | — | 734 | — | — | — | — |
| production_v8 | triangle_top | 548 | — | 548 | — | — | — | — |
| frozen_confirmation | bull_flag | 6849 | 6982 | 6981 | 0 | 3637 | 0 | 1.6531 |
| frozen_confirmation | pure_neckline_bottom | 11141 | 14205 | 9347 | 4858 | 5845 | 0 | 1.7693 |
| frozen_confirmation | support_spring | 6688 | 9109 | 6688 | 2410 | 5310 | 0 | 1.6337 |
| frozen_confirmation | triangle_bottom | 735 | 597 | 597 | 0 | 8504 | 0 | 1.2211 |
| frozen_confirmation | triangle_top | 299 | 299 | 299 | 0 | 0 | 0 | 0.0000 |
| frozen_confirmation_flag | bull_flag | 1655 | 1689 | 1689 | 0 | 850 | 0 | 1.6832 |
| frozen_confirmation_flag | pure_neckline_bottom | 11141 | 14205 | 9347 | 4858 | 5845 | 0 | 1.7693 |
| frozen_confirmation_flag | support_spring | 6688 | 9109 | 6688 | 2410 | 5310 | 0 | 1.6337 |
| frozen_confirmation_flag | triangle_bottom | 735 | 597 | 597 | 0 | 8504 | 0 | 1.2211 |
| frozen_confirmation_flag | triangle_top | 299 | 299 | 299 | 0 | 0 | 0 | 0.0000 |

## 同日冲突

保留冲突的每个形态快照与被选主形态 ID；完整 JSON 中含各项明细。

## 因果检查

确认日期和形态事件日期必须不晚于各自信号日期。

- production_v8：0 个未来事件/确认日期
- frozen_confirmation：0 个未来事件/确认日期
- frozen_confirmation_flag：0 个未来事件/确认日期

## 可复查性

报告生成器逐文件校验快照 SHA256，逐账户核对数据 mtime/size 修订、截止日、Universe 和完成状态。
每套口径的引擎、规则、撮合身份、运行时间和账户统计保存在相邻 JSON。
