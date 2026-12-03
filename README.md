# 脱敏识别虚构样本集与召回 / 误报评测

AI 辅助工具 · 模型网关与 AI 复核队列的评测子工程：为 PII 脱敏识别能力提供可复现的虚构样本集与召回 / 误报评测。

本仓库提供两件事：

1. **一份可复现的虚构样本集生成器**（`tools/gen_pii_samples.py`）：按号段与校验位规则随机生成 500 条虚构文本，固定随机种子，两次生成字节级一致。
2. **一套可复现的识别评测**（`tools/eval_pii.py`）：输出各实体类型的召回率、精确率与负例误报率，并在 CI 里把「低于门槛」变成任务失败。

仓库里**不含任何真实个人信息、企业信息或具体号码字面量**；样本全部由脚本在运行时按规则合成，产物写在被忽略的 `.work/` 目录。

---

## 1. 目录结构

| 路径 | 说明 |
| --- | --- |
| `tools/gen_pii_samples.py` | 虚构样本集生成器（固定随机种子，可复现） |
| `tools/eval_pii.py` | 评测脚本：召回率 / 精确率 / 负例误报率 + 门槛判定 |
| `tools/pii_detector.py` | 规则基线识别器（接口桩；评测对象） |
| `config/thresholds.txt` | 门槛配置（改这里即可调门槛） |
| `tests/test_pii_pipeline.py` | 端到端回归测试 |
| `docs/checks/eval-report.md` | 评测报告（由脚本生成） |
| `docs/checks/ac-states.log` | 机读验收证据（5 列） |
| `docs/checks/` | 其余证据：复现日志、反向对照日志等 |
| `.github/workflows/pii-sample-eval.yml` | CI 配置片段 |

## 2. 依赖与运行环境

| 项 | 值 |
| --- | --- |
| Python | 3.11+（本机实测 3.11.9） |
| 运行脚本依赖 | 仅标准库（无第三方依赖、无网络调用） |
| 测试依赖 | `pytest>=8.0,<9.0`（见 `requirements-dev.txt`） |
| 数据库 / 缓存 | 本单无依赖，不需要连接任何中间件 |
| 外部账号 | 不需要 |

安装：

```bash
python -m pip install -r requirements-dev.txt
```

（只跑生成与评测脚本时不需要安装任何包。）

## 3. 运行与测试命令

```bash
# ① 生成虚构样本集（运行产物，落在被忽略的 .work/ 目录）
python tools/gen_pii_samples.py --out-dir .work/samples --seed 20261203

# ② 评测（低于门槛时退出码为 1）
python tools/eval_pii.py \
  --samples .work/samples/samples.jsonl \
  --labels .work/samples/labels.jsonl \
  --thresholds config/thresholds.txt \
  --report docs/checks/eval-report.md \
  --details-json .work/eval-details.json

# ③ 单元测试
python -m pytest -q
```

预期输出（脚本实测，数字随样本集变化）：

```
phone: recall=100.00% precision=100.00% negative_fpr=0.00% (tp=100 fp=0 fn=0)
id_card: recall=100.00% precision=100.00% negative_fpr=0.00% (tp=100 fp=0 fn=0)
email: recall=100.00% precision=100.00% negative_fpr=0.00% (tp=75 fp=0 fn=0)
passport: recall=100.00% precision=100.00% negative_fpr=0.00% (tp=75 fp=0 fn=0)
...
RESULT: PASS
```

退出码：`eval_pii.py` 全部达标返回 `0`，任一门槛不达标返回 `1`；`gen_pii_samples.py` 正常返回 `0`。

## 4. 样本生成规则

固定默认种子 `20261203`，默认 `500` 条（`--seed` / `--count` 可改）。样本按计划配比后打散顺序：

| 类别 | 条数 | 规则 |
| --- | --- | --- |
| 手机号正例 | 100 | 号段取自国内移动号段表（`SEGMENTS`，前 3 位闭区间），后 8 位随机；写法覆盖裸号、`+86` 前缀、空格分组、短横线分组四种 |
| 身份证正例 | 100 | 行政区划码 = 省码 + 随机市/区县码（结构合法、取值虚构）；出生日期取 1950–2005 年随机合法日；顺序码随机；第 18 位按 GB 11643 加权算出校验码，其中约 20% 样本刻意取末位 `X` |
| 护照号正例 | 75 | 形态为「字母 + 8 位数字」或「两位字母 + 7 位数字」；正例文本一律带关键词（护照号码 / 护照号 / passport number / passport no.） |
| 邮箱正例 | 75 | 本地部分取自固定合成词表；域名一半为 ASCII 保留示例域名、一半为中文域名（中文顶级域） |
| 易混负例 | 150 | 九类：订单号、发票号、金额、日期时间、校验位错误的 18 位数字、无关键词的护照形态串、对公结算卡号、内部长流水号、统一社会信用代码 |

产出两个文件：

- `.work/samples/samples.jsonl` —— 每行 `{"id","text"}`
- `.work/samples/labels.jsonl` —— 每行 `{"id","label","entity_type","entities"}`，`entities` 给出标注区间（`type/start/end/text`）

**两次生成一致性**：同一 seed 下 `samples.jsonl` 与 `labels.jsonl` 的 SHA-256 完全相同（`docs/checks/ac-states.log` 的 `AC1` 行与 `docs/checks/ac1-reproduce.log`）。

## 5. 评测口径

- **匹配粒度**为「实体区间」：预测区间的 `type/start/end` 与标注区间完全相同才算命中（TP）；其余预测记为误报（FP）。
- **召回率** = TP / 该类型标注实体数；**精确率** = TP / 该类型预测实体数。
- **负例误报率** = 负例中至少误报 1 个该类型实体的样本数 / 负例总数。
- 身份证召回率只统计**校验位有效**的正例；校验位错误的 18 位串按负例计。
- 护照号必须带关键词才判为实体；无关键词的同形态串按负例计。
- 评测报告只含聚合统计值，不含任何具体号码或邮箱字面量。

门槛（`config/thresholds.txt`，来自本单 scope）：

| 门槛 | 值 |
| --- | --- |
| 手机号召回率 | ≥ 99% |
| 邮箱召回率 | ≥ 99% |
| 身份证召回率（校验位有效） | 100% |
| 负例误报率（逐类型） | ≤ 1% |

## 6. CI

CI 配置见 `.github/workflows/pii-sample-eval.yml`（GitHub Actions）。流水线依次执行：安装依赖 → 生成样本集 → 校验同种子两次生成 SHA-256 一致 → 运行评测（**低于门槛时该步骤退出码非 0，任务失败**）→ 运行单元测试 → 上传报告产物。

CI 与本地共用同一套脚本与同一份 `config/thresholds.txt`，门槛口径不会漂移。

### 反向对照：证明门禁真的会红

仓库内置 `weakened` profile（`tools/pii_detector.py` 里刻意调弱的规则集：手机号只认纯 11 位、邮箱只认纯 ASCII 域名、身份证不校验校验位）。用它跑评测，门槛项必然变红：

```bash
python tools/eval_pii.py --profile weakened --report .work/eval-weakened.md
# 退出码 1，报告里出现 FAIL
```

实测结果与原始输出见 `docs/checks/reverse-control-weakened.log`。另有 `docs/checks/reverse-control-threshold.log`：把门槛改成不可能达到的取值后评测同样失败。两份记录共同证明「门槛会红」而不是「脚本没崩」。

## 7. 对接点说明（接口桩）

`tools/pii_detector.py` 是**规则基线的接口桩**，代表模型网关 / AI 复核队列在本单中的可评测替身：

- 输入：一段文本。
- 输出：若干带类型的实体区间 `Span(type, start, end, text)`。
- 真实环境接入时，只需把该模块替换为 AI 复核队列的识别实现（或在其之上再包一层），评测脚本、门槛口径、CI 配置都不需要改。
- 掩码 / 脱敏输出由下游 AI 复核队列处理，本单只负责「识别质量」的可度量。

## 8. 数据与合规

- 样本集**全部为脚本按规则合成**，不取自任何真实数据源，不对应任何真实自然人。
- 仓库不提交生成产物（`.work/` 已进 `.gitignore`）；`README` 与评测报告只描述生成规则与统计口径，不写具体号码。
- 代码不引入任何第三方网络 SDK，不向境外发送数据；生成与评测过程完全离线。

## 9. 已知限制

- 规则基线只覆盖本单 scope 列出的 4 类实体；真实场景里还有地址、银行卡号（负例里作为易混项出现）等类型，未纳入本单门槛。
- 负例误报率按「负例中至少误报 1 个该类型」计，不统计误报实体个数占比。
- 样本量 500 条、负例 150 条，因此负例误报率的最小可分辨粒度是 1/150 ≈ 0.67%；要区分 0% 与 0.67% 需要更大样本量。
- 评测的匹配采用精确区间匹配（不做容错偏移），对边界偏移零容忍；这与「识别后再掩码」的流水线假设一致。
