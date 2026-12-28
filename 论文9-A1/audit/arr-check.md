# ACL 长文稿的投稿前检查

本页留在项目内部，记录可供作者填写的事实和需要作者判断的事项。未创建会议投稿或代签声明。核对依据为 [ARR 征稿说明](https://aclrollingreview.org/cfp)、[作者核对表](https://aclrollingreview.org/authorchecklist)、[ACLPUB 格式指南](https://acl-org.github.io/ACLPUB/formatting.html)和[负责任研究问题说明](https://aclrollingreview.org/responsibleNLPresearch)。

## 当前送审稿

**Three Scores or a Thousand? How Reward Spacing Shapes GRPO Advantage Recovery**

A verifier can inspect a tool call even when its verdict arrives after the final answer. How closely can final answers alone recover the resulting group relative policy optimization (GRPO) advantages? We derive bounds from archived verdict counts that separate the direction of a contrast from its magnitude. In 336 active groups of structured Chinese answers, the three scores $\{0,10^{-6},1\}$ permit smaller mean relative squared error than every uniform grid of 16 to 1,001 scores spanning $[0,1]$. On 80 free-text groups the mean error ordering reverses. Both orderings persist on 35 matched tasks. The small gap allows a weak contrast to survive normalization at reduced magnitude. Uniform grids better express several distinct pass rates. For groups of eight, at most 259 shared real scores suffice to attain the continuous optimum for every answer partition. We analyze existing records without rescoring or training.

可在理论与分析、强化学习、语言智能体训练等主题中按当期选项选择。稿件的实证部分是既有训练记录和复核结果的核算。没有新训练、盲审标签或准确率增益估计。

| 检查 | 这份稿件的状态 |
|---|---|
| 正文及后置材料 | 正文结论在第 8 页。限制从第 8 页起。伦理说明第 8 页，AI 辅助声明第 8 页，文献第 8 页起。附录与正文同一 PDF，共 11 页 |
| 标题和摘要 | 上方为原稿的标题与摘要。按空白分隔约 142 词，低于 200 词上限 |
| 版式 | 官方模板 review 模式，A4 双栏，连续 860 个行号，全部 23 个 PDF 字体资源均嵌入。核对了引用和版面警告，逐页查看渲染结果 |
| 文件 | 第 22 份冻结稿与[论文 PDF](../manuscript/output/pdf/paper9-A1.pdf)、[匿名补充包](../output/supplement.zip)的摘要一致。对应的 SHA-256 在[送审记录](../reviews/README.md) |
| 文件范围 | 只考虑论文 PDF 和匿名 ZIP。不要上传本页、作者工作区、仓库地址、审阅记录、内部数据索引或原始导出。文稿披露使用了 Codex |

## 负责任研究表的依据

以下按 ARR 问题分组。页码指这份稿件。保留未核实事项，避免把不适用、不知道和已经完成混写。

| 问项 | 有据可填的事实 | 仍需确认的范围 |
|---|---|---|
| A1、A2 局限与风险 | 见 Limitations 和 Ethical considerations。两套非嵌套分数的误差范围只约束原有回答上的最优重构，按题等权，不能外推为梯度或性能变化 | 不把条件公式解释为普遍训练建议 |
| B、B1 研究材料 | 使用既有模型轨迹、判定、历史复核与损失记录。轨迹涉及 Qwen3.6-27B、GRPO 和工具调用。提供脱敏逐条表与标准库脚本 | 内部轨迹不能由第三方完整重获。说明具体来源时需兼顾匿名性 |
| B2、B3 使用条件 | 上游[模型卡](https://huggingface.co/Qwen/Qwen3.6-27B)和[训练框架](https://github.com/verl-project/verl)标示 Apache-2.0。材料用途与分发范围见[匿名包说明](../evidence/README.md) | 模型或软件许可不能代替内部数据、中文字段、脱敏表和脚本的外部分发授权。尚未建立对外发布的许可依据 |
| B4–B6 数据说明 | 导出时去除完整题面、完整回答、个人路径、数据库、工具回包、查询及原始标识。保留组内相等关系、槽位、判定、有效位置和少量中文字段。主路径 5,888 份回答，重启重合区另有 704 份，早期自由文本 2,080 份和两次短训共 128 份。匿名包还含保留组及早期自由文本的终答脱敏结构、配对编号和部分排序片段。题目和检查点有重合 | 再确认字段及小样本的间接识别风险。没有新划分的泛化测试集 |
| C、C1–C4 计算 | 匿名复算使用 Python 标准库，内部另用 PyArrow 读取原始任务表。无新采样、训练、推理、SQL 核验、重评分或算法实验。[复算入口](../evidence/views.py)和[原表清单](sources.csv)给出分母和覆盖范围 | 如表单将历史训练也纳入计算问题，引用原配置并说明未核实的总算力和环境，不将旧训练成本填为零。没有独立重复实验的置信区间 |
| D、D1–D5 人员 | 本轮无新招募、人工标注或受试者研究。旧档案的判定来自原系统，缺少独立盲审金标 | 不能据此推断原数据采集的同意、审查豁免、人员构成或薪酬。若适用，应由原数据责任方核实 |
| E、E1 AI 辅助 | 见 Acknowledgments。使用 Codex 参与研究问题整理、理论推导与核对、文献检索、写作、代码和排版。内部模拟审阅也使用 Codex | 作者确认最终内容、引用和责任。内部模拟审稿不能作为真实同行评审经历 |

实际投稿还要核对当期作者身份、冲突、匿名与预印本声明，检查与同期相关工作的内容重合和互引安排。这里没有这些账户和署名信息，未代表作者作决定。内部评分只按用户指定门槛记录，与 [ARR 的总评分项](https://aclrollingreview.org/reviewform)对照，不代表会议意见。
