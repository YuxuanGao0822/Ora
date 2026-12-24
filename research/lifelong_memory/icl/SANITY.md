# 冻结 Ora 的 ICL 通路审查

**决定采用 Assistant `<think>` 开场续写。** 初版直接闭合 9/9，修订后 0/9。复查中两种方案均成功 6/9，各独胜 1 局，同分 7 局。根据[预先记录的选择规则](PROTOCOL.md)保留 Assistant 方案。结果支持继续评测，尚未证明经验带来收益。

## 实际卡片

挂杯、装盘、投瓶各用 1000–1004 五个种子原生采样一次。按[宪章](../RESEARCH_DIRECTION_CHARTER.md)保留挂杯失败 4 张、装盘成功 4 张加失败 1 张、投瓶成功 5 张。下表抽取的真实检查问题均由冻结 Ora 生成。三个任务在本页分别指 `hang_mug_on_mug_rack`、`load_plates_into_dish_rack`、`put_plastic_bottles_in_bin`。

|来源|官方结果|原 lesson|修订后阶段与 lesson|
|---|---|---|---|
|挂杯 1003|768 块内未成功|mug handle seated on peg before release|transport · Is mug handle aligned with rack peg during transport?|
|装盘 1003|135 块首次成功，196 块终局失败|white plate 2's rim raised by right gripper|approach · Is one gripper at plate's rim and the other gripper at opposite side?|
|投瓶 1002|151 块首次成功，768 块终局成功|gray bottle still on tabletop after right arm movement|grasp · Is gripper closed around bottle?|

原投瓶 5 张有 3 张提及颜色，另 1 张带固定数量。第一次直接过滤实例词只剩 4/14，不足以验证每任务 Top-3，未用这版库执行对局。最终版本从同一组已保存的三视角首帧、末帧、任务、运动和推理摘要重写。传入策略的部分只包括旧局结果、可能的适用条件、阶段和关系检查。原卡的场景、计划、颜色、编号与来源仅作追溯。14/14 的 observed_outcome 保持不变。适用条件可能有误，例如挂杯卡所说的掉落没有逐帧真值验证。成功卡的作用也有限，投瓶 1001 和 1003 都问 “Is gripper above bottle?”。正式结果需要同时审查 B2 与 B3 的卡片及文本重合。

## 配对联调与真实开场

两轮用同九个任务与场景组合，每项任务 9000–9002。每轮每对两种注入方案检索的三张卡及其顺序相同。另取同场景 B0 原生开局，仅生成首个动作块，不执行、不计分。36 局的三视角初帧与这九次 B0 逐一比较，108/108 张 JPEG 相同。45 次开局复位检查均通过。

|版本与位置|挂杯|装盘|投瓶|终局|曾成功|有效续写|闭合前字符中位数|
|---|---:|---:|---:|---:|---:|---:|---:|
|初检 User|0/3|3/3|3/3|6/9|6/9|9/9|363|
|初检 Assistant|0/3|1/3|3/3|4/9|6/9|0/9|0|
|复查 User|1/3|2/3|3/3|6/9|6/9|9/9|425|
|复查 Assistant|1/3|2/3|3/3|6/9|7/9|9/9|192|

初检 User 独胜的两局是装盘 9000、9001。对应 Assistant 局均曾成功，最终失去成功。复查 Assistant 独胜装盘 9000，User 独胜装盘 9002。后者的 Assistant 局第 196 块曾成功，第 305 块结束时失败。样本不足以证明任一方案更优。两轮使用相同场景，卡片、末句和长度同时变化，不能分离各项作用。

以下均取 9000，省略号表示节选。新版 Assistant 预填以 `In the current scene, I'll` 收尾。表内只列其后由模型生成的开头，原始前缀与完整开场分列存档。

|任务|原生无注入|初检 Assistant|复查 Assistant|
|---|---|---|---|
|挂杯|I'll hang both mugs by their handles on the central rack…|`</think>` I'll reach forward and down with my left gripper…|pick up the white mug … from the tabletop with my left gripper and hang it by its handle on the mug rack. Then I'll pick up the red mug …|
|装盘|I'll load the three plates lying beside the empty dish rack in order…|`</think>` I'll lower my right gripper to gray plate 1…|load gray plate 1 …, the flat plate beside the dish rack.|
|投瓶|I'll collect all the plastic bottles from the tabletop one at a time…|`</think>` I'll reach forward and down with my right gripper…|collect the black bottle … from the tabletop with my left arm, then the gray bottle …|

初检挂杯 9000 的 User 提到 “all three mugs”，原生开局为 “both mugs”。复查 Assistant 在这一局正确区分白杯与红杯，终局仍失败。新版 Assistant 前缀为 159–187 token，首个联合五槽动作块相对 B0 有 8/9 发生变化。条件输入可以改变首动作，原因可能包含措辞和长度，检索价值须由正式 B1、B2 对照检验。

## 可追溯证据

- [28 张卡片版本](../evidence/icl_v1/sanity_cards.csv)对应 14 个来源。[45 次开局](../evidence/icl_v1/sanity_openings.csv)包含三视角匹配数、前缀、原始输出、首个动作、成功记录与原始日志相对路径。B0 的物理结果列留空。
- Amax 运行目录为 `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-v1/`。首批支持采样 `ab0daa8`，初检 `988511f`，第一次筛选归档 `writer_audit/9291e08/`，最终重写和复查 `0fd8f51`。B0 开局跨 `9291e08` 与 `0fd8f51`，原生通路相同。每条记录含完整提交号。
- [写卡与去实例化](experience_writer.py)、[注入文本](experience_retriever.py)、[原生首轮前填](cot_injector.py)、[逐局统计与通路选择](lifelong_runner.py)。首次联调旧判定曾把标签后文本计为通过。CSV 的 opening_clean 已依闭合前实际续写重算，原始 JSON 保留。
