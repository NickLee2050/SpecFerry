<a id="endpoint-correction"></a>

# 端侧生成结果的修正

这个本地C++接口负责接收或修改尚未确认的生成内容。调用方提供决定，测试使用预设决定。
接口不调用大模型，不估算接收率，也不增加预测token或网络服务。普通生成流程保持不变。

<a id="state-and-decisions"></a>

## 会话状态与处理规则

`CorrectionLoop`独占一个模型回调。模型必须比回调存活得久，有待确认内容时不要单独调用模型。
循环对象不可复制，也不保证线程安全。会话由`CorrectionSession`对象标识。
版本号仅在该对象内有效，不能直接用作跨进程请求编号。

- `start(prompt, maximum)`重置模型并生成第一份待确认内容。提示为空时使用策略指定的序列起始符。
  Qwen的调用方应传入按对话模板渲染好的提示。
- `apply({revision, accepted_count, token}, maximum)`接收开头的`accepted_count`个token。
  可选的`token`替换第一个被拒绝的token，若全部接收则追加到末尾。
  省略它时直接丢弃被拒绝的后缀。
- 已接收的token和已经送入模型计算的token分开记。模型最后一次预测的token尚未写入状态，
  因此即使全部接收，下一步也可能还要处理它。
- 决定须对应当前版本。版本过旧、token或数量无效、已接收的序列结束符（EOS）后仍有token、
  长度超限等错误均在调用设备之前拒绝。
- 接收EOS，或模型已用完容量且只剩最后一个未处理的预测token时，会话结束，不再调用模型。
  此时不保证设备状态已回退，下次`start`会重置模型。
- 执行失败后会话失效，不要重试`apply`。按模型约定决定是否重建模型，完成相应的设备恢复检查后重新开始。

<a id="execution-strategy"></a>

## 执行方式

全部接收时，只有修正后的前缀保留了完整的待确认历史并在其后续写，才能复用状态。
拒绝导致历史改变时，重置模型并重放修正后的整个前缀。这样能同时重建Qwen的FP32递归矩阵、
卷积历史和注意力的键值缓存（KV）。只缩短KV会使其他状态与新历史不一致。
重置改变了KV的可见范围，被遮蔽的位置可以保留旧值。

该方案沿用已验证的重置逻辑，无需在设备上额外保存快照、图实例或权重，代价是重放时间。
尚未实现检查点回退或局部重算。未验证续写的适配器须设置`supports_retention=false`，
这会让所有未结束的决定都触发重放。OPT明确禁止在映射槽位模式下续写。

```cpp
using namespace specferry;
inference::CorrectionLoop session(
    policy, [&](const auto &tokens, unsigned maximum, bool retain) {
      return model.generate(tokens, maximum, np101::TensorReadback::MappedHost,
                            retain ? models::qwen3_5::HistoryMode::Retain
                                   : models::qwen3_5::HistoryMode::Reset);
    });
auto draft = session.start(prompt, 4);
// The caller supplies a revision-matched decision; no target inference happens here.
auto next = session.apply({draft.proposal->revision, 1, replacement_token}, 4);
```

`CorrectionStep::response_seconds`包括重置、重放、生成和本地状态管理。
可选的`Generation`保留预填充、首词延迟（TTFT）和解码计时，不含重置时间。
`replayed_prefix_tokens`统计重放的全部修正前缀，`retained_consumed`统计复用的设备位置。
首次处理提示不算回退重放。会话结束时不会产生新的`Generation`或`CorrectionProposal`。
统计新增模型输出时，不要把之前已生成、本次才接收的token重复计入。

CPU测试覆盖全部拒绝、部分接收、全部接收、替换与追加、EOS、容量限制、过期或无效决定、
执行失败和包含递归状态的重放等价性。设备验证范围见[状态记录](np101-status.md)。
单靠协议测试无法证明设备状态正确或推测推理能够提速。
