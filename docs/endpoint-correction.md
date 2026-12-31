<a id="endpoint-correction"></a>

# 端侧生成结果的修正

[Correction](../framework/inference/correction.rs)处理调用方提供的接受或替换决定。
每次调用传入同一个[模型执行器](../framework/inference/session.rs)，期间不要单独改变模型状态。
这个接口不连接目标模型，也不估计推测解码的接受率。

<a id="state-and-decisions"></a>

## 会话与决定

1. `Correction::new(policy, bos, retain)`指定生成策略、序列起始词元和是否允许复用状态。
2. `start(&mut model, prompt, maximum)`从头生成。空提示使用起始词元。返回的`Response.revision`只在当前会话内有效。
3. `apply(&mut model, decision, maximum)`要求`Decision.revision`匹配上次响应。
   `accept`指定接受的前缀长度，未接受的后缀被丢弃。`replacement`可在前缀末尾追加一个词元。
   过期决定、非法词元、接受长度超出候选、在结束符后追加或超过容量时，在执行前拒绝。
4. 接受结束符或达到容量时，`generation`为空，不再执行模型。生成失败后必须重新调用`start`。

<a id="execution-strategy"></a>

## 复用和重放

上轮最后一个预测尚未写入模型。启用复用时，修正后的前缀必须保留上轮完整输入和输出，
下一次计算才可沿用已消费的位置。历史改变时从头重放修正后的前缀。
Qwen需要同时重建递归矩阵、卷积历史和注意力键值缓存，单独截短缓存会使三者不一致。

`Response.retained`和`replayed`按词元计数。从头开始时，首次提示也计入`replayed`。
`elapsed`覆盖本次模型处理，生成内部的分段计时保存在`generation`中。
已生成、这次才被接受的词元不重复计入吞吐。

[早期设备实验](np101-status.md#local-endpoint-correction)使用原C++实现。
Rust接口的本地测试覆盖修订号、末词消费、失败后失效和容量终止。
