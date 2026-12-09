# Day 1：张量、autograd 与训练循环（2026-12-06）

> 环境说明：RTX 4060 Laptop GPU (8GB)，Miniconda `rl` 环境，PyTorch CUDA 12.1。

## 练习 1：autograd 初体验

手写了对 `y = w·x + b` 拟合 `y = 2x + 1` 的最小例子：

```python
x = torch.linspace(-3, 3, 100)
w = torch.randn((), requires_grad=True)
b = torch.randn((), requires_grad=True)
y = x * w + b
loss = ((y - x*2 - 1) ** 2).mean()
loss.backward()
print(w.grad, b.grad)
```

**关键发现（实验验证）**：对同一个 loss 多次 `backward()`，`.grad` 会累加而不是覆盖。
实测：第一次打印 `w.grad = -42.65`，重新 forward 后再 backward，变成 `-63.98`
（多了第三笔累加）。所以真实训练循环每步开头必须 `optimizer.zero_grad()`。

**另一个发现**：对已 backward 过的图再次 backward 会报
`RuntimeError: Trying to backward through the graph a second time`——
计算图在 backward 后默认释放，想再求导必须重新 forward。

## 练习 2：手写训练循环学会 y = 2x + 1

```python
opt = torch.optim.SGD([w, b], lr=0.1)
for epoch in range(100):
    loss = ((x * w + b - target) ** 2).mean()  # forward
    opt.zero_grad()                            # 清零
    loss.backward()                            # 反向传播
    opt.step()                                 # 更新参数
```

**结果**：loss 从 2.0174 降到 0.0000（4 位小数截断），w 收敛到 2.000，b 收敛到 1.000。

**四步循环的理解**：
1. forward：用当前参数算 loss（这次考了多少分）
2. zero_grad：清掉旧梯度（翻新账本）
3. backward：算新梯度写入 .grad（错在哪）
4. step：`w ← w − lr × grad`（针对性改进）

**学习率的消融雏形**：lr=0.1 十轮收敛；lr 过大跨过谷底来回震荡，过小收敛慢。
这与后面要对 PPO 做的超参消融是同一件事。

## 踩坑记录

| 坑 | 原因 | 教训 |
|---|---|---|
| `AttributeError: no attribute 'gard'` | 把 grad 拼成了 gard | 读报错最后一行 + Cell/line 定位 |
| `RuntimeError: backward a second time` | 忘了重新 forward | backward 一次消耗一张图 |
| `NameError: 'optimizer' is not defined` | 变量命名前后不一致（opt/optimizer） | 改名要全文改 |
| `[w, b] = opt` 语法错误 | 更新参数要调用 `opt.step()` 方法 | step 才是"真正改动参数"的那步 |
