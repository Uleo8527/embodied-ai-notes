# Day 2：nn.Module + MNIST + Gymnasium 入门（2026-12-07）

> 承接 Day 1 的训练循环骨架。本日目标：从 2 个参数的线性回归升级到约 10 万参数的神经网络，
> 并进入 RL 接口。环境同 Day 1（RTX 4060 Laptop 8GB / conda `rl` / W&B 离线模式）。

## 1.3 nn.Module + MNIST

### 结果

两层 MLP（Flatten → Linear 784→128 → ReLU → Linear 128→10），
SGD lr=0.1，batch_size=64，5 个 epoch：

| epoch | 测试集准确率 |
|---|---|
| 0 | 94.68% |
| 1 | 95.87% |
| 2 | 96.61% |
| 3 | 96.80% |
| 4 | **97.16%** ✅（达标线 97%+） |

### 关键理解

- **DataLoader**：分批（每次 64 张，6 万张吃不下）+ 打乱（防背顺序、让每轮更新方向更平均）；
- **nn.Linear(784,128)** = 784×128 个 w + 128 个 b，是 Day 1 手写 `x*w+b` 的放大版；
- **ReLU 必须有**：两层线性叠加仍是线性，不加激活函数再深也等价于一条直线；
- **train/eval 双开关**：
  - `model.eval()` 改变层的行为（dropout/BatchNorm 在推理时关闭）；
  - `torch.no_grad()` 不构建计算图、不算梯度——本质是"评估不是学习"；
  - 惯例：训练时 train，推理/评估时 eval + no_grad。

### 自测三题（含订正）

1. **batch_size / shuffle 各解决什么？** ✅
   分批解决显存与效率；打乱防背顺序，另有一个隐蔽作用：固定批次顺序会让最后
   一批反复影响训练后期，打乱让更新更平均。
2. **backward 和 step 的分工，为什么不可换序？** ❌ 已订正
   backward 是批改试卷（对当前 loss 算梯度），step 是改答案（用梯度更新参数）。
   若先 step 后 backward，step 用的是上一轮的旧梯度——"拿着上一个路口的方向牌
   走下一个路口"，新算的梯度永远在过期。顺序恒为 forward → backward → step。
3. **为什么 no_grad？** ✅
   评估不是学习，不构建计算图省显存提速；且避免测试数据梯度悄悄累加进 .grad。

### 评估段代码逻辑（"监考流程"）

```
model.eval()                    开考：切换层行为
correct, total = 0, 0           两张记分表
for X, y in test_loader:        发卷（1 万张 ≈ 157 批）
    model(X).argmax(dim=1)      答题：[64,10] 得分表每行挑最高分的列号 → 预测 0~9
    (pred == y).sum().item()    判卷：逐个对比 → True 当 1 → 数出答对数（item 取出普通数）
    total += y.numel()          记总题数
correct/total                   放榜：97.16%
```

结构确认：外层 5 个 epoch = 5 个"学期"；每个学期先训练（938 批 ≈ 938 次参数更新），
再考试（只答题不更新）。5 个 epoch 背后是约 4690 次小步更新。

### 消融雏形实验

隐藏层 128 → 32 / 512 的对比（准确率 vs 速度），与后面 PPO 超参消融同一方法论。

## 1.4 Gymnasium（RL 世界的接口）

```python
env = gym.make("CartPole-v1")
obs, info = env.reset()
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
```

- RL 接口本质：`obs → action → reward, next_obs` 的循环；所有算法都在往这个
  循环里塞更聪明的 action 选择策略（REINFORCE、PPO 都如此）；
- 随机策略一局仅约 20 步即倒；`render_mode="human"` 可弹出 pygame 窗口观看；
- **terminated vs truncated**（自测答对）：
  - terminated = 环境自然结束（杆倒/车出界），任务失败；
  - truncated = 人为时限（CartPole 撑满 500 步），是胜利而非失败；
  - 区分原因：截断时环境仍可继续，RL 算法对"提前打断"的价值计算需区别处理
    （PPO/GAE 阶段会用到）；
- 反直觉事实：CartPole 每活一步 +1 分，满分策略的结局是 truncated=True、
  500 步拿满——"被截断"反而 = 500 分满分。

## 踩坑记录

| 现象 | 原因 | 教训 |
|---|---|---|
| 1.4 代码"没反应" | 循环静默跑完，没有 print | 给循环加 steps 计数让它开口 |
| 弹窗里没有画面 | 默认 render_mode 不渲染 | `gym.make(..., render_mode="human")` |