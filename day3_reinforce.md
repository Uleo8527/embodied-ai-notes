# Day 3：手写 REINFORCE 达标

> 手写策略梯度，CartPole 近 100 局平均回报 **485.1**
> 项目结构：代码迁入 `ppo-mujoco\notebooks\`（01_阶段1练习 / 02_reinforce_采集一局）。

## 一、RL 四概念（CartPole 语境）

- **policy 策略**：obs(4 数) → 网络 → 2 个 logits → softmax → 概率（如 [0.6, 0.4]）→ 采样动作。
  结构与 MNIST 的 MLP 同构（4→64→2）；训练前瞎猜，训练后学会平衡。
- **log_prob**：动作被选中概率的对数。想让某动作更常见 = 增大它的 log_prob。
  取对数：连乘变连加、数值稳定、好求导。
- **return 回报 R**：一局所有 reward 之和（CartPole = 活的步数）。
- **baseline 基线**：烂局也在被奖励的问题的解法——用 R−平均分 做权重（改进②实现）。

## 二、REINFORCE 核心思想

> 跑一局 → 打总分 → 这局里每个动作按分数"赏罚" → 重复几千局。

```
loss = − Σ log_prob × R
```

- R 为正时，梯度下降自动推高每步动作的 log_prob；R 越大推得越有力；
- 负号：最小化 loss ⇔ 增大 log_prob ⇔ 增大动作概率；
- 采集阶段只是记账（logps / rewards 两个列表），不能训练的原因：
  还没做"成绩 R × 每步 log_prob"的绑定乘法，没有 loss 就没有梯度。
  （我的答案订正：之前说"prob 变化和选择动作概率没联系上"，精确说法是缺 loss 绑定这步）

## 三、实现过程（02 号 notebook）

### 采集一局（新概念 3 个）

```python
policy = nn.Sequential(nn.Linear(4,64), nn.Tanh(), nn.Linear(64,2))
opt = torch.optim.Adam(policy.parameters(), lr=1e-3)   # Adam：RL 标配
...
logits = policy(torch.tensor(obs, dtype=torch.float32))
probs = torch.softmax(logits, dim=-1)                  # 得分→概率，手动做（MNIST 里 CE loss 内部做过）
dist = torch.distributions.Categorical(probs=probs)    # "2 选 1"骰子
a = dist.sample()                                      # 掷骰子而非选最高分：探索是学习原材料
logps.append(dist.log_prob(a))                         # 记账
obs, r, term, trunc, _ = env.step(a.item())            # 不再瞎选！
```

首局：活了 30 步，记 30 个 log_prob。

### 完整训练（2000 局）

```python
for episode in range(2000):
    （采集一局，同上）
    R = sum(rewards)
    loss = -(torch.stack(logps).sum() * R)   # ★ 关键绑定
    opt.zero_grad(); loss.backward(); opt.step()
```

- `torch.stack(logps)`：30 个散张量摞成一个才能 sum+backward；
- `Categorical(logits=...)`：直接喂 logits，省手动 softmax（同 MNIST 用 CE 的省事逻辑）；
- Jupyter 变量共享：重跑定义 cell = 网络重新随机初始化 = 训练清零（坑，已记）。

### 训练曲线（真实数据）

```
episode 0-800:    R 10 → 74    缓慢爬坡：瞎选 → 摸到门道
episode 900-1100: 117 → 325    加速期，R 首次冲到 500（ep1050）
episode 1300:     平均 436 → 跨过达标线 ✅
episode 1400 后:  满屏 R=500，平均峰值 485.1
[{"type":"attachment","data":{"uri":"c:\\Users\\20136\\.trae-cn\\attachments\\a94ff1c7-44cf-478c-b91d-6f8c2c3233b9_03f13e66-ce1e-4ecb-bcc5-93191d626563_image.png","filename":"image.png"}}]
```

- R=500 = 活满 500 步、truncated=True——"被截断的胜利"（呼应 1.4 满分结局）；
- episode 650 附近有回撤（68.8→57.5）：策略梯度是有噪声的算法，单局采样随机，
  波动是常态——看趋势不看单点。

## 四、思考题判定与订正

| 题 | 我的答案 | 判定 | 订正 |
|---|---|---|---|
| 为什么不能直接训练 | prob 变化和动作概率没联系上 | 半对 | 精确：缺 loss = -Σ log_prob×R 的绑定 |
| R 恒正，烂局也在被奖励？ | 概率和为 1，R 大的占比变多 | 直觉好但没答到点 | softmax 再分配 ≠ baseline；baseline 用 R−平均分，烂局权重为负被真削弱 |

## 五、下一步：三个改进（一次一个变量 = 项目第一批消融）

1. **折扣回报 γ=0.99**（进行中）：`G = r + 0.99*G` 倒序累加，越近的奖励权重越高；
   对比 γ=1 与 γ=0.99 的达标速度。
2. **baseline**：权重改为 R − mean(recent)，观察烂局是否真被削弱、方差是否变小。
3. **逐时刻 G_t**：把 `log_prob × R` 改成每步 `log_prob × G_t`（信用分配更精细）。

## 六、检查点自答（面试题库板块二 ⭐）

**为什么 loss 是负的 log_prob 乘回报？**
log_prob 是"动作被选概率"的对数，梯度下降只能最小化 loss，加负号后最小化 loss
就等价于最大化动作概率。乘 R 是给这局所有动作的"赏罚权重"：回报高的局整段概率
被推得更狠。本质：用整局回报当每个动作的打分器，把"好局的选择"概率调大。
（注：这是 REINFORCE 的粗粒度版——整局共用一个 R；改进③把 R 换成逐步 G_t）
