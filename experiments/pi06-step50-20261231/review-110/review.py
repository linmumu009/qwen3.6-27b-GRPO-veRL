"""Read the bundled CSV files. No server, model, credentials or private traces needed."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HOME = Path(__file__).resolve().parent
LINK = ['ahead', 'bridge']
OPS = dict(ahead='前序关联', bridge='后续关联', rise='上升次数', direct='全表相邻日',
           span='峰谷差', distinct='地点交集', peak='高峰合计', write='拒答',
           over='超额', rank='前两单', swing='变动总量', cap='限额')


def interval(x):
    """Resample complete question histories together, treating items as exchangeable."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(20270102)
    boot = rng.choice(x, (20000, len(x))).mean(axis=1)
    return np.round([x.mean(), *np.quantile(boot, [.025, .975])], 4)


def load():
    def read(name):
        return pd.read_csv(HOME / 'metrics' / (name + '.csv'))

    m = read('updates').set_index('batch')
    t = read('train_selected')
    v = read('validation_tasks')
    h = read('validation_steps').set_index('step')
    q = read('sql_replay')
    t['used'] = t.active_response_tokens > 0
    t['passed'] = t.state == 'PASS'
    v['passed'] = v.state == 'PASS'
    v['est'] = v['rounds'].fillna(v.gen_count - 1)
    v['width'] = v.calls / v['rounds'].replace(0, np.nan)
    v['status'] = np.where(v.passed, 'P', np.where(v.timeout > 0, 'T', 'F'))
    v['tokens'] = v.done + v.active
    t['mass'] = t.advantage_mean * t.active_response_tokens
    t['full'] = t.advantage_mean * t.generated
    a = t[t.used].groupby('batch')
    m['proxy'] = -a.mass.sum() / a.active_response_tokens.sum()
    m['full_proxy'] = -a.full.sum() / a.generated.sum()
    m['success'] = t.groupby('batch').passed.mean()
    m['limit'] = t.groupby('batch').budget_hit.mean()
    return m, t, v, h, q


def verify(m, t, v, h, q):
    equal = np.testing.assert_allclose
    equal(m.index, np.arange(1, 111))
    equal(m.index, m['training/optimizer_step'])
    assert len(t) == 3520 and not t.duplicated(['batch', 'seq']).any()
    assert (t.groupby('batch').size() == 32).all()
    assert t.task.nunique() == 440 and (t.groupby('task').size() == 8).all()
    assert not set(t.task) & set(v.task)
    a = t[t.used]
    assert a.behavior_valid.all() and (a.behavior_version + 1 == a.batch).all()
    equal(a.groupby('batch').size(), m['grpo/effective_samples'])
    equal(a.groupby('batch').task.nunique(), m['grpo/strict_mixed_groups'])
    assert a.groupby('task').passed.nunique().eq(2).all()
    assert (a.passed == (a.advantage_mean > 0)).all()
    equal(m['grpo/strict_mixed_groups'] + m['grpo/skipped_uniform_groups'] +
          m['grpo/skipped_hard_gate_groups'], 4)
    b = a[a.budget_hit]
    equal(b.active_response_tokens, b.final_turn.clip(upper=512))
    assert b.state.eq('FAIL').all()
    equal(m['actor/lr'], 5e-8)
    r = m.dropna(subset=['actor/loss'])
    equal(r.index, np.arange(1, 109))
    equal(r['actor/loss'], r['actor/pg_loss'] + .001 * r['actor/kl_loss'], atol=2e-7)
    assert np.isfinite(m[['proxy', 'actor/grad_norm', 'actor/pg_loss']]).all().all()
    equal(h.index, np.arange(0, 101, 10))
    assert len(v) == 2200 and v.task.nunique() == 200
    assert v.groupby('task').step.nunique().eq(11).all()
    assert v.groupby('task')['rounds'].count().isin([0, 11]).all()
    g = v.groupby('step')
    equal(g.passed.sum(), h.correct)
    equal(g.timeout.sum(), h.timeouts)
    equal(g.est.mean(), h.rounds_est)
    equal(g.width.mean(), h.parallelism)
    equal(g.seconds.mean(), h.mean_seconds)
    equal(g.seconds.sum() / h.correct, h.latency_sum_per_pass)
    equal((pd.to_datetime(h.completed_at) - pd.to_datetime(h.started_at)).dt.total_seconds(),
          h.validation_s)
    equal(v.dropna(subset=['rounds'])['rounds'], v.dropna(subset=['rounds']).gen_count - 1)
    z = v.pivot(index='task', columns='step', values='status')
    assert set(q.task) == set(z[(z[0] == 'P') & (z[100] == 'F')].index)
    assert len(q) == 28 and q.sql_matches_reply_0.sum() == 28
    assert q.sql_matches_reply_100.sum() == 26 and q.seed.count() == 8
    assert (q.reason == q.replay_100.replace('no_query', 'format_multiline')).all()
    reward = t[t.timeout == 0].groupby('batch').score.mean()
    equal(reward.loc[r.index], r['critic/rewards/mean'], atol=1e-7)
    post = (m.index > 1) & (m.index % 10 == 1)
    assert m.loc[~post, 'grpo/excluded_timeouts'].sum() == 0
    equal(m['grpo/excluded_timeouts'], t.groupby('batch').timeout.sum())
    print('After validation vs others')
    print(m.groupby(post)[['grpo/strict_mixed_groups', 'grpo/excluded_timeouts',
                           'grpo/effective_samples']].sum().to_string())
    print('All checks passed. Paired states by question, rows 0 and columns 100')
    print(pd.crosstab(z[0], z[100]))
    print('Paired changes with percentile intervals, 20,000 question draws')
    y = (z == 'P').astype(int)
    is_link = v[v.step == 0].set_index('task').op.isin(LINK)
    for label, frame in [('all', y), ('links', y[is_link]), ('other', y[~is_link])]:
        diff = frame[100] - frame[0]
        print(label, 'pp', interval(100 * diff), 'McNemar exact',
              binomtest(int((diff > 0).sum()), int(diff.abs().sum())).pvalue,
              'mean 60..100 vs 0 pp', interval(100 * (frame.loc[:, 60:].mean(axis=1) - frame[0])))
    for key in ['seconds', 'est', 'width', 'tokens', 'thought']:
        w = v.pivot(index='task', columns='step', values=key)
        d = (w[100] - w[0]).dropna()
        print(key, len(d), interval(d), 'both PASS', interval(d[y[0].eq(1) & y[100].eq(1)]))
    print('pg_loss, proxy, full-length proxy means', m[['actor/pg_loss', 'proxy', 'full_proxy']].mean())
    print('proxy correlation and MAE', m.proxy.corr(m['actor/pg_loss']),
          (m.proxy - m['actor/pg_loss']).abs().mean())
    print('Train signal totals', a.groupby(['passed', 'budget_hit'])[
        ['generated', 'active_response_tokens', 'mass']].sum())
    print('Per-phase equal-weight op means')
    groups = t.groupby(['batch', 'task', 'op']).agg(
        acc=('passed', 'mean'), hit=('budget_hit', 'mean'), used=('used', 'max')).reset_index()
    phase = pd.cut(groups.batch, [0, 30, 70, 100, 110])
    print(groups.groupby([phase, 'op'], observed=True)[['acc', 'hit', 'used']].mean()
          .groupby(level=0, observed=True).mean())
    elapsed = (pd.to_datetime(h.completed_at.iloc[-1]) - pd.to_datetime(h.completed_at.iloc[0]))
    print('Hours from first validation to last', elapsed.total_seconds() / 3600,
          'incl. validation', h.validation_s.iloc[1:].sum() / 3600)

def plot(m, t, v, h, q):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    font = FontProperties(family=['Microsoft YaHei', 'Noto Sans CJK SC', 'PingFang SC',
                                  'Source Han Sans SC', 'WenQuanYi Zen Hei'])
    family = FontProperties(fname=findfont(font, fallback_to_default=False)).get_name()
    ink, grey, rule = '#142F48', '#50667C', '#DFE7EE'
    blue, teal, red, gold = '#2363A2', '#007A70', '#BA4931', '#AE6B13'
    mpl.rcParams.update({'font.family': family, 'text.color': ink, 'axes.edgecolor': rule,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'xtick.color': grey, 'ytick.color': grey,
                         'axes.unicode_minus': False, 'xtick.major.size': 0, 'ytick.major.size': 0,
                         'xtick.major.pad': 6, 'ytick.major.pad': 6, 'font.size': 11})
    dest = HOME / 'figures'
    dest.mkdir(exist_ok=True)

    def page(no, title, detail, dims=(14, 9)):
        fig = plt.figure(figsize=dims, facecolor='#FFFFFF')
        fig.text(.055, .941, 'PI 06     /     QWEN3.6-27B      +      GRPO                         ' + no,
                 color=teal, fontsize=11, weight='bold')
        fig.text(.055, .876, title, fontsize=22, weight='bold')
        fig.text(.055, .829, detail, fontsize=12, color=grey)
        return fig

    def panel(fig, i, heading, text='', color=ink):
        ax = fig.add_axes([.075 + (i % 2) * .49, .51 - (i // 2) * .367, .39, .221])
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=rule, linewidth=.8)
        ax.text(-.03, 1.15, heading, transform=ax.transAxes, fontsize=14, weight='bold')
        ax.text(1.02, 1.15, text, transform=ax.transAxes, fontsize=13, ha='right',
                color=color, weight='bold')
        return ax

    def save(fig, name, caption):
        fig.text(.055, .035, caption, fontsize=10.8, color=grey)
        fig.savefig(dest / (name + '.png'), dpi=150, facecolor='white')
        plt.close(fig)

    fig = page('01    /    固定验证集', '验证正确率未超过起点，单题推理时间基本持平',
               '横轴为优化器步数，每次在相同的 200 题上各采样一次。右侧数字比较 Step 0 和 Step 100。')
    for i, (key, head, fmt, col, lim) in enumerate([
            ('accuracy', '严格正确率', '.1%', blue, (.24, .46)),
            ('rounds_est', '每题工具轮数 · 估计', '.3f', teal, (4.78, 5.50)),
            ('parallelism', '每题每轮工具数', '.3f', teal, (2.09, 2.27)),
            ('mean_seconds', '每题推理耗时 · 秒', '.1f', blue, (580, 660))]):
        y = h[key]
        ax = panel(fig, i, head, f'{y.iloc[0]:{fmt}}  →  {y.iloc[-1]:{fmt}}', col)
        ax.axhline(y.iloc[0], color=grey, linestyle='--', linewidth=1)
        ax.plot(h.index, y, color=col, lw=2.5, marker='o', ms=6)
        ax.set(xticks=h.index, xlim=(-2, 102), ylim=lim)
        if i == 0:
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.scatter([90], [y.loc[90]], c=red, s=48, zorder=4)
            ax.annotate('27.5%', (90, y.loc[90]), (-55, -4),
                        textcoords='offset points', color=red)
    save(fig, 'validation', '虚线为起点。每次 145 题有工具计数，其余 55 题用生成次数减一补估轮数。每轮工具数只统计有记录且轮数大于零的 142–145 题。')

    fig = page('02    /    优化过程', '损失受有效 token 权重影响，参考 KL 持续升高',
               '横轴为优化器步数。浅线为每步实测，深线为最近 10 步均值。损失和梯度记录至 110 步，KL 与裁剪比例至 108 步。')
    for i, (key, head, note, col) in enumerate([
            ('actor/pg_loss', '策略损失', '代理相关 0.99985', blue),
            ('actor/kl_loss', '对 SFT 参考的 KL', '系数 0.001', teal),
            ('actor/grad_norm', '梯度范数 · 对数轴', 'Step 60 峰值 28.04', red),
            ('actor/pg_clipfrac', '策略比率裁剪占比', '均值 2.705%', blue)]):
        y = m[key].dropna()
        ax = panel(fig, i, head, note, col)
        ax.plot(y, color=col, alpha=.35, lw=1.15)
        avg = y.rolling(10, min_periods=1).mean()
        ax.plot(avg, color=col, lw=2.4)
        ax.set(xticks=[1, 20, 40, 60, 80, 100, 110], xlim=(0, 111))
        if i == 0:
            ax.plot(m.proxy.rolling(10, min_periods=1).mean(), color=gold,
                    linestyle='--', lw=1.6)
        if i == 2:
            ax.set_yscale('log')
            ax.set(yticks=[.5, 1, 2, 5, 10, 30], yticklabels=['0.5', '1', '2', '5', '10', '30'])
            ax.minorticks_off()
            ax.axhline(1, color=grey, ls='--', lw=1.2)
            ax.scatter([60], [y[60]], color=red, s=34)
        if i == 3:
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    save(fig, 'optimization', '左上金色虚线为有效 token 加权优势的负均值，经 10 步平滑。左下虚线为梯度裁剪阈值。参考 KL 为未乘系数的日志值。')

    fig = page('03    /    分题型对照', '前序与后续关联合计少答对 13 题',
               '方格内为答对题数，颜色为各类正确率。每行在全部检查点使用同一批题，最右列是 Step 100 与 Step 0 的题数差。')
    a = v.groupby(['op', 'step']).passed.sum().unstack().loc[list(OPS)]
    n = v[v.step == 0].groupby('op').size().reindex(a.index)
    z = a.div(n, axis=0)
    ax = fig.add_axes([.185, .11, .67, .64])
    cmap = LinearSegmentedColormap.from_list('perf', ['#F5F8FC', '#9DCED7', '#045E6B'])
    ax.imshow(z, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.set(yticks=range(len(a)), yticklabels=[f'{OPS[k]}   /   {n[k]}' for k in a.index],
           xticks=range(len(a.columns)), xticklabels=a.columns)
    ax.xaxis.tick_top()
    ax.tick_params(axis='y', pad=14)
    ax.tick_params(axis='x', pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for j in range(1, len(a.columns)):
        ax.axvline(j - .5, color='white', lw=2)
    for i in range(len(a)):
        ax.axhline(i - .5, color='white', lw=2)
        for j in range(len(a.columns)):
            ax.text(j, i, int(a.iloc[i, j]), ha='center', va='center',
                    color='white' if z.iloc[i, j] > .69 else ink, fontsize=12)
        delta = int(a.iloc[i, -1] - a.iloc[i, 0])
        ax.text(11.3, i, f'{delta:+d}' if delta else '0', color=red if delta < 0 else teal,
                va='center', ha='center', fontsize=13, weight='bold')
    ax.text(11.3, -1.0, '净变化', color=grey, va='center', ha='center')
    ax.text(-2.0, -1.0, '题型 / 题数', color=grey, va='center', ha='center')
    save(fig, 'tasks', '前序和后续关联共 36 题，起点答对 23 题，更新后的 10 次验证各答对 7–16 题。其余 164 题合计从 62 题降到 58 题。')

    fig = page('04    /    训练信号与系统开销', '预算触顶和验证后的首批超时，需要分开排查',
               '左侧按每 10 批聚合，每个区间含 40 道训练题、320 条入选轨迹。右侧按本轮训练记录分组。')
    block = (m.index - 1) // 10 * 10 + 10
    ax = panel(fig, 0, '有效组占比', '共 288 / 440', teal)
    rate = m['grpo/strict_mixed_groups'].groupby(block).mean() / 4
    ax.bar(rate.index, rate, width=7.2, color=teal)
    ax.set(xticks=rate.index, ylim=(0, 1), xlim=(4, 116))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax = panel(fig, 2, '入选轨迹', '触顶率与通过率', ink)
    for k, c, name in [('limit', red, '预算触顶'), ('success', blue, '严格通过')]:
        ax.plot(m[k].groupby(block).mean(), color=c, label=name, marker='o', lw=2.3)
    ax.legend(frameon=False, ncol=2, loc='upper right', fontsize=10)
    ax.set(xticks=rate.index, ylim=(0, .71), xlim=(4, 116))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax = panel(fig, 1, '有效组与超时率', '按批次位置', ink)
    post = (m.index > 1) & (m.index % 10 == 1)
    x = np.array([0, 1])
    for ix, (sub, c, name) in enumerate([(m.loc[post], red, '验证后首批'), (m.loc[~post], blue, '其余批次')]):
        vals = [sub['grpo/strict_mixed_groups'].mean() / 4, sub['grpo/excluded_timeouts'].mean() / 32]
        bar = ax.bar(x + (ix - .5) * .32, vals, width=.30, color=c, label=name)
        ax.bar_label(bar, labels=[f'{z:.1%}' for z in vals], padding=4, fontsize=11)
    ax.set(xticks=x, xticklabels=['有效组 / 题', '超时 / 轨迹'], ylim=(0, .94))
    ax.legend(loc='upper right', fontsize=10, frameon=False)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax = panel(fig, 3, '进入更新的轨迹', '百万 token', ink)
    a = t[t.used].groupby(['passed', 'budget_hit'])[['generated', 'active_response_tokens']].sum()
    a = a.loc[[(True, False), (False, False), (False, True)]] / 1e6
    for ix, (k, c, name) in enumerate([('generated', '#9FB7CD', '已生成'), ('active_response_tokens', teal, '实际计入损失')]):
        bar = ax.bar(np.arange(3) + (ix - .5) * .32, a[k], width=.30, color=c, label=name)
        ax.bar_label(bar, fmt='%.2f', padding=4, fontsize=10)
    ax.set(xticks=[0, 1, 2], xticklabels=['正确', '其他错答', '预算耗尽'], ylim=(0, 4.7))
    ax.legend(frameon=False, loc='upper left', fontsize=10)
    save(fig, 'signal', '验证后首批指第 11、21、…、101 批。每组只统计入选的 8 条。预算耗尽的负例仅保留最后一轮末尾至多 512 个 token 计算损失。')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', action='store_true', help='Regenerate all four PNG figures')
    args = parser.parse_args()
    data = load()
    verify(*data)
    if args.plot:
        plot(*data)
