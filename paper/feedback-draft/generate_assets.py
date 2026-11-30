"""Generate selected-study tables/figures from recorded results; no training/network calls."""

import hashlib
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE / "figures"
TABLE = HERE / "tables"
SOURCES = {}
COLORS = ["#929ca6", "#22638b", "#c37b2e", "#258579"]


def read(name):
    path = ROOT / name
    SOURCES[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def rows(name):
    path = ROOT / name
    SOURCES[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def table(name, values):
    (TABLE / name).write_text("\n".join(" & ".join(row) + r" \\" for row in values)
                              + "\n\\bottomrule\n")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    TABLE.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.16,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    stats = read("results/rl-v1/analysis/comparison-statistics.json")
    per = read("results/rl-v1/analysis/per-prompt-results.json")
    numeric_summaries = read("results/rl-v1/analysis/evaluation-summaries.json")
    numeric_base = read("results/sft-v1/report.json")
    scipy_ref = read("paper/numerical-summary.json")["scipy_reference"]
    numeric_rows = []
    for key, label in [("target_histogram_kl", "Histogram KL"),
                       ("ks_statistic", "KS distance"),
                       ("normalized_wasserstein", "Normalized Wasserstein")]:
        for agg in ("mean", "median"):
            d = stats[key]
            numeric_rows.append([label, agg, f"{d[f'sft_{agg}']:.5f}",
                                 f"{d[f'rl_{agg}']:.5f}",
                                 f"{d[f'relative_{agg}_reduction_percent']:.2f}\\%"])
    table("numeric_overall.tex", numeric_rows)
    numeric_groups = []
    for family in ["normal", "uniform", "exponential", "beta", "gamma", "binomial",
                   "weibull", "poisson"]:
        a = [v for v in per["sft"].values() if v["family"] == family]
        b = [v for v in per["rl"].values() if v["family"] == family]
        numeric_groups.append([family.title() + (r"$^\star$" if family in ("weibull", "poisson") else ""),
                               str(len(a)), f"{np.mean([r['target_histogram_kl'] for r in a]):.4f}",
                               f"{np.mean([r['target_histogram_kl'] for r in b]):.4f}",
                               f"{np.median([r['ks_statistic'] for r in a]):.4f}",
                               f"{np.median([r['ks_statistic'] for r in b]):.4f}"])
    table("numeric_families.tex", numeric_groups)
    categories = []
    for category, title in [("unseen_parameters", "Unseen parameters"),
                            ("unseen_family", "Unseen families"),
                            ("paraphrase", "New wording")]:
        a = [v for v in per["sft"].values() if v["category"] == category]
        b = [v for v in per["rl"].values() if v["category"] == category]
        categories.append([title, str(len(a)),
                           f"{np.mean([r['target_histogram_kl'] for r in a]):.5f}",
                           f"{np.mean([r['target_histogram_kl'] for r in b]):.5f}"])
    table("numeric_categories.tex", categories)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75), layout="constrained")
    for ax, key, title in zip(axes, ["target_histogram_kl", "normalized_wasserstein"],
                              ["Histogram KL", "Normalized Wasserstein"]):
        for cat, color, label in [("unseen_parameters", COLORS[1], "New parameters"),
                                  ("unseen_family", COLORS[2], "New families"),
                                  ("paraphrase", COLORS[3], "New wording")]:
            ids = [i for i in per['sft'] if per['sft'][i]['category'] == cat]
            a = [per['sft'][i][key] for i in ids]
            b = [per['rl'][i][key] for i in ids]
            ax.scatter(a, b, s=16, alpha=.8, color=color, label=label)
        all_values = [v[key] for model in ['sft','rl'] for v in per[model].values()]
        assert all(math_value > 0 and np.isfinite(math_value) for math_value in all_values)
        bounds = [min(all_values)*.8, max(all_values)*1.2]
        ax.plot(bounds, bounds, '--', color='#58606a', lw=1)
        ax.set(xscale='log', yscale='log', xlim=bounds, ylim=bounds,
               xlabel=f'SFT {title}', ylabel=f'SFT + RL {title}')
        ax.set_title('Below diagonal = improvement', fontsize=9)
    axes[0].legend(fontsize=7, frameon=False, loc='upper left')
    save(fig, "numeric_scatter")
    cases = rows('results/sft-v1/test-cases.jsonl')
    case = next(c for c in cases if c['id'] == 'test-00000')
    mean, std = case['parameters']['mean'], case['parameters']['std']
    edges = norm.ppf(np.linspace(0, 1, 17), loc=mean, scale=std)
    target = np.diff(norm.cdf(edges, loc=mean, scale=std))
    fig, ax = plt.subplots(figsize=(6.6, 2.4), layout='constrained')
    x = np.arange(16)
    for offset, (folder, label, color) in zip([-.19, .19],
            [('sft-evaluation', 'SFT', COLORS[1]), ('evaluation', 'SFT + RL', COLORS[3])]):
        samples = rows(f'results/rl-v1/{folder}/samples/test-00000.jsonl')
        assert len(samples) == 1000 and all(r['valid'] for r in samples)
        counts = np.histogram([r['value'] for r in samples], bins=edges)[0] / len(samples)
        ax.bar(x+offset, counts, width=.36, label=label, color=color, alpha=.9)
    ax.plot(x, target, color='#222222', linestyle='--', lw=1.2, label='Target bin mass')
    ax.set(xlabel='Target-quantile bin (16 display bins)', ylabel='Observed probability',
           ylim=(0, max(.10, ax.get_ylim()[1])), xticks=x[::2], xticklabels=(x+1)[::2])
    ax.legend(ncol=3, fontsize=8, frameon=False)
    save(fig, 'normal_pmf')
    sh_bi = read('results/passage-rl-v1/ddp/comparison.json')
    sh_uni = read('results/passage-unigram-v1/comparison.json')
    sh_diag = read('results/passage-unigram-v1/final-diagnostics.json')
    sh_post = read('results/passage-rl-v1/ddp/posthoc-diagnostics.json')
    sr = []
    for key, label in [('unigram', 'Word KL'), ('bigram', 'Bigram KL')]:
        policies = sh_diag['distribution_metrics'][key]['policies']
        sr.append([label] + [f"{policies[m]['raw_kl']:.4f}"
                            for m in ['baseline', 'bigram_trained', 'unigram_trained']])
    sr.extend([
        ['Judge quality', *[f'{x:.4f}' for x in [sh_bi['baseline']['quality_reward_mean'],
          sh_bi['final']['quality_reward_mean'], sh_uni['final']['quality_reward_mean']]]],
        ['Mean words', *[f'{x:.1f}' for x in [sh_bi['baseline']['mean_word_count'],
          sh_bi['final']['mean_word_count'], sh_uni['final']['mean_word_count']]]],
        ['Termination', r'100\%', r'100\%', r'98.4\%'],
    ])
    table('shakespeare.tex', sr)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), layout='constrained')
    for ax, values, label in zip(axes,
       [[3.059830379860365, 2.776576950916323, 2.587594831082701],
        [8.071027126275682, 7.928232451070379, 7.869924356917116],
        [.7419146029278636, .8029196032633384, .7874300582334399]],
       ['Word KL (lower)', 'Bigram KL (lower)', 'Judge quality (higher)']):
        ax.bar(range(3), values, color=COLORS[:3], width=.65)
        ax.set(xticks=range(3), xticklabels=['Base', 'Bigram', 'Word'], title=label)
        ax.set_ylim(0, max(values)*1.17)
        for i,v in enumerate(values):ax.text(i,v+max(values)*.035,f'{v:.3f}',ha='center',fontsize=8)
    save(fig,'shakespeare_outcomes')
    emma_paths = {
        'E1': 'results/emma-v1/reinforce-long-4gpu-v1',
        'E2': 'results/emma-v1/length-penalty-long-4gpu-v1',
        'E3': 'results/emma-v1/stronger-word-kl05-1000-4gpu-v1',
    }
    emma = {name:read(path+'/comparison.json') for name,path in emma_paths.items()}
    analyses = {name:read(path+'/final-analysis.json') for name,path in emma_paths.items()}
    policies = [emma['E3']['baseline']] + [emma[k]['final'] for k in ['E1','E2','E3']]
    er = []
    for label, values, fmt in [
        ('Raw word KL', [d['distribution_kl'] for d in policies], '.5f'),
        ('Word JSD', [d['distribution_js'] for d in policies], '.5f'),
        ('Raw judge quality', [d.get('judge_quality_mean',d['quality_reward_mean']) for d in policies], '.5f'),
        ('Mean words', [d['mean_word_count'] for d in policies], '.1f'),
        ('In 250--350 words', [100*25/64,100*15/64,100*39/64,100*33/64], '.1f'),
    ]:
        er.append([label] + [format(v,fmt)+(r'\%' if label.startswith('In ') else '') for v in values])
    table('emma.tex',er)
    emma_count_rows = [
        ['Base','0.51122','0.51122','17,506'],
        ['E1: no length penalty','0.50278','0.56611','26,638'],
        ['E2: length penalty','0.52828','0.55886','20,491'],
        ['E3: stronger word KL','0.45678','0.48975','21,437'],
    ]
    table('emma_count.tex',emma_count_rows)
    fig, axes = plt.subplots(2,2,figsize=(6.6,4.15),layout='constrained')
    values = [[p['distribution_kl'] for p in policies],
              [p.get('judge_quality_mean',p['quality_reward_mean']) for p in policies],
              [25/64,15/64,39/64,33/64], [p['mean_word_count'] for p in policies]]
    for ax, vals, title in zip(axes.flat,values,
       ['Raw word KL (lower)', 'Judge quality (higher)', 'Length compliance (higher)', 'Mean words']):
        ax.bar(range(4),vals,color=COLORS,width=.65)
        ax.set(xticks=range(4),xticklabels=['Base','E1','E2','E3'],title=title)
        ax.set_ylim(0,max(vals)*1.18)
        for i,v in enumerate(vals):ax.text(i,v+max(vals)*.035,f'{v:.2f}',ha='center',fontsize=8)
    save(fig,'emma_outcomes')
    fig, axes = plt.subplots(1,3,figsize=(6.6,2.6),layout='constrained')
    for name,color in zip(['E1','E2','E3'],COLORS[1:]+[COLORS[0]]):
        vals=[]
        for step in range(0, (1000 if name=='E3' else 500)+1, 50):
            vals.append((step,read(emma_paths[name]+f'/validation-{step}-metrics.json')))
        for ax,key in zip(axes,['distribution_kl','quality_reward_mean','mean_word_count']):
            y=[m.get('judge_quality_mean',m['quality_reward_mean']) if key=='quality_reward_mean' else m[key] for _,m in vals]
            ax.plot([s for s,_ in vals],y,lw=1.2,marker='.',markersize=3,color=color,label=name)
    for ax,title in zip(axes,['Validation raw KL','Validation judge quality','Validation mean words']):
        ax.set(xlabel='Training updates',title=title)
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,'emma_validation')
    # Hash the selected configuration/provenance files as well as the metrics.
    for name in ['results/sft-v1/training/run_config.json','results/rl-v1/training/run_config.json',
                 'results/sft-v1/data-manifest.json','results/rl-v1/provenance.json',
                 'results/passage-rl-v1/corpus/manifest.json','results/passage-rl-v1/ddp/run_config.json',
                 'results/passage-unigram-v1/run_config.json','results/emma-v1/data-manifest.json']:
        read(name)
    for path in emma_paths.values():read(path+'/run_config.json')
    summary={'numeric_statistics':stats,'numeric_summaries':numeric_summaries,
             'numeric_base_report':numeric_base,'scipy_reference':scipy_ref,
             'shakespeare_quality_ci':sh_post['paired_prompt_bootstrap_judge_quality_delta_95pct'],
             'emma':emma,'emma_analyses':analyses,'sources_sha256':SOURCES,
             'normal_display_case':case,
             'scope':'Numerical PMFs, Shakespeare and Emma only; feedback draft, not submitted'}
    (HERE/'selected-results.json').write_text(json.dumps(summary,indent=2)+'\n')
    (HERE/'source-records.json').write_text(json.dumps(SOURCES,indent=2)+'\n')
    print(f'Generated {len(list(FIG.glob("*.pdf")))} figures; hashed {len(SOURCES)} source files')


if __name__=='__main__':main()
