"""Rebuild manuscript assets from saved generations; no model or network calls."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {}
SEED = 20261226
RESAMPLES = 2000
BOOTSTRAPS = 10000
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
COLORS = ["#80909c", "#c58b35", "#5c819c", "#2c887d", "#8d648f"]
DISPLAY = {
    "Base": "Initial model",
    "L500": "$500$; $\\lambda=0.1$; $\\gamma=0$",
    "L500+len": "$500$; $\\lambda=0.1$; $\\gamma=0.2$",
    "L1000": "$1{,}000$; $\\lambda=0.1$; $\\gamma=0.2$",
    "H1000": "$1{,}000$; $\\lambda=0.5$; $\\gamma=0.2$",
}
EMMA = {
    "L500": "results/emma-v1/reinforce-long-4gpu-v1",
    "L500+len": "results/emma-v1/length-penalty-long-4gpu-v1",
    "L1000": "results/emma-v1/word-kl01-1000-control-4gpu-v2",
    "H1000": "results/emma-v1/stronger-word-kl05-1000-4gpu-v1",
}


def read(path, jsonl=False):
    file = ROOT / path
    SOURCES[path] = hashlib.sha256(file.read_bytes()).hexdigest()
    with file.open() as stream:
        return [json.loads(line) for line in stream if line.strip()] if jsonl else json.load(stream)


def tokens(text):
    return [word.lower().replace("’", "'") for word in WORD.findall(text)]


class Target:
    def __init__(self, probabilities, other):
        self.index = {word: i for i, word in enumerate(probabilities)}
        self.p = np.array([*probabilities.values(), other], dtype=float)
        self.alpha = 1 / len(self.p)
        assert np.isclose(self.p.sum(), 1)

    def counts(self, rows):
        counts = np.zeros((len(rows), len(self.p)), dtype=np.int64)
        for i, row in enumerate(rows):
            words = tokens(row["passage"])
            for word, count in Counter(words).items():
                counts[i, self.index.get(word, len(self.index))] += count
            if not words:
                counts[i, -1] = 1
        return counts

    def kl(self, counts):
        q = (counts + self.alpha) / (counts.sum() + 1)
        mask = self.p > 0
        return float(np.sum(self.p[mask] * np.log(self.p[mask] / q[mask])))

    def js(self, counts):
        q = (counts + self.alpha) / (counts.sum() + 1)
        mid = (self.p + q) / 2
        mask = self.p > 0
        return float(
            (np.sum(self.p[mask] * np.log(self.p[mask] / mid[mask])) + np.sum(q * np.log(q / mid)))
            / 2
        )


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"]].append(row[key])
    assert len(groups) == 16 and all(len(values) == 4 for values in groups.values())
    return {key: float(np.mean(value)) for key, value in groups.items()}


def paired(left, right, key):
    a, b = grouped(left, key), grouped(right, key)
    assert set(a) == set(b)
    d = np.array([a[key] - b[key] for key in sorted(a)])
    rng = np.random.default_rng(SEED)
    boot = d[rng.integers(0, len(d), size=(BOOTSTRAPS, len(d)))].mean(1)
    return {
        "delta": float(d.mean()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "prompts_improved": int((d > 0).sum()),
        "prompts": len(d),
    }


def matched(target, counts, n):
    if int(counts.sum()) == n:
        return target.kl(counts)
    rng = np.random.default_rng(SEED)
    return float(
        np.mean([target.kl(rng.multivariate_hypergeometric(counts, n)) for _ in range(RESAMPLES)])
    )


def table(name, rows):
    (HERE / "tables" / name).write_text(
        "\n".join(" & ".join(row) + r" \\" for row in rows) + "\n\\bottomrule\n"
    )


def save(fig, name):
    fig.savefig(HERE / "figures" / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(HERE / "figures" / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    for name in ("figures", "tables", "analysis"):
        (HERE / name).mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.15,
            "pdf.fonttype": 42,
        }
    )
    numeric = read("results/rl-v1/analysis/comparison-statistics.json")
    per = read("results/rl-v1/analysis/per-prompt-results.json")
    sft = read("results/sft-v1/report.json")
    summaries = read("results/rl-v1/analysis/evaluation-summaries.json")
    base = sft["base"]["all"]
    ft = sft["sft"]["all"]
    nr = [
        [
            "Numeric validity (\\%)",
            f"{base['numeric_valid_rate'] * 100:.3f}",
            f"{ft['numeric_valid_rate'] * 100:.3f}",
            f"{summaries['rl']['all']['numeric_valid_rate'] * 100:.3f}",
        ]
    ]
    for key, label, agg, base_key in [
        ("target_histogram_kl", "Histogram KL (mean)", "mean", None),
        ("target_histogram_kl", "Histogram KL (median)", "median", None),
        ("ks_statistic", "KS distance (median)", "median", "median_ks_statistic"),
        (
            "normalized_wasserstein",
            "Normalized $W_1$ (median)",
            "median",
            "median_normalized_wasserstein",
        ),
    ]:
        nr.append(
            [
                label,
                "---" if base_key is None else f"{base[base_key]:.5f}",
                f"{numeric[key]['sft_' + agg]:.5f}",
                f"{numeric[key]['rl_' + agg]:.5f}",
            ]
        )
    table("numeric.tex", nr)
    categories = []
    for category, label in [
        ("unseen_parameters", "Unseen parameters"),
        ("unseen_family", "Unseen families"),
        ("paraphrase", "New wording"),
    ]:
        a = [v for v in per["sft"].values() if v["category"] == category]
        b = (
            [per["rl"][v["id"]] for v in a]
            if a and "id" in a[0]
            else [v for v in per["rl"].values() if v["category"] == category]
        )
        categories.append(
            [
                label,
                str(len(a)),
                f"{np.mean([v['target_histogram_kl'] for v in a]):.5f}",
                f"{np.mean([v['target_histogram_kl'] for v in b]):.5f}",
            ]
        )
    table("numeric_categories.tex", categories)
    families = []
    for family in (
        "normal",
        "uniform",
        "exponential",
        "beta",
        "gamma",
        "binomial",
        "weibull",
        "poisson",
    ):
        a = [v for v in per["sft"].values() if v["family"] == family]
        b = [v for v in per["rl"].values() if v["family"] == family]
        families.append(
            [
                family.title() + ("$^*$" if family in ("weibull", "poisson") else ""),
                str(len(a)),
                f"{np.mean([v['target_histogram_kl'] for v in a]):.4f}",
                f"{np.mean([v['target_histogram_kl'] for v in b]):.4f}",
                f"{np.median([v['ks_statistic'] for v in a]):.4f}",
                f"{np.median([v['ks_statistic'] for v in b]):.4f}",
            ]
        )
    table("numeric_families.tex", families)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65), layout="constrained")
    for ax, key, label in zip(
        axes,
        ["target_histogram_kl", "normalized_wasserstein"],
        ["Histogram KL", "Normalized Wasserstein"],
    ):
        for category, color, name in [
            ("unseen_parameters", COLORS[2], "New parameters"),
            ("unseen_family", COLORS[1], "New families"),
            ("paraphrase", COLORS[3], "New wording"),
        ]:
            ids = [i for i in per["sft"] if per["sft"][i]["category"] == category]
            ax.scatter(
                [per["sft"][i][key] for i in ids],
                [per["rl"][i][key] for i in ids],
                s=17,
                color=color,
                alpha=0.8,
                label=name,
            )
        values = [v[key] for model in ("sft", "rl") for v in per[model].values()]
        assert all(value > 0 and np.isfinite(value) for value in values)
        bounds = [min(values) * 0.8, max(values) * 1.2]
        ax.plot(bounds, bounds, "--", color="#555555", lw=0.8)
        ax.set(
            xscale="log",
            yscale="log",
            xlim=bounds,
            ylim=bounds,
            xlabel="SFT " + label,
            ylabel="SFT + RL " + label,
        )
    axes[0].legend(fontsize=7, frameon=False)
    save(fig, "numeric_pairs")
    cases = read("results/sft-v1/test-cases.jsonl", True)
    case = next(row for row in cases if row["id"] == "test-00000")
    mu, sigma = case["parameters"]["mean"], case["parameters"]["std"]
    edges = norm.ppf(np.linspace(0, 1, 17), loc=mu, scale=sigma)
    fig, ax = plt.subplots(figsize=(6.6, 2.2), layout="constrained")
    for offset, folder, name, color in [
        (-0.19, "sft-evaluation", "SFT", COLORS[2]),
        (0.19, "evaluation", "SFT + RL", COLORS[3]),
    ]:
        draws = read(f"results/rl-v1/{folder}/samples/test-00000.jsonl", True)
        assert len(draws) == 1000 and all(row["valid"] for row in draws)
        mass = np.histogram([row["value"] for row in draws], edges)[0] / len(draws)
        ax.bar(np.arange(16) + offset, mass, width=0.36, color=color, label=name)
    ax.axhline(1 / 16, color="#222222", linestyle="--", lw=1, label="Target")
    ax.set(
        xlabel="Normal target-quantile bin (16 display bins)",
        ylabel="Probability",
        ylim=(0, 0.105),
        xticks=np.arange(0, 16, 2),
        xticklabels=np.arange(1, 17, 2),
    )
    ax.legend(ncol=3, fontsize=8, frameon=False)
    save(fig, "normal_pmf")

    # Shakespeare: use only the word-trained policy and its own base generations.
    sh_root = "results/passage-unigram-v1/"
    sh = read(sh_root + "comparison.json")
    sh_base, sh_final = (
        read(sh_root + "baseline-samples.jsonl", True),
        read(sh_root + "final-samples.jsonl", True),
    )
    sh_target = read(sh_root + "distribution-target.json")
    target = Target(sh_target["probabilities"], sh_target["unknown_probability"])
    sh_counts = {"Base": target.counts(sh_base).sum(0), "Word RL": target.counts(sh_final).sum(0)}
    sh_matched = {name: matched(target, count, 6200) for name, count in sh_counts.items()}
    for name, record in [("Base", sh["baseline"]), ("Word RL", sh["final"])]:
        assert np.isclose(target.kl(sh_counts[name]), record["distribution_kl"])
    sh_quality = paired(sh_final, sh_base, "quality_reward")
    table(
        "shakespeare.tex",
        [
            [
                "Word KL",
                f"{sh['baseline']['distribution_kl']:.4f}",
                f"{sh['final']['distribution_kl']:.4f}",
            ],
            ["Count-matched word KL", f"{sh_matched['Base']:.4f}", f"{sh_matched['Word RL']:.4f}"],
            [
                "Judge reward",
                f"{sh['baseline']['quality_reward_mean']:.4f}",
                f"{sh['final']['quality_reward_mean']:.4f}",
            ],
            [
                "Mean words",
                f"{sh['baseline']['mean_word_count']:.1f}",
                f"{sh['final']['mean_word_count']:.1f}",
            ],
            ["Natural termination", "100\\%", "98.4\\%"],
        ],
    )

    # Emma: reconstruct the exact training-only target, then check saved metrics.
    vocabulary_path = "experiments/emma-word-kl/data/vocabulary.json"
    if (ROOT / vocabulary_path).exists():
        vocab = read(vocabulary_path)["categories"]
    else:
        vocab = read("paper/preprint/analysis/emma-target.json")
    target = Target(
        {row["word"]: row["probability"] for row in vocab[:-1]}, vocab[-1]["probability"]
    )
    (HERE / "analysis/emma-target.json").write_text(json.dumps(vocab, indent=2) + "\n")
    comparisons = {name: read(path + "/comparison.json") for name, path in EMMA.items()}
    baselines = {name: read(path + "/baseline-samples.jsonl", True) for name, path in EMMA.items()}

    def common(rows):
        return {row["id"]: row["passage"] for row in rows}

    assert all(common(value) == common(baselines["H1000"]) for value in baselines.values())
    samples = {
        "Base": baselines["H1000"],
        **{name: read(path + "/final-samples.jsonl", True) for name, path in EMMA.items()},
    }
    metrics = {
        "Base": comparisons["H1000"]["baseline"],
        **{name: comparison["final"] for name, comparison in comparisons.items()},
    }
    counts = {name: target.counts(rows).sum(0) for name, rows in samples.items()}
    matched_n = min(int(value.sum()) for value in counts.values())
    assert matched_n == 17506
    details = {}
    for name, rows in samples.items():
        metric = metrics[name]
        lengths = [len(tokens(row["passage"])) for row in rows]
        raw_quality = np.mean([row["normalized_reward"] for row in rows])
        assert len(rows) == 64
        assert np.isclose(target.kl(counts[name]), metric["distribution_kl"])
        assert np.isclose(target.js(counts[name]), metric["distribution_js"])
        recorded_quality = metric.get(
            "judge_quality_mean",
            metric.get("normalized_quality_before_penalty", metric["quality_reward_mean"]),
        )
        assert np.isclose(raw_quality, recorded_quality)
        assert np.isclose(np.mean(lengths), metric["mean_word_count"])
        details[name] = {
            "raw_kl": target.kl(counts[name]),
            "jsd": target.js(counts[name]),
            "judge_quality": float(raw_quality),
            "mean_words": float(np.mean(lengths)),
            "in_range": sum(250 <= length <= 350 for length in lengths),
            "under_range": sum(length < 250 for length in lengths),
            "over_range": sum(length > 350 for length in lengths),
            "observed_words": int(counts[name].sum()),
            "count_matched_kl": matched(target, counts[name], matched_n),
        }
    names = list(details)
    er = []
    for field, label, fmt in [
        ("raw_kl", "Word KL", ".5f"),
        ("jsd", "JSD", ".5f"),
        ("judge_quality", "Judge quality", ".5f"),
        ("mean_words", "Mean words", ".1f"),
    ]:
        er.append([label] + [format(details[name][field], fmt) for name in names])
    er.append(
        ["In range (\\%)"] + [f"{details[name]['in_range'] / 64 * 100:.1f}" for name in names]
    )
    table("emma.tex", er)
    table(
        "count_control.tex",
        [
            [
                DISPLAY[name],
                f"{details[name]['raw_kl']:.5f}",
                f"{details[name]['count_matched_kl']:.5f}",
                f"{details[name]['observed_words']:,}",
            ]
            for name in names
        ],
    )
    contrasts = {}
    for a, b in [
        ("L500", "Base"),
        ("L500+len", "L500"),
        ("H1000", "Base"),
        ("L1000", "Base"),
        ("H1000", "L1000"),
        ("L1000", "L500+len"),
    ]:
        contrasts[a + " minus " + b] = paired(samples[a], samples[b], "normalized_reward")
    table(
        "quality_contrasts.tex",
        [
            [
                name.replace("L500+len", "500: length penalty")
                .replace("L500", "500: no length penalty")
                .replace("H1000", r"1,000: $\lambda=0.5$")
                .replace("L1000", r"1,000: $\lambda=0.1$")
                .replace("Base", "initial model")
                .replace(" minus ", " vs. "),
                f"{value['delta']:+.5f}",
                f"[{value['ci95'][0]:+.5f}, {value['ci95'][1]:+.5f}]",
                f"{value['prompts_improved']}/16",
            ]
            for name, value in contrasts.items()
        ],
    )
    ticklabels = [
        "Initial model",
        r"500 updates; $\lambda=0.1$, $\gamma=0$",
        r"500 updates; $\lambda=0.1$, $\gamma=0.2$",
        r"1,000 updates; $\lambda=0.1$, $\gamma=0.2$",
        r"1,000 updates; $\lambda=0.5$, $\gamma=0.2$",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.25, 2.5), sharey=True, layout="constrained")
    for ax, field, title in zip(
        axes,
        ["raw_kl", "judge_quality", "in_range"],
        ["Word KL", "Judge score", "Length compliance"],
    ):
        vals = [details[name][field] / (64 if field == "in_range" else 1) for name in names]
        ax.barh(np.arange(len(names)), vals, color=COLORS, height=0.6)
        ax.set(yticks=np.arange(len(names)), title=title, xlim=(0, max(vals) * 1.24))
        ax.tick_params(axis="y", labelsize=7.5, length=0)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="y", visible=False)
        for i, value in enumerate(vals):
            ax.text(value + max(vals) * 0.035, i, f"{value:.2f}", va="center", fontsize=7)
    axes[0].set_yticklabels(ticklabels)
    axes[0].invert_yaxis()
    save(fig, "emma_tradeoffs")
    fig, ax = plt.subplots(figsize=(6.6, 2.7), layout="constrained")
    for i, name in enumerate(names):
        x, y = details[name]["raw_kl"], details[name]["judge_quality"]
        ax.scatter(x, y, s=90, color=COLORS[i], zorder=3)
        ax.annotate(name, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.annotate(
        "",
        (details["H1000"]["raw_kl"], details["H1000"]["judge_quality"]),
        (details["L1000"]["raw_kl"], details["L1000"]["judge_quality"]),
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1},
    )
    ax.set(
        xlabel="Target-to-generated word KL (lower is better)",
        ylabel="Frozen-judge quality (higher is better)",
        xlim=(0.44, 0.595),
        ylim=(0.765, 0.9),
    )
    save(fig, "matched_budget")
    for path in [
        "results/sft-v1/training/run_config.json",
        "results/rl-v1/training/run_config.json",
        "results/sft-v1/data-manifest.json",
        "results/passage-unigram-v1/run_config.json",
        "results/passage-unigram-v1/provenance.json",
        "results/emma-v1/data-manifest.json",
    ]:
        read(path)
    for path in EMMA.values():
        read(path + "/run_config.json")
    summary = {
        "analysis_seed": SEED,
        "count_resamples": RESAMPLES,
        "bootstrap_resamples": BOOTSTRAPS,
        "numeric": numeric,
        "numeric_scipy_reference": sft["scipy_reference"],
        "shakespeare": {"quality": sh_quality, "matched_kl": sh_matched},
        "emma": details,
        "quality_contrasts": contrasts,
        "identical_emma_base_generations": True,
        "scope": "Numerical sampling, word-level Shakespeare, and Emma only",
    }
    (HERE / "analysis/results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "analysis/source-records.json").write_text(json.dumps(SOURCES, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
