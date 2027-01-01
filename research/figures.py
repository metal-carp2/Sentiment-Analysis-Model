"""Draw the research figures from the JSON results in docs/."""
import json
import sys
from pathlib import Path
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project.dependencies.multimodal_sentiment.figures import AQUA, AXIS, BLUE, GRID, INK, MUTED, ORANGE, percent, plt, save

NAMES = {'ravdess': 'RAVDESS', 'crema': 'CREMA-D', 'tess': 'TESS', 'emodb': 'EmoDB (German)', 'mess': 'MESS', 'albemo': 'AlbEmo (Albanian)'}
METHODS = (('home', 'Usual cut-off', BLUE), ('crossed', 'Crossed cut-off', ORANGE), ('voting', 'Corpus voting', AQUA))


def promises(rows):
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6), sharex=True, sharey=True, layout='constrained')
    for ax, (corpus, title) in zip(axes.flat, NAMES.items()):
        here = [r for r in rows if r['target'] == corpus]
        ax.plot([.6, .95], [.6, .95], color=MUTED, lw=1.2, ls='--', label='Promise kept exactly')
        for key, name, color in (METHODS[0], METHODS[2]):
            points = []
            for i, row in enumerate(here[0][key]['rows']):
                found = [r[key]['rows'][i]['delivered'] for r in here if r[key]['rows'][i]['delivered'] is not None]
                if len(found) >= 3:
                    points.append((row['promise'], np.mean(found)))
            ax.plot(*zip(*points), 'o-', color=color, lw=2, ms=7, mec='white', label=name)
        ax.set(title=title, xlim=(.58, .97), ylim=(.48, 1.02))
        percent(ax.xaxis)
        percent(ax.yaxis)
        ax.grid(color=GRID, lw=.8)
    fig.supxlabel('Accuracy promised', color=MUTED, fontsize=10)
    fig.supylabel('Accuracy delivered', color=MUTED, fontsize=10)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside upper center', ncols=3)
    save(fig, 'promises.png')


def tradeoff(rows):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout='constrained')
    kept = lambda r, k: np.mean([x['delivered'] is None or x['delivered'] >= x['promise']-.02 for x in r[k]['rows']])
    panels = (('Promises kept', kept), ('Clips answered', lambda r, k: r[k]['coverage']), ('Kept coverage', lambda r, k: r[k]['kept_coverage']))
    for ax, (title, value) in zip(axes, panels):
        for i, (key, _, color) in enumerate(METHODS):
            v = np.mean([value(r, key) for r in rows])
            ax.bar(i, v, width=.55, color=color)
            ax.text(i, v+.015, f'{v:.0%}', ha='center', weight='bold')
        ax.set_xticks(range(3), ['Usual', 'Crossed', 'Voting'])
        ax.set(title=title, ylim=(0, .9))
        percent(ax.yaxis)
        ax.grid(axis='y', color=GRID, lw=.8)
    save(fig, 'tradeoff.png')


def benchmark(data):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9), layout='constrained')
    for i, (key, name, color) in enumerate((('cnn', 'CNN, from scratch', BLUE), ('wavlm', 'WavLM, fine-tuned', ORANGE))):
        r = data[key]
        low, high = r['ci95']
        left.bar(i, r['accuracy'], width=.5, color=color)
        shift = np.linspace(-.18, .18, len(r['by_actor']))
        left.plot(i+shift, r['by_actor'], 'o', ms=5, color='white', mec=INK, mew=.8, label='one actor' if i == 0 else None)
        left.errorbar(i+.36, r['accuracy'], yerr=[[r['accuracy']-low], [high-r['accuracy']]], color=INK, lw=1.4, capsize=4, label='95% interval' if i == 0 else None)
        left.text(i+.42, r['accuracy'], f"{r['accuracy']:.1%}", va='center', weight='bold')
        right.plot(r['coverage'], r['answered_accuracy'], 'o-', color=color, lw=2, ms=6, mec='white', label=name)
    left.axhline(192/1440, color=MUTED, lw=1.2, ls='--')
    left.text(1.72, 192/1440+.015, 'chance', color=MUTED, ha='right', fontsize=9)
    left.set_xticks(range(2), ['CNN, from scratch', 'WavLM, fine-tuned'])
    left.set(xlim=(-.45, 1.75), ylim=(0, 1.02), ylabel='Accuracy on unheard actors', title='RAVDESS, 8 emotions')
    right.set(xlim=(0, 1.04), ylim=(0, 1.02), xlabel='Share of clips answered, most confident first', ylabel='Accuracy on answered clips', title='If the model may skip clips')
    percent(right.xaxis)
    for ax in (left, right):
        percent(ax.yaxis)
        ax.grid(axis='y', color=GRID, lw=.8)
        ax.legend(loc='lower left', fontsize=9, frameon=True, edgecolor=AXIS, framealpha=1)
    save(fig, 'ravdess.png')


def speaker(data, checks):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9), layout='constrained')
    few = {int(k): np.mean(v) for k, v in data['few'].items()}
    left.plot([*few, 60], [*few.values(), data['speaker']['accuracy']], 'o-', color=BLUE, lw=2, ms=7, mec='white', label='Scaled to the speaker')
    left.axhline(data['none']['accuracy'], color=MUTED, lw=1.2, ls='--', label='Nothing known about the speaker')
    left.set(xlim=(0, 63), ylim=(.6, 1), xlabel='Unlabelled clips from the new speaker', ylabel='Accuracy on unheard actors', title='Random clips, mixed emotions')
    left.legend(loc='lower right', fontsize=9, frameon=True, edgecolor=AXIS, framealpha=1)
    rows = (('All 60 clips', 'all_clips'), ('No angry, fearful or happy', 'no_angry_fear_happy'), ('Angry only', 'angry_only'), ('Calm and neutral only', 'calm_and_neutral_only'))
    for i, (_, key) in enumerate(rows):
        right.barh(-i, checks[key], height=.55, color=BLUE)
        right.text(checks[key]+.015, -i, f'{checks[key]:.0%}', va='center', weight='bold')
    right.set_yticks([-i for i in range(len(rows))], [name for name, _ in rows])
    right.set(xlim=(0, 1.04), xlabel='Accuracy on unheard actors', title='Which clips the speaker is scaled from')
    percent(left.yaxis)
    percent(right.xaxis)
    left.grid(axis='y', color=GRID, lw=.8)
    right.grid(axis='x', color=GRID, lw=.8)
    save(fig, 'speaker.png')


def emotions(data):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), sharey=True, layout='constrained')
    shades = LinearSegmentedColormap.from_list('blue', ['#ffffff', BLUE])
    for ax, (key, title) in zip(axes, (('none', 'Nothing known about the speaker'), ('speaker', 'Scaled to the speaker'))):
        names = list(data[key]['emotions'])
        order = [names.index(n) for n in ('angry', 'disgust', 'surprise', 'fear', 'happy', 'sad', 'neutral', 'calm')]
        share = np.array(data[key]['confusion'])[np.ix_(order, order)]
        share = share/share.sum(1, keepdims=True)
        ax.imshow(share, cmap=shades, vmin=0, vmax=1)
        for i, j in np.ndindex(*share.shape):
            if share[i, j] >= .005:
                ax.text(j, i, f'{share[i, j]:.0%}', ha='center', va='center', fontsize=9, color='white' if share[i, j] > .6 else INK)
        ax.set_xticks(range(8), [names[k] for k in order], rotation=35, ha='right')
        ax.set_yticks(range(8), [names[k] for k in order])
        ax.set(title=f"{title}: {data[key]['accuracy']:.1%}", xlabel='What the model said')
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel('What the actor performed')
    save(fig, 'emotions.png')


if __name__ == '__main__':
    votes = json.loads((ROOT/'docs/voting.json').read_text(encoding='utf-8'))
    promises(votes)
    tradeoff(votes)
    benchmark(json.loads((ROOT/'docs/benchmark.json').read_text(encoding='utf-8')))
    speaker(*(json.loads((ROOT/f'docs/{name}.json').read_text(encoding='utf-8')) for name in ('speaker', 'speaker_checks')))
    emotions(json.loads((ROOT/'docs/speaker.json').read_text(encoding='utf-8')))
