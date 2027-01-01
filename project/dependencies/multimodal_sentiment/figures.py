"""Draw the README figures from docs/results.json and the bundled sample recordings."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT/'docs/figures'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
RAMP = LinearSegmentedColormap.from_list('blue', ['#ffffff', '#9dc8f7', '#338ced', '#0e3d7e'])
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.edgecolor': AXIS, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 180, 'figure.facecolor': 'white'})


def percent(axis):
    axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def save(fig, name):
    fig.savefig(OUT/name, bbox_inches='tight')
    plt.close(fig)


def comparison(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout='constrained')
    for ax, key, title in zip(axes, ('eight_class', 'four_class'), ('8 emotions', '4 emotions')):
        block = results[key]
        for i, (name, color) in enumerate((('audio', BLUE), ('text', ORANGE), ('fusion', AQUA))):
            model = block['models'][name]
            value, (low, high) = model['accuracy'], model['accuracy_ci95']
            ax.bar(i, value, width=.55, color=color)
            ax.errorbar(i, value, yerr=[[value-low], [high-value]], color=INK, lw=1.2, capsize=4)
            ax.text(i, high+.012, f'{value:.1%}', ha='center', weight='bold')
        majority = block['majority_accuracy']
        ax.axhline(majority, color=MUTED, lw=1.2, ls='--')
        ax.text(2.95, majority+.008, f'always guess the\nmost common: {majority:.0%}', ha='left', fontsize=8.5, color=MUTED)
        ax.set_xticks(range(3), ['Audio', 'Text', 'Audio + text'])
        ax.set_xlim(-.5, 4.1)
        ax.set_title(f"{title} (n={block['clips']})")
        ax.grid(axis='y', color=GRID, lw=.8)
    axes[0].set_ylim(0, .68)
    axes[0].set_ylabel('Cross-validated accuracy')
    percent(axes[0].yaxis)
    save(fig, 'model_comparison.png')


def confusion(results):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), width_ratios=(1.25, 1), layout='constrained')
    for ax, key, title in zip(axes, ('eight_class', 'four_class'), ('8 emotions', '4 emotions')):
        labels, matrix = results[key]['labels'], np.array(results[key]['confusion'])
        ax.imshow(matrix, cmap=RAMP, vmin=0, vmax=.75)
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, f'{v:.0%}', ha='center', va='center', fontsize=9, color='white' if v > .36 else INK)
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha='right')
        ax.set_yticks(range(len(labels)), labels)
        ax.set(xlabel='Model said', ylabel='Annotators said', title=title)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    save(fig, 'confusion.png')


def confidence(results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4), layout='constrained')
    left.plot([0, 1], [0, 1], color=AXIS, lw=1.2, ls='--')
    left.text(.86, .78, 'perfect', color=MUTED, fontsize=9, ha='left')
    for key, name, color in (('fusion', 'Before scaling', BLUE), ('fusion_scaled', 'After temperature scaling', ORANGE)):
        data = results['eight_class']['calibration'][key]
        rows = [r for r in data['bins'] if r['share'] >= .01]
        left.plot([r['confidence'] for r in rows], [r['accuracy'] for r in rows], 'o-', lw=2, ms=7, color=color,
                  mec='white', label=f"{name} (error {data['ece']:.3f})")
    left.set(xlim=(0, 1), ylim=(0, 1), xlabel='Model confidence', ylabel='Actual accuracy', title='Is the confidence honest? (8 emotions)')
    left.legend(loc='upper left', fontsize=9)
    for key, name, color in (('four_class', '4 emotions', BLUE), ('eight_class', '8 emotions', ORANGE)):
        curve = results[key]['coverage']
        right.plot(curve['levels'], curve['accuracy'], lw=2, color=color, label=name)
        right.annotate(name, (curve['levels'][9], curve['accuracy'][9]), xytext=(0, 9), textcoords='offset points', color=INK)
    right.set(xlim=(0, 1.02), ylim=(0, 1), xlabel='Share of clips answered, most confident first', ylabel='Accuracy on answered clips',
              title='What skipping unsure clips buys')
    percent(right.xaxis)
    right.legend(loc='lower left', fontsize=9)
    for ax in (left, right):
        percent(ax.yaxis)
        ax.grid(color=GRID, lw=.8)
    percent(left.xaxis)
    save(fig, 'confidence.png')


def disagreement(results):
    data = results['human_disagreement']
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.5), layout='constrained')
    for i, band in enumerate(data['bands']):
        low, high = band['ci95']
        left.bar(i, band['accuracy'], width=.55, color=BLUE)
        left.errorbar(i, band['accuracy'], yerr=[[band['accuracy']-low], [high-band['accuracy']]], color=INK, lw=1.2, capsize=4)
        left.text(i, high+.012, f"{band['accuracy']:.0%}", ha='center', weight='bold')
    left.set_xticks(range(3), [f"{b['band'].capitalize()}\n(n={b['clips']})" for b in data['bands']])
    left.set(ylim=(0, .68), ylabel='Model accuracy (8 emotions)', title='By how much annotators agreed')
    percent(left.yaxis)
    left.grid(axis='y', color=GRID, lw=.8)
    names = {'model_entropy': 'Model uncertainty', 'audio_text_gap': 'Audio vs text gap', 'error': 'Model error'}
    for i, (key, name) in enumerate(reversed(names.items())):
        row = data['correlations'][key]
        right.plot(row['ci95'], [i, i], color=BLUE, lw=2)
        right.plot(row['rho'], i, 'o', color=BLUE, ms=9, mec='white')
        right.text(row['rho'], i+.16, f"{row['rho']:+.2f}", ha='center')
    right.axvline(0, color=MUTED, lw=1.2, ls='--')
    right.set_yticks(range(3), list(reversed(names.values())))
    right.set(xlim=(-.3, .5), ylim=(-.5, 2.6), xlabel='Rank correlation with annotator disagreement (95% interval)', title='Does it track human disagreement?')
    right.grid(axis='x', color=GRID, lw=.8)
    save(fig, 'disagreement.png')


def learning(results):
    points = results['learning_curve']
    x, y, sd = (np.array([p[k] for p in points]) for k in ('clips', 'accuracy', 'sd'))
    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout='constrained')
    ax.fill_between(x, y-sd, y+sd, color=BLUE, alpha=.15, lw=0, label='spread across folds (1 SD)')
    ax.plot(x, y, 'o-', color=BLUE, lw=2, ms=8, mec='white', label='audio + text, 8 emotions')
    for i in (0, -1):
        ax.annotate(f'{y[i]:.0%}', (x[i], y[i]), xytext=(0, 9), textcoords='offset points', ha='center', weight='bold')
    ax.set(xlim=(0, 900), ylim=(.2, .5), xlabel='Training clips', ylabel='Cross-validated accuracy', title='More data is still helping')
    percent(ax.yaxis)
    ax.grid(color=GRID, lw=.8)
    ax.legend(loc='lower right', fontsize=9)
    save(fig, 'learning_curve.png')


def samples():
    import librosa
    from speech_emotion.models import Predictor
    predictor = Predictor()
    clips = (('03-01-01-01-01-01-01', 'neutral'), ('03-01-03-01-01-01-01', 'happy'), ('03-01-05-01-01-01-01', 'angry'))
    fig, axes = plt.subplots(3, 3, figsize=(11, 6.6), height_ratios=(1, 1.7, 1.9), layout='constrained')
    for (wave, mel, bars), (stem, acted) in zip(axes.T, clips):
        y, rate = librosa.load(ROOT/f'samples/{stem}.wav', sr=16000)
        wave.plot(np.arange(len(y))/rate, y, color=BLUE, lw=.5)
        wave.set(title=f'Actor performing: {acted}', xlim=(0, len(y)/rate), ylim=(-.12, .12), xticks=[])
        power = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=rate, n_mels=80), ref=1, top_db=70)
        mel.imshow(power, origin='lower', aspect='auto', cmap=RAMP, extent=(0, len(y)/rate, 0, 80))
        mel.set_xlabel('Seconds')
        scores = predictor.predict(y)['scores']
        names = list(reversed(scores))
        bars.barh(names, [scores[n] for n in names], height=.6, color=BLUE)
        bars.set(xlim=(0, 1), xlabel='Model score')
        percent(bars.xaxis)
        bars.grid(axis='x', color=GRID, lw=.8)
    axes[0][0].set_ylabel('Waveform')
    axes[1][0].set_ylabel('Mel band')
    save(fig, 'samples.png')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = json.loads((ROOT/'docs/results.json').read_text(encoding='utf-8'))
    for draw in (comparison, confusion, confidence, disagreement, learning):
        draw(results)
    samples()
    print(f'Wrote {len(list(OUT.glob("*.png")))} figures to {OUT}')


if __name__ == '__main__':
    main()
