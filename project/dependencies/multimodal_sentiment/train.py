"""Train the audio model the app ships, using the supplied v2.1 CSV. Run from the repository root."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from project.dependencies.multimodal_sentiment.construct_model import build_model, fit, predict_proba, set_seed
from speech_emotion.network import save_bundle


csv.field_size_limit(10**9)
# Order of the vote columns, from model_data.serialized_emotions.
VOTE_ORDER = ('frustrated', 'angry', 'sad', 'disgust', 'excited', 'fear', 'neutral', 'surprise', 'happy')


def decode(cell):
    return np.array(json.loads(base64.b64decode(cell)), dtype=np.float32)


def read_rows(path):
    with open(path, encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if r['major_emotion'] != 'other']


def load_text(path):
    """One 384-value MiniLM embedding per clip, averaged over its sentences."""
    return np.array([decode(r['text_embedding']).mean(axis=0) for r in read_rows(path)], dtype=np.float32)


def load_votes(path):
    """How annotators spread their votes, one row per clip in VOTE_ORDER."""
    return np.array([decode(r['label']) for r in read_rows(path)], dtype=np.float32)


def load_data(path):
    rows = read_rows(path)
    x = np.array([decode(r['mfcc']) for r in rows], dtype=np.float32)
    labels = sorted(set(r['major_emotion'] for r in rows))
    y = np.array([labels.index(r['major_emotion']) for r in rows])
    groups = np.array([' '.join(r['text'].lower().split()) for r in rows])
    if x.shape != (len(rows),40) or not np.isfinite(x).all():
        raise ValueError('Expected 40 finite MFCC values per row.')
    return x,y,groups,labels


def split_data(x,y,groups):
    # Choose the first deterministic group split with every class represented.
    # No model scores are used to select the split.
    classes=set(y)
    for seed in range(42,142):
        trainval,test=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=seed).split(x,y,groups))
        tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.1765,random_state=seed).split(x[trainval],y[trainval],groups[trainval]))
        train,val=trainval[tr],trainval[va]
        if all(set(y[idx])==classes for idx in (train,val,test)):
            return train,val,test,seed
    raise ValueError('Could not make group-disjoint splits covering all classes.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).parent/'datasets/v2.1.csv')
    parser.add_argument('--output',type=Path,required=True,help='New empty model directory; existing outputs are refused')
    args=parser.parse_args()
    if args.output.exists():parser.error('Output already exists; use a new directory.')
    set_seed(42)
    x,y,groups,labels=load_data(args.data)
    train,val,test,seed=split_data(x,y,groups)
    counts=np.bincount(y[train],minlength=len(labels))
    model=build_model(x[train],len(labels))
    run=fit(model,x[train],y[train],x[val],y[val],len(labels))
    predicted=predict_proba(model,x[test]).argmax(axis=1)
    report={'accuracy':accuracy_score(y[test],predicted),'balanced_accuracy':balanced_accuracy_score(y[test],predicted),
        'majority_baseline_accuracy':float(np.mean(y[test]==np.argmax(counts))),
        'classification_report':classification_report(y[test],predicted,labels=list(range(len(labels))),target_names=labels,output_dict=True,zero_division=0),
        'confusion_matrix':confusion_matrix(y[test],predicted,labels=list(range(len(labels)))).tolist(),
        'split_counts':{'train':len(train),'validation':len(val),'test':len(test)},'split_seed':seed,
        'split_method':'Disjoint normalized transcript groups. Speaker IDs are unavailable; this is NOT a speaker-independent evaluation.',
        'epochs':run['epochs'],'optimizer_steps':run['optimizer_steps'],
        'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest()}
    metadata={'labels':labels,'sample_rate':16000,'n_mfcc':40,'aggregation':'mean_over_time',
        'audio_normalization':'peak','feature_scaling':'training-only mean and std stored in the model',
        'framework':'pytorch','status':'experimental_trained','training_data':'supplied v2.1.csv; other excluded',
        'preprocessing_note':'Reconstructed from recovered extract_dataset2. Original feature-generation provenance is not fully documented.',
        'evaluation':report}
    save_bundle(model,args.output,metadata)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
