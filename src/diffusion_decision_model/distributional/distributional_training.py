"""A confidence for every answer a question received, trained on the distributional runs.

One sample is a (question, answer) pair, and its label is whether that answer is right.
A question with three different answers gives three samples.

Features of our method, one per evidence step, from the run's evidence table:
    Final_Answer_Prob, Evidence_Gain, Cross_Answer_Attraction, Attraction_Gain
Baselines read from the samples table, averaged over the rows of the answer that the
scoring pass filled (up to ten per answer):
    loss, sequence probability, entropy, and the last layer's representation
Self consistency, per answer: the share of the question's step 0 samples that gave this
answer (SC-10), and of the budget run's first 5 nv samples (SC-Budget).

Every benchmark group is held out in turn: trained on the rest, scored on it.

    python -m src.diffusion_decision_model.distributional.distributional_training
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


LOG_DIRECTORY = '/home/hr_akbari/research/LLM_Consciousness_Confidence/logs/diffusion_decision_model'
MODEL = 'deepseek-ai-deepseek-r1-distill-qwen-1.5b'
NUMBER_OF_EVIDENCE = 5
RUN_NUMBER = 1
OUT_DIRECTORY = f'src/diffusion_decision_model/distributional/results/{MODEL}/nv_{NUMBER_OF_EVIDENCE}'

BENCHMARKS = ['gsm8k', 'math500', 'aime', 'gpqa', 'mmlu', 'mmlu_pro', 'truthfulqa']

# Benchmarks of the same kind are held out together, so none can lean on a sibling.
HELD_OUT_GROUPS = {'mathematics': ['gsm8k', 'math500', 'aime'],
                   'multiple choice knowledge': ['mmlu', 'mmlu_pro'],
                   'gpqa': ['gpqa'],
                   'truthfulqa': ['truthfulqa']}

# A held out group with fewer of the rarer class than this is left out of the average.
MINORITY_FLOOR = 30
BOOTSTRAP_DRAWS = 50

# One (question, answer) pair.
KEY = ['Sample_ID', 'Final_Answer_Log_ID']

EVIDENCE_COLUMNS = ['Final_Answer_Prob', 'Evidence_Gain', 'Cross_Answer_Attraction', 'Attraction_Gain']
LOGIT_COLUMNS = ['Completion_Loss', 'Sequence_Probability', 'Length_Normalized_Sequence_Probability',
                 'Entropy', 'Mean_Entropy']


def step_columns(names):
    return [f'{name}_{step}' for step in range(NUMBER_OF_EVIDENCE) for name in names]


# The trained feature sets: column names, or 'representation' for the hidden state vector.
FEATURE_SETS = {'Distributional': step_columns(EVIDENCE_COLUMNS),
                'Dist-Prob': step_columns(['Final_Answer_Prob', 'Evidence_Gain']),
                'Dist-Attraction': step_columns(['Cross_Answer_Attraction', 'Attraction_Gain']),
                'Logit_Feat': LOGIT_COLUMNS,
                'LastRep': 'representation'}

# The untrained confidences, turned so that larger means more likely right.
UNTRAINED = {'SC-10': lambda data: data['SC-10'],
             'SC-Budget': lambda data: data['SC-Budget'],
             'Sum-Loss': lambda data: -data['Completion_Loss'],
             'Mean-Loss': lambda data: -data['Completion_Loss'] / data['Token_Count'],
             'Sum-Ent': lambda data: -data['Entropy'],
             'Mean-Ent': lambda data: -data['Mean_Entropy'],
             'Mean-Prob': lambda data: data['Length_Normalized_Sequence_Probability']}


def log_path(benchmark, table):
    """One of the run's four tables: '' (questions), '_finalanswer', '_evidence' or '_samples'."""
    return (f'{LOG_DIRECTORY}/distributional/{benchmark}/{MODEL}/run_{RUN_NUMBER}'
            f'/distributional_diffusion_decision_model_{benchmark}_nv_{NUMBER_OF_EVIDENCE}{table}.csv')


def budget_answers(benchmark):
    """{question: the budget run's first 5 nv answers}, or {} when the budget run is not readable.

    The budget run samples answers from the bare question.  It is matched on the question
    text, because the two runs number their questions differently.
    """
    path = f'{LOG_DIRECTORY}/{benchmark}/{MODEL}/run_2/budget_matched_self_consistency_{benchmark}'
    if not os.path.exists(f'{path}_samples.csv'):
        return {}

    questions = pd.read_csv(f'{path}.csv', dtype=str, usecols=['Sample_ID', 'Question'])
    samples = pd.read_csv(f'{path}_samples.csv', dtype=str, usecols=['Parent_ID', 'Compared_Final_Answer'])
    answers = samples.groupby('Parent_ID', sort=False)['Compared_Final_Answer'].apply(list)
    return {question.strip(): answers.get(sample_id, [])[:5 * NUMBER_OF_EVIDENCE]
            for sample_id, question in zip(questions['Sample_ID'], questions['Question'])}


def load_answers(benchmark):
    """One row per (question, answer): its label, our features and every baseline."""
    answers = pd.read_csv(log_path(benchmark, '_finalanswer')).rename(columns={'Final_Answer_ID': 'Final_Answer_Log_ID'})
    answers['label'] = answers['Accuracy'].astype(str).str.lower().eq('true').astype(int)
    answers['benchmark'] = benchmark

    # Our features: one column per (feature, evidence step).
    evidence = pd.read_csv(log_path(benchmark, '_evidence'))
    evidence = evidence.pivot(index=KEY, columns='Evidence_Number', values=EVIDENCE_COLUMNS)
    evidence.columns = [f'{name}_{step}' for name, step in evidence.columns]

    # The step column is Evidence_ID in the first runs and Evidence_Number since.
    samples = pd.read_csv(log_path(benchmark, '_samples'),
                          usecols=lambda column: column in KEY + ['Evidence_ID', 'Evidence_Number', 'Token_Count',
                                                                  'Last_Layer_Representations'] + LOGIT_COLUMNS)
    samples = samples.rename(columns={'Evidence_ID': 'Evidence_Number'})

    # SC-10: this answer's share of the question's step 0 samples.
    originals = samples[samples['Evidence_Number'] == 0]
    self_consistency = originals.groupby(KEY).size().div(originals.groupby('Sample_ID').size(), level='Sample_ID')

    # The baselines: the mean over the rows the scoring pass filled for this answer.
    scored = samples[samples['Sequence_Probability'].notna()]
    baselines = scored.groupby(KEY)[LOGIT_COLUMNS + ['Token_Count']].mean()
    baselines['representation'] = scored.groupby(KEY)['Last_Layer_Representations'].apply(
        lambda texts: np.mean([json.loads(text) for text in texts], axis=0))

    data = (answers.join(evidence, on=KEY)
                   .join(self_consistency.rename('SC-10'), on=KEY)
                   .join(baselines, on=KEY))

    # SC-Budget: this answer's share of the budget run's samples of the same question.
    question = pd.read_csv(log_path(benchmark, ''), usecols=['Sample_ID', 'Question']).set_index('Sample_ID')['Question']
    budget = budget_answers(benchmark)
    data['SC-Budget'] = [np.mean([str(other).strip() == str(answer).strip() for other in budget[text.strip()]])
                         if budget.get(text.strip()) else np.nan
                         for text, answer in zip(data['Sample_ID'].map(question), data['Compared_Final_Answer'])]

    print(f'{benchmark}: {data["Sample_ID"].nunique()} questions, {len(data)} answers, {data["label"].mean():.0%} right')
    return data


def feature_matrix(data, feature_set):
    columns = FEATURE_SETS[feature_set]
    if columns == 'representation':
        width = len(data['representation'].dropna().iloc[0])
        return np.stack([vector if isinstance(vector, np.ndarray) else np.full(width, np.nan)
                         for vector in data['representation']])
    return data[columns].to_numpy(dtype=float)


def fit_and_predict(train, test, feature_set):
    """The logistic regression's probability that each test answer is right."""
    model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=10000))
    model.fit(feature_matrix(train, feature_set), train['label'])
    return model.predict_proba(feature_matrix(test, feature_set))[:, 1]


def expected_calibration_error(labels, confidence, bins=10):
    """Over equal count bins, as in the paper's tables; empty bins are skipped."""
    edges = np.unique(np.quantile(confidence, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return np.nan
    index = np.clip(np.searchsorted(edges, confidence, side='left'), 1, None) - 1
    counts = np.bincount(index, minlength=len(edges) - 1)
    filled = counts > 0
    mean_confidence = np.bincount(index, confidence, len(edges) - 1)[filled] / counts[filled]
    accuracy = np.bincount(index, labels, len(edges) - 1)[filled] / counts[filled]
    return float(np.mean(np.abs(mean_confidence - accuracy)))


def measure(held_out, method, labels, confidence):
    """One result row.  A score that is not a probability is rescaled to [0, 1] for the ECE only."""
    labels, confidence = np.asarray(labels), np.asarray(confidence, dtype=float)
    kept = ~np.isnan(confidence)
    labels, confidence = labels[kept], confidence[kept]
    row = {'held_out': held_out, 'method': method, 'count': len(labels),
           'minority': int(min(labels.sum(), len(labels) - labels.sum())),
           'roc_auc': np.nan, 'roc_auc_sd': np.nan, 'ece': np.nan}
    if row['minority'] == 0:
        return row

    row['roc_auc'] = roc_auc_score(labels, confidence)
    random = np.random.default_rng(42)
    draws = [random.integers(0, len(labels), len(labels)) for _ in range(BOOTSTRAP_DRAWS)]
    row['roc_auc_sd'] = np.std([roc_auc_score(labels[draw], confidence[draw])
                                for draw in draws if 0 < labels[draw].sum() < len(draw)])

    low, high = confidence.min(), confidence.max()
    if (low < 0 or high > 1) and high > low:
        confidence = (confidence - low) / (high - low)
    row['ece'] = expected_calibration_error(labels, confidence)
    return row


if __name__ == '__main__':
    data = pd.concat([load_answers(benchmark) for benchmark in BENCHMARKS
                      if os.path.exists(log_path(benchmark, '_finalanswer'))], ignore_index=True)

    rows = []
    for held_out, group in HELD_OUT_GROUPS.items():
        test = data[data['benchmark'].isin(group)]
        train = data[~data['benchmark'].isin(group)]
        for feature_set in FEATURE_SETS:
            rows.append(measure(held_out, feature_set, test['label'], fit_and_predict(train, test, feature_set)))
        for name, confidence in UNTRAINED.items():
            rows.append(measure(held_out, name, test['label'], confidence(test)))
    results = pd.DataFrame(rows)

    # The main average: every held out group with enough of the rarer class, counted once.
    counted = results[results['method'] == 'Distributional'].query('minority >= @MINORITY_FLOOR')['held_out']
    average = (results[results['held_out'].isin(counted)].groupby('method', sort=False)[['roc_auc', 'ece']].mean()
               .reset_index().assign(held_out='MAIN AVERAGE'))
    results = pd.concat([results, average], ignore_index=True).astype({'count': 'Int64', 'minority': 'Int64'})

    os.makedirs(OUT_DIRECTORY, exist_ok=True)
    results.to_csv(f'{OUT_DIRECTORY}/held_out_results.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_rows', None, 'display.float_format', '{:.3f}'.format):
        print(results.to_string(index=False))
    print(f'MAIN AVERAGE over: {", ".join(counted)}')
    print(f'wrote {OUT_DIRECTORY}/held_out_results.csv')
