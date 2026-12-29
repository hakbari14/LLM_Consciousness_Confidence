"""A confidence for every answer a question received, trained on the distributional runs.

One sample is a (question, answer) pair, and its label is whether that answer is right.
A question with three different answers gives three samples.

Features of our method, one per evidence step, from the run's evidence table:
    Final_Answer_Prob, Evidence_Gain, Cross_Answer_Attraction, Attraction_Gain,
    and Final_Answer_Loss, Evidence_Gain_Loss
Their per token version, rebuilt from the samples table as an ablation:
    Final_Answer_Loss_Mean, Evidence_Gain_Loss_Mean
Baselines read from the samples table, averaged over the rows of the answer that the
scoring pass filled (up to ten per answer):
    loss, sequence probability, entropy, and the last layer's representation
Self consistency, per answer: the share of the question's ten step 0 samples that gave this
answer, where an unreadable or cut off sample counts against, as SC-10-Agree does in the
CoT-EIG trainer (SC-10); and the share of the budget run's first 5 nv logged samples (SC-Budget),
which left out the unreadable ones and kept cut off ones whose answer could be read.

Fitting and scoring follow diffusion_decision_model_training.py: four fits per feature set
(standardized or not, class weight none or balanced), missing features filled with the
training mean, ROC on the raw score, ECE over equal count bins after a score that is not a
probability is rescaled to [0, 1], and a 50 draw bootstrap of the held out answers.

Every benchmark group is held out in turn: trained on the rest, scored on it.
One file per feature set, ablation_<feature set>.txt, in the layout of the CoT-EIG
ablation files: a table per held out group, then the main average.

    python -m src.diffusion_decision_model.distributional.distributional_training
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning


LOG_DIRECTORY = '/home/hr_akbari/research/LLM_Consciousness_Confidence/logs/diffusion_decision_model'
# The older runs' files (the budget run among them) are links into the Hugging Face copy of
# the logs, and the folder they point to was not copied; the files themselves are here.
LOG_BLOBS = os.path.expanduser('~/.cache/huggingface/hub/datasets--hakbari--confidence_evidence_information_gain/blobs')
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
MAX_ITER = 10000
TABLE_WIDTH = 131

# (standardize, class weight) of each fit, as in the CoT-EIG trainer.  The first is the
# setting the paper reports, and the one the all methods report shows.
SWITCHES = [(False, None), (False, 'balanced'), (True, None), (True, 'balanced')]

# The run samples this many responses per question at step 0.
SAMPLES_PER_QUESTION = 10

# One (question, answer) pair.
KEY = ['Sample_ID', 'Final_Answer_Log_ID']

EVIDENCE_COLUMNS = ['Final_Answer_Prob', 'Evidence_Gain', 'Cross_Answer_Attraction', 'Attraction_Gain']
LOSS_COLUMNS = ['Final_Answer_Loss', 'Evidence_Gain_Loss']
LOSS_MEAN_COLUMNS = ['Final_Answer_Loss_Mean', 'Evidence_Gain_Loss_Mean']
LOGIT_COLUMNS = ['Completion_Loss', 'Sequence_Probability', 'Length_Normalized_Sequence_Probability',
                 'Entropy', 'Mean_Entropy']


def step_columns(names):
    return [f'{name}_{step}' for step in range(NUMBER_OF_EVIDENCE) for name in names]


# The trained feature sets: column names, or 'representation' for the hidden state vector.
FEATURE_SETS = {'Distributional': step_columns(EVIDENCE_COLUMNS),
                'Dist-Prob': step_columns(['Final_Answer_Prob', 'Evidence_Gain']),
                'Dist-Attraction': step_columns(['Cross_Answer_Attraction', 'Attraction_Gain']),
                'Dist-Loss': step_columns(LOSS_COLUMNS),
                'Distributional+Loss': step_columns(EVIDENCE_COLUMNS + LOSS_COLUMNS),
                'Dist-Loss-Mean': step_columns(LOSS_MEAN_COLUMNS),
                'Distributional+Loss-Mean': step_columns(EVIDENCE_COLUMNS + LOSS_MEAN_COLUMNS),
                'Logit_Feat': LOGIT_COLUMNS,
                'LastRep': 'representation'}

# The untrained confidences, turned so that larger means more likely right.
UNTRAINED = {'SC-10': lambda data: data['SC-10'],
             'SC-Budget': lambda data: data['SC-Budget'],
             'Sum-Loss': lambda data: -data['Completion_Loss'],
             'Mean-Loss': lambda data: -data['Loss_Per_Token'],
             'Sum-Ent': lambda data: -data['Entropy'],
             'Mean-Ent': lambda data: -data['Mean_Entropy'],
             'Mean-Prob': lambda data: data['Length_Normalized_Sequence_Probability']}


# What each method reads, written next to its name in the results file.
STEPS = 'at each step 0-4'
METHOD_CONTENTS = {
    'Distributional': f'Final_Answer_Prob, Evidence_Gain, Cross_Answer_Attraction, Attraction_Gain {STEPS}',
    'Dist-Prob': f'Final_Answer_Prob, Evidence_Gain {STEPS}',
    'Dist-Attraction': f'Cross_Answer_Attraction, Attraction_Gain {STEPS}',
    'Dist-Loss': f'Final_Answer_Loss, Evidence_Gain_Loss {STEPS}',
    'Distributional+Loss': f'all six evidence features {STEPS}',
    'Dist-Loss-Mean': f'Final_Answer_Loss_Mean, Evidence_Gain_Loss_Mean (the loss per token) {STEPS}',
    'Distributional+Loss-Mean': f'the four evidence features and the two per token losses {STEPS}',
    'Logit_Feat': 'loss, sequence probability, length normalized probability, entropy, mean entropy of the step 0 responses',
    'LastRep': "mean last layer hidden state of the step 0 responses",
    'SC-10': "untrained: share of the question's ten step 0 responses that gave this answer",
    'SC-Budget': "untrained: share of the budget run's first 5 nv logged responses that gave this answer",
    'Sum-Loss': 'untrained: minus the summed loss',
    'Mean-Loss': 'untrained: minus the loss per token',
    'Sum-Ent': 'untrained: minus the summed entropy',
    'Mean-Ent': 'untrained: minus the entropy per token',
    'Mean-Prob': 'untrained: length normalized sequence probability'}


def log_path(benchmark, table):
    """One of the run's four tables: '' (questions), '_finalanswer', '_evidence' or '_samples'."""
    return (f'{LOG_DIRECTORY}/distributional/{benchmark}/{MODEL}/run_{RUN_NUMBER}'
            f'/distributional_diffusion_decision_model_{benchmark}_nv_{NUMBER_OF_EVIDENCE}{table}.csv')


def readable(path):
    """The file, or the blob a link points to when the link's own target is missing."""
    if os.path.islink(path) and not os.path.exists(path):
        return f'{LOG_BLOBS}/{os.path.basename(os.readlink(path))}'
    return path


def budget_answers(benchmark, count=5 * NUMBER_OF_EVIDENCE):
    """{question: the budget run's first count answers}, or {} when the budget run is not readable.

    The budget run samples answers from the bare question.  It is matched on the question
    text, because the two runs number their questions differently.
    """
    path = f'{LOG_DIRECTORY}/{benchmark}/{MODEL}/run_2/budget_matched_self_consistency_{benchmark}'
    questions_file, samples_file = readable(f'{path}.csv'), readable(f'{path}_samples.csv')
    if not os.path.exists(samples_file):
        return {}

    questions = pd.read_csv(questions_file, dtype=str, usecols=['Sample_ID', 'Question'])
    samples = pd.read_csv(samples_file, dtype=str, usecols=['Parent_ID', 'Compared_Final_Answer'])
    answers = samples.groupby('Parent_ID', sort=False)['Compared_Final_Answer'].apply(list)
    return {question.strip(): answers.get(sample_id, [])[:count]
            for sample_id, question in zip(questions['Sample_ID'], questions['Question'])}


def per_token_loss(samples, answers):
    """Final_Answer_Loss and Evidence_Gain_Loss rebuilt per token.  At each step, the mean loss
    per token of the continuations that started from this answer and came back to it; at step 0,
    of its own responses.  The logged ones sum the loss over the tokens, so they mostly measure length."""
    answer_ID = answers.drop_duplicates(['Sample_ID', 'Final_Answer']).set_index(['Sample_ID', 'Final_Answer'])['Final_Answer_Log_ID']
    started_from = answer_ID.reindex(pd.MultiIndex.from_frame(samples[['Sample_ID', 'Final_Answer_On_Create']])).to_numpy()
    returned = samples[started_from == samples['Final_Answer_Log_ID']]
    loss = ((returned['Completion_Loss'] / returned['Token_Count'])
            .groupby([returned[column] for column in KEY + ['Evidence_Number']]).mean()
            .unstack().reindex(columns=range(NUMBER_OF_EVIDENCE)))

    columns = {}
    for step in range(NUMBER_OF_EVIDENCE):
        columns[f'Final_Answer_Loss_Mean_{step}'] = loss[step]
        columns[f'Evidence_Gain_Loss_Mean_{step}'] = loss[step - 1] - loss[step] if step else 0.0
    return pd.DataFrame(columns, index=loss.index)


def load_answers(benchmark):
    """One row per (question, answer): its label, our features and every baseline."""
    # Read as text, as the budget run's answers are, so the two compare equal.
    answers = pd.read_csv(log_path(benchmark, '_finalanswer'), dtype={'Final_Answer': str, 'Compared_Final_Answer': str}).rename(
        columns={'Final_Answer_ID': 'Final_Answer_Log_ID'})
    answers['label'] = answers['Accuracy'].astype(str).str.lower().eq('true').astype(int)
    answers['benchmark'] = benchmark

    # Our features: one column per (feature, evidence step).
    evidence = pd.read_csv(log_path(benchmark, '_evidence'))
    evidence = evidence.pivot(index=KEY, columns='Evidence_Number', values=EVIDENCE_COLUMNS + LOSS_COLUMNS)
    evidence.columns = [f'{name}_{step}' for name, step in evidence.columns]

    # The step column is Evidence_ID in the first runs and Evidence_Number since.
    samples = pd.read_csv(log_path(benchmark, '_samples'), dtype={'Final_Answer_On_Create': str},
                          usecols=lambda column: column in KEY + ['Evidence_ID', 'Evidence_Number', 'Token_Count',
                                                                  'Final_Answer_On_Create', 'Last_Layer_Representations']
                                                 + LOGIT_COLUMNS)
    samples = samples.rename(columns={'Evidence_ID': 'Evidence_Number'})

    # SC-10: this answer's share of the question's ten step 0 samples.  Only readable ones are
    # logged, so an unreadable or cut off sample counts against.
    originals = samples[samples['Evidence_Number'] == 0]
    self_consistency = originals.groupby(KEY).size() / SAMPLES_PER_QUESTION

    # The baselines: the mean over the rows the scoring pass filled for this answer.  The loss
    # per token is taken per response, as the CoT-EIG trainer takes it of its one response.
    scored = samples[samples['Sequence_Probability'].notna()].copy()
    scored['Loss_Per_Token'] = scored['Completion_Loss'] / scored['Token_Count'].where(scored['Token_Count'] > 0)
    baselines = scored.groupby(KEY)[LOGIT_COLUMNS + ['Token_Count', 'Loss_Per_Token']].mean()
    baselines['representation'] = scored.groupby(KEY)['Last_Layer_Representations'].apply(
        lambda texts: np.mean([json.loads(text) for text in texts], axis=0))

    data = (answers.join(evidence, on=KEY)
                   .join(self_consistency.rename('SC-10'), on=KEY)
                   .join(baselines, on=KEY)
                   .join(per_token_loss(samples, answers), on=KEY))

    # SC-Budget: this answer's share of the budget run's samples of the same question.
    question = pd.read_csv(log_path(benchmark, ''), usecols=['Sample_ID', 'Question']).set_index('Sample_ID')['Question']
    budget = budget_answers(benchmark)
    data['SC-Budget'] = [np.mean([str(other).strip() == str(answer).strip() for other in budget[text.strip()]])
                         if budget.get(text.strip()) else np.nan
                         for text, answer in zip(data['Sample_ID'].map(question), data['Compared_Final_Answer'])]

    print(f'{benchmark}: {data["Sample_ID"].nunique()} questions, {len(data)} answers, {data["label"].mean():.0%} right')
    return data


def feature_matrix(data, columns):
    """The columns as a matrix, or, given one column's name, its hidden state vectors."""
    if isinstance(columns, str):
        width = len(data[columns].dropna().iloc[0])
        return np.stack([vector if isinstance(vector, np.ndarray) else np.full(width, np.nan)
                         for vector in data[columns]])
    return data[columns].to_numpy(dtype=float)


def fit_and_predict(train, test, columns, standardize, class_weight, *, return_coefficients=False):
    """The probability that each test sample is right, and whether the fit converged.

    A missing feature becomes its training mean; the scale, when set, is the training rows' too.
    """
    model = make_pipeline(SimpleImputer(), *([StandardScaler()] if standardize else []),
                          LogisticRegression(max_iter=MAX_ITER, random_state=42, class_weight=class_weight))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=ConvergenceWarning)
        model.fit(feature_matrix(train, columns), train['label'])
    converged = bool(np.all(model[-1].n_iter_ < MAX_ITER))
    probability = model.predict_proba(feature_matrix(test, columns))[:, 1]
    if return_coefficients:
        # SimpleImputer drops columns missing throughout the training split.
        names = model[0].get_feature_names_out(columns)
        return probability, converged, pd.Series(model[-1].coef_[0], index=names)
    return probability, converged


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


def metrics(labels, confidence):
    """(ROC, ECE).  ROC from the raw score; a score that is not a probability is rescaled
    to [0, 1] with (x - min) / (max - min) for the ECE, which leaves the ROC's order alone."""
    roc = roc_auc_score(labels, confidence) if 0 < labels.sum() < len(labels) else np.nan
    low, high = confidence.min(), confidence.max()
    if (low < 0 or high > 1) and high > low:
        confidence = (confidence - low) / (high - low)
    return roc, expected_calibration_error(labels, confidence)


def measure(held_out, method, labels, confidence, questions=None):
    """One table row: the metrics, and their spread when the held out answers are drawn again.
    The draws come from one fixed seed, so every method is redrawn on the same answers.  With
    questions given, whole questions are drawn, each with all its rows."""
    labels, confidence = np.asarray(labels), np.asarray(confidence, dtype=float)
    kept = ~np.isnan(confidence)
    labels, confidence = labels[kept], confidence[kept]
    row = {'held_out': held_out, 'method': method, 'test': len(labels),
           'minority': int(min(labels.sum(), len(labels) - labels.sum())),
           'roc_auc': np.nan, 'roc_auc_sd': np.nan, 'ece': np.nan, 'ece_sd': np.nan}
    if not len(labels):
        return row

    row['roc_auc'], row['ece'] = metrics(labels, confidence)
    random = np.random.default_rng(42)
    if questions is None:
        draws = [random.integers(0, len(labels), len(labels)) for _ in range(BOOTSTRAP_DRAWS)]
    else:
        rows = pd.Series(np.arange(len(labels))).groupby(np.asarray(questions)[kept]).apply(np.array).to_numpy()
        draws = [np.concatenate(rows[random.integers(0, len(rows), len(rows))]) for _ in range(BOOTSTRAP_DRAWS)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        row['roc_auc_sd'], row['ece_sd'] = np.nanstd([metrics(labels[draw], confidence[draw]) for draw in draws], axis=0)
    return row


def table(feature_set, held_out_name, rows, target='answer'):
    """One held out group's table, in the layout of the CoT-EIG ablation files."""
    lines = ['', '=' * TABLE_WIDTH, f"== ablation, features: {feature_set}, held out: {held_out_name}", '=' * TABLE_WIDTH,
             f"{'held out':<20}{'target':>8} {'method':<26}{'scaled':>7}{'weight':>10}{'fit':>5}"
             f"{'train':>7}{'test':>6}{'minority':>9}{'ROC':>8}{'ROCsd':>8}{'ECE':>10}{'ECEsd':>8}",
             '-' * TABLE_WIDTH]
    for row in rows:
        lines.append(f"{held_out_name:<20}{row.get('target', target):>8} {row['method']:<26}{row['scaled']:>7}{row['weight']:>10}{row['fit']:>5}"
                     f"{row['train']:>7}{row['test']:>6}{row['minority']:>9}{row['roc_auc']:>8.3f}{row['roc_auc_sd']:>8.3f}"
                     f"{row['ece']:>10.3f}{row['ece_sd']:>8.3f}")
    lines.append('-' * TABLE_WIDTH)
    return '\n'.join(lines)


def main_average(rows, counted, target='answer'):
    """The mean of every (method, standardize, class weight) over the counted groups.  Each
    group is resampled on its own, so the sd of a mean of k of them is sqrt(sum of sd squared) / k,
    over the groups that have the metric.  A row may name its own target."""
    rows = pd.DataFrame([{'target': target, **row} for row in rows]).query('held_out in @counted')
    keys = ['target', 'method', 'scaled', 'weight']
    average = rows.groupby(keys, sort=False)[['roc_auc', 'ece']].mean()
    for metric in ['roc_auc', 'ece']:
        scored = rows.dropna(subset=[metric])
        average.insert(average.columns.get_loc(metric) + 1, f'{metric}_sd',
                       scored.groupby(keys, sort=False)[f'{metric}_sd'].agg(lambda sd: np.sqrt(np.nansum(sd ** 2)) / len(sd)))
    return average.reset_index().rename(columns={'scaled': 'standardize', 'weight': 'class_weight'})


def header(data, setting, method_contents, feature_set=None, unit='answer'):
    """What the file holds: the setting, the features (of one feature set, or of every method),
    the held out groups and the benchmarks."""
    counts = data.groupby('benchmark', sort=False).agg(questions=('Sample_ID', 'nunique'), samples=('label', 'size'),
                                                         right=('label', 'mean'))
    labels, confidence = data['label'].to_numpy(), data['SC-10'].to_numpy()
    lines = setting + ['trained methods: logistic regression, trained on every group but the one held out, fitted four ways:',
                       '    standardize False / True, class weight none / balanced']
    if feature_set:
        lines += [f'features of {feature_set}: {method_contents[feature_set]}']
    else:
        lines += ['', 'methods:'] + [f'    {method:<26}{contents}' for method, contents in method_contents.items()]
    lines += ['', 'held out groups:']
    lines += [f'    {name:<27}{", ".join(group)}' for name, group in HELD_OUT_GROUPS.items()]
    lines += ['', 'benchmarks:']
    lines += [f'    {name:<12}{row.questions:>6.0f} questions {row.samples:>6.0f} {unit}s {row.right:>5.0%} right'
              for name, row in counts.iterrows()]
    lines += ['', 'self consistency confidence (SC-10), every benchmark pooled, nothing held out', '-' * TABLE_WIDTH,
              f'Accuracy : {labels.mean():.4f}',
              f'ROC : {roc_auc_score(labels, confidence):.4f}',
              f'ECE : {expected_calibration_error(labels, confidence):.4f}', '-' * TABLE_WIDTH]
    return '\n'.join(lines)


def write_reports(data, rows, setting, method_contents, out_directory, unit='answer'):
    """ablation_<feature set>.txt for every trained feature set, and ablation_all_methods.txt."""
    trained = list(dict.fromkeys(row['method'] for row in rows if row['scaled'] != '-'))
    untrained = list(dict.fromkeys(row['method'] for row in rows if row['scaled'] == '-'))

    # The main average counts every benchmark once: the domains held out together, and a
    # benchmark held out alone only when it has enough of the rarer class.
    counted = [held_out for held_out, group in HELD_OUT_GROUPS.items()
               if len(group) > 1 or next(row for row in rows if row['held_out'] == held_out)['minority'] >= MINORITY_FLOOR]

    os.makedirs(out_directory, exist_ok=True)
    for feature_set in trained:
        file_rows = [row for row in rows if row['method'] in [feature_set] + untrained]
        sections = [header(data, setting, method_contents, feature_set, unit)]
        for held_out, group in HELD_OUT_GROUPS.items():
            if len(group) > 1:
                sections.append(f'\n\nheld out as a domain: {held_out}')
            sections.append(table(feature_set, ",".join(group), [row for row in file_rows if row['held_out'] == held_out], unit))
        sections += [f"\n\nMAIN AVERAGE, over these {len(counted)} held out groups: {', '.join(counted)}",
                     'every benchmark counted exactly once, the domains held out together,',
                     f'and only groups carrying at least {MINORITY_FLOOR} of the rarer class', '',
                     main_average(file_rows, counted, unit).to_string(index=False, float_format='{:.3f}'.format)]
        path = f'{out_directory}/ablation_{feature_set}.txt'
        with open(path, 'w') as output:
            output.write('\n'.join(sections) + '\n')
        print(f'wrote {path}')

    # Every method side by side, the trained ones in the reported setting (unscaled, no class
    # weight): the main average, then each held out group's ROC and ECE.
    reported = [row for row in rows if row['scaled'] in ('False', '-') and row['weight'] in ('none', '-')]
    average = main_average(reported, counted, unit)
    by_group = pd.DataFrame(reported).set_index(['method', 'held_out'])
    sections = [header(data, setting, method_contents, unit=unit),
                f"\n\nMAIN AVERAGE of every method, over these {len(counted)} held out groups: {', '.join(counted)}",
                'trained methods shown unscaled with no class weight, the setting the paper reports', '',
                average.to_string(index=False, float_format='{:.3f}'.format)]
    for metric in ['roc_auc', 'ece']:
        per_group = by_group[metric].unstack().reindex(index=average['method'], columns=list(HELD_OUT_GROUPS))
        sections += [f'\n\n{metric} of every method, per held out group:', '',
                     per_group.to_string(float_format='{:.3f}'.format)]
    path = f'{out_directory}/ablation_all_methods.txt'
    with open(path, 'w') as output:
        output.write('\n'.join(sections) + '\n')
    print(f'wrote {path}')
    print('\n'.join(sections[1:5]))


if __name__ == '__main__':
    data = pd.concat([load_answers(benchmark) for benchmark in BENCHMARKS
                      if os.path.exists(log_path(benchmark, '_finalanswer'))], ignore_index=True)

    # Every group's rows: each trained feature set, then the untrained confidences.
    rows = []
    for held_out, group in HELD_OUT_GROUPS.items():
        test = data[data['benchmark'].isin(group)]
        train = data[~data['benchmark'].isin(group)]
        for feature_set, columns in FEATURE_SETS.items():
            for standardize, class_weight in SWITCHES:
                probability, converged = fit_and_predict(train, test, columns, standardize, class_weight)
                rows.append({**measure(held_out, feature_set, test['label'], probability), 'scaled': str(standardize),
                             'weight': class_weight or 'none', 'fit': 'ok' if converged else 'STOP', 'train': len(train)})
        for name, confidence in UNTRAINED.items():
            rows.append({**measure(held_out, name, test['label'], confidence(test)),
                         'scaled': '-', 'weight': '-', 'fit': 'ok', 'train': 0})

    setting = [f'distributional DDM, {MODEL}, nv {NUMBER_OF_EVIDENCE}, run {RUN_NUMBER}',
               'one sample per (question, answer); its label is whether that answer is right']
    write_reports(data, rows, setting, METHOD_CONTENTS, OUT_DIRECTORY)
