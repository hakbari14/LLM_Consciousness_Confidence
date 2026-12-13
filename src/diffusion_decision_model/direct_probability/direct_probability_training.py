"""A confidence for every answer a question received, trained on the direct probability runs.

One sample is a (question, answer) pair, and its label is whether that answer is right.

The run splits each response's reasoning into nv parts.  After the first k parts (k = 0 is the
bare question) it closes the reasoning, asks for the final answer, and logs the mean probability
of the tokens the model wrote when that answer is the response's own, and 0 when it is not
(Final_Answer_Prob), with its change from step k - 1 (Evidence_Gain_Prob).  An answer's features
are these two at every step, averaged over the step 0 responses that gave the answer.

A further feature set is the question's own representation, the mean last layer hidden state
over the prompt; it is the same for every answer of a question.

The baselines, SC-10, SC-Budget, the fitting and the scoring are those of
distributional_training.py, and its functions are used here.

    python -m src.diffusion_decision_model.direct_probability.direct_probability_training 5
"""

import os
import sys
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
from src.diffusion_decision_model.distributional.distributional_training import (
    LOG_DIRECTORY, MODEL, RUN_NUMBER, BENCHMARKS, HELD_OUT_GROUPS, MINORITY_FLOOR, MAX_ITER, TABLE_WIDTH,
    SWITCHES, SAMPLES_PER_QUESTION, KEY, LOGIT_COLUMNS, UNTRAINED as BASELINES, METHOD_CONTENTS as BASELINE_CONTENTS,
    budget_answers, expected_calibration_error, measure, table, main_average)


# The number of evidence steps, from the command line: the run has 5, 15 and 25.
NUMBER_OF_EVIDENCE = int(sys.argv[1]) if len(sys.argv) > 1 else 5
OUT_DIRECTORY = f'src/diffusion_decision_model/direct_probability/results/{MODEL}/nv_{NUMBER_OF_EVIDENCE}'

EVIDENCE_COLUMNS = ['Final_Answer_Prob', 'Evidence_Gain_Prob']
EVIDENCE_FEATURES = [f'{name}_{step}' for step in range(NUMBER_OF_EVIDENCE) for name in EVIDENCE_COLUMNS]
LAST_STEP = f'Final_Answer_Prob_{NUMBER_OF_EVIDENCE - 1}'

# The trained feature sets: column names, or the name of a hidden state vector column.
FEATURE_SETS = {'Direct-Prob': EVIDENCE_FEATURES,
                'PromptRep': 'prompt_representation',
                'Logit_Feat': LOGIT_COLUMNS,
                'LastRep': 'representation'}

# The untrained confidences, larger meaning more likely right.
UNTRAINED = {'Direct-Prob-Last': lambda data: data[LAST_STEP], **BASELINES}

STEPS = f'at each step 0-{NUMBER_OF_EVIDENCE - 1}'
METHOD_CONTENTS = {
    'Direct-Prob': f"Final_Answer_Prob, Evidence_Gain_Prob {STEPS}, mean over the answer's responses",
    'PromptRep': 'mean last layer hidden state of the prompt (the same for every answer of a question)',
    'Logit_Feat': BASELINE_CONTENTS['Logit_Feat'],
    'LastRep': BASELINE_CONTENTS['LastRep'],
    'Direct-Prob-Last': f"untrained: Final_Answer_Prob at the last step {NUMBER_OF_EVIDENCE - 1}",
    **{method: BASELINE_CONTENTS[method] for method in BASELINES}}


def log_path(benchmark, table):
    """One of the run's four tables: '' (questions), '_finalanswer', '_evidence' or '_samples'."""
    return (f'{LOG_DIRECTORY}/direct_probability/{benchmark}/{MODEL}/run_{RUN_NUMBER}'
            f'/direct_probability_diffusion_decision_model_{benchmark}_nv_{NUMBER_OF_EVIDENCE}{table}.csv')


def vector(text):
    """A logged hidden state, or nan where the scoring pass left none."""
    return np.array(json.loads(text)) if isinstance(text, str) and text.startswith('[') else np.nan


def load_answers(benchmark):
    """One row per (question, answer): its label, our features and every baseline."""
    # Read as text, as the budget run's answers are, so the two compare equal.
    answers = pd.read_csv(log_path(benchmark, '_finalanswer'), dtype={'Final_Answer': str, 'Compared_Final_Answer': str}).rename(
        columns={'Final_Answer_ID': 'Final_Answer_Log_ID'})
    answers['label'] = answers['Accuracy'].astype(str).str.lower().eq('true').astype(int)
    answers['benchmark'] = benchmark

    # Our features: at each step, the mean over the answer's responses.
    evidence = pd.read_csv(log_path(benchmark, '_evidence'), usecols=KEY + ['Evidence_Number'] + EVIDENCE_COLUMNS)
    evidence = evidence.groupby(KEY + ['Evidence_Number'])[EVIDENCE_COLUMNS].mean().unstack()
    evidence.columns = [f'{name}_{step}' for name, step in evidence.columns]

    # SC-10: this answer's share of the question's ten responses.  Only readable, finished
    # responses are logged, so an unreadable or cut off one counts against.
    samples = pd.read_csv(log_path(benchmark, '_samples'),
                          usecols=KEY + ['Token_Count', 'Last_Layer_Representations'] + LOGIT_COLUMNS)
    self_consistency = samples.groupby(KEY).size() / SAMPLES_PER_QUESTION

    # The baselines: the mean over the answer's responses that the scoring pass filled.
    scored = samples[samples['Sequence_Probability'].notna()].copy()
    scored['Loss_Per_Token'] = scored['Completion_Loss'] / scored['Token_Count'].where(scored['Token_Count'] > 0)
    baselines = scored.groupby(KEY)[LOGIT_COLUMNS + ['Loss_Per_Token']].mean()
    baselines['representation'] = scored.groupby(KEY)['Last_Layer_Representations'].apply(
        lambda texts: np.mean([json.loads(text) for text in texts], axis=0))

    data = (answers.join(evidence, on=KEY)
                   .join(self_consistency.rename('SC-10'), on=KEY)
                   .join(baselines, on=KEY))

    questions = pd.read_csv(log_path(benchmark, ''), usecols=['Sample_ID', 'Question', 'Prompt_Last_Layer_Representations'])
    questions = questions.set_index('Sample_ID')
    data['prompt_representation'] = data['Sample_ID'].map(questions['Prompt_Last_Layer_Representations'].map(vector))

    # SC-Budget: this answer's share of the budget run's first 5 nv samples of the same question.
    budget = budget_answers(benchmark, 5 * NUMBER_OF_EVIDENCE)
    data['SC-Budget'] = [np.mean([str(other).strip() == str(answer).strip() for other in budget[text.strip()]])
                         if budget.get(text.strip()) else np.nan
                         for text, answer in zip(data['Sample_ID'].map(questions['Question']), data['Compared_Final_Answer'])]

    print(f'{benchmark}: {data["Sample_ID"].nunique()} questions, {len(data)} answers, {data["label"].mean():.0%} right')
    return data


def feature_matrix(data, feature_set):
    columns = FEATURE_SETS[feature_set]
    if isinstance(columns, str):
        width = len(data[columns].dropna().iloc[0])
        return np.stack([vector if isinstance(vector, np.ndarray) else np.full(width, np.nan)
                         for vector in data[columns]])
    return data[columns].to_numpy(dtype=float)


def fit_and_predict(train, test, feature_set, standardize, class_weight):
    """The probability that each test answer is right, and whether the fit converged.

    A missing feature becomes its training mean; the scale, when set, is the training rows' too.
    """
    model = make_pipeline(SimpleImputer(), *([StandardScaler()] if standardize else []),
                          LogisticRegression(max_iter=MAX_ITER, random_state=42, class_weight=class_weight))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=ConvergenceWarning)
        model.fit(feature_matrix(train, feature_set), train['label'])
    converged = bool(np.all(model[-1].n_iter_ < MAX_ITER))
    return model.predict_proba(feature_matrix(test, feature_set))[:, 1], converged


def header(data, feature_set = None):
    """What the file holds: the setting, the features (of one feature set, or of every method),
    the held out groups and the benchmarks."""
    counts = data.groupby('benchmark', sort=False).agg(questions=('Sample_ID', 'nunique'), answers=('label', 'size'),
                                                         right=('label', 'mean'))
    labels, confidence = data['label'].to_numpy(), data['SC-10'].to_numpy()
    lines = [f'direct probability DDM, {MODEL}, nv {NUMBER_OF_EVIDENCE}, run {RUN_NUMBER}',
             'one sample per (question, answer); its label is whether that answer is right',
             'trained methods: logistic regression, trained on every group but the one held out, fitted four ways:',
             '    standardize False / True, class weight none / balanced']
    if feature_set:
        lines += [f'features of {feature_set}: {METHOD_CONTENTS[feature_set]}']
    else:
        lines += ['', 'methods:'] + [f'    {method:<26}{contents}' for method, contents in METHOD_CONTENTS.items()]
    lines += ['', 'held out groups:']
    lines += [f'    {name:<27}{", ".join(group)}' for name, group in HELD_OUT_GROUPS.items()]
    lines += ['', 'benchmarks:']
    lines += [f'    {name:<12}{row.questions:>6.0f} questions {row.answers:>6.0f} answers {row.right:>5.0%} right'
              for name, row in counts.iterrows()]
    lines += ['', 'self consistency confidence (SC-10), every benchmark pooled, nothing held out', '-' * TABLE_WIDTH,
              f'Accuracy : {labels.mean():.4f}',
              f'ROC : {roc_auc_score(labels, confidence):.4f}',
              f'ECE : {expected_calibration_error(labels, confidence):.4f}', '-' * TABLE_WIDTH]
    return '\n'.join(lines)


if __name__ == '__main__':
    data = pd.concat([load_answers(benchmark) for benchmark in BENCHMARKS
                      if os.path.exists(log_path(benchmark, '_finalanswer'))], ignore_index=True)

    # Every group's rows: each trained feature set, then the untrained confidences.
    rows = []
    for held_out, group in HELD_OUT_GROUPS.items():
        test = data[data['benchmark'].isin(group)]
        train = data[~data['benchmark'].isin(group)]
        for feature_set in FEATURE_SETS:
            for standardize, class_weight in SWITCHES:
                probability, converged = fit_and_predict(train, test, feature_set, standardize, class_weight)
                rows.append({**measure(held_out, feature_set, test['label'], probability), 'scaled': str(standardize),
                             'weight': class_weight or 'none', 'fit': 'ok' if converged else 'STOP', 'train': len(train)})
        for name, confidence in UNTRAINED.items():
            rows.append({**measure(held_out, name, test['label'], confidence(test)),
                         'scaled': '-', 'weight': '-', 'fit': 'ok', 'train': 0})

    # The main average counts every benchmark once: the domains held out together, and a
    # benchmark held out alone only when it has enough of the rarer class.
    counted = [held_out for held_out, group in HELD_OUT_GROUPS.items()
               if len(group) > 1 or next(row for row in rows if row['held_out'] == held_out)['minority'] >= MINORITY_FLOOR]

    os.makedirs(OUT_DIRECTORY, exist_ok=True)
    for feature_set in FEATURE_SETS:
        methods = [feature_set] + list(UNTRAINED)
        file_rows = [row for row in rows if row['method'] in methods]
        sections = [header(data, feature_set)]
        for held_out, group in HELD_OUT_GROUPS.items():
            if len(group) > 1:
                sections.append(f'\n\nheld out as a domain: {held_out}')
            sections.append(table(feature_set, ",".join(group), [row for row in file_rows if row['held_out'] == held_out]))
        sections += [f"\n\nMAIN AVERAGE, over these {len(counted)} held out groups: {', '.join(counted)}",
                     'every benchmark counted exactly once, the domains held out together,',
                     f'and only groups carrying at least {MINORITY_FLOOR} of the rarer class', '',
                     main_average(file_rows, counted).to_string(index=False, float_format='{:.3f}'.format)]
        path = f'{OUT_DIRECTORY}/ablation_{feature_set}.txt'
        with open(path, 'w') as output:
            output.write('\n'.join(sections) + '\n')
        print(f'wrote {path}')

    # Every method side by side, the trained ones in the reported setting (unscaled, no class
    # weight): the main average, then each held out group's ROC and ECE.
    reported = [row for row in rows if row['scaled'] in ('False', '-') and row['weight'] in ('none', '-')]
    average = main_average(reported, counted)
    by_group = pd.DataFrame(reported).set_index(['method', 'held_out'])
    sections = [header(data),
                f"\n\nMAIN AVERAGE of every method, over these {len(counted)} held out groups: {', '.join(counted)}",
                'trained methods shown unscaled with no class weight, the setting the paper reports', '',
                average.to_string(index=False, float_format='{:.3f}'.format)]
    for metric in ['roc_auc', 'ece']:
        per_group = by_group[metric].unstack().reindex(index=average['method'], columns=list(HELD_OUT_GROUPS))
        sections += [f'\n\n{metric} of every method, per held out group:', '',
                     per_group.to_string(float_format='{:.3f}'.format)]
    path = f'{OUT_DIRECTORY}/ablation_all_methods.txt'
    with open(path, 'w') as output:
        output.write('\n'.join(sections) + '\n')
    print(f'wrote {path}')
    print('\n'.join(sections[1:5]))
