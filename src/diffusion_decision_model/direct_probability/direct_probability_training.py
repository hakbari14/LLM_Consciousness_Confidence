"""A confidence for one response, trained on the direct probability runs.

The run splits each response's reasoning into nv parts.  After the first k parts (k = 0 is the
bare question) it closes the reasoning, puts the response's own answer after "\\boxed{", and logs
the loss the model gives that answer, -log P(answer | first k parts) (Final_Answer_Loss), with its
drop since step k - 1 (Evidence_Gain_Loss; at step 0 it is the loss itself).  The IG features
(direct_probability_feature_extractor.py) summarize the drops at steps 1 onward.

The target is what one training row stands for:
    response  DP-Response: one row per response, its own features and label
    answer    one row per (question, answer), averaged over the responses that gave the answer:
              DP-Answer-AvgThenFeat averages their gains, then computes the IG features
              DP-Answer-FeatThenAvg computes each response's IG features, then averages them
All are scored on single responses, each with its own features and labelled by whether its answer
is right, so the confidence needs one chain of thought.  SC-10 and SC-Budget need many chains; they
are shown for reference only.

Two tests:
    held out groups  trained on the other benchmark groups, scored on the one left out
                     (ablation_*.txt, the reports of distributional_training.py)
    hold-out         for each benchmark, trained on 80% of its questions, scored on the other 20%,
                     over HOLD_OUT_SPLITS random splits (hold_out.txt)
Both score each benchmark on its own and then average: over all of them pooled, the benchmark's
name alone reaches a ROC of 0.73, as some benchmarks are easier than others.

An L1 method keeps the features an L1 fit on its training rows gives a weight;
feature_importance_{method}.txt lists those weights.

    python -m src.diffusion_decision_model.direct_probability.direct_probability_training 10
"""

import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from src.diffusion_decision_model.distributional.distributional_training import (
    LOG_DIRECTORY, MODEL, BENCHMARKS, HELD_OUT_GROUPS, MAX_ITER, SWITCHES, SAMPLES_PER_QUESTION, KEY,
    LOGIT_COLUMNS, UNTRAINED as BASELINES, METHOD_CONTENTS as BASELINE_CONTENTS,
    budget_answers, fit_and_predict, measure, metrics, write_reports)


# Run 6 is the first to log the IG features of every response.
RUN_NUMBER = 6
# From the command line: the number of evidence steps (run 6 has 10, 20 and 30).
NUMBER_OF_EVIDENCE = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT_DIRECTORY = f'src/diffusion_decision_model/direct_probability/results/{MODEL}/run_{RUN_NUMBER}/nv_{NUMBER_OF_EVIDENCE}'

HOLD_OUT_SPLITS = 20
# The strength of the L1 fit; the ROC is flat from 0.03 to 1, and 0.03 keeps the fewest features.
L1_C = 0.03
JOBS = 20

EVIDENCE_COLUMNS = ['Final_Answer_Loss', 'Evidence_Gain_Loss']
EVIDENCE_FEATURES = [f'{name}_{step}' for step in range(NUMBER_OF_EVIDENCE) for name in EVIDENCE_COLUMNS]
IG_FEATURES = ['Total_IG', 'Mean_IG', 'Std_IG', 'Max_IG', 'Min_IG', 'IG_Entropy', 'Effective_Number', 'Top_3_IG_Ratio',
               'Early_IG', 'Middle_IG', 'Late_IG', 'IG_Slope', 'IG_Variance', 'Negative_IG_Ratio', 'IG_Sign_Changes',
               'Linear_Fit_R2', 'IG_Autocorrelation_Lag_1']
# Left out of the L1 fit, which would split a weight between copies: the mean is the total over
# the number of steps, and the gain at step 0 is the loss at step 0.
COPIES = ['Mean_IG', 'Evidence_Gain_Loss_0']

DP_FEATURES = EVIDENCE_FEATURES + IG_FEATURES
L1_FEATURES = [name for name in DP_FEATURES if name not in COPIES]

FEATURE_SETS = {'DP-Answer-AvgThenFeat': DP_FEATURES,
                'DP-Answer-AvgThenFeat-L1': L1_FEATURES,
                'DP-Answer-FeatThenAvg': DP_FEATURES,
                'DP-Answer-FeatThenAvg-L1': L1_FEATURES,
                'DP-Response': DP_FEATURES,
                'DP-Response-L1': L1_FEATURES,
                'Logit_Feat-Answer': LOGIT_COLUMNS,
                'Logit_Feat-Response': LOGIT_COLUMNS}
# What a training row of each method stands for; the baselines are not trained.
TARGETS = {**{method: 'answer' if '-Answer' in method else 'response' for method in FEATURE_SETS},
           **{method: '-' for method in BASELINES}}

METHOD_CONTENTS = {
    'DP-Answer-AvgThenFeat': "one training row per answer: average the gains of its responses, then compute the IG features",
    'DP-Answer-AvgThenFeat-L1': 'DP-Answer-AvgThenFeat with only the features an L1 fit on the training rows keeps',
    'DP-Answer-FeatThenAvg': "one training row per answer: compute the IG features of each response, then average them",
    'DP-Answer-FeatThenAvg-L1': 'DP-Answer-FeatThenAvg with only the features an L1 fit on the training rows keeps',
    'DP-Response': 'one training row per response, with its own features',
    'DP-Response-L1': 'DP-Response with only the features an L1 fit on the training rows keeps',
    'Logit_Feat-Answer': 'one training row per answer: the features of Logit_Feat-Response, averaged over its responses',
    'Logit_Feat-Response': 'one training row per response: its loss, sequence probability, length normalized probability, entropy, mean entropy',
    **{method: BASELINE_CONTENTS[method] for method in BASELINES}}

SETTING = [f'direct probability DDM, {MODEL}, nv {NUMBER_OF_EVIDENCE}, run {RUN_NUMBER}',
           'target: what one training row stands for, a response or an answer (the average of its responses)',
           'every method is scored on single responses; the label is whether the response is right',
           f'features of the DP methods: Final_Answer_Loss, Evidence_Gain_Loss at each step 0-{NUMBER_OF_EVIDENCE - 1}, and the IG features: '
           + ', '.join(IG_FEATURES)]


def log_path(benchmark, table):
    """One of the run's tables: '' (questions), '_finalanswer', '_evidence' or '_samples'."""
    return (f'{LOG_DIRECTORY}/direct_probability/{benchmark}/{MODEL}/run_{RUN_NUMBER}'
            f'/direct_probability_diffusion_decision_model_{benchmark}_nv_{NUMBER_OF_EVIDENCE}{table}.csv')


def load(benchmark):
    """Three tables: the responses' rows (label, our features, every baseline), and the answers' rows
    (label, features) with the gains averaged first, and with the features averaged."""
    # One column per (feature, evidence step).
    evidence = pd.read_csv(log_path(benchmark, '_evidence'), usecols=KEY + ['Log_Detail_ID', 'Evidence_Number'] + EVIDENCE_COLUMNS)
    evidence = evidence.pivot(index=KEY + ['Log_Detail_ID'], columns='Evidence_Number', values=EVIDENCE_COLUMNS)
    evidence.columns = [f'{name}_{step}' for name, step in evidence.columns]

    # The answers are read as text, as the budget run's are, so the two compare equal.
    data = pd.read_csv(log_path(benchmark, '_samples'), dtype={'Compared_Final_Answer': str},
                       usecols=KEY + ['ID', 'Accuracy', 'Compared_Final_Answer', 'Token_Count'] + LOGIT_COLUMNS + IG_FEATURES)
    data = data.join(evidence, on=KEY + ['ID'])
    data['benchmark'] = benchmark
    data['label'] = data['Accuracy'].astype(str).str.lower().eq('true').astype(int)
    data['Loss_Per_Token'] = data['Completion_Loss'] / data['Token_Count'].where(data['Token_Count'] > 0)

    # SC-10: the share of the question's ten responses that gave this answer.  Only readable,
    # finished responses are logged, so an unreadable or cut off one counts against.
    data['SC-10'] = data.groupby(KEY)['ID'].transform('size') / SAMPLES_PER_QUESTION
    # SC-Budget: this answer's share of the budget run's first 5 nv samples of the same question.
    question = pd.read_csv(log_path(benchmark, ''), usecols=['Sample_ID', 'Question']).set_index('Sample_ID')['Question']
    budget = budget_answers(benchmark, 5 * NUMBER_OF_EVIDENCE)
    data['SC-Budget'] = [np.mean([str(other).strip() == str(answer).strip() for other in budget[text.strip()]])
                         if budget.get(text.strip()) else np.nan
                         for text, answer in zip(data['Sample_ID'].map(question), data['Compared_Final_Answer'])]

    # The two answer tables differ in the IG features only.  Averaging the gains first is what
    # the run logs for an answer; the other is the mean of its responses' features.
    feature_means = data.groupby(KEY + ['benchmark', 'label'], as_index=False)[DP_FEATURES + LOGIT_COLUMNS].mean()
    logged = pd.read_csv(log_path(benchmark, '_finalanswer'), usecols=['Sample_ID', 'Final_Answer_ID'] + IG_FEATURES)
    answers = feature_means.drop(columns=IG_FEATURES).join(logged.set_index(['Sample_ID', 'Final_Answer_ID']), on=KEY)
    return data, answers, feature_means


def l1_weights(train, columns):
    """Each feature's weight in an L1 fit on the scaled training rows; 0 for a feature it drops."""
    model = make_pipeline(SimpleImputer(), StandardScaler(),
                          LogisticRegression(l1_ratio=1, solver='liblinear', C=L1_C, max_iter=MAX_ITER, random_state=42))
    return pd.Series(model.fit(train[columns], train['label'])[-1].coef_[0], index=columns)


def chosen_columns(train, method):
    """The method's features; for the L1 method, those the training rows choose, or all of them
    when they choose none (math500, which has few wrong responses)."""
    columns = FEATURE_SETS[method]
    if not method.endswith('-L1'):
        return columns
    weights = l1_weights(train, columns)
    return list(weights.index[weights != 0]) or columns


def measure_group(held_out, method, test, confidence):
    """measure() on each of the group's benchmarks on its own, averaged into one row."""
    confidence = pd.Series(confidence, index=test.index)
    rows = pd.DataFrame([measure(held_out, method, part['label'], confidence[part.index], part['Sample_ID'])
                         for _, part in test.groupby('benchmark')])
    # The benchmarks are redrawn separately, so the sd of their mean is sqrt(sum of sd squared) / count.
    spread = np.sqrt((rows[['roc_auc_sd', 'ece_sd']] ** 2).sum()) / len(rows)
    return {'held_out': held_out, 'method': method, **rows[['test', 'minority']].sum(),
            **rows[['roc_auc', 'ece']].mean(), **spread}


def training_rows(method, data, answers, feature_means):
    if TARGETS[method] == 'response':
        return data
    return feature_means if 'FeatThenAvg' in method else answers


def held_out_group(data, answers, feature_means, held_out, group):
    """The report rows of every method on one group, trained on the other groups."""
    test = data[data['benchmark'].isin(group)]
    rows = []
    for method in FEATURE_SETS:
        train = training_rows(method, data, answers, feature_means)
        train = train[~train['benchmark'].isin(group)]
        columns = chosen_columns(train, method)
        for standardize, class_weight in SWITCHES:
            probability, converged = fit_and_predict(train, test, columns, standardize, class_weight)
            rows.append({**measure_group(held_out, method, test, probability), 'target': TARGETS[method], 'scaled': str(standardize),
                         'weight': class_weight or 'none', 'fit': 'ok' if converged else 'STOP', 'train': len(train)})
    for method, confidence in BASELINES.items():
        rows.append({**measure_group(held_out, method, test, confidence(test)),
                     'target': TARGETS[method], 'scaled': '-', 'weight': '-', 'fit': 'ok', 'train': 0})
    return rows


def hold_out(data, answers, feature_means, split):
    """One random split of one benchmark's questions: every method's (ROC, ECE) on the 20%, and
    the weights of the L1 methods.  The features are scaled, so that the weights compare."""
    [(train, test)] = GroupShuffleSplit(1, test_size=0.2, random_state=split).split(data, groups=data['Sample_ID'])
    data, test = data.iloc[train], data.iloc[test]
    answers, feature_means = (table[table['Sample_ID'].isin(data['Sample_ID'])] for table in (answers, feature_means))
    confidences = {method: confidence(test).to_numpy() for method, confidence in BASELINES.items()}
    weights = {}
    for method in FEATURE_SETS:
        train = training_rows(method, data, answers, feature_means)
        confidences[method], _ = fit_and_predict(train, test, chosen_columns(train, method), True, None)
        if method.endswith('-L1'):
            weights[method] = l1_weights(train, FEATURE_SETS[method])

    scores = []
    for method in METHOD_CONTENTS:
        confidence = confidences[method]
        known = ~np.isnan(confidence)
        roc, ece = metrics(test['label'].to_numpy()[known], confidence[known])
        scores.append({'benchmark': test['benchmark'].iloc[0], 'split': split, 'method': method, 'roc_auc': roc, 'ece': ece})
    return scores, weights


def write_hold_out(scores):
    """hold_out.txt: every method's mean over the splits, per benchmark and over the benchmarks."""
    sections = SETTING + [f'hold-out: for each benchmark, trained on 80% of its questions, scored on the other 20%, mean of {HOLD_OUT_SPLITS} random splits',
                          'average: the mean over the benchmarks, each counted once; sd: its spread over the splits',
                          'SC-10 and SC-Budget need many responses per question; they are a reference, not a rival', '', 'methods:']
    sections += [f'    {method:<26}{contents}' for method, contents in METHOD_CONTENTS.items()]
    for metric in ['roc_auc', 'ece']:
        report = scores.groupby(['method', 'benchmark'], sort=False)[metric].mean().unstack()[BENCHMARKS]
        report.insert(0, 'average', report.mean(axis=1))
        report.insert(1, 'sd', scores.groupby(['method', 'split'])[metric].mean().groupby('method').std())
        report.insert(0, 'target', report.index.map(TARGETS))
        sections += ['', '', f'{metric}:', '', report.to_string(float_format='{:.3f}'.format)]
    with open(f'{OUT_DIRECTORY}/hold_out.txt', 'w') as output:
        output.write('\n'.join(sections) + '\n')


def write_feature_importance(method, weights):
    """feature_importance_{method}.txt: the L1 weights of the hold-out fits, one row per (benchmark, split)."""
    report = weights.groupby('benchmark', sort=False).mean().T
    report.insert(0, 'kept', (weights.drop(columns='benchmark') != 0).mean())
    report.insert(1, 'size', report[BENCHMARKS].abs().mean(axis=1))
    count = (weights.drop(columns='benchmark') != 0).sum(axis=1).groupby(weights['benchmark'], sort=False).mean()
    sections = SETTING + [f'feature importance: L1 logistic regression (C = {L1_C}) on the scaled features of {method}, in the {HOLD_OUT_SPLITS} hold-out splits of each benchmark',
                          'kept: the share of the fits that keep the feature; size: the mean absolute weight over the benchmarks',
                          "a benchmark's column: its mean weight, above 0 where a larger value means more likely right",
                          'features that move together share their weight, so a dropped feature is not a useless one', '',
                          'features kept: ' + ', '.join(f'{benchmark} {kept:.0f}' for benchmark, kept in count.items()), '',
                          report.sort_values('size', ascending=False).to_string(float_format='{:.3f}'.format)]
    with open(f'{OUT_DIRECTORY}/feature_importance_{method}.txt', 'w') as output:
        output.write('\n'.join(sections) + '\n')


if __name__ == '__main__':
    loaded = Parallel(JOBS)(delayed(load)(benchmark) for benchmark in BENCHMARKS)
    data, answers, feature_means = (pd.concat(tables, ignore_index=True) for tables in zip(*loaded))

    groups = Parallel(JOBS)(delayed(held_out_group)(data, answers, feature_means, held_out, group) for held_out, group in HELD_OUT_GROUPS.items())
    write_reports(data, sum(groups, []), SETTING + ['each benchmark of a held out group is scored on its own, and the group shows their mean'],
                  METHOD_CONTENTS, OUT_DIRECTORY, 'response')

    splits = [(benchmark, split) for benchmark in range(len(BENCHMARKS)) for split in range(HOLD_OUT_SPLITS)]
    results = Parallel(JOBS)(delayed(hold_out)(*loaded[benchmark], split) for benchmark, split in splits)
    write_hold_out(pd.DataFrame([score for scores, _ in results for score in scores]))
    for method in results[0][1]:
        write_feature_importance(method, pd.DataFrame([weights[method] for _, weights in results]).assign(
            benchmark=[BENCHMARKS[benchmark] for benchmark, _ in splits]))
