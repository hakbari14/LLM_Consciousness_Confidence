"""A confidence for a response, or for an answer, trained on the direct probability runs.

The run splits each response's reasoning into nv parts.  After the first k parts (k = 0 is the
bare question) it closes the reasoning, puts the response's own answer after "\\boxed{", and logs
the loss the model gives that answer, -log P(answer | first k parts) (Final_Answer_Loss), with its
drop since step k - 1 (Evidence_Gain_Loss; at step 0 it is the loss itself).  The IG features
(direct_probability_feature_extractor.py) summarize the drops at steps 1 onward.

The two levels, each reported in its own folder:
    response  DP-Response: trained on one row per response, with its own features.  The confidence
              needs one chain of thought.
    answer    trained on one row per (question, answer), averaged over the responses that gave the
              answer.  The confidence needs all ten responses.
              DP-Answer-AvgThenFeat averages their gains, then computes the IG features
              DP-Answer-FeatThenAvg computes each response's IG features, then averages them
Both are scored on the same rows, one per response, labelled by whether its answer is right: at the
answer level every response gets the confidence of its answer.  So the two levels compare.  SC-10 and
SC-Budget need many responses, so at the response level they are shown for reference only.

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
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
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
JOBS = 40

EVIDENCE_COLUMNS = ['Final_Answer_Loss_Temperature_Normalized', 'Evidence_Gain_Loss_Temperature_Normalized']
EVIDENCE_FEATURES = [f'{name}_{step}' for step in range(NUMBER_OF_EVIDENCE) for name in EVIDENCE_COLUMNS]
IG_FEATURES = ['Total_IG', 'Mean_IG', 'Std_IG', 'Max_IG', 'Min_IG', 'IG_Entropy', 'Effective_Number', 'Top_3_IG_Ratio',
               'Early_IG', 'Middle_IG', 'Late_IG', 'IG_Slope', 'IG_Variance', 'Negative_IG_Ratio', 'IG_Sign_Changes',
               'Linear_Fit_R2', 'IG_Autocorrelation_Lag_1']
# Left out of the L1 fit, which would split a weight between copies: the mean is the total over
# the number of steps, and the gain at step 0 is the loss at step 0.
COPIES = ['Mean_IG', 'Evidence_Gain_Loss_0']

# The mean last layer hidden state of the completion.
REPRESENTATION = [f'Representation_{index}' for index in range(1536)]

DP_FEATURES = IG_FEATURES
L1_FEATURES = [name for name in DP_FEATURES if name not in COPIES]

FEATURE_SETS = {'DP-Answer-AvgThenFeat': DP_FEATURES,
                'DP-Answer-AvgThenFeat-L1': L1_FEATURES,
                'DP-Answer-FeatThenAvg': DP_FEATURES,
                'DP-Answer-FeatThenAvg-L1': L1_FEATURES,
                'DP-Response': DP_FEATURES,
                'DP-Response-L1': L1_FEATURES,
                'DP-Response+CompletionRep': DP_FEATURES + ['Representation_Score'],
                'Logit_Feat-Answer': LOGIT_COLUMNS,
                'Logit_Feat-Response': LOGIT_COLUMNS}

METHOD_CONTENTS = {
    'DP-Answer-AvgThenFeat': "one row per answer: average the gains of its responses, then compute the IG features",
    'DP-Answer-AvgThenFeat-L1': 'DP-Answer-AvgThenFeat with only the features an L1 fit on the training rows keeps',
    'DP-Answer-FeatThenAvg': "one row per answer: compute the IG features of each response, then average them",
    'DP-Answer-FeatThenAvg-L1': 'DP-Answer-FeatThenAvg with only the features an L1 fit on the training rows keeps',
    'DP-Response': 'one row per response, with its own features',
    'DP-Response-L1': 'DP-Response with only the features an L1 fit on the training rows keeps',
    'DP-Response+CompletionRep': "DP-Response and Representation_Score, the chance of being right read from the completion's last layer representation",
    'Logit_Feat-Answer': 'one row per answer: the features of Logit_Feat-Response, averaged over its responses',
    'Logit_Feat-Response': 'one row per response: its loss, sequence probability, length normalized probability, entropy, mean entropy',
    **{method: BASELINE_CONTENTS[method] for method in BASELINES}}
# The methods of each level; the untrained baselines belong to both.
METHODS = {level: {method: contents for method, contents in METHOD_CONTENTS.items()
                   if method in BASELINES or f'-{level.capitalize()}' in method} for level in ['answer', 'response']}

SETTING = [f'direct probability DDM, {MODEL}, nv {NUMBER_OF_EVIDENCE}, run {RUN_NUMBER}',
           f'features of the DP methods: the IG features: '
           + ', '.join(IG_FEATURES)]
LEVEL_SETTING = {'answer': 'answer level: trained on one row per (question, answer), the average of its responses; scored on every response, with the confidence of its answer',
                 'response': 'response level: trained and scored on one row per response, with its own features'}


def log_path(benchmark, table):
    """One of the run's tables: '' (questions), '_finalanswer', '_evidence' or '_samples'."""
    return (f'{LOG_DIRECTORY}/direct_probability/{benchmark}/{MODEL}/run_{RUN_NUMBER}'
            f'/direct_probability_diffusion_decision_model_{benchmark}_nv_{NUMBER_OF_EVIDENCE}{table}.csv')


def load(benchmark):
    """Three tables: the responses' rows (label, our features, every baseline), and the answers' rows
    (the same columns) with the gains averaged first, and with the features averaged."""
    # One column per (feature, evidence step).
    evidence = pd.read_csv(log_path(benchmark, '_evidence'), usecols=KEY + ['Log_Detail_ID', 'Evidence_Number'] + EVIDENCE_COLUMNS)
    evidence = evidence.pivot(index=KEY + ['Log_Detail_ID'], columns='Evidence_Number', values=EVIDENCE_COLUMNS)
    evidence.columns = [f'{name}_{step}' for name, step in evidence.columns]

    # The answers are read as text, as the budget run's are, so the two compare equal.
    data = pd.read_csv(log_path(benchmark, '_samples'), dtype={'Compared_Final_Answer': str},
                       usecols=KEY + ['ID', 'Accuracy', 'Compared_Final_Answer', 'Token_Count', 'Last_Layer_Representations'] + LOGIT_COLUMNS + IG_FEATURES)
    representations = np.array([json.loads(text) for text in data.pop('Last_Layer_Representations')])
    data = data.join(pd.DataFrame(representations, index=data.index, columns=REPRESENTATION))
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
    feature_means = data.groupby(KEY + ['benchmark', 'label'], as_index=False)[DP_FEATURES + LOGIT_COLUMNS + ['Loss_Per_Token', 'SC-10', 'SC-Budget']].mean()
    # The mean of equal shares can be off by 1e-16, which would break ties between answers.
    feature_means = feature_means.round({'SC-10': 9, 'SC-Budget': 9})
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


def rows_of(method, level, data, answers, feature_means):
    """The rows a method is trained on, and the rows it is scored on.  The scored ones are always one
    per response; at the answer level a response carries the averaged features of its answer."""
    if level == 'response':
        return data, data
    table = answers if 'AvgThenFeat' in method else feature_means
    return table, data[KEY + ['benchmark']].merge(table, on=KEY + ['benchmark'], how='left')


def with_representation_score(train, test, groups):
    """train and test with Representation_Score: the chance of being right, from a fit on the
    representation alone, so its 1536 values enter as one feature.  A training row's score comes
    from a fit that did not see its group, as a test row's does."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=MAX_ITER, random_state=42))
    score = cross_val_predict(model, train[REPRESENTATION], train['label'], groups=groups, method='predict_proba',
                              cv=GroupKFold(min(5, groups.nunique())))[:, 1]
    model.fit(train[REPRESENTATION], train['label'])
    return (train.assign(Representation_Score=score),
            test.assign(Representation_Score=model.predict_proba(test[REPRESENTATION])[:, 1]))


def held_out_group(level, tables, held_out, group):
    """The report rows of the level's methods on one group, trained on the other groups."""
    rows = []
    for method in METHODS[level]:
        train, test = rows_of(method, level, *tables)
        train, test = train[~train['benchmark'].isin(group)], test[test['benchmark'].isin(group)]
        if method in BASELINES:
            rows.append({**measure_group(held_out, method, test, BASELINES[method](test)),
                         'target': '-', 'scaled': '-', 'weight': '-', 'fit': 'ok', 'train': 0})
            continue
        if method.endswith('+CompletionRep'):
            group_of = {benchmark: name for name, members in HELD_OUT_GROUPS.items() for benchmark in members}
            train, test = with_representation_score(train, test, train['benchmark'].map(group_of))
        columns = chosen_columns(train, method)
        for standardize, class_weight in SWITCHES:
            probability, converged = fit_and_predict(train, test, columns, standardize, class_weight)
            rows.append({**measure_group(held_out, method, test, probability), 'target': level, 'scaled': str(standardize),
                         'weight': class_weight or 'none', 'fit': 'ok' if converged else 'STOP', 'train': len(train)})
    return rows


def hold_out(level, tables, split):
    """One random split of one benchmark's questions: the (ROC, ECE) of the level's methods on the
    20%, and the weights of the L1 methods.  The features are scaled, so that the weights compare."""
    scores, weights, coefficients = [], {}, {}
    for method in METHODS[level]:
        train, test = rows_of(method, level, *tables)
        [(kept, _)] = GroupShuffleSplit(1, test_size=0.2, random_state=split).split(train, groups=train['Sample_ID'])
        questions = train['Sample_ID'].iloc[kept]
        train, test = train[train['Sample_ID'].isin(questions)], test[~test['Sample_ID'].isin(questions)]
        if method in BASELINES:
            confidence = BASELINES[method](test).to_numpy()
        else:
            if method.endswith('+CompletionRep'):
                train, test = with_representation_score(train, test, train['Sample_ID'])
            confidence, _, coef = fit_and_predict(
                train, test, chosen_columns(train, method), True, None, return_coefficients=True)
            # Zero for omitted candidates. Features outside this method are excluded from its vote.
            coefficients[method] = coef.reindex(FEATURE_SETS[method], fill_value=0.0).rename(test['benchmark'].iloc[0])
        if method.endswith('-L1'):
            weights[method] = l1_weights(train, FEATURE_SETS[method])
        known = ~np.isnan(confidence)
        roc, ece = metrics(test['label'].to_numpy()[known], confidence[known])
        scores.append({'benchmark': test['benchmark'].iloc[0], 'split': split, 'method': method, 'roc_auc': roc, 'ece': ece})
    return scores, weights, coefficients


def write_feature_means(level, coefficients):
    """Signed means across all fits and within each benchmark, separately for each method."""
    sections = []
    for method, values in coefficients.items():
        # Each coefficient Series is named after the benchmark of its hold-out split.
        fits = pd.DataFrame(values).rename_axis('benchmark')
        report = pd.DataFrame({'mean_coefficient': fits.mean(), 'model_count': fits.count()})
        report[BENCHMARKS] = fits.groupby(level='benchmark').mean().T[BENCHMARKS]
        report = report.sort_values('mean_coefficient', key=abs, ascending=False, kind='stable')
        table = report.rename_axis('feature').reset_index().to_string(index=False, float_format='{:.2f}'.format)
        sections.append(f'[{method}]\n{table}')
    directory = Path(OUT_DIRECTORY) / f"{level}_level"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'hold_out_feature_means.txt').open('w', encoding='utf-8') as output:
        output.write('\n\n'.join(sections) + '\n')


def write_hold_out(level, scores):
    """hold_out.txt: every method's mean over the splits, per benchmark and over the benchmarks."""
    sections = SETTING + [LEVEL_SETTING[level], f'hold-out: for each benchmark, trained on 80% of its questions, scored on the other 20%, mean of {HOLD_OUT_SPLITS} random splits',
                          'average: the mean over the benchmarks, each counted once; sd: its spread over the splits',
                          'SC-10 needs ten responses per question and SC-Budget 5 nv: a reference at the response level, a rival at the answer level', '', 'methods:']
    sections += [f'    {method:<26}{contents}' for method, contents in METHODS[level].items()]
    for metric in ['roc_auc', 'ece']:
        report = scores.groupby(['method', 'benchmark'], sort=False)[metric].mean().unstack()[BENCHMARKS]
        report.insert(0, 'average', report.mean(axis=1))
        report.insert(1, 'sd', scores.groupby(['method', 'split'])[metric].mean().groupby('method').std())
        sections += ['', '', f'{metric}:', '', report.to_string(float_format='{:.3f}'.format)]
    with open(f'{OUT_DIRECTORY}/{level}_level/hold_out.txt', 'w') as output:
        output.write('\n'.join(sections) + '\n')


def write_feature_importance(level, method, weights):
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
    with open(f'{OUT_DIRECTORY}/{level}_level/feature_importance_{method}.txt', 'w') as output:
        output.write('\n'.join(sections) + '\n')


if __name__ == '__main__':
    loaded = Parallel(JOBS)(delayed(load)(benchmark) for benchmark in BENCHMARKS)
    tables = [pd.concat(parts, ignore_index=True) for parts in zip(*loaded)]
    splits = [(benchmark, split) for benchmark in range(len(BENCHMARKS)) for split in range(HOLD_OUT_SPLITS)]

    for level in METHODS:
        groups = Parallel(JOBS)(delayed(held_out_group)(level, tables, held_out, group) for held_out, group in HELD_OUT_GROUPS.items())
        write_reports(tables[0], sum(groups, []),
                      SETTING + [LEVEL_SETTING[level], 'each benchmark of a held out group is scored on its own, and the group shows their mean'],
                      METHODS[level], f'{OUT_DIRECTORY}/{level}_level', 'response')

        results = Parallel(JOBS)(delayed(hold_out)(level, loaded[benchmark], split) for benchmark, split in splits)
        write_hold_out(level, pd.DataFrame([score for scores, _, _ in results for score in scores]))
        level_coefficients = {}
        for _, _, coefficients in results:
            for method, values in coefficients.items():
                level_coefficients.setdefault(method, []).append(values)
        write_feature_means(level, level_coefficients)
        for method in results[0][1]:
            write_feature_importance(level, method, pd.DataFrame([weights[method] for _, weights, _ in results]).assign(
                benchmark=[BENCHMARKS[benchmark] for benchmark, _ in splits]))
