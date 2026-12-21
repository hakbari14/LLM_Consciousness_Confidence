"""A confidence for every answer, or every response, trained on the direct probability runs.

The run splits each response's reasoning into nv parts.  After the first k parts (k = 0 is the
bare question) it closes the reasoning, puts the response's own answer after "\\boxed{", and logs
the loss the model gives that answer, -log P(answer | first k parts) (Final_Answer_Loss), with its
drop since step k - 1 (Evidence_Gain_Loss; at step 0 it is the loss itself).  Run 5 also logs, for
every answer, the IG features of direct_probability_feature_extractor.py: summaries (total, spread,
entropy, early / late share, slope, ...) of the gains at steps 1 onward, averaged over its responses.

The level of a sample, chosen on the command line:
    answer    DP-Answer: one sample per (question, answer), labelled by whether the answer is
              right; its features are the means over the responses that gave it, and the
              representation added to it (PromptRep) is the prompt's, which those responses share
    response  DP-Response: one sample per response, labelled by whether its answer is right; its
              features are its own, and the representation added to it (CompletionRep) is its
              completion's
The representation enters as one number (Representation_Score, see with_representation_score),
so its 1536 values cannot outweigh the evidence features.
SC-10 and SC-Budget score a response by its answer's share.

The baselines, the fitting, the scoring and the reports are those of distributional_training.py.
The bootstrap draws whole questions, as a question's rows are alike.

    python -m src.diffusion_decision_model.direct_probability.direct_probability_training 15 answer
    python -m src.diffusion_decision_model.direct_probability.direct_probability_training 15 response
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from src.diffusion_decision_model.distributional.distributional_training import (
    LOG_DIRECTORY, MODEL, BENCHMARKS, HELD_OUT_GROUPS, MAX_ITER, SWITCHES, SAMPLES_PER_QUESTION, KEY,
    LOGIT_COLUMNS, UNTRAINED as BASELINES, METHOD_CONTENTS as BASELINE_CONTENTS,
    budget_answers, feature_matrix, fit_and_predict, measure, write_reports)


# Runs 1 and 2 sampled the answer and logged a probability, so this trainer does not read them; run 3 misread the losses (fixed in d32ad3a).
# Run 4 (nv 10) has no IG features.
RUN_NUMBER = 5
# From the command line: the number of evidence steps (run 5 has 15), and the level.
NUMBER_OF_EVIDENCE = int(sys.argv[1]) if len(sys.argv) > 1 else 15
UNIT = sys.argv[2] if len(sys.argv) > 2 else 'answer'
OUT_DIRECTORY = f'src/diffusion_decision_model/direct_probability/results/{MODEL}/nv_{NUMBER_OF_EVIDENCE}/{UNIT}_level'

# The method's name at this level, and the representation added to it: its name and its column.
DP = {'answer': 'DP-Answer', 'response': 'DP-Response'}[UNIT]
MERGED_NAME, MERGED_COLUMN = {'answer': ('PromptRep', 'prompt_representation'),
                              'response': ('CompletionRep', 'representation')}[UNIT]
OF_SAMPLE = {'answer': "averaged over the answer's responses", 'response': 'of the response'}[UNIT]

EVIDENCE_COLUMNS = ['Final_Answer_Loss', 'Evidence_Gain_Loss']
EVIDENCE_FEATURES = [f'{name}_{step}' for step in range(NUMBER_OF_EVIDENCE) for name in EVIDENCE_COLUMNS]
# Step 0 has no reasoning behind it.  The gain at step 1 is measured from step 0, so it is left out too.
WITHOUT_STEP_0 = [name for name in EVIDENCE_FEATURES if not name.endswith('_0') and name != 'Evidence_Gain_Loss_1']
LAST_STEP = f'Final_Answer_Loss_{NUMBER_OF_EVIDENCE - 1}'
# The answer's IG features; a response gets those of its answer.
IG_FEATURES = ['Total_IG', 'Mean_IG', 'Std_IG', 'Max_IG', 'Min_IG', 'IG_Entropy', 'Effective_Number', 'Top_3_IG_Ratio',
               'Early_IG', 'Middle_IG', 'Late_IG', 'IG_Slope', 'IG_Variance', 'Negative_IG_Ratio', 'IG_Sign_Changes',
               'Linear_Fit_R2', 'IG_Autocorrelation_Lag_1']

# The trained feature sets: column names, or the name of a hidden state vector column.
FEATURE_SETS = {DP: EVIDENCE_FEATURES,
                f'{DP}+{MERGED_NAME}': EVIDENCE_FEATURES + ['Representation_Score'],
                f'{DP}-NoStep0': WITHOUT_STEP_0,
                f'{DP}-NoStep0+{MERGED_NAME}': WITHOUT_STEP_0 + ['Representation_Score'],
                f'{DP}-IG': IG_FEATURES,
                f'{DP}-IG+{MERGED_NAME}': IG_FEATURES + ['Representation_Score'],
                f'{DP}+IG': EVIDENCE_FEATURES + IG_FEATURES,
                f'{DP}+IG+{MERGED_NAME}': EVIDENCE_FEATURES + IG_FEATURES + ['Representation_Score'],
                'Logit_Feat': LOGIT_COLUMNS,
                'LastRep': 'representation'}

# The untrained confidences, larger meaning more likely right.
UNTRAINED = {f'{DP}-Last': lambda data: np.exp(-data[LAST_STEP]), **BASELINES}

METHOD_CONTENTS = {
    DP: f'Final_Answer_Loss, Evidence_Gain_Loss at each step 0-{NUMBER_OF_EVIDENCE - 1}, {OF_SAMPLE}',
    f'{DP}+{MERGED_NAME}': f"the features of {DP} and Representation_Score, the chance of being right read from the {MERGED_COLUMN.replace('_', ' ')}",
    f'{DP}-NoStep0': f'the features of {DP} without step 0: no Final_Answer_Loss_0, Evidence_Gain_Loss_0, Evidence_Gain_Loss_1',
    f'{DP}-NoStep0+{MERGED_NAME}': f'the features of {DP}-NoStep0 and Representation_Score',
    f'{DP}-IG': "the answer's IG features only: " + ', '.join(IG_FEATURES),
    f'{DP}-IG+{MERGED_NAME}': f'the features of {DP}-IG and Representation_Score',
    f'{DP}+IG': f'the features of {DP} and of {DP}-IG',
    f'{DP}+IG+{MERGED_NAME}': f'the features of {DP}+IG and Representation_Score',
    'Logit_Feat': f'loss, sequence probability, length normalized probability, entropy, mean entropy, {OF_SAMPLE}',
    'LastRep': f'mean last layer hidden state of the completion, {OF_SAMPLE}',
    f'{DP}-Last': f'untrained: exp(-Final_Answer_Loss) at the last step {NUMBER_OF_EVIDENCE - 1}',
    **{method: BASELINE_CONTENTS[method] for method in BASELINES}}

SETTING = [f'direct probability DDM, {MODEL}, nv {NUMBER_OF_EVIDENCE}, run {RUN_NUMBER}',
           {'answer': 'answer level: one sample per (question, answer); its label is whether that answer is right',
            'response': 'response level: one sample per response; its label is whether its answer is right'}[UNIT]]


def log_path(benchmark, table):
    """One of the run's four tables: '' (questions), '_finalanswer', '_evidence' or '_samples'."""
    return (f'{LOG_DIRECTORY}/direct_probability/{benchmark}/{MODEL}/run_{RUN_NUMBER}'
            f'/direct_probability_diffusion_decision_model_{benchmark}_nv_{NUMBER_OF_EVIDENCE}{table}.csv')


def vector(text):
    """A logged hidden state, or nan where the scoring pass left none."""
    return np.array(json.loads(text)) if isinstance(text, str) and text.startswith('[') else np.nan


def load(benchmark):
    """One row per sample (answer or response): its label, our features and every baseline."""
    # Read as text, as the budget run's answers are, so the two compare equal.
    answers = pd.read_csv(log_path(benchmark, '_finalanswer'), dtype={'Compared_Final_Answer': str}).rename(
        columns={'Final_Answer_ID': 'Final_Answer_Log_ID'})
    answers['label'] = answers['Accuracy'].astype(str).str.lower().eq('true').astype(int)
    answers['benchmark'] = benchmark

    # Each response's curve: one column per (feature, evidence step).
    evidence = pd.read_csv(log_path(benchmark, '_evidence'), usecols=KEY + ['Log_Detail_ID', 'Evidence_Number'] + EVIDENCE_COLUMNS)
    evidence = evidence.pivot(index=KEY + ['Log_Detail_ID'], columns='Evidence_Number', values=EVIDENCE_COLUMNS)
    evidence.columns = [f'{name}_{step}' for name, step in evidence.columns]

    responses = pd.read_csv(log_path(benchmark, '_samples'),
                            usecols=KEY + ['ID', 'Token_Count', 'Last_Layer_Representations'] + LOGIT_COLUMNS)
    responses = responses.join(evidence, on=KEY + ['ID'])
    responses['Loss_Per_Token'] = responses['Completion_Loss'] / responses['Token_Count'].where(responses['Token_Count'] > 0)
    responses['representation'] = responses.pop('Last_Layer_Representations').map(vector)
    # SC-10: the share of the question's ten responses that gave this answer.  Only readable,
    # finished responses are logged, so an unreadable or cut off one counts against.
    responses['SC-10'] = responses.groupby(KEY)['ID'].transform('size') / SAMPLES_PER_QUESTION

    if UNIT == 'response':
        data = responses.join(answers.set_index(KEY)[['Compared_Final_Answer', 'label', 'benchmark'] + IG_FEATURES], on=KEY)
    else:
        features = responses.groupby(KEY)[EVIDENCE_FEATURES + LOGIT_COLUMNS + ['Loss_Per_Token', 'SC-10']].mean()
        features['representation'] = responses.groupby(KEY)['representation'].apply(
            lambda vectors: np.mean([vector for vector in vectors if isinstance(vector, np.ndarray)], axis=0))
        data = answers.join(features, on=KEY)

    questions = pd.read_csv(log_path(benchmark, ''), usecols=['Sample_ID', 'Question', 'Prompt_Last_Layer_Representations'])
    questions = questions.set_index('Sample_ID')
    if MERGED_COLUMN == 'prompt_representation':
        data['prompt_representation'] = data['Sample_ID'].map(questions['Prompt_Last_Layer_Representations'].map(vector))

    # SC-Budget: this answer's share of the budget run's first 5 nv samples of the same question.
    budget = budget_answers(benchmark, 5 * NUMBER_OF_EVIDENCE)
    data['SC-Budget'] = [np.mean([str(other).strip() == str(answer).strip() for other in budget[text.strip()]])
                         if budget.get(text.strip()) else np.nan
                         for text, answer in zip(data['Sample_ID'].map(questions['Question']), data['Compared_Final_Answer'])]

    print(f'{benchmark}: {data["Sample_ID"].nunique()} questions, {len(data)} {UNIT}s, {data["label"].mean():.0%} right')
    return data


def with_representation_score(train, test):
    """train and test with Representation_Score: the chance of being right, from a fit on the
    representation alone, so the representation enters the evidence fit as one feature.

    A training row's score comes from a fit that left its benchmark group out, as a held out row's
    comes from a fit that never saw its group; a score fitted on the row's own label would look
    more trustworthy in training than it is on the held out rows.
    """
    model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=MAX_ITER, random_state=42))
    vectors = feature_matrix(train, MERGED_COLUMN)
    group = train['benchmark'].map({benchmark: name for name, members in HELD_OUT_GROUPS.items() for benchmark in members})
    train = train.assign(Representation_Score=cross_val_predict(model, vectors, train['label'], groups=group,
                                                                cv=LeaveOneGroupOut(), method='predict_proba')[:, 1])
    model.fit(vectors, train['label'])
    test = test.assign(Representation_Score=model.predict_proba(feature_matrix(test, MERGED_COLUMN))[:, 1])
    return train, test


if __name__ == '__main__':
    data = pd.concat([load(benchmark) for benchmark in BENCHMARKS
                      if os.path.exists(log_path(benchmark, '_finalanswer'))], ignore_index=True)

    # Every group's rows: each trained feature set, then the untrained confidences.
    rows = []
    for held_out, group in HELD_OUT_GROUPS.items():
        train, test = with_representation_score(data[~data['benchmark'].isin(group)], data[data['benchmark'].isin(group)])
        questions = test['benchmark'] + '/' + test['Sample_ID'].astype(str)
        for feature_set, columns in FEATURE_SETS.items():
            for standardize, class_weight in SWITCHES:
                probability, converged = fit_and_predict(train, test, columns, standardize, class_weight)
                rows.append({**measure(held_out, feature_set, test['label'], probability, questions), 'scaled': str(standardize),
                             'weight': class_weight or 'none', 'fit': 'ok' if converged else 'STOP', 'train': len(train)})
        for name, confidence in UNTRAINED.items():
            rows.append({**measure(held_out, name, test['label'], confidence(test), questions),
                         'scaled': '-', 'weight': '-', 'fit': 'ok', 'train': 0})

    write_reports(data, rows, SETTING, METHOD_CONTENTS, OUT_DIRECTORY, UNIT)
