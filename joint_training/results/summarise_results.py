"""Reproduces the step (c) summary numbers of the report from stepc_test_results_all_runs.csv.
Usage: python summarise_results.py > summary_tables.txt"""
import pandas as pd, numpy as np
df = pd.read_csv('stepc_test_results_all_runs.csv')
m = ['student_test_auc', 'student_test_acc', 'teacher_test_auc', 'teacher_test_acc']
print('1. Mean over the datasets each run covers\n')
print(df.groupby(['setting', 'run'])[m].mean().round(4).to_string())
print('\n2. Settings with several seeds: mean and SD over seeds of the per-seed means (student)\n')
g = df.groupby(['setting', 'run'])[m[:2]].mean().reset_index()
g = g[~g.setting.str.startswith('single-task')]
s = g.groupby('setting').agg(seeds=('run', 'count'), auc_mean=('student_test_auc', 'mean'), auc_sd=('student_test_auc', 'std'), acc_mean=('student_test_acc', 'mean'), acc_sd=('student_test_acc', 'std'))
print(s[s.seeds > 1].round(4).to_string())
print('\n3. Single-task controls on the six 3D datasets (one model per dataset; seed taken from the run name)\n')
st = df[df.setting.str.startswith('single-task')].copy(); st['seed'] = st.run.str[-1].astype(int)
ps = st.groupby(['setting', 'seed'])[m[:2]].mean()
print(ps.round(4).to_string()); print(); print(ps.groupby('setting').agg(['mean', 'std']).round(4).to_string())
print('\n4. Regularised 3D models, per dataset: mean and SD over three seeds of test AUC\n')
a = st[st.setting.str.contains('weight decay')].groupby('dataset').student_test_auc.agg(['mean', 'std'])
b = df[df.run.str.startswith('j6_reg_seed')].groupby('dataset').student_test_auc.agg(['mean', 'std'])
t = a.join(b, lsuffix='_single', rsuffix='_joint'); t['joint_minus_single'] = t.mean_joint - t.mean_single
print(t.round(4).to_string())
