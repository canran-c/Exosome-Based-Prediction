import os

# 集群核心大于32时调度有问题，pc可以不设置
os.environ["OPENBLAS_NUM_THREADS"] = '8'
os.environ["NUM_THREADS"] = '8'
os.environ["OMP_NUM_THREADS"] = '8'
os.environ['JOBLIB_NESTED'] = '1'

import pandas as pd
import numpy as np
import warnings as _std_warnings

np.warnings = _std_warnings
import matplotlib.pyplot as plt
from itertools import combinations
from tqdm import tqdm
import random
from joblib import Parallel, delayed
import math

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
import lightgbm as lgb
from lightgbm import early_stopping, log_evaluation
from flaml import AutoML
import optuna

import logging

logging.getLogger('flaml').setLevel(logging.ERROR)

N_split = 5  # 内外k-fold（相同，也可以不同）
ORDER = 2  # 最大特征组合阶数，大于2会很慢
ABLATE_TH = 0.  # 特征组合过滤阈值
N_TRIALS = 200  # 参数优化随机次数
PSEUDO_TH = 0.94  # 伪标签高置信阈值
CORR_THRES = 0.95  # 相关性过滤阈值
OPT_METRIC = 'AUC'  # 注意这是优化目标不是评价指标，用AUC做评价指标需要重新调参
OPTIM_FEA = False  # 是否进行参数优化，增加集从X_中选择，删除集从全体选择【注意，筛选结果只是参考，会过拟合，需要再人工检查,如果统一一组特征也可以在测试集搜;目前评价ACC不用加特征】
OPTIM_CORR = False  # 是否进行相关性过滤
OPTIM_PARAM_FOR_FEA = True  # 优化特征时搜索参数， 会过拟合，但是不搜需要自己慢慢试
OPTIM_PARAM_FOR_PSEU = True  # 优化伪样本时搜索参数， 会过拟合
OPTIM_ORI_FEA = True  # 是否允许删除原始列
BEAM_SEARCH = 4  # 特征组合过滤的搜索宽度, 太大会慢太小会震荡需要设跳出条件
EARLY_STOP_NUM = 20  # clf的早停
PSEUDO_WEIGHT = [1, 1]  # 加入的伪标签valset和testset的权重，[X, 0.1]AUC更高， 置0则不加入
TRANS = lambda x: ColumnTransformer([
    (k, Pipeline([
        ("scale", PowerTransformer(method="yeo-johnson", standardize=True)),
        ("scaler", StandardScaler(with_mean=False))
    ]), v) for k, v in x.items()])  # 标准化，影响lgbm正则
SEED = [42]  # [42, 0, 111, 2025] #list>1表示clf集成, 已经实现但需要结合模型选择（未实现）
N_JOB = max(1, math.floor(os.cpu_count() * 0.8))
N_JOB_PER_CLF = 2  # 每个lgbm用几个核心

ORI_COLS = ['LBP', 'TFRC', 'CD151', 'PLA2G7', 'HSPA8', 'APCS', 'FN1', 'FCN3', 'LPA', 'LRP1', 'APOA2', 'ORM2', 'ANPEP',
            'HSPA5', 'HPR', 'IGHA2', 'LTBP1', 'HEG1', 'HRNR', 'TGFBI', 'COL6A3']
ROBUST_PARAMS = {
    'n_estimators': 250,
    'learning_rate': 0.05,
    'max_depth': 4,
    'num_leaves': 12,
    'min_child_samples': 10,
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'lambda_l1': 0.01,
    'lambda_l2': 0.001,
    'random_state': 42,
}

random.seed(SEED[0])
np.random.seed(SEED[0])
n_cpus = N_JOB_PER_CLF * N_split * 2 ** BEAM_SEARCH
if n_cpus > N_JOB:
    while True:
        r = input(
            f"BEAM_SEARCH:{BEAM_SEARCH} is too large for parallelization (cpus={N_JOB_PER_CLF}*{N_split}*2**{BEAM_SEARCH}={n_cpus}), please reduce the value or cancel parallelization.\n abort?[y]/n")
        if r == 'y':
            raise "abort"
        elif r == 'n':
            break


# 只有少量零散缺失值，直接线性插值
def attention_fill(df, K=-1):
    df_filled = df.copy()

    good_data_v = df_filled[df_filled.notnull().all(axis=1)].copy()
    mean, std = good_data_v.mean(), good_data_v.std(ddof=0)
    good_data = (good_data_v - mean) / std  # 标准化后的参考样本

    missing_rows = df_filled[df_filled.isnull().any(axis=1)]

    for idx, row in missing_rows.iterrows():
        mask = row.notnull()
        row_known = ((row[mask] - mean[mask]) / std[mask]).values
        good_part = good_data.loc[:, mask].values

        dists = np.linalg.norm(good_part - row_known, axis=1)
        if K > 0 and K < len(dists):  # 只算前k个
            topk_idx = np.argpartition(dists, K)[:K]
        else:
            topk_idx = np.arange(len(dists))  # 默认所有都参与
        weights = 1 / (dists[topk_idx] + 1e-8)
        weights /= weights.sum()

        # 填充缺失值（在原始值空间，不是标准化后）
        missing_cols = row.index[~mask]
        df_filled.loc[idx, missing_cols] = np.dot(weights, good_data_v.iloc[topk_idx][missing_cols].values)

    return df_filled


# spearman关于排序，pearson关于分布
def compute_corr(X, mode):
    corr_matrix = X.corr(method='spearman').abs() if mode != 'pearson' else X.corr(method='pearson').abs()
    return corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))


# 得到重要性排序
def get_feature_importance(X, y, feature_list):
    # 训一个简单模型
    prep = TRANS({"feature_list": feature_list}).fit(X, y)
    X_prep = prep.transform(X)
    clf = lgb.LGBMClassifier(**ROBUST_PARAMS)
    clf.fit(X_prep, y)

    # 计算重要性
    result = permutation_importance(clf, X, y, n_repeats=5, random_state=SEED[0], n_jobs=N_JOB)
    importance = pd.Series(result.importances_mean, index=feature_list)
    return pd.DataFrame({
        "feature": feature_list,
        "importance": importance
    }).set_index("feature")["importance"].to_dict()


# 得到重要性排序、高相关性对，高相关性对移除新加的/重要性低的
def remove_correlated(X, y, ori_cols, corr_thres, mode):
    keep_cols = X.columns
    new_cols = list(set(list(keep_cols)) - set(ori_cols))
    new_cols.sort()
    corr_matrix = compute_corr(X[keep_cols], mode=mode)
    importance = get_feature_importance(X, y, keep_cols)

    to_remove = set()

    for col1 in corr_matrix.columns:
        for col2 in corr_matrix.index:
            if col1 == col2 or corr_matrix.loc[col2, col1] < (corr_thres) or np.isnan(corr_matrix.loc[col2, col1]):
                continue
            if col1 in ori_cols and col2 in new_cols:
                to_remove.add(col2)
            elif col2 in ori_cols and col1 in new_cols:
                to_remove.add(col1)
            else:
                # 都是 new，删除 importance 小的
                imp1 = importance.get(col1, 0)
                imp2 = importance.get(col2, 0)
                if imp1 > imp2:
                    to_remove.add(col2)
                else:
                    to_remove.add(col1)

    return [c for c in ori_cols if c not in to_remove], [c for c in new_cols if c not in to_remove]


def minmax(x):
    mi = x.min()
    scale = x.max() - mi + 1e-12
    return (x - mi) / scale, mi, scale


def cal_th(x, L):
    L = sorted(set(L))

    # 找所有比 x 小的数
    smaller = [num for num in L if num < x]
    # 找所有比 x 大的数
    larger = [num for num in L if num > x]

    if not smaller or not larger:
        return x  # 无法找到一大一小的数
    else:
        return (max(smaller) + min(larger)) / 2


def acc_score(gt, pred, step=0.01):
    pred, mi, scale = minmax(pred)
    acc = 0.
    hyp = None
    for th in np.arange(0, 1. + step, step):
        s = ((pred > th) == gt).mean()
        if s > acc:
            acc = s
            hyp = th
    return acc, cal_th(hyp, pred) * scale + mi


def norm(x, mu=None):
    return (x - (x.mean() if mu is None else mu)) / (1e-8 + x.std(ddof=0))


# 对L长的list产生全组合序号，偏移基准是base
def all_index_combos(L, base=0):
    return [list(combo) for k in range(L + 1) for combo in combinations(range(1 + base, L + 1 + base), k)]


# automl作为baseline, 只需要改time_budget
def single_automl(X_train_val, y_train_val, X_test, y_test, time_budget=1000):
    automl = AutoML()
    automl_settings = {
        "time_budget": time_budget,
        "metric": 'roc_auc' if OPT_METRIC == 'AUC' else 'accuracy',
        "task": 'classification',
        "log_file_name": 'automl.log',
        "n_jobs": N_JOB_PER_CLF,
        "seed": SEED[0]
    }
    automl.fit(X_train_val, y_train_val, **automl_settings)
    pred = automl.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, pred)
    acc = acc_score(y_test, pred)[0]
    print(f"AutoML AUC on Hold-out Test: {auc:.4f}")
    return auc, acc


# 进行一步内层CV
def single_eval(X_train_val, y_train_val, preprocessor_dict, params_list, return_all=True, X_test=None, y_test=None,
                mark=None, kfold_inner=None, pseudo_data=None, n_jobs=4, final_select=False):
    # 传入params_list时，每折选择val性能最好的
    if not isinstance(params_list, list):
        params_list = [params_list]
    assert 'random_state' in params_list[0]

    # inner for output-emb
    models, auc_val, acc_val, best_ths = [], [], [], []
    kfold_inner = StratifiedKFold(n_splits=N_split, shuffle=True, random_state=SEED[0]).split(X_train_val, y_train_val)
    for kfold_idx, (train_idx, val_idx) in enumerate(kfold_inner):
        train_idx = np.setdiff1d(np.arange(len(train_idx) + len(val_idx)), val_idx)
        X_train, X_val = X_train_val.iloc[train_idx], X_train_val.iloc[val_idx]
        y_train, y_val = y_train_val.iloc[train_idx], y_train_val.iloc[val_idx]
        weights = None
        # 传入pseudo_data时，进行第二轮训练，注意X_val不要变
        if pseudo_data is not None:
            X_pseudo_val, y_pseudo_val, X_pseudo_test, y_pseudo_test = pseudo_data
            if PSEUDO_WEIGHT[0]:
                weights = np.array(
                    [1] * len(X_train) + [PSEUDO_WEIGHT[0]] * len(X_pseudo_val[kfold_idx]) + [PSEUDO_WEIGHT[1]] * len(
                        X_pseudo_test))
                X_train, y_train = pd.concat([X_train, X_pseudo_val[kfold_idx], X_pseudo_test]), pd.concat(
                    [y_train, pd.Series(y_pseudo_val[kfold_idx], index=X_pseudo_val[kfold_idx].index),
                     pd.Series(y_pseudo_test, index=X_pseudo_test.index)])
            else:  # 置0则val集不加入伪标签
                weights = np.array([1] * len(X_train) + [PSEUDO_WEIGHT[1]] * len(X_pseudo_test))
                X_train, y_train = pd.concat([X_train, X_pseudo_test]), pd.concat(
                    [y_train, pd.Series(y_pseudo_test, index=X_pseudo_test.index)])

        # 训练lgm
        preprocessor = TRANS(preprocessor_dict)
        prep = preprocessor.fit(X_train, y_train)
        X_train_prep = prep.transform(X_train)
        X_val_prep = prep.transform(X_val)

        val_record = 0

        # 并行训练
        def train_clf(params):
            clf = lgb.LGBMClassifier(verbose=-1, n_jobs=n_jobs, **params, )
            clf.fit(X_train_prep, y_train,
                    sample_weight=weights,
                    eval_set=[(X_val_prep, y_val)],
                    eval_metric="auc" if OPT_METRIC == 'AUC' else 'binary_error',
                    # early_stopping_rounds=20,
                    callbacks=[early_stopping(stopping_rounds=EARLY_STOP_NUM), log_evaluation(period=0)])

            # 是否纠正训练结果分布? 可能过拟合
            # clf_ = CalibratedClassifierCV(estimator=clf,
            #                               method='sigmoid',
            #                               cv='prefit')
            # clf_.fit(X_val_prep, y_val)
            # model_s = Pipeline([
            #     ("prep", preprocessor),
            #     ("clf", clf_)
            # ])

            model_s = Pipeline([
                ("prep", preprocessor),
                ("clf", clf)
            ])
            return model_s

        # 每一折数据多组最优参数选最佳
        for model_s in Parallel(n_jobs=len(params_list))(delayed(train_clf)(params) for params in params_list):
            val_pred = model_s.predict_proba(X_val)[:, 1]
            auc_val_s = roc_auc_score(y_val, val_pred)
            acc_val_s, best_th_s = acc_score(y_val, val_pred)
            val_result = auc_val_s if OPT_METRIC == 'AUC' else acc_val_s
            if val_result > val_record:
                val_record, model, best_th, auc_val_, acc_val_ = val_result, model_s, best_th_s, auc_val_s, acc_val_s

        auc_val.append(auc_val_);
        acc_val.append(acc_val_)
        best_ths.append(best_th)
        models.append(model)

    print(auc_val, acc_val)
    auc_val, acc_val = sum(auc_val) / N_split, sum(acc_val) / N_split

    # 预测test，模型输出集成（平均）
    if return_all and X_test is not None:
        test_preds = np.zeros(len(X_test))
        for model_idx, (model, th) in enumerate(zip(models, best_ths)):
            # if final_select and model_idx==1:continue
            test_pred = norm(model.predict_proba(X_test)[:, 1], )
            print(roc_auc_score(y_test, test_pred), acc_score(y_test, test_preds))
            test_preds += test_pred
        test_preds /= len(models)
        auc_test = roc_auc_score(y_test, test_preds)
        acc_test = acc_score(y_test, test_preds)[0]
        return auc_val, acc_val, auc_test, acc_test, models, best_ths, kfold_inner
    else:
        return auc_val if OPT_METRIC == 'AUC' else acc_val


# 参数搜索范围
# 二轮训练过拟合风险高，只调整lambda
def params_searcher(X_train_val, y_train_val, preprocessor_dict, local_seed, all_params, pseudo_data=None, n_jobs=8):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500) if all_params is None else all_params[
                "n_estimators"],
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1) if all_params is None else all_params[
                "learning_rate"],
            "max_depth": trial.suggest_int("max_depth", 2, 6) if all_params is None else all_params["max_depth"],
            "num_leaves": trial.suggest_int("num_leaves", 5, 50) if all_params is None else all_params["num_leaves"],
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100) if all_params is None else all_params[
                "min_child_samples"],
            "subsample": trial.suggest_float("subsample", 0.6, 1.0) if all_params is None else all_params["subsample"],
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0) if all_params is None else all_params[
                "colsample_bytree"],
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0,
                                             log=True) if all_params is None else trial.suggest_float("lambda_l1",
                                                                                                      all_params[
                                                                                                          "lambda_l1"] * 0.1,
                                                                                                      all_params[
                                                                                                          "lambda_l1"] * 10,
                                                                                                      log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0,
                                             log=True) if all_params is None else trial.suggest_float("lambda_l2",
                                                                                                      all_params[
                                                                                                          "lambda_l2"] * 0.1,
                                                                                                      all_params[
                                                                                                          "lambda_l2"] * 10,
                                                                                                      log=True),
            "random_state": local_seed

        }
        return single_eval(X_train_val, y_train_val, preprocessor_dict, params_list=params, return_all=False,
                           pseudo_data=pseudo_data, n_jobs=n_jobs)

    return objective


# 自动超参搜索，all_params传入就只搜lamda
def optim_params(X_train_val, y_train_val, preprocessor_dict, local_seed=SEED[0], pseudo_data=None, n_jobs=8,
                 all_params=None):
    sampler = optuna.samplers.TPESampler(seed=local_seed)  # 固定随机性
    study = optuna.create_study(sampler=sampler, direction="maximize")
    objective = params_searcher(X_train_val, y_train_val, preprocessor_dict, local_seed=local_seed,
                                all_params=all_params, pseudo_data=pseudo_data, n_jobs=n_jobs)
    study.optimize(objective, n_trials=N_TRIALS)
    best_params = study.best_params
    # 会丢掉不搜的内容，这里补上
    best_params['random_state'] = local_seed
    if all_params is not None:
        for k, v in all_params.items():
            if k not in list(best_params.keys()):
                best_params[k] = v
    return study.best_value, best_params


fea_scoring_func = lambda x, y, prep, n_jobs: (
    optim_params(x, y, prep, n_jobs=n_jobs)[0] if OPTIM_PARAM_FOR_FEA else single_eval(x, y, prep,
                                                                                       params_list=ROBUST_PARAMS,
                                                                                       return_all=False, n_jobs=n_jobs))


# 内层特征集合优化，combos是目前已确定”操作集“，搜素范围是combos之外
# 加入特征时，候选是new_cols， 移除特征时，候选是全体
# 传入 best_params 时不重新搜索参数，注意比较的基准base_score也不能重新搜索，
# 需要基于一套鲁棒的参数
def optim_fea_inner(X_train_val, y_train_val, ori_cols, new_cols, combos, base_score, ablate_th=ABLATE_TH):
    def get_ablated_score(X_train_val, y_train_val, ori_cols, new_cols, base_score, featset, n_jobs=N_JOB_PER_CLF):
        ori_cols_ablated = [col for col in featset if col in ori_cols]
        new_cols_ablated = [col for col in featset if col in new_cols]
        preprocessor_dict = {"ori": ori_cols_ablated, "new": new_cols_ablated}
        return fea_scoring_func(X_train_val[featset], y_train_val, preprocessor_dict, n_jobs) - base_score

    # 每个参数组合并行搜索
    ablated_score = Parallel(n_jobs=N_JOB // (N_JOB_PER_CLF * 1))(
        delayed(get_ablated_score)(X_train_val, y_train_val, ori_cols, new_cols, base_score, featset)
        for featset in combos
    )
    # 只保留大于阈值的，并按分数排序
    scores = [(score, featset) for score, featset in zip(ablated_score, combos) if score > ablate_th]
    scores.sort(key=lambda x: x[0], reverse=True)
    return [score[1] for score in scores]


# 外层循环，先找独自能提升的，然后按顺序beam search得到最大组合
def optim_fea_outer(X_train_val, y_train_val, ori_cols, new_cols, combos, mode='add', order=1, ablate_th=ABLATE_TH):
    op_idx = 1
    while True:
        candidate = [col for col in (new_cols if (mode == 'add' or not OPTIM_ORI_FEA) else X_train_val.columns) if
                     col not in combos]
        # 设置基准组算base_score，只在提升base_score的交叉组中beam search
        basesets = list(dict.fromkeys(ori_cols + combos)) if mode == 'add' else [col for col in X_train_val.columns if
                                                                                 col not in combos]
        base_score = fea_scoring_func(X_train_val[basesets], y_train_val,
                                      {"ori": [col for col in basesets if col in ori_cols],
                                       "new": [col for col in basesets if col in new_cols]},
                                      n_jobs=8)
        cand_combos = [list(comb) for comb in combinations(candidate, order)]
        feat_combos = [
            list(dict.fromkeys(basesets + combo)) if mode == 'add' else [col for col in basesets if col not in combo]
            for combo in cand_combos]
        feat_combos = optim_fea_inner(X_train_val, y_train_val, ori_cols, new_cols, feat_combos, base_score,
                                      ablate_th=ablate_th)
        feat_combos = [[x for x in feat_combo + basesets if x not in feat_combo or x not in basesets] for feat_combo in
                       feat_combos]  # 异或解出操作集
        # print(feat_combos)
        # input('outer1')
        if len(feat_combos) == 0:
            return combos

        # beamsearch
        sub_combos, feat_idx = [], -1
        for feat_idx in tqdm(range(max(0, len(feat_combos) - BEAM_SEARCH + 1))):
            feat_combo = feat_combos[feat_idx]
            if all([fea in sub_combos for fea in feat_combo]):
                continue
            # 前一半含有当前步目标元素集合，后一半不含
            with_feat_combo_set = [list(dict.fromkeys(
                ori_cols + combos + sub_combos + feat_combo + [i_ for i in idxs for i_ in
                                                               feat_combos[i]])) if mode == 'add' else [col for col in
                                                                                                        X_train_val.columns
                                                                                                        if col not in (
                                                                                                                    combos + sub_combos + feat_combo + [
                                                                                                                i_ for i
                                                                                                                in idxs
                                                                                                                for i_
                                                                                                                in
                                                                                                                feat_combos[
                                                                                                                    i]])]
                                   for idxs in all_index_combos(BEAM_SEARCH - 1, feat_idx)]
            without_feat_combo_set = [list(dict.fromkeys(
                ori_cols + combos + sub_combos + [i_ for i in idxs for i_ in feat_combos[i]])) if mode == 'add' else [
                col for col in X_train_val.columns if
                col not in (combos + sub_combos + [i_ for i in idxs for i_ in feat_combos[i]])] for idxs in
                                      all_index_combos(BEAM_SEARCH - 1, feat_idx)]
            feat_combo_sets = with_feat_combo_set + without_feat_combo_set

            # 并行搜索一步的全二叉树决定是否留下当前元素
            base_score_ = Parallel(n_jobs=len(feat_combo_sets))(
                delayed(fea_scoring_func)(X_train_val[feat_combo_set],
                                          y_train_val,
                                          {"ori": [col for col in feat_combo_set if col in ori_cols],
                                           "new": [col for col in feat_combo_set if col in new_cols]},
                                          n_jobs=N_JOB_PER_CLF)
                for feat_combo_set in feat_combo_sets
            )
            if max(base_score_[:len(with_feat_combo_set)]) > max(base_score_[len(with_feat_combo_set):]):
                sub_combos = list(dict.fromkeys(sub_combos + feat_combo))
        # beamsearch最后尾巴元素处理
        feat_combos = feat_combos[feat_idx + 1:]
        feat_combo_sets = [list(dict.fromkeys(
            ori_cols + combos + sub_combos + [i_ for i in idxs for i_ in feat_combos[i]])) if mode == 'add' else [col
                                                                                                                  for
                                                                                                                  col in
                                                                                                                  X_train_val.columns
                                                                                                                  if
                                                                                                                  col not in (
                                                                                                                              combos + sub_combos + [
                                                                                                                          i_
                                                                                                                          for
                                                                                                                          i
                                                                                                                          in
                                                                                                                          idxs
                                                                                                                          for
                                                                                                                          i_
                                                                                                                          in
                                                                                                                          feat_combos[
                                                                                                                              i]])]
                           for idxs in all_index_combos(len(feat_combos), -1)]
        base_score_ = Parallel(n_jobs=len(feat_combo_sets))(
            delayed(fea_scoring_func)(X_train_val[feat_combo_set],
                                      y_train_val,
                                      {"ori": [col for col in feat_combo_set if col in ori_cols],
                                       "new": [col for col in feat_combo_set if col in new_cols]},
                                      n_jobs=N_JOB_PER_CLF)
            for feat_combo_set in feat_combo_sets
        )
        sub_combos = list(dict.fromkeys(
            sub_combos + [i_ for i in all_index_combos(len(feat_combos), -1)[base_score_.index(max(base_score_))] for i_
                          in feat_combos[i]]))
        ###################################   end beam search

        # print(sub_combos)
        # input('outer2')
        if len(sub_combos) == 0:
            return combos
        combos = list(dict.fromkeys(combos + sub_combos))
        op_idx += 1


# 筛选特征
def optim_fea(X_train_val, y_train_val, ori_cols, ablate_th=ABLATE_TH):
    ori_cols = ori_cols.copy()
    new_cols = [col for col in X_train_val.columns if col not in ori_cols]

    # spearman+pearson先过滤高相关，这部分会过拟合并且影响参数设置
    if OPTIM_CORR:
        ori_cols, new_cols = remove_correlated(X_train_val, y_train_val, ori_cols, corr_thres=CORR_THRES,
                                               mode='spearman')
        X_train_val = X_train_val[ori_cols + new_cols]
        ori_cols, new_cols = remove_correlated(X_train_val, y_train_val, ori_cols, corr_thres=CORR_THRES,
                                               mode='pearson')
        X_train_val = X_train_val[ori_cols + new_cols]

    # 迭代一步增加特征一步减少特征，直到收敛
    op_record = []
    while True:
        all_cols = ori_cols + new_cols
        combos = []
        # 增加new_cols中的1~ORDER阶组合
        for order in range(ORDER):
            c = optim_fea_outer(X_train_val[all_cols], y_train_val, ori_cols, new_cols, combos, 'add', order + 1,
                                ablate_th=ablate_th)
            combos = list(dict.fromkeys(combos + c))

        new_cols_ = combos.copy()
        op_record.append(('add', combos))
        # print(op_record)
        # input('add')

        # 减少全部（ori_cols+new_cols_）中的1~ORDER阶组合
        combos = []
        for order in range(ORDER):
            c = optim_fea_outer(X_train_val[ori_cols + new_cols_], y_train_val, ori_cols, new_cols_, combos, 'remove',
                                order + 1, ablate_th=ablate_th)
            combos = list(dict.fromkeys(combos + c))
        ori_cols, new_cols = [col for col in (ori_cols + new_cols_) if col not in combos], []
        op_record.append(('remove', combos))
        # print(op_record)
        # input('remove')
        if len(set(new_cols_) ^ set(combos)) == 0:
            break
        new_cols = [col for col in all_cols if col not in ori_cols]

    return ori_cols


# 产生伪标签数据集
def optim_data(X, y, X_, models, best_ths=None):
    X_pseudo_val, y_pseudo_val, pseudo_test = [], [], np.zeros(len(X_))
    # 必须使用相同分割，否则不能用val数据
    kfold_inner = StratifiedKFold(n_splits=N_split, shuffle=True, random_state=SEED[0]).split(X,
                                                                                              y)  # if kfold_inner is None else kfold_inner
    for (_, val_idx), model, th in zip(kfold_inner, models, best_ths):
        X_val = X.iloc[val_idx]

        # 每轮只预测没见过的val（留下的一折），和全体test
        pseudo_test += norm(model.predict_proba(X_)[:, 1], )
        pseudo_probs = model.predict_proba(X_val)[:, 1]
        conf_mask = (pseudo_probs > PSEUDO_TH) | (pseudo_probs < (1 - PSEUDO_TH))  # 高置信过滤
        X_pseudo_val.append(X_val[conf_mask].copy())
        y_pseudo_val.append((pseudo_probs[conf_mask] > 0.5).astype(int))

    pseudo_test /= len(models)
    conf_mask = (pseudo_test > PSEUDO_TH) | (pseudo_test < (1 - PSEUDO_TH))
    X_pseudo_test = X_[conf_mask].copy()
    y_pseudo_test = (pseudo_test[conf_mask] > 0.5).astype(int)

    return X_pseudo_val, y_pseudo_val, X_pseudo_test, y_pseudo_test


def main(X, y, ori_cols=ORI_COLS, ablate_th=ABLATE_TH):
    auc_lgbm, auc_lgbm_, acc_lgbm, acc_lgbm_, auc_bl, acc_bl, results = [], [], [], [], [], [], []
    # outter for eval performance
    #     split_group = df["TRG"].astype(str)+'_'+df["group"].astype(str)
    kfold_outter = StratifiedKFold(n_splits=N_split, shuffle=True, random_state=SEED[0])

    # 每一折的训练并行
    def cv_single(outter_idx, train_val_idx, test_idx):
        X_train_val, X_test = X.iloc[train_val_idx], X.iloc[test_idx]
        y_train_val, y_test = y.iloc[train_val_idx], y.iloc[test_idx]

        # automl基准
        auc_test_bl, acc_test_bl = single_automl(X_train_val, y_train_val, X_test, y_test)

        # 先优化特征
        if OPTIM_FEA:
            cols_optim = optim_fea(X_train_val, y_train_val, ori_cols, ablate_th=ablate_th)
            ori_cols_optim, new_cols_optim = [col for col in cols_optim if col in ori_cols], [col for col in cols_optim
                                                                                              if col in (
                                                                                                          set(X_train_val.columns) - set(
                                                                                                      ori_cols))]
            preprocessor_dict = {"ori": ori_cols_optim, "new": new_cols_optim}
            X_train_val, X_test = X_train_val[cols_optim], X_test[cols_optim]  # 更新全体数据
        else:
            ori_cols_optim, new_cols_optim = ori_cols, [col for col in X_train_val.columns if col not in ori_cols]
            preprocessor_dict = {"ori": ori_cols_optim, "new": new_cols_optim}

        # 第一轮参数优化和预测
        best_params = optim_params(X_train_val, y_train_val, preprocessor_dict)[1]
        _, _, auc_test_lgbm, acc_test_lgbm, models, best_ths, kfold_inner = single_eval(X_train_val, y_train_val,
                                                                                        preprocessor_dict, best_params,
                                                                                        X_test=X_test, y_test=y_test)
        print(
            f"Test Fold{outter_idx:02d} LGBM-1st: {auc_test_lgbm:.4f}/{acc_test_lgbm:.4f} Baseline: {auc_test_bl:.4f}/{acc_test_bl:.4f}/{y_test.mean():.4f}")

        # 产生伪标签并进行第二轮训练
        pseudo_data = optim_data(X_train_val, y_train_val, X_test, models, best_ths)
        best_params = [optim_params(X_train_val, y_train_val, preprocessor_dict, local_seed=s, pseudo_data=pseudo_data,
                                    all_params=None if OPTIM_PARAM_FOR_PSEU else best_params)[1] for s in SEED]
        _, _, auc_test_lgbm_, acc_test_lgbm_, _, _, _ = single_eval(X_train_val, y_train_val, preprocessor_dict,
                                                                    best_params, X_test=X_test, y_test=y_test,
                                                                    kfold_inner=kfold_inner, final_select=True)
        print(f"Test Fold{outter_idx:02d} LGBM-2nd: {auc_test_lgbm_:.4f}/{acc_test_lgbm_:.4f}")

        return [auc_test_lgbm, acc_test_lgbm, auc_test_lgbm_, acc_test_lgbm_, auc_test_bl, acc_test_bl]

    # 串行
    # results = np.array([cv_single(outter_idx, train_val_idx, test_idx) for outter_idx, (train_val_idx, test_idx) in enumerate(kfold_outter.split(X, y))])
    # # results = []
    # # for outter_idx, (train_val_idx, test_idx) in enumerate(kfold_outter.split(X, y)):
    # #     results.append(cv_single(outter_idx, train_val_idx, test_idx))
    # # results = np.array(results)
    # 并行 并行调度好像有问题
    results = np.array(Parallel(n_jobs=N_split)(
        delayed(cv_single)(outter_idx, train_val_idx, test_idx) for outter_idx, (train_val_idx, test_idx) in
        enumerate(kfold_outter.split(X, y))))
    auc_lgbm, acc_lgbm, auc_lgbm_, acc_lgbm_, auc_bl, acc_bl = results[:, 0].mean(), results[:, 1].mean(), results[:,
                                                                                                           2].mean(), results[
                                                                                                                      :,
                                                                                                                      3].mean(), results[
                                                                                                                                 :,
                                                                                                                                 4].mean(), results[
                                                                                                                                            :,
                                                                                                                                            5].mean()

    print(
        f"Test KFoldAvg LGBM-1: {auc_lgbm:.4f}/{acc_lgbm:.4f} LGBM-2: {auc_lgbm_:.4f}/{acc_lgbm_:.4f} Baseline: {auc_bl:.4f}/{acc_bl:.4f}")

    return auc_lgbm, acc_lgbm, auc_lgbm_, acc_lgbm_, auc_bl, acc_bl


# TODO
# 模型筛选策略
# TODO


df = pd.read_csv("data.csv")
df.drop(columns=["ID_T", "序号"], inplace=True)
y = (df["疗效"] == "好").astype(int)

new_cols = []
X = df[ORI_COLS]
X = attention_fill(X, K=5)

# # 绘制每个数值列的分布直方图
# for col in ORI_COLS:
#     plt.figure()
#     X[col].hist()
#     plt.title(f"Distribution of {col}")
#     plt.xlabel(col)
#     plt.ylabel("Frequency")
#     plt.show()

# 1. 均值
X_ = pd.DataFrame()
X_['LTBP1_TGFBI_sum'] = X[['LTBP1', 'TGFBI']].mean(axis=1)
X_['FN1_TGFBI_sum'] = X[['FN1', 'TGFBI']].mean(axis=1)
X_['LBP_FCN3_sum'] = X[['LBP', 'FCN3']].mean(axis=1)
X_['LBP_APCS_sum'] = X[['LBP', 'APCS']].mean(axis=1)
X_['LBP_ORM2_sum'] = X[['LBP', 'ORM2']].mean(axis=1)
# 没出现过 X_['APCS_ORM2_sum']           = X[['APCS','ORM2']].mean(axis=1)
X_['FN1_ORM2_sum'] = X[['FN1', 'ORM2']].mean(axis=1)
# corr95 X_['FN1_COL6A3_sum']        = X[['FN1','COL6A3']].mean(axis=1)
X_['FN1_ANPEP'] = X[['FN1', 'ANPEP']].mean(axis=1)
X_['COL6A3_ANPEP'] = X[['COL6A3', 'ANPEP']].mean(axis=1)
X_['COL6A3_HRNR'] = X[['COL6A3', 'HRNR']].mean(axis=1)
# corr95 X_['acute_phase_sum']   = X[['APCS','ORM2']].mean(axis=1)
X_['heat_shock_sum'] = X[['HSPA5', 'HSPA8']].mean(axis=1)
X_['rec_lig_sum'] = X[['LRP1', 'APOA2']].mean(axis=1)

# 2. 比值
X_['LTBP1_TGFBI_sum_to_IGHA2'] = np.log1p(X_['LTBP1_TGFBI_sum'] / X['IGHA2'].replace(0, np.nan))
X_['LTBP1_TGFBI_sum_to_CD151'] = np.log1p(X_['LTBP1_TGFBI_sum'] / X['CD151'].replace(0, np.nan))
X_['heat_shock_sum_to_HPR'] = np.log1p(X_['heat_shock_sum'] / X['HPR'].replace(0, np.nan))
X_['LRP1_to_FN1_COL6A3_sum'] = np.log1p(X['LRP1'] / X[['FN1', 'COL6A3']].mean(axis=1).replace(0, np.nan))
X_['LBP_FCN3_sum_to_IGHA2'] = np.log1p(X_['LBP_FCN3_sum'] / X['IGHA2'].replace(0, np.nan))
X_['FN1_ORM2_sum_to_LPA'] = np.log1p(X_['FN1_ORM2_sum'] / X['LPA'].replace(0, np.nan))
X_['COL6A3_to_HEG1'] = np.log1p(X['COL6A3'] / X['HEG1'].replace(0, np.nan))
X_['HRNR_to_HEG1'] = np.log1p(X['HRNR'] / X['HEG1'].replace(0, np.nan))
# corr95 X_['TGFBI_to_IGHA2']   =   np.log1p(X['TGFBI']  /  X['IGHA2'].replace(0, np.nan))
X_['LTBP1_to_IGHA2'] = np.log1p(X['LTBP1'] / X['IGHA2'].replace(0, np.nan))
X_['TGFBI_sum_to_CD151'] = np.log1p(X['TGFBI'] / X['CD151'].replace(0, np.nan))
X_['LTBP1_to_CD151'] = np.log1p(X['LTBP1'] / X['CD151'].replace(0, np.nan))  # 这个特征不错
# corr95 X_['HSPA8_to_HPR']     =   np.log1p(X['HSPA8']  /  X['HPR'].replace(0, np.nan))
# corr95 X_['HSPA5_to_HPR']     =   np.log1p(X['HSPA5']  /  X['HPR'].replace(0, np.nan))
# 没出现过 X_['HSPA5_to_LPA']     =   np.log1p(X['HSPA5']  /  X['LPA'].replace(0, np.nan))
X_['LRP1_to_COL6A3'] = np.log1p(X['LRP1'] / X['COL6A3'].replace(0, np.nan))
X_['LRP1_to_FN1'] = np.log1p(X['LRP1'] / X['FN1'].replace(0, np.nan))
# corr95 X_['FCN3_to_IGHA2']    = np.log1p(X['FCN3']  /   X['IGHA2'].replace(0, np.nan))
X_['FN1_to_LPA'] = np.log1p(X['FN1'] / X['LPA'].replace(0, np.nan))
X_['ORM2_to_LPA'] = np.log1p(X['ORM2'] / X['LPA'].replace(0, np.nan))
X_['TFRC_to_HPR'] = np.log1p(X['TFRC'] / X['HPR'].replace(0, np.nan))
X_['IGHA2_to_LBP'] = np.log1p(X['IGHA2'] / X['LBP'].replace(0, np.nan))
X_['LBA_to_APOA2'] = np.log1p(X['LPA'] / X['APOA2'].replace(0, np.nan))
# corr95 X_['LBP_to_ORM2']       = np.log1p(X['LBP']    / X['ORM2'].replace(0, np.nan))
# 没出现过 X_['TFRC_to_LRP1']      = np.log1p(X['TFRC']   / X['LRP1'].replace(0, np.nan))
X_['HSPA5_to_HSPA8'] = np.log1p(X['HSPA5'] / X['HSPA8'].replace(0, np.nan))
# 没出现过 X_['APCS_to_FCN3']      = np.log1p(X['APCS']   / X['FCN3'].replace(0, np.nan))
X_ = X_.apply(lambda col: col.fillna(col.max()))

# 3. 乘积
# corr95 X_['heat_shock_gmean']  = (X['HSPA5'] * X['HSPA8'])**0.5
# 没出现过 X_['APCS_mul_ANPEP'] =  (X['APCS']  *  X['ANPEP'])**0.5
X_['ORM2_mul_ANPEP'] = (X['ORM2'] * X['ANPEP']) ** 0.5
# corr95 X_['LTBP1_mul_TGFBI']   = (X['LTBP1'] * X['TGFBI'])**0.5
# 没出现过 X_['HEG1_mul_CD151']     = (X['HEG1']   * X['CD151'])**0.5
X_['LBP_mul_CD151'] = (X['LBP'] * X['CD151']) ** 0.5
# 没出现过 X_['PLA2G7_mul_TGFBI']  = (X['PLA2G7']* X['TGFBI'])**0.5
X_['TFRC_mul_LRP1'] = (X['TFRC'] * X['LRP1']) ** 0.5
X_['APOA2_mul_LPA'] = (X['APOA2'] * X['LPA']) ** 0.5

# 4. 差值 & 差值×比值
X_['LBP_minus_PLA2G7'] = X['LBP'] - X['PLA2G7']
# corr95 X_['LBP_minus_ORM2']      = X['LBP'] - X['ORM2']
X_['LPA_minus_FN1'] = X['LPA'] - X['FN1']
# 感觉没意义 X_['abs_LBP_minus_PLA2G7']      = (X['LBP'] - X['PLA2G7']).abs()
# 感觉没意义 X_['abs_LBP_minus_ORM2']      = (X['LBP'] - X['ORM2']).abs()
# 感觉没意义 X_['abs_LPA_minus_FN1']      = (X['LPA'] - X['FN1']).abs()

# # 5. 幂／根／对
# 感觉没意义 X_['TFRC_sq']           = X['TFRC']**2
# 感觉没意义 X_['sqrt_COL6A3']       = np.sqrt(X['COL6A3'].clip(lower=0))
# 感觉没意义 X_['log1p_ANPEP']       = np.log1p(X['ANPEP'].clip(lower=0))

# 6. 三元
# corr95 X_['APCS_ORM2_sum_mul_ANPEP']    = (X_['APCS_ORM2_sum']*X['ANPEP']) ** (1/2)
# 没出现过 X_['LBP_APCS_ORM2_sum']           = X[['LBP','APCS','ORM2']].mean(axis=1)
# 没出现过 X_['ecm_sum']                     = X[['FN1','COL6A3','TGFBI']].mean(axis=1)
X_['FN1_COL6A3_ANPEP'] = X[['FN1', 'COL6A3', 'ANPEP']].mean(axis=1)
# 太长 X_['LBPtoORM2_mul_diff_LBP_ORM2'] = np.log1p(X['LBP']    / X['ORM2'].replace(0, np.nan))
# 太长 X_ = X_.apply(lambda col: col.fillna(col.max()))
# 太长 X_['LBPtoORM2_mul_diff_LBP_ORM2'] = X_['LBPtoORM2_mul_diff_LBP_ORM2'] * (X['LBP'] - X['ORM2'])
X_['LBP_mul_CD151_mul_TFRC'] = (X['LBP'] * X['CD151'] * X['TFRC']) ** (1 / 3)
# 没出现过 X_['hs_module_mul_TGFBI']         = (X_['heat_shock_sum'] * X['TGFBI']) ** (1/2)
X_['acute_FCN3_gmean'] = (X['APCS'] * X['ORM2'] * X['FCN3']) ** (1 / 3)
# corr95 X_['ECM_pathway_score'] = (X['FN1']*0.4 + X['COL6A3']*0.3 + X['TGFBI']*0.3)


print(main(pd.concat([X, X_] if OPTIM_FEA else X, axis=1), y))