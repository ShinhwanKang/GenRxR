import warnings
import numpy as np
from sklearn.metrics import jaccard_score, f1_score, average_precision_score

warnings.filterwarnings("ignore")

def multi_label_metric(y_gt, y_pred, y_prob):
    def jaccard(y_gt, y_pred):
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = np.where(y_pred[b] == 1)[0]
            inter = set(out_list) & set(target)
            union = set(out_list) | set(target)
            jaccard_score = 0 if union == 0 else len(inter) / len(union)
            score.append(jaccard_score)
        return np.mean(score)

    def average_prc(y_gt, y_pred): 
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = np.where(y_pred[b] == 1)[0]
            inter = set(out_list) & set(target)
            prc_score = 0 if len(out_list) == 0 else len(inter) / len(out_list)
            score.append(prc_score)
        return score

    def average_recall(y_gt, y_pred):
        score = []
        for b in range(y_gt.shape[0]):
            target = np.where(y_gt[b] == 1)[0]
            out_list = np.where(y_pred[b] == 1)[0]
            inter = set(out_list) & set(target)
            recall_score = 0 if len(target) == 0 else len(inter) / len(target)
            score.append(recall_score)
        return score

    def average_f1(average_prc, average_recall):
        score = []
        for idx in range(len(average_prc)):
            if average_prc[idx] + average_recall[idx] == 0:
                score.append(0)
            else:
                score.append(2* average_prc[idx]* average_recall[idx] / (average_prc[idx] + average_recall[idx]))
        return score

    def precision_auc(y_gt, y_prob):
        all_micro = []
        for b in range(len(y_gt)):
            try:
                all_micro.append(average_precision_score(y_gt[b], y_prob[b], average="macro"))
            except ValueError:
                all_micro.append(0)
        return np.mean(all_micro)

    if y_prob is None:
        prauc = 0
    else:
        prauc = precision_auc(y_gt, y_prob)

    ja = jaccard(y_gt, y_pred)
    avg_prc = average_prc(y_gt, y_pred) 
    avg_recall = average_recall(y_gt, y_pred) 
    avg_f1 = average_f1(avg_prc, avg_recall) 

    return ja, prauc, np.mean(avg_prc), np.mean(avg_recall), np.mean(avg_f1)

def macro_metric(y_gt, y_pred, y_prob):
    macro_f1 = f1_score(y_gt, y_pred, average='macro')
    macro_jaccard = jaccard_score(y_gt, y_pred, average='macro')

    if y_prob is None:
        macro_prauc = 0
    else:
        try:
            macro_prauc = average_precision_score(y_gt, y_prob, average='macro')
        except ValueError:
            macro_prauc = 0.

    return macro_jaccard, macro_f1, macro_prauc