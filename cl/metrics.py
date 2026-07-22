"""Continual-learning metrics, all derived from the T x T accuracy matrix R.

R[i][j] = accuracy on task j after finishing training stage i.

    Average Accuracy  ACC  = mean_j R[T-1][j]
        how good the model is at everything, at the end.

    Backward Transfer  BWT = mean_{j<T-1} ( R[T-1][j] - R[j][j] )
        how much learning later tasks helped (+) or hurt (-) earlier ones.
        Strongly negative BWT *is* catastrophic forgetting.

    Forgetting         FGT = mean_{j<T-1} ( max_{i>=j} R[i][j] - R[T-1][j] )
        same idea, but measured from each task's best-ever score. Always >= 0-ish.

    Forward Transfer   FWT = mean_{j>0} ( R[j-1][j] - zeroshot[j] )
        how much training on earlier tasks helped a task before we ever saw it.
"""

import numpy as np


def average_accuracy(matrix) -> float:
    return float(np.mean(np.asarray(matrix, dtype=float)[-1]))


def backward_transfer(matrix) -> float:
    R = np.asarray(matrix, dtype=float)
    T = R.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))


def forgetting(matrix) -> float:
    R = np.asarray(matrix, dtype=float)
    T = R.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([R[j:T, j].max() - R[T - 1, j] for j in range(T - 1)]))


def forward_transfer(matrix, zeroshot=None) -> float:
    R = np.asarray(matrix, dtype=float)
    T = R.shape[0]
    if zeroshot is None or T < 2:
        return 0.0
    z = np.asarray(zeroshot, dtype=float)
    return float(np.mean([R[j - 1, j] - z[j] for j in range(1, T)]))


def learning_accuracy(matrix) -> float:
    """Mean of the diagonal: how well each task was learned when it was current."""
    R = np.asarray(matrix, dtype=float)
    return float(np.mean(np.diag(R)))


def summarize(matrix, zeroshot=None) -> dict:
    return {
        "avg_accuracy": average_accuracy(matrix),
        "learning_accuracy": learning_accuracy(matrix),
        "backward_transfer": backward_transfer(matrix),
        "forgetting": forgetting(matrix),
        "forward_transfer": forward_transfer(matrix, zeroshot),
    }


def format_matrix(matrix, tasks, zeroshot=None) -> str:
    """Pretty ASCII table summarizing the accuracy matrix and derived metrics."""
    R = np.asarray(matrix, dtype=float)
    w = max(10, max(len(t) for t in tasks) + 2)
    lines = []
    head = "after training".ljust(18) + "".join(t.rjust(w) for t in tasks) + "avg".rjust(w)
    lines.append(head)
    lines.append("-" * len(head))
    if zeroshot is not None:
        row = "zero-shot".ljust(18) + "".join(f"{a*100:.1f}".rjust(w) for a in zeroshot)
        lines.append(row + f"{np.mean(zeroshot)*100:.1f}".rjust(w))
    for i, t in enumerate(tasks[: R.shape[0]]):
        row = f"{i+1}. {t}".ljust(18) + "".join(f"{a*100:.1f}".rjust(w) for a in R[i])
        lines.append(row + f"{R[i].mean()*100:.1f}".rjust(w))
    s = summarize(matrix, zeroshot)
    lines.append("")
    lines.append(
        f"ACC {s['avg_accuracy']*100:.1f}   "
        f"LA {s['learning_accuracy']*100:.1f}   "
        f"BWT {s['backward_transfer']*100:+.1f}   "
        f"FGT {s['forgetting']*100:.1f}   "
        f"FWT {s['forward_transfer']*100:+.1f}"
    )
    return "\n".join(lines)
