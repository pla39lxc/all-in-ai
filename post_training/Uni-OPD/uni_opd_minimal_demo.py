from __future__ import annotations
from dataclasses import dataclass
import math
import random
import torch

@dataclass
class Sample:
    prompt: str
    student_log_probs: torch.Tensor
    teacher_log_probs: torch.Tensor
    response_correct: bool
    group_id: int = 0
    remove_sample: bool = False

    def mean_advantage(self) -> float:
        return float(self.advantage().mean().item())

    def advantage(self) -> torch.Tensor:
        return (self.teacher_log_probs - self.student_log_probs)


def extract_teacher_log_probs(
    input_token_logprobs: list[list[float]],
    response_length: int,
) -> torch.Tensor:
    vals = [item[0] for item in input_token_logprobs[1:]]
    out = torch.tensor(vals, dtype=torch.float32)
    return out[-response_length:]


def balance_rollout_samples(
    groups: list[list[Sample]],
    ratio: float = 1.0,
    mode: str = "sample",
    seed: int = 0,
) -> None:
    
    rng = random.Random(seed)

    def mask_excess(correct: list[Sample], incorrect: list[Sample]) -> None:
        if ratio < 0:
            return
        if ratio == 0:
            for s in correct:
                s.remove_sample = True
            return
        if math.isinf(ratio):
            for s in incorrect:
                s.remove_sample = True
            return
        n_correct, n_incorrect = len(correct), len(incorrect)
        if n_correct == 0 or n_incorrect == 0:
            return
        
        # 期望的正确样本数量
        desired_correct = int(n_incorrect * ratio)
        # 期望的错误样本数量
        desired_incorrect = int(n_correct / ratio) if ratio > 0 else n_correct
        if n_correct > desired_correct and desired_correct >= 1:
            for s in rng.sample(correct, n_correct - desired_correct):
                s.remove_sample = True
        elif n_incorrect > desired_incorrect and desired_incorrect >= 1:
            for s in rng.sample(incorrect, n_incorrect - desired_incorrect):
                s.remove_sample = True

    if mode == "global":
        flat = [s for g in groups for s in g]
        correct = [s for s in flat if s.response_correct is True]
        incorrect = [s for s in flat if s.response_correct is not True]
        mask_excess(correct, incorrect)
        return

    elif mode == "sample":
        for group in groups:
            correct = [s for s in group if s.response_correct is True]
            incorrect = [s for s in group if s.response_correct is not True]
            mask_excess(correct, incorrect)
        return
    
    else:
        raise ValueError(f"unknown balance mode: {mode}")


def _gap(values_pos: list[float], values_neg: list[float], mode: str) -> float:
    
    if mode == "mean":
        return sum(values_pos) / len(values_pos) - sum(values_neg) / len(values_neg)
    if mode == "minmax":
        return min(values_pos) - max(values_neg)
    raise ValueError(f"unknown margin mode: {mode}")


def margin_shift_group(
    group: list[Sample],
    delta: float = 0.0,
    mode: str = "mean",
    direction: str = "correct_up",
) -> list[torch.Tensor]:
    
    advs = [s.advantage().clone() for s in group]
    pos_idx = [i for i, s in enumerate(group) if s.response_correct is True]
    neg_idx = [i for i, s in enumerate(group) if s.response_correct is False]
    if not pos_idx or not neg_idx:
        return advs

    mean_advs = [float(a.mean().item()) for a in advs]
    pos_vals = [mean_advs[i] for i in pos_idx]
    neg_vals = [mean_advs[i] for i in neg_idx]
    cur_gap = _gap(pos_vals, neg_vals, mode)
    if cur_gap >= delta:
        return advs

    shift = delta - cur_gap
    if direction == "correct_up":
        for i in pos_idx:
            advs[i] = advs[i] + shift
    elif direction == "incorrect_down":
        for i in neg_idx:
            advs[i] = advs[i] - shift
    elif direction == "both":
        half = shift / 2.0
        for i in pos_idx:
            advs[i] = advs[i] + half
        for i in neg_idx:
            advs[i] = advs[i] - half
    else:
        raise ValueError(f"unknown direction: {direction}")
    return advs


def greedy_margin_mask_group(
    group: list[Sample],
    delta: float = 0.0,
    mode: str = "mean",
    min_retain_ratio: float = 0.25,
) -> list[torch.Tensor]:
    
    advs = [s.advantage().clone() for s in group]
    scored = [(float(a.mean().item()), i) for i, a in enumerate(advs)]
    pos = sorted([x for x in scored if group[x[1]].response_correct is True], key=lambda x: x[0])
    neg = sorted([x for x in scored if group[x[1]].response_correct is False], key=lambda x: -x[0])
    if not pos or not neg:
        return advs

    min_pos = max(1, int(len(pos) * min_retain_ratio))
    min_neg = max(1, int(len(neg) * min_retain_ratio))
    pos_ptr, neg_ptr = 0, 0
    masked: set[int] = set()

    while _gap([v for v, _ in pos[pos_ptr:]], [v for v, _ in neg[neg_ptr:]], mode) < delta:
        rem_pos = pos[pos_ptr:]
        rem_neg = neg[neg_ptr:]
        can_drop_pos = len(rem_pos) > min_pos
        can_drop_neg = len(rem_neg) > min_neg
        if not can_drop_pos and not can_drop_neg:
            break

        cur_gap = _gap([v for v, _ in rem_pos], [v for v, _ in rem_neg], mode)
        best_gap = cur_gap
        best_action = None
        if can_drop_pos:
            new_gap = _gap([v for v, _ in rem_pos[1:]], [v for v, _ in rem_neg], mode)
            if new_gap > best_gap:
                best_gap = new_gap
                best_action = "pos"
        if can_drop_neg:
            new_gap = _gap([v for v, _ in rem_pos], [v for v, _ in rem_neg[1:]], mode)
            if new_gap > best_gap:
                best_gap = new_gap
                best_action = "neg"
        if best_action is None:
            break

        if best_action == "pos":
            masked.add(rem_pos[0][1])
            pos_ptr += 1
        else:
            masked.add(rem_neg[0][1])
            neg_ptr += 1

    for i in masked:
        advs[i] = torch.zeros_like(advs[i])
    return advs


def uni_opd_loss(
    groups: list[list[Sample]],
    calibration: str = "shift",
    balance_ratio: float = 1.0,
    balance_mode: str = "global",
    margin_mode: str = "minmax",
    margin_delta: float = 0.0,
    margin_direction: str = "correct_up",
    min_retain_ratio: float = 0.25,
) -> torch.Tensor:
    
    balance_rollout_samples(groups, ratio=balance_ratio, mode=balance_mode)

    weighted_terms: list[torch.Tensor] = []
    for group in groups:
        active = [s for s in group if not s.remove_sample]
        if not active:
            continue

        if calibration == "shift":
            calibrated = margin_shift_group(
                active,
                delta=margin_delta,
                mode=margin_mode,
                direction=margin_direction,
            )
        elif calibration == "mask":
            calibrated = greedy_margin_mask_group(
                active,
                delta=margin_delta,
                mode=margin_mode,
                min_retain_ratio=min_retain_ratio,
            )
        elif calibration == "none":
            calibrated = [s.advantage() for s in active]
        else:
            raise ValueError(f"unknown calibration: {calibration}")

        for sample, adv in zip(active, calibrated):
            weighted_terms.append(-(adv.detach() * sample.student_log_probs).sum())

    if not weighted_terms:
        return torch.tensor(0.0)
    return torch.stack(weighted_terms).mean()


def make_demo_group() -> list[list[Sample]]:
    
    g0 = [
        Sample(
            prompt="q0",
            student_log_probs=torch.tensor([-1.1, -1.0, -1.2]),
            teacher_log_probs=torch.tensor([-0.9, -0.8, -1.0]),
            response_correct=True,
            group_id=0,
        ),
        Sample(
            prompt="q0",
            student_log_probs=torch.tensor([-0.6, -0.7, -0.5]),
            teacher_log_probs=torch.tensor([-0.4, -0.6, -0.3]),
            response_correct=False,
            group_id=0,
        ),
    ]
    g1 = [
        Sample(
            prompt="q1",
            student_log_probs=torch.tensor([-1.4, -1.3]),
            teacher_log_probs=torch.tensor([-1.2, -1.0]),
            response_correct=True,
            group_id=1,
        ),
        Sample(
            prompt="q1",
            student_log_probs=torch.tensor([-0.9, -1.1]),
            teacher_log_probs=torch.tensor([-1.0, -1.2]),
            response_correct=False,
            group_id=1,
        ),
    ]
    return [g0, g1]


if __name__ == "__main__":
    groups = make_demo_group()
    loss = uni_opd_loss(
        groups,
        calibration="shift",
        balance_ratio=1.0,
        balance_mode="global",
        margin_mode="minmax",
        margin_delta=0.2,
        margin_direction="correct_up",
    )
    print(f"uni_opd_loss={loss.item():.6f}")
