from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import sqrt
from typing import List


@dataclass(frozen=True)
class RubricItem:
    criterion_id: str
    criterion: str
    points: int


@dataclass(frozen=True)
class StructuredRubric:
    rubrics: List[RubricItem]

    @property
    def maximum_score(self) -> int:
        return sum(item.points for item in self.rubrics)


@dataclass(frozen=True)
class VerifierScore:
    judgement: List[bool]
    final_score: int


@dataclass(frozen=True)
class PairResult:
    teacher_scores: List[int]
    student_score: int
    reward: float


class TeacherClient:
    def generate(self, prompt: str) -> List[str]:
        return [
            "We compute 2+2=4. Final answer: 4.",
            "2 plus 2 equals 4, so the final answer is 4.",
        ]
        

class RubricatorClient:
    def generate(self, prompt: str, teacher_responses: List[str], student_responses: List[str]) -> StructuredRubric:
        rubrics = [
            RubricItem("c1", "Gives an explicit final answer.", 2),
            RubricItem("c2", "Answer is numerically correct for the prompt.", 3),
            RubricItem("c3", "Shows at least one reasoning step.", 1),
        ]
        return StructuredRubric(rubrics=rubrics)


@dataclass(frozen=True)
class AnswerScore:
    answer_index: int
    judgement: List[bool]
    final_score: int


@dataclass(frozen=True)
class GroupVerifierScores:
    answers: List[AnswerScore]


@dataclass(frozen=True)
class AnswerItem:
    source: str
    source_index: int
    text: str


class VerifierClient:
    def score_group(self, prompt: str, rubric: StructuredRubric, answers: List[str]) -> GroupVerifierScores:
        # 验证器是同时对教师和学生的答案进行评分的，评分时不区分来源（盲审），完全根据文本内容和评分标准来打分。
        scored_answers: List[AnswerScore] = []
        
        # 如下过程应该是由模型生成结构化评分内容的，这里直接用规则来模拟评分过程。
        # ```json
        # {
        # "schema_version": "ropd.batch_verifier.v2",
        # "answers": [
        #     {
        #     "answer_index": 1,
        #     "judgement": [true, false, true],
        #     "final_score": 7
        #     },
        #     {
        #     "answer_index": 2,
        #     "judgement": [false, false, true],
        #     "final_score": 2
        #     }
        # ]
        # }
        # ```
        for answer_index, answer in enumerate(answers):
            text = answer.lower()
            judgement = []

            has_final = "final answer" in text or text.strip().endswith("4") or "answer:" in text
            is_correct = "4" in text if "2+2" in prompt else False
            has_reasoning = any(token in text for token in ["because", "compute", "therefore", "="])

            checks = {
                "c1": has_final,
                "c2": is_correct,
                "c3": has_reasoning,
            }

            final_score = 0
            for item in rubric.rubrics:
                passed = checks.get(item.criterion_id, False)
                judgement.append(passed)
                if passed:
                    final_score += item.points

            scored_answers.append(
                AnswerScore(
                    answer_index=answer_index,
                    judgement=judgement,
                    final_score=final_score,
                )
            )

        return GroupVerifierScores(answers=scored_answers)


class ROPDPipeline:
    def __init__(self, teacher_client: TeacherClient, rubricator_client: RubricatorClient, verifier_client: VerifierClient):
        self.teacher_client = teacher_client
        self.rubricator_client = rubricator_client
        self.verifier_client = verifier_client

    def _build_shuffled_answer_items(
        self,
        uid: str,
        teacher_responses: List[str],
        student_group: List[str],
    ) -> List[AnswerItem]:
        answer_items = [
            AnswerItem(source="teacher", source_index=index, text=answer)
            for index, answer in enumerate(teacher_responses)
        ] + [
            AnswerItem(source="student", source_index=index, text=answer)
            for index, answer in enumerate(student_group)
        ]
        return sorted(answer_items, key=lambda item: self._answer_shuffle_key(uid=uid, item=item))

    # 混合教师和学生的答案（打乱）
    def _answer_shuffle_key(self, uid: str, item: AnswerItem) -> tuple[str, str, int]:
        digest = hashlib.sha256(
            f"{uid}\x1f{item.source}\x1f{item.source_index}\x1f{item.text}".encode("utf-8")
        ).hexdigest()
        return digest, item.source, item.source_index

    def _restore_scores_by_source(
        self,
        answer_items: List[AnswerItem],
        ordered_answer_scores: List[int],
        teacher_count: int,
        student_count: int,
    ) -> tuple[List[int], List[int]]:
        teacher_scores: List[int | None] = [None] * teacher_count
        student_scores: List[int | None] = [None] * student_count

        for item, score in zip(answer_items, ordered_answer_scores, strict=True):
            if item.source == "teacher":
                teacher_scores[item.source_index] = score
            elif item.source == "student":
                student_scores[item.source_index] = score
            else:
                raise ValueError(f"Unknown source: {item.source}")

        return [int(score) for score in teacher_scores], [int(score) for score in student_scores]

    def evaluate_pair(self, prompt: str, student_response: str, student_group: List[str]) -> PairResult:
        teacher_responses = self.teacher_client.generate(prompt)
        rubric = self.rubricator_client.generate(prompt, teacher_responses, student_group)

        uid = prompt
        answer_items = self._build_shuffled_answer_items(uid, teacher_responses, student_group)
        answers = [item.text for item in answer_items]
        verifier_scores = self.verifier_client.score_group(prompt, rubric, answers)

        ordered_answer_scores = [item.final_score for item in verifier_scores.answers]
        teacher_scores, student_scores = self._restore_scores_by_source(
            answer_items,
            ordered_answer_scores,
            teacher_count=len(teacher_responses),
            student_count=len(student_group),
        )

        target_student_index = student_group.index(student_response)
        student_score = student_scores[target_student_index]
        reward = student_score / rubric.maximum_score
        return PairResult(
            teacher_scores=teacher_scores,
            student_score=student_score,
            reward=reward,
        )


def compute_grpo_advantages(rewards: List[float]) -> List[float]:
    mean_reward = sum(rewards) / len(rewards)
    variance = sum((r - mean_reward) ** 2 for r in rewards) / len(rewards)
    std_reward = sqrt(variance) + 1e-8
    return [(r - mean_reward) / std_reward for r in rewards]


def main() -> None:
    prompt = "What is 2+2?"
    student_rollouts = [
        "2+2=4. Final answer: 4.",
        "I think it is 5.",
        "We compute 2+2=4, therefore the answer is 4.",
        "Final answer: 4",
    ]

    pipeline = ROPDPipeline(
        teacher_client=TeacherClient(),
        rubricator_client=RubricatorClient(),
        verifier_client=VerifierClient(),
    )

    pair_results = [pipeline.evaluate_pair(prompt, response, student_rollouts) for response in student_rollouts]
    rewards = [result.reward for result in pair_results]
    advantages = compute_grpo_advantages(rewards)

    print(f"Prompt: {prompt}\n")
    for idx, (response, result, adv) in enumerate(zip(student_rollouts, pair_results, advantages), start=1):
        print(f"[Rollout {idx}]")
        print(f"Student response : {response}")
        print(f"Teacher scores   : {result.teacher_scores}")
        print(f"Student score    : {result.student_score}")
        print(f"Reward           : {result.reward:.4f}")
        print(f"GRPO advantage   : {adv:.4f}")
        print()


if __name__ == "__main__":
    main()
