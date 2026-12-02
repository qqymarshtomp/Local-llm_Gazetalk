from __future__ import annotations

import json
import unittest

from gazetalk_synthetic.behaviour import (
    PILOT_CONFIG_VERSION,
    make_behaviour_schedule,
)
from gazetalk_synthetic.constraints import (
    ConstraintConfig,
    check_dialogue_constraints,
)
from gazetalk_synthetic.controlled_schema import validate_content_plan
from gazetalk_synthetic.generate import _balanced_quotas
from gazetalk_synthetic.planning import PROFILES, plan_jobs
from gazetalk_synthetic.prompts import (
    PROMPT_VERSION,
    build_content_plan_prompt,
    build_patient_prompt,
)
from gazetalk_synthetic.schema import validate_dialogue_text


class V27Tests(unittest.TestCase):
    def test_version_identifiers_are_frozen(self) -> None:
        self.assertEqual(PROMPT_VERSION, "v2.7-pragmatic-dialogue")
        self.assertEqual(
            PILOT_CONFIG_VERSION,
            "v2.7-pragmatic-dialogue-pilot",
        )

    def test_balanced_plan(self) -> None:
        personas = [
            {
                "persona_id": f"P_{profile}",
                "profile": profile,
                "severity": "severe" if profile == "global" else "moderate",
            }
            for profile in PROFILES
        ]
        jobs = plan_jobs(
            personas,
            samples_per_persona=1,
            profile_counts=_balanced_quotas(20),
            seed=42,
            id_prefix="V27_",
        )
        self.assertEqual(len(jobs), 20)
        self.assertEqual(
            {
                profile: sum(job["profile"] == profile for job in jobs)
                for profile in PROFILES
            },
            {profile: 5 for profile in PROFILES},
        )

    def test_evaluated_schedule_checkpoint(self) -> None:
        job = {
            "persona_id": "SYN_BROCA_00081",
            "dialogue_id": "V27_SYN_BROCA_00081_D1",
            "profile": "broca",
            "severity": "moderate",
            "session_index": 1,
            "session_topic": "family",
        }
        schedule = make_behaviour_schedule(job, 42)
        self.assertEqual(
            schedule["scenario_variant"],
            {
                "temporal_mode": "past",
                "time_frame": "this morning",
                "social_frame": "with a family member",
                "discourse_goal": "describe one concrete event",
                "turn_progression": "main event -> compatible detail -> outcome",
            },
        )
        self.assertNotIn("length_calibration_band", schedule["style_specification"])
        self.assertEqual(
            [
                [event["type"] for event in turn["events"]]
                for turn in schedule["turns"]
            ],
            [[], ["filled_pause"], ["agrammatic_omission", "filled_pause"]],
        )

    def test_v27_prompts_do_not_contain_later_experimental_controls(self) -> None:
        job = {
            "persona_id": "SYN_BROCA_00081",
            "dialogue_id": "V27_SYN_BROCA_00081_D1",
            "profile": "broca",
            "severity": "moderate",
            "session_index": 1,
            "session_topic": "family",
        }
        schedule = make_behaviour_schedule(job, 42)
        _, plan_prompt = build_content_plan_prompt(job, schedule)
        self.assertIn("v2.7-pragmatic-dialogue", plan_prompt)
        self.assertNotIn("topic_grounding_terms", plan_prompt)
        self.assertNotIn("required_response_function", plan_prompt)

        content_turn = {
            "therapist_goal": "Ask about breakfast.",
            "intended_message": "I ate breakfast with my daughter.",
            "content_units": ["ate", "breakfast", "daughter"],
            "lexical_target": None,
            "misunderstood_message": None,
            "misunderstood_content_units": [],
            "support_options": [],
        }
        _, patient_prompt = build_patient_prompt(
            job=job,
            schedule=schedule,
            content_turn=content_turn,
            planned_events=[],
            therapist_utterance="What did you do this morning?",
            visible_history=[],
            patient_turn_index=1,
        )
        self.assertNotIn("length-calibration band", patient_prompt)

    def test_content_plan_validation_and_six_turn_schema(self) -> None:
        job = {
            "persona_id": "SYN_BROCA_00081",
            "dialogue_id": "V27_SYN_BROCA_00081_D1",
            "profile": "broca",
            "severity": "moderate",
            "session_index": 1,
            "session_topic": "family",
        }
        schedule = make_behaviour_schedule(job, 42)
        plan = {
            "opening_therapist_utterance": (
                "What did you do with your family member this morning?"
            ),
            "scenario_anchor": "breakfast",
            "turns": [
                {
                    "therapist_goal": "Ask about breakfast.",
                    "intended_message": "I ate breakfast with my daughter.",
                    "content_units": ["ate", "breakfast", "daughter"],
                    "lexical_target": None,
                    "misunderstood_message": None,
                    "misunderstood_content_units": [],
                    "support_options": [],
                },
                {
                    "therapist_goal": "Ask for a breakfast detail.",
                    "intended_message": "We had eggs for breakfast.",
                    "content_units": ["eggs", "breakfast"],
                    "lexical_target": None,
                    "misunderstood_message": None,
                    "misunderstood_content_units": [],
                    "support_options": [],
                },
                {
                    "therapist_goal": "Ask what followed breakfast.",
                    "intended_message": "We talked after breakfast.",
                    "content_units": ["talked", "breakfast"],
                    "lexical_target": None,
                    "misunderstood_message": None,
                    "misunderstood_content_units": [],
                    "support_options": [],
                },
            ],
        }
        self.assertIs(validate_content_plan(plan, schedule), plan)

        dialogue = {
            "dialogue": [
                {"speaker": "therapist", "utterance": "What happened?"},
                {"speaker": "patient", "utterance": "I ate breakfast."},
                {"speaker": "therapist", "utterance": "What did you eat?"},
                {"speaker": "patient", "utterance": "I had eggs."},
                {"speaker": "therapist", "utterance": "What happened next?"},
                {"speaker": "patient", "utterance": "We talked."},
            ]
        }
        self.assertEqual(
            validate_dialogue_text(json.dumps(dialogue)),
            dialogue,
        )

    def test_global_length_constraint_is_reported(self) -> None:
        dialogue = {
            "dialogue": [
                {"speaker": "therapist", "utterance": "What happened?"},
                {
                    "speaker": "patient",
                    "utterance": "I went to the shop with my daughter yesterday morning.",
                },
                {"speaker": "therapist", "utterance": "What did you buy?"},
                {"speaker": "patient", "utterance": "Bread."},
                {"speaker": "therapist", "utterance": "Anything else?"},
                {"speaker": "patient", "utterance": "Milk."},
            ]
        }
        issues = check_dialogue_constraints(
            "global",
            dialogue,
            config=ConstraintConfig(),
        )
        self.assertTrue(
            any(
                issue.code in {
                    "global_turn_unusually_long",
                    "global_turn_excessively_long",
                }
                for issue in issues
            )
        )


if __name__ == "__main__":
    unittest.main()
