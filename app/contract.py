from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

RuleId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Rule(Contract):
    id: RuleId
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4500)]


class Ask(Contract):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
    rules: list[Rule] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def validate_rules(self):
        if len({rule.id for rule in self.rules}) != len(self.rules):
            raise ValueError("Rule IDs must be unique")
        if sum(len(rule.text) for rule in self.rules) > 4500:
            raise ValueError("Rule text exceeds 4500 characters in total")
        return self


class Decision(Contract):
    status: Literal["answered", "gap", "ambiguous"]
    rule_ids: list[RuleId] = Field(max_length=12)
    reason: ShortText
    answer: ShortText | None
    clarification: ShortText | None
    interpretations: list[ShortText] = Field(max_length=2)

    @model_validator(mode="after")
    def validate_decision(self):
        if len(set(self.rule_ids)) != len(self.rule_ids):
            raise ValueError("Rule references must be unique")
        if self.status == "answered":
            valid = self.answer and not self.clarification and not self.interpretations and self.rule_ids
        else:
            count = 2 if self.status == "ambiguous" else 0
            valid = not self.answer and self.clarification and len(set(self.interpretations)) == count and len(self.interpretations) == count
        if not valid:
            raise ValueError("Fields do not match the decision status")
        return self


class Answer(Decision):
    request_id: str
    release_version: str
    rules_digest: str
