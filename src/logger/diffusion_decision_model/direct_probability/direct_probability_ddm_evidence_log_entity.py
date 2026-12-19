from __future__ import annotations
from typing import Optional, TYPE_CHECKING
from dataclasses import dataclass, field
if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_detail_entity import direct_probability_ddm_log_detail_entity

@dataclass
class direct_probability_ddm_evidence_log_entity:

    evidence_number : Optional[int] = None
    text : Optional[str] = None
    token_count : Optional[int] = None
    instruction_tokens : Optional[list[int]] = None
    partial_prompt_tokens : Optional[list[int]] = None
    final_answer_tokens : Optional[list[int]] = None

    final_answer_loss : Optional[float] = None
    final_answer_loss_temperature_normalized: Optional[float] = None

    evidence_gain_loss : Optional[float] = None
    evidence_gain_loss_temperature_normalized: Optional[float] = None

    log_detail: Optional[direct_probability_ddm_log_detail_entity] = field(default=None,repr=False)

    def validate_partial(self): 
        if self.evidence_number is None:
            raise Exception('evidence number required')

        if self.text is None:
            raise Exception('text required')
        if self.log_detail is None:
            raise Exception('log_detail required')

    def validate(self): 
        if self.evidence_number is None:
            raise Exception('evidence number required')

        if self.token_count is None:
            raise Exception('token_count required')

        if self.final_answer_loss is None:
            raise Exception('final_answer_loss required')
        if self.final_answer_loss_temperature_normalized is None:
            raise Exception('final_answer_loss_temperature_normalized required')
        if self.evidence_gain_loss is None:
            raise Exception('evidence_gain_loss required')
        if self.evidence_gain_loss_temperature_normalized is None:
            raise Exception('evidence_gain_loss_temperature_normalized required')

        if self.text is None:
            raise Exception('text required')
        if self.log_detail is None:
            raise Exception('log_detail required')


    def to_text_token_list(self) -> list[int]: 
        return self.partial_prompt_tokens + self.instruction_tokens + self.final_answer_tokens

